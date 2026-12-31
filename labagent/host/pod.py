"""Runs ON a rented container (a RunPod pod), where there is no Docker: it takes the few `docker` commands the bench uses and starts the same programs
as plain processes. So a test is written once, and a pod runs the same server, load generator and settings as a VM.

What it can start: the pod's own image (the vLLM image it was created from), Python packages in their own venv (AgentX, lm-eval), and the official
releases of Prometheus, its node exporter and Grafana, checked against the publishers' SHA-256. NVIDIA's DCGM needs rights a pod does not have, so the GPU
readings come from nvidia-smi, under the names NVIDIA's exporter uses. Any other image is refused: a test that did not run must not look like one that did.
"""
import hashlib
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("LABAGENT_POD_ROOT", "/opt/labagent"))
PROGRAMS = {        # image: (url, sha256 from the publisher, the program in it)
    "prom/prometheus:v3.17.0": ("https://github.com/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.linux-amd64.tar.gz",
                                "9a73a05033c76ccec9dba2285eabdd897d347186908fa79417356f915fdb9427", "prometheus"),
    "prom/node-exporter:v1.13.1": ("https://github.com/prometheus/node_exporter/releases/download/v1.13.1/node_exporter-1.13.1.linux-amd64.tar.gz",
                                   "5c00c5234f1ee45900b25539a5a0ab82146a098c15c16a4ec3bc855b597a6477", "node_exporter"),
    "grafana/grafana:13.4.1": ("https://dl.grafana.com/oss/release/grafana-13.4.1.linux-amd64.tar.gz",
                               "b5b19a018c5cd20bb94b6fdbe248a1572a04a51b060e9cf4ee16275ccc8f32ba", "bin/grafana")}
EXPORTER = "nvcr.io/nvidia/k8s/dcgm-exporter:"
VALUES = ("--name", "--label", "--gpus", "--ulimit", "--env-file", "--network", "--entrypoint", "--pid", "--cap-add", "--ipc", "--shm-size", "-e", "-v", "-p", "-u")
# name of the reading: (nvidia-smi's field, factor to the exporter's unit)
READINGS = {"DCGM_FI_DEV_GPU_TEMP_CELSIUS": ("temperature.gpu", 1), "DCGM_FI_DEV_MEMORY_TEMP_CELSIUS": ("temperature.memory", 1),
            "DCGM_FI_DEV_BOARD_POWER_WATTS": ("power.draw", 1), "DCGM_FI_DEV_SM_CLOCK_HERTZ": ("clocks.sm", 1e6),
            "DCGM_FI_DEV_GPU_UTIL_RATIO": ("utilization.gpu", 0.01), "DCGM_FI_DEV_FB_USED_BYTES": ("memory.used", 2**20),
            "DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS": ("enforced.power.limit", 1), "DCGM_FI_DEV_MEMORY_CLOCK_HERTZ": ("clocks.mem", 1e6),
            "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL": ("ecc.errors.corrected.volatile.total", 1), "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL": ("ecc.errors.uncorrected.volatile.total", 1)}


class Refused(Exception):
    pass


# ---- images -------------------------------------------------------------------------------------------------------------------------------

def base_env():
    """An ssh login does not get the image's own environment (PATH, CUDA's library folders). The first process of the pod has it."""
    try:
        rows = Path("/proc/1/environ").read_bytes().split(b"\0")
        env = dict(r.decode("utf-8", "replace").split("=", 1) for r in rows if b"=" in r)
    except OSError:
        env = {}
    env = {**os.environ, **env}
    return {k: v for k, v in env.items() if not k.startswith("RUNPOD_") and k not in ("PUBLIC_KEY", "JUPYTER_PASSWORD")}


def own_image():
    return base_env().get("LABAGENT_IMAGE", "")


def made():
    f = ROOT / "images.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def program(image):
    return ROOT / "programs" / image.replace("/", "_").replace(":", "_")


def known(image):
    return image == own_image() or image.startswith(("python:", EXPORTER)) or image in made() or image in PROGRAMS and (program(image) / "ok").exists()


def pull(image):
    if known(image):
        return
    if image not in PROGRAMS:
        raise Refused(f"this machine is a container, started from {own_image() or 'an unknown image'}. It cannot run {image}")
    url, want, _ = PROGRAMS[image]
    folder = program(image)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    packed = folder / "download"
    with urllib.request.urlopen(url, timeout=60) as r, packed.open("wb") as f:
        shutil.copyfileobj(r, f)
    digest = hashlib.sha256()
    with packed.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            digest.update(part)
    if digest.hexdigest() != want:
        packed.unlink()
        raise Refused(f"{url} is not the file its publisher names: sha256 {digest.hexdigest()}")
    with tarfile.open(packed, encoding="utf-8") as t:
        t.extractall(folder, filter="data")
    packed.unlink()
    (folder / "ok").touch()


def venv(folder):
    for command in ([sys.executable, "-m", "venv", str(folder)], ["uv", "venv", "--seed", "--python", sys.executable, str(folder)]):
        shutil.rmtree(folder, ignore_errors=True)
        try:
            if subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=base_env()).returncode == 0 and (folder / "bin" / "pip").exists():
                return
        except OSError:
            pass
    raise Refused("could not make a Python environment: neither python3 -m venv nor uv works in this image")


# ---- boxes: what a container is on a pod ----------------------------------------------------------------------------------------------------

def box_dir(name):
    return ROOT / "boxes" / name


def load(name):
    f = box_dir(name) / "box.json"
    if not f.is_file():
        raise Refused(f"No such container: {name}")
    return json.loads(f.read_text(encoding="utf-8"))


def save(name, box):
    box_dir(name).mkdir(parents=True, exist_ok=True)
    (box_dir(name) / "box.json").write_text(json.dumps(box), encoding="utf-8")


def stat(pid):
    """(state, session) of a process, or None. The name in the middle may hold spaces and brackets."""
    try:
        rest = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()
        return rest[0], int(rest[3])
    except (OSError, IndexError, ValueError):
        return None


def running(box):
    """Nobody may collect a dead child here, so a zombie counts as gone."""
    s = stat(box["pid"]) if box.get("pid") else None
    return bool(s) and s[0] not in "ZX" and s[1] == box["pid"]


def kill(box):
    """Everything in the box's session: vLLM starts a process for every GPU. Wait until they are gone, because only then is the GPU's memory free."""
    for session in [p for p in [box.get("pid"), *box.get("forwards", [])] if p]:
        for _ in range(60):
            left = [int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit() and (stat(p.name) or ("Z", 0))[1] == session and stat(p.name)[0] not in "ZX"]
            if not left:
                break
            for pid in left:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.5)


def options(args):
    """docker's options, the image, and the command after it."""
    out, i = {}, 0
    while i < len(args) and args[i].startswith("-"):
        name, eq, value = args[i].partition("=") if args[i].startswith("--") else (args[i], "", "")
        if name in VALUES and not eq:
            i += 1
            value = args[i]
        elif name not in VALUES and name not in ("-d", "--rm"):
            raise Refused(f"option {name} is not supported on a pod")
        out.setdefault(name, []).append(value)
        i += 1
    if i >= len(args):
        raise Refused("no image")
    return out, args[i], args[i + 1:]


def make(args):
    opt, image, command = options(args)
    pull(image)
    name = (opt.get("--name") or [f"box-{os.getpid()}"])[0]
    if (box_dir(name) / "box.json").exists():
        raise Refused(f"the name {name} is already in use")
    env, secret = {}, {}
    for f in opt.get("--env-file", []):
        with open(f, encoding="utf-8") as fh:
            secret.update(line.rstrip("\n").split("=", 1) for line in fh if "=" in line)
    for e in opt.get("-e", []):
        k, eq, v = e.partition("=")
        env[k] = v if eq else os.environ.get(k, "")
    for v in opt.get("-v", []):
        source, target = v.split(":")[:2]
        if target == "/hf":
            folder = Path(source) if source.startswith("/") else ROOT / "volumes" / source
            folder.mkdir(parents=True, exist_ok=True)
            link = Path("/hf")
            if link.is_symlink():
                link.unlink()
            if link != folder:
                link.symlink_to(folder)
    device = (opt.get("--gpus") or [""])[0].strip('"')
    if device.startswith("device="):
        env["CUDA_VISIBLE_DEVICES"] = device[len("device="):]
    box = {"image": image, "labels": opt.get("--label", []), "env": env, "ports": opt.get("-p", []), "folder": ""}
    entry = opt.get("--entrypoint", [])
    if image.startswith("python:"):
        box["folder"] = str(ROOT / "venvs" / f"{name}-{int(time.time())}")
        venv(Path(box["folder"]))
    elif image in made():
        box["folder"] = made()[image]
    elif image in PROGRAMS:
        home = next(p for p in program(image).iterdir() if p.is_dir())
        entry = [str(home / PROGRAMS[image][2])]
        if "grafana" in image:
            entry += ["server", "--homepath", str(home)]
            env["GF_PATHS_DATA"] = str(ROOT / "grafana")
        command = [c for c in command if c != "--path.rootfs=/host"]      # there is no other root than the pod's own
    elif image.startswith(EXPORTER):
        entry = [sys.executable, os.path.abspath(__file__), "exporter"]
    box["command"] = entry + command
    save(name, box)
    return name, box, secret, opt


def environment(box, secret=None):
    env = {**base_env(), **box["env"], **(secret or {})}
    if box["folder"]:
        env.update(VIRTUAL_ENV=box["folder"], PATH=f"{box['folder']}/bin:{env.get('PATH', '')}")
        env.pop("PYTHONPATH", None)
    return env


def start(name, box, secret=None, wait=False):
    if name == "labagent-client":                               # a new container has an empty /tmp/out. Here the last run's numbers would still be there
        shutil.rmtree("/tmp/out", ignore_errors=True)
    env = environment(box, secret)
    program_path = shutil.which(box["command"][0], path=env.get("PATH"))
    if not program_path:
        raise Refused(f"{box['command'][0]} is not in this image")
    log = None if wait else (box_dir(name) / "log").open("ab")
    p = subprocess.Popen([program_path, *box["command"][1:]], env=env, start_new_session=True, stdin=None if wait else subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT if log else None)
    box["pid"] = p.pid
    box["forwards"] = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "forward", *x.split(":")[-2:]], start_new_session=True, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid for x in box["ports"]]
    save(name, box)
    return p.wait() if wait else 0


def remove(name):
    kill(load(name))
    shutil.rmtree(box_dir(name), ignore_errors=True)
    if name == "labagent-prometheus":
        shutil.rmtree("/prometheus", ignore_errors=True)
    if name == "labagent-grafana":
        shutil.rmtree(ROOT / "grafana", ignore_errors=True)


# ---- what Docker or NVIDIA's exporter would do ------------------------------------------------------------------------------------------------

def forward(listen, target):
    """`-p 127.0.0.1:19800:8000`: Prometheus reads vLLM's numbers there."""
    s = socket.create_server(("127.0.0.1", int(listen)))

    def pump(a, b):
        try:
            while True:
                data = a.recv(65536)
                if not data:
                    break
                b.sendall(data)
        except OSError:
            pass
        for x in (a, b):
            try:
                x.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def serve(c):
        try:
            t = socket.create_connection(("127.0.0.1", int(target)), 10)
            t.settimeout(None)
        except OSError:
            c.close()
            return
        back = threading.Thread(target=pump, args=(t, c), daemon=True)
        back.start()
        pump(c, t)
        back.join()
        c.close()
        t.close()
    while True:
        threading.Thread(target=serve, args=(s.accept()[0],), daemon=True).start()


def smi(fields):
    r = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(["index", "uuid", "name", *fields]), "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", timeout=20)
    return [[c.strip() for c in row.split(",")] for row in r.stdout.splitlines()] if r.returncode == 0 else []


def exposition(names, rows):
    """Prometheus' text format. A reading this card does not have ("[N/A]") is left out."""
    out = []
    for i, name in enumerate(names):
        for row in rows:
            try:
                value = float(row[3 + i]) * READINGS[name][1]
            except (ValueError, IndexError):
                continue
            out.append(f'{name}{{gpu="{row[0]}",UUID="{row[1]}",modelName="{row[2]}"}} {value:.10g}')
    return "\n".join(out) + "\n"


def exporter(args):
    given = dict(zip(args[::2], args[1::2]))
    wanted = [line.split(",")[0].strip() for line in Path(given["-f"]).read_text(encoding="utf-8").splitlines()]
    names = [n for n in wanted if n in READINGS and smi([READINGS[n][0]])]      # one field a driver does not know would fail the whole question
    host, port = given["-a"].rsplit(":", 1)

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = exposition(names, smi([READINGS[n][0] for n in names])).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    http.server.ThreadingHTTPServer((host, int(port)), Page).serve_forever()


# ---- the commands ---------------------------------------------------------------------------------------------------------------------------------

def copy(source, target):
    if target == "-":                                           # a box's files are the pod's files
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", encoding="utf-8") as t:
            path = Path(source.split(":", 1)[1])
            t.add(path, arcname=path.name)
        return
    to = Path(target.split(":", 1)[1])
    if Path(source).is_dir():
        shutil.copytree(source, to, dirs_exist_ok=True)
    else:
        shutil.copy(source, to)


def main(argv):
    what, args = argv[0], argv[1:]
    if what == "forward":
        forward(*args)
    elif what == "exporter":
        exporter(args)
    elif what == "info":
        print(ROOT)
    elif what == "own-image":
        print(own_image())
    elif what == "pull":
        pull(args[-1])
        print(args[-1])
    elif what == "image":                                       # image inspect [-f ...] IMAGE
        if not known(args[-1]):
            return 1
        if "-f" in args:
            name, _, digest = args[-1].partition("@")
            print(f"{name.rsplit(':', 1)[0]}@{digest}" if digest else "")
    elif what == "ps":
        want = [args[i + 1].partition("label=")[2] for i, a in enumerate(args) if a == "--filter"]
        for f in sorted((ROOT / "boxes").glob("*/box.json")):
            box = json.loads(f.read_text(encoding="utf-8"))
            if all(w in box["labels"] for w in want):
                print(f.parent.name)
    elif what == "create":
        name, box, _, _ = make(args)
        print(name)
    elif what == "start":
        for name in args:
            start(name, load(name))
    elif what == "run":
        name, box, secret, opt = make(args)
        if "-d" in opt:
            start(name, box, secret)
            print(name)
            return 0
        try:
            return start(name, box, secret, wait=True)
        finally:
            if "--rm" in opt and (box_dir(name) / "box.json").exists():
                remove(name)
    elif what == "exec":
        later = args[0] == "-d"
        name, command = args[later], args[later + 1:]
        box = load(name)
        if not running(box):
            raise Refused(f"container {name} is not running")
        if command[0] == "wget":                                # not every image has it
            sys.stdout.write(urllib.request.urlopen(command[-1], timeout=120).read().decode("utf-8", "replace"))
        elif later:
            subprocess.Popen(command, env=environment(box), start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            return subprocess.run(command, env=environment(box)).returncode
    elif what == "inspect":
        print(str(running(load(args[-1]))).lower())
    elif what == "logs":
        load(args[-1])
        f = box_dir(args[-1]) / "log"
        sys.stdout.flush()
        if f.exists():
            subprocess.run(["tail", "-n", args[args.index("--tail") + 1] if "--tail" in args else "+1", str(f)])
    elif what == "cp":
        copy(*args)
    elif what == "commit":
        images = made()
        images[args[1]] = load(args[0])["folder"]
        (ROOT / "images.json").write_text(json.dumps(images), encoding="utf-8")
        print(args[1])
    elif what == "rm":
        rc = 0
        for name in [a for a in args if not a.startswith("-")]:
            try:
                remove(name)
                print(name)
            except Refused as e:
                print(f"Error: {e}", file=sys.stderr)
                rc = 1
        return rc
    else:
        raise Refused(f"{what} is not supported on a pod")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (Refused, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(125)
