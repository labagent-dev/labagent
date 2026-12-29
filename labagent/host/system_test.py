"""Runs INSIDE the vLLM container (its text is passed to python3 -c): short speed tests of the CPU, memory, disk, network and GPUs.
One JSON object per test on stdout, with an `error` when a test could not run. The last is {"done": true}. fio and sysbench are installed in the
container only. SYSTEM_CPU=N (N made-up GPUs), SYSTEM_SKIP and SYSTEM_SIZE are for trying it without a GPU."""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request

SECONDS = int(os.environ.get("SYSTEM_SECONDS", "10"))
DISK_GB = int(os.environ.get("SYSTEM_DISK_GB", "4"))
FOLDER = os.environ.get("SYSTEM_FOLDER", "/hf")
SKIP = os.environ.get("SYSTEM_SKIP", "").split(",")
FAKE = int(os.environ.get("SYSTEM_CPU", "0"))
SIZE = int(os.environ.get("SYSTEM_SIZE", "8192"))
CLOUDFLARE = "https://speed.cloudflare.com"
MODEL = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors"     # 1.5 GB, public
AGENT = {"User-Agent": "Mozilla/5.0 labagent"}
LANE = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}       # GB/s for one PCIe lane, one way


def say(**k):
    print(json.dumps(k), flush=True)


def tell(name, work):
    if name in SKIP:
        return
    try:
        say(test=name, **work())
    except Exception as e:
        say(test=name, error=f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")


def sh(*cmd, timeout=300):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} ended with {r.returncode}: " + " ".join((r.stderr or r.stdout).split())[-200:])
    return r.stdout


def number(pattern, text):
    m = re.search(pattern, text)
    if not m:
        raise RuntimeError("the output is not readable")
    return float(m.group(1))


def tools():
    env = ["env", "DEBIAN_FRONTEND=noninteractive"]
    sh(*env, "apt-get", "update", "-q")
    sh(*env, "apt-get", "install", "-yq", "--no-install-recommends", "fio", "sysbench")
    return {"fio": sh("fio", "--version").strip(), "sysbench": sh("sysbench", "--version").strip()}


def cpu():
    name = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo", encoding="utf-8") if l.startswith("model name")), "") if os.path.exists("/proc/cpuinfo") else ""
    threads = os.cpu_count() or 1
    run = lambda n: round(number(r"events per second:\s*([\d.]+)", sh("sysbench", "cpu", "--cpu-max-prime=20000", f"--threads={n}", f"--time={SECONDS}", "run")))      # noqa: E731
    return {"model": name, "threads": threads, "events_s_one_thread": run(1), "events_s_all_threads": run(threads)}


def memory():
    out = {}
    for way in ("read", "write"):       # 64 MB for each thread, so the CPU's cache cannot hold it
        text = sh("sysbench", "memory", "--memory-block-size=64M", "--memory-total-size=1000T", f"--memory-oper={way}", f"--threads={os.cpu_count() or 1}", f"--time={SECONDS}", "run")
        out[way + "_gb_s"] = round(number(r"\(([\d.]+) MiB/sec\)", text) * 2 ** 20 / 1e9, 1)
    return out


def disk():
    path, out = os.path.join(FOLDER, "labagent-disk-test"), {}
    try:
        for name, rw, bs, jobs, way in (("write", "write", "1M", 1, "write"), ("read", "read", "1M", 1, "read"), ("random_read", "randread", "4k", 4, "read"),
                                        ("random_write", "randwrite", "4k", 4, "write")):
            text = sh("fio", "--name=t", f"--filename={path}", f"--size={DISK_GB}G", f"--rw={rw}", f"--bs={bs}", f"--numjobs={jobs}", "--iodepth=32", "--ioengine=libaio",
                      "--direct=1", "--time_based", f"--runtime={SECONDS}", "--group_reporting", "--output-format=json", timeout=900)
            got = json.loads(text[text.index("{"):])["jobs"][0][way]
            if name.startswith("random"):
                out[name + "_iops"] = round(got["iops"])
                out[name + "_ms_p99"] = round(got["clat_ns"]["percentile"]["99.000000"] / 1e6, 2)
            else:
                out[name + "_mb_s"] = round(got["bw_bytes"] / 1e6)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    return out


def fetch(requests):
    """Mbit/s over 8 connections. `requests(n)` makes the n-th request; a request with a body is an upload."""
    total, errors, turn, lock = [0], [], [0], threading.Lock()
    began = time.monotonic()
    end = began + SECONDS

    def work():
        buf = bytearray(2 ** 20)
        while time.monotonic() < end:
            with lock:
                n = turn[0]
                turn[0] += 1
            r = requests(n)
            try:
                with urllib.request.urlopen(r, timeout=20) as f:
                    if r.data:
                        f.read()
                        with lock:
                            total[0] += len(r.data)
                        continue
                    while time.monotonic() < end:
                        got = f.readinto(buf)
                        if not got:
                            break
                        with lock:
                            total[0] += got
            except OSError as e:
                errors.append(str(e))
                return
    workers = [threading.Thread(target=work) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if not total[0]:
        raise RuntimeError(errors[0] if errors else "nothing was transferred")
    return round(total[0] * 8 / (time.monotonic() - began) / 1e6)


def network():
    waits = []
    for _ in range(6):
        t = time.monotonic()
        urllib.request.urlopen(urllib.request.Request(CLOUDFLARE + "/__down?bytes=0", headers=AGENT), timeout=20).read()
        waits.append(time.monotonic() - t)
    body, part = bytes(8 * 10 ** 6), 64 * 10 ** 6
    out = {"https_request_ms": round(sorted(waits)[len(waits) // 2] * 1000)}
    jobs = {"download_mbit_s": lambda n: urllib.request.Request(CLOUDFLARE + "/__down?bytes=50000000", headers=AGENT),
            "upload_mbit_s": lambda n: urllib.request.Request(CLOUDFLARE + "/__up", data=body, headers={**AGENT, "Content-Type": "application/octet-stream"}),
            "hugging_face_mbit_s": lambda n: urllib.request.Request(MODEL, headers={**AGENT, "Range": f"bytes={n % 23 * part}-{(n % 23 + 1) * part - 1}"})}
    for name, job in jobs.items():
        try:
            out[name] = fetch(job)
        except RuntimeError as e:
            out.setdefault("not_measured", []).append(f"{name}: {str(e)[:120]}")
    return out


def software():
    import importlib.metadata as m
    t = time.monotonic()
    import torch
    took = round(time.monotonic() - t, 1)
    try:
        vllm = m.version("vllm")
    except m.PackageNotFoundError:
        vllm = None
    nccl = None if FAKE else ".".join(map(str, torch.cuda.nccl.version()))
    return {"import_torch_s": took, "torch": torch.__version__, "cuda": torch.version.cuda, "nccl": nccl, "vllm": vllm}


def rate(sync, work, amount, seconds=2.0):
    """amount per second, after one round that does not count."""
    work()
    sync()
    n, t = 0, time.monotonic()
    while time.monotonic() - t < seconds:
        for _ in range(4):
            work()
        sync()
        n += 4
    return amount * n / (time.monotonic() - t)


def gpu(i):
    import torch
    dev = torch.device("cpu") if FAKE else torch.device("cuda", i)
    sync = (lambda: None) if FAKE else (lambda: torch.cuda.synchronize(dev))
    n = 2 ** 28 if not FAKE else 2 ** 22
    host = torch.ones(n, dtype=torch.uint8, pin_memory=not FAKE)
    a, b = torch.zeros(n, dtype=torch.uint8, device=dev), torch.zeros(n, dtype=torch.uint8, device=dev)
    out = {"gpu": i, "to_gpu_gb_s": rate(sync, lambda: a.copy_(host, non_blocking=True), n / 1e9), "from_gpu_gb_s": rate(sync, lambda: host.copy_(a, non_blocking=True), n / 1e9),
           "memory_gb_s": rate(sync, lambda: b.copy_(a), 2 * n / 1e9)}                 # a copy reads and writes
    del a, b
    for name, kind in (("tflops_32bit", torch.float32), ("tflops_bf16", torch.bfloat16)):
        x, y = (torch.randn(SIZE, SIZE, device=dev, dtype=kind) for _ in range(2))
        z = torch.empty(SIZE, SIZE, device=dev, dtype=kind)
        out[name] = rate(sync, lambda: torch.matmul(x, y, out=z), 2 * SIZE ** 3 / 1e12)
    out = {k: v if k == "gpu" else round(v, 1) for k, v in out.items()}
    if not FAKE:
        w = sh("nvidia-smi", "-i", str(i), "--query-gpu=pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader").split(",")
        try:
            out["pcie"], out["pcie_max_gb_s"] = f"Gen{int(w[0])} x{int(w[1])}", round(LANE[int(w[0])] * int(w[1]), 1)
        except (KeyError, ValueError, IndexError):
            pass
    return out


def links(count):
    """From each GPU to the next, one pair at a time."""
    import torch
    out = {}
    for i in range(count):
        j = (i + 1) % count
        a, b = (torch.zeros(2 ** 22 if FAKE else 2 ** 28, dtype=torch.uint8, device="cpu" if FAKE else f"cuda:{d}") for d in (i, j))
        out[f"{i} to {j}"] = round(rate((lambda: None) if FAKE else (lambda: (torch.cuda.synchronize(i), torch.cuda.synchronize(j))), lambda: b.copy_(a, non_blocking=True), a.numel() / 1e9), 1)
    return {"gb_s": out}


tell("tools", tools)
tell("cpu", cpu)
tell("memory", memory)
tell("disk", disk)
tell("network", network)
tell("software", software)
try:
    import torch
    count = FAKE or torch.cuda.device_count()
except Exception as e:
    count = 0
    say(test="gpu", error=str(e)[:300])
if not count:
    say(test="gpu", error="PyTorch finds no GPU")
for k in range(count):
    tell("gpu", lambda: gpu(k))
if count > 1:
    tell("links", lambda: links(count))
say(done=True)
