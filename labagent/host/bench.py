"""`labagent audit`: run a profile's steps on a GPU machine over ssh. Every step is a plain shell script, so --dry-run can show it.

The machine is checked first and again at the end. One vLLM container is started, measured from inside and removed. The image and the model
stay in Docker's storage, so a second run starts faster.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from shlex import quote
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import agentx, check, metrics, profile as profiles, security, specs
from .profile import CLIENTS, VLLM_CUDA12, VLLM_IMAGE

BOX = "labagent-bench"
POD = "/opt/labagent"        # on a rented container: pod.py and everything it starts
AIPERF_BOX = "labagent-aiperf"
DIAG_TIME = {1: "seconds", 2: "up to 10 minutes", 3: "10 to 35 minutes", 4: "45 minutes to over 2 hours"}   # NVIDIA's times for 4 and 8 GPUs
SIZES = {"diag": 3, "power": 3, "nvbandwidth": 3, "nccl": 10, "stream": 8, "hpl": 8}     # GB to download, for the message: 2.7 for DCGM, 9.1 for NVIDIA's PyTorch, 7.9 for its HPC benchmarks, and about 10 for vLLM
BANDWIDTH = {"host_to_device_memcpy_ce": "to_gpu_gb_s", "device_to_host_memcpy_ce": "from_gpu_gb_s", "host_to_device_bidirectional_memcpy_ce": "to_gpu_both_ways_gb_s",
             "device_to_host_bidirectional_memcpy_ce": "from_gpu_both_ways_gb_s", "device_local_copy": "local_copy_gb_s", "host_device_latency_sm": "latency_ns"}
BETWEEN = {"device_to_device_memcpy_read_ce": "one way", "device_to_device_bidirectional_memcpy_read_ce": "while the other way is busy too"}     # one number for each pair of GPUs
JQ = "ghcr.io/jqlang/jq:1.7.1"  # ClusterMAX needs jq: the project's own image holds it as one file
PIP = "python:3.12-slim"
BURN_DROP_PCT = 10.0            # labagent's own limits, not NVIDIA's: some loss is normal as a cold GPU warms up
BURN_LOAD_PCT = 75.0            # of the power limit. NVIDIA's own power test asks for the same share
BURN_UNEVEN_PCT = 5.0           # GPUs of one model in one machine
THROTTLE = {0x08: "hardware slowdown", 0x20: "software thermal limit", 0x40: "hardware thermal limit", 0x80: "power brake"}   # NVML's reason bits
PERSISTENCE = 29                # DCGM_FR_PERSISTENCE_MODE in NVIDIA's dcgm_errors.h
REFUSED = re.compile(r"HTTP Error (403|429)")
NCCL_REFERENCE_BYTES = 16 * 1024 ** 3     # the size the published NCCL results in cards/ were measured with
REFERENCE_PCT = 90.0            # of a published result of a healthy machine with the same card. labagent's own limit, a warning and never a failure
LINK_PCT = 50.0                 # of what the PCIe link can carry. A healthy one reaches about 80
SPEC_PCT = 50                   # of NVIDIA's peak figure. labagent's own limit: peaks are never reached, and how close a healthy card comes differs per model
SYSTEM_UNEVEN_PCT = 10.0        # a short test, so more room than in the burn
VLLM_GB = 35                    # the unpacked vLLM image, when it still has to come
SPREAD_PCT = 5.0                # repeats further apart than this are reported as unsteady
METRICS = {"output_tok_s": "output_throughput", "total_tok_s": "total_token_throughput", "requests_s": "request_throughput",
           "ttft_ms_p50": "p50_ttft_ms", "ttft_ms_p95": "p95_ttft_ms", "ttft_ms_p99": "p99_ttft_ms",
           "tpot_ms_p50": "p50_tpot_ms", "tpot_ms_p95": "p95_tpot_ms", "e2e_ms_p50": "p50_e2el_ms", "e2e_ms_p95": "p95_e2el_ms"}
HEALTH = "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=5)"


class BenchError(ValueError):
    """A step could not do its work, and why. The steps after it do not run."""


class DoesNotFit(BenchError):
    """This model needs a bigger machine. The others go on."""


# ---- the scripts -----------------------------------------------------------------------------------------------------------------------

def _gpu_env(image: str) -> str:
    """These images refuse to start on a driver without their exact CUDA version, or on a GeForce card, although NVIDIA supports every CUDA 13 build
    from R580 on and every CUDA 12 build from R525 on. _suit has already matched image and driver, so that check is switched off for them."""
    return "-e NVIDIA_DISABLE_REQUIRE=1 " if image in (VLLM_IMAGE, VLLM_CUDA12) else ""


def _flags(args: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for k, v in args.items():
        if v is False or v is None:
            continue
        out.append(f"--{k}")
        if v is not True:
            out += [str(x) for x in v] if isinstance(v, list) else [json.dumps(v) if isinstance(v, dict) else str(v)]
    return out


def diag_start_script(step: Dict[str, Any], docker: str) -> str:
    """DCGM from NVIDIA's own image, so nothing is installed on the machine and every machine gets the same version. The test itself runs
    detached (level 4 can take hours) and leaves its exit code in a file when it is done."""
    what = str(step["level"]) if step["use"] == "diag" else f"targeted_power -p 'targeted_power.test_duration={step['minutes'] * 60};targeted_power.is_allowed=true'"
    test = f"dcgmi diag -r {what} -j >/tmp/diag.json 2>/tmp/diag.err; echo $? >/tmp/diag.rc"
    return f"""set -e
{docker} run -d --name {BOX} --label labagent=bench --gpus all --ipc=host {quote(step['image'])} -n -b 127.0.0.1 --log-level NONE -f - >/dev/null
n=0
until {docker} exec {BOX} dcgmi discovery -l >/dev/null 2>&1; do
  n=$((n+1)); if [ $n -ge 30 ]; then {docker} logs --tail 20 {BOX} >&2; exit 1; fi; sleep 2
done
{docker} exec -d {BOX} sh -c {quote(test)}
"""


def diag_state_script(docker: str) -> str:
    return f"""if [ "$({docker} inspect -f '{{{{.State.Running}}}}' {BOX} 2>/dev/null)" != true ]; then echo stopped
elif {docker} exec {BOX} test -s /tmp/diag.rc; then echo done; else echo true; fi
"""


def diag_result_script(docker: str) -> str:
    return f"""echo "@@ rc $({docker} exec {BOX} cat /tmp/diag.rc)"
{docker} exec {BOX} cat /tmp/diag.json; echo; echo '@@ err'; {docker} exec {BOX} tail -c 4000 /tmp/diag.err
"""


def prepare_script(step: Dict[str, Any], docker: str) -> str:
    """Pull the image, say how much room there is where Docker keeps its files, and clear a container an earlier run left behind."""
    where = quote(step["cache"]) if step.get("cache", "").startswith("/") else f'"$({docker} info -f \'{{{{.DockerRootDir}}}}\')"'
    sudo = "sudo -n " if docker.startswith("sudo") else ""
    return f"""set -e
old=$({docker} ps -aq --filter label=labagent=bench)
if [ -n "$old" ]; then {docker} rm -f $old >/dev/null; fi
d={where}
while ! {sudo}test -d "$d"; do d=$(dirname "$d"); done
echo "free_kb=$({sudo}df -Pk "$d" | awk 'NR==2 {{print $4}}')"
if {docker} image inspect {quote(step['image'])} >/dev/null 2>&1; then echo cached=yes; else echo cached=no; fi
"""


def pull_script(step: Dict[str, Any], docker: str) -> str:
    return f"""set -e
{docker} image inspect {quote(step['image'])} >/dev/null 2>&1 || {docker} pull -q {quote(step['image'])} </dev/null >&2
{docker} image inspect -f '{{{{join .RepoDigests " "}}}}' {quote(step['image'])}
"""


def serve_script(step: Dict[str, Any], docker: str, gpus: int, token: bool = False) -> str:
    device = "all" if step["gpus"] == "all" else '"device=' + ",".join(map(str, range(gpus))) + '"'
    serve = ["serve", step["model"], "--host", "0.0.0.0", "--port", "8000", "--tensor-parallel-size", str(gpus), "--seed", str(step["seed"]),
             "--no-enable-prefix-caching"]                      # repeats send the same prompts: a cache would make every repeat but the first look fast
    if step["revision"]:
        serve += ["--revision", step["revision"]]
    # The token goes in through a pipe, never on a command line.
    pre, env = ('printf \'HF_TOKEN=%s\\n\' "$HF_TOKEN" | ', " --env-file /dev/stdin") if token else ("", "")
    return (f"{pre}{docker} run -d --name {BOX} --label labagent=bench {metrics.PUBLISH} --gpus {quote(device)} --ipc=host{env} {_gpu_env(step['image'])}-e HF_HOME=/hf -v {quote(step['cache'])}:/hf "
            f"--entrypoint vllm {quote(step['image'])} {' '.join(quote(a) for a in serve + _flags(step['args']))}\n")


def ready_script(docker: str) -> str:
    return f"""if [ "$({docker} inspect -f '{{{{.State.Running}}}}' {BOX} 2>/dev/null)" != true ]; then echo stopped; {docker} logs --tail 600 {BOX} 2>&1; exit 0; fi
if {docker} exec {BOX} python3 -c {quote(HEALTH)} >/dev/null 2>&1; then echo ready; else echo waiting; fi
"""


def versions_script(step: Dict[str, Any], docker: str) -> str:
    folder = "/hf/hub/models--" + step["model"].replace("/", "--")
    return f"""echo "vllm=$({docker} exec {BOX} python3 -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)"
echo "snapshots=$({docker} exec {BOX} ls {quote(folder + '/snapshots')} 2>/dev/null | tr '\\n' ' ')"
echo "main=$({docker} exec {BOX} cat {quote(folder + '/refs/main')} 2>/dev/null)"
"""


def warmups_for(step: Dict[str, Any], users: int) -> int:
    return step["warmups_per_user"] * users or step["warmups"]


def requests_for(step: Dict[str, Any], users: int) -> int:
    return max(step["min_requests"], users * step["requests_per_user"])


def _measured(before: str, command: str, result: str) -> str:
    """Run a load generator while nvidia-smi samples power and heat, then print its result file and the samples."""
    return f"""t=$(mktemp); trap 'kill $p 2>/dev/null; rm -f "$t"' EXIT
{before}
nvidia-smi --query-gpu=index,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 >"$t" 2>/dev/null </dev/null & p=$!
{command}
rc=$?
kill $p 2>/dev/null
[ $rc = 0 ] || exit $rc
echo '@@ result'; {result}; echo
echo '@@ gpu'; cat "$t"
"""


def aiperf_script(step: Dict[str, Any], docker: str, work: Dict[str, Any], users: int, revision: str) -> str:
    """The same load from NVIDIA's AIPerf. It has its own container (it needs an older Python than the vLLM image has), inside the server's network, so
    no port is opened. Its prompts are other text than vLLM's, of the same length."""
    folder = f"/hf/hub/models--{step['model'].replace('/', '--')}/snapshots/{revision}"
    pinned = bool(re.fullmatch(r"[0-9a-f]{40}", revision))
    cmd = ["aiperf", "profile", "--model", step["model"], "--url", "http://127.0.0.1:8000", "--endpoint-type", "completions", "--streaming", "--use-server-token-count",
           "--tokenizer", folder if pinned else step["model"], "--isl", str(work["input_tokens"]), "--isl-stddev", "0", "--osl", str(work["output_tokens"]), "--osl-stddev", "0",
           "--extra-inputs", "ignore_eos:true", "temperature:0", "--concurrency", str(users), "--request-count", str(requests_for(step, users)),
           *(["--warmup-request-count", str(warmups_for(step, users))] if warmups_for(step, users) else []), "--random-seed", str(step["seed"]),
           *(["--goodput", f"time_to_first_token:{step['goodput']['ttft_ms']} inter_token_latency:{step['goodput']['tpot_ms']}"] if step["goodput"] else []),
           "--no-gpu-telemetry", "--no-server-metrics", "--export-level", "summary", "--ui", "none", "--artifact-dir", "/tmp/aiperf"]
    run = (f"{docker} run --name {AIPERF_BOX} --label labagent=bench --network container:{BOX} -v {quote(step['cache'])}:/hf:ro -e HOME=/tmp"
           f"{' -e HF_HUB_OFFLINE=1' if pinned else ''} --entrypoint aiperf {quote(step['aiperf_image'])} {' '.join(quote(a) for a in cmd[1:])} </dev/null >&2")
    gone = f"{docker} rm -f {AIPERF_BOX} >/dev/null 2>&1"
    return _measured(gone, run, f"{docker} cp {AIPERF_BOX}:/tmp/aiperf/profile_export_aiperf.json - | tar -xO; {gone}")


def load_script(step: Dict[str, Any], docker: str, work: Dict[str, Any], users: int) -> str:
    cmd = ["vllm", "bench", "serve", "--host", "127.0.0.1", "--port", "8000", "--model", step["model"], "--dataset-name", "random",
           "--random-input-len", str(work["input_tokens"]), "--random-output-len", str(work["output_tokens"]), "--ignore-eos", "--temperature", "0",
           "--num-prompts", str(requests_for(step, users)), "--max-concurrency", str(users), "--num-warmups", str(warmups_for(step, users)), "--seed", str(step["seed"]),
           "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99", "--disable-tqdm",
           "--save-result", "--result-dir", "/tmp", "--result-filename", "labagent.json"]
    if re.fullmatch(r"[0-9a-f]{40}", step["revision"]):         # a branch name has no folder of its own. The client loads the tokenizer itself: from the snapshot the server already fetched
        cmd += ["--tokenizer", f"/hf/hub/models--{step['model'].replace('/', '--')}/snapshots/{step['revision']}"]
    return _measured(f"{docker} exec {BOX} rm -f /tmp/labagent.json", f"{docker} exec {BOX} {' '.join(quote(a) for a in cmd)} </dev/null >&2", f"{docker} exec {BOX} cat /tmp/labagent.json")


def burn_script(step: Dict[str, Any], docker: str) -> str:
    """Detached, so a dropped connection does not end it. It stops by itself when the time is up."""
    code = Path(__file__).with_name("burn_gpu.py").read_text(encoding="utf-8")
    return (f"{docker} run -d --name {BOX} --label labagent=bench --gpus all --ipc=host {_gpu_env(step['image'])}-e BURN_MINUTES={step['minutes']} -e BURN_MEMORY={step['memory']} "
            f"--entrypoint python3 {quote(step['image'])} -c {quote(code)}\n")


def system_script(step: Dict[str, Any], docker: str) -> str:
    """Detached like the burn. The disk test writes where the models are kept, because that is the disk that matters."""
    code = Path(__file__).with_name("system_test.py").read_text(encoding="utf-8")
    return (f"{docker} run -d --name {BOX} --label labagent=bench --gpus all --ipc=host {_gpu_env(step['image'])}-v {quote(step['cache'])}:/hf -e SYSTEM_SECONDS={step['seconds']} "
            f"-e SYSTEM_DISK_GB={step['disk_gb']} -e SYSTEM_SKIP={','.join(k for k in ('network', 'gpu') if not step[k])} --entrypoint python3 {quote(step['image'])} -c {quote(code)}\n")


def nvbandwidth_script(step: Dict[str, Any], docker: str, cuda: int = 13) -> str:
    """NVIDIA's nvbandwidth, as built by NVIDIA for its DCGM image."""
    program = f"/usr/libexec/datacenter-gpu-manager-4/plugins/cuda{cuda}/nvbandwidth"
    return f"{docker} run --rm --name {BOX} --label labagent=bench --gpus all --entrypoint {program} {quote(step['image'])} -j -t {' '.join([*BANDWIDTH, *BETWEEN])} </dev/null\n"


def nccl_script(step: Dict[str, Any], docker: str, gpus: int) -> str:
    """NVIDIA's NCCL tests, one after the other. Each value that arrives is checked (-c 1). The first test that fails ends the step."""
    run = (f"{docker} run --rm --name {BOX} --label labagent=bench --gpus all --ipc=host --ulimit memlock=-1 --entrypoint $t\"_perf\" {quote(step['image'])} "
           f"-g {gpus} -b 1M -e {step['max_bytes']} -f 2 -c 1 </dev/null 2>&1")
    return f"for t in {' '.join(step['tests'])}; do\n  echo \"@@ $t\"\n  {run} || exit $?\ndone\n"


# The options NVIDIA gives for running this image: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/hpc-benchmarks
# No network: these tests stay inside one machine, and UCX, which HPL talks through, hung for ever while it looked at the network of a JarvisLabs VM (2026-12-30)
HPC_RUN = f"run --rm --name {BOX} --label labagent=bench --network none --ipc=host --ulimit memlock=-1 --ulimit stack=67108864"


def stream_script(step: Dict[str, Any], docker: str, gpus: int) -> str:
    """NVIDIA's STREAM: the speed of each GPU's memory, one GPU after the other."""
    inside = f"for d in $(seq 0 {gpus - 1}); do echo \"@@ gpu $d\"; ./stream-gpu-test.sh --d $d --n {step['elements']} || exit $?; done"
    return f"{docker} {HPC_RUN} --gpus all {quote(step['image'])} bash -c {quote(inside)} </dev/null 2>&1\n"


def hpl_script(step: Dict[str, Any], docker: str, gpus: int) -> str:
    """NVIDIA's HPL over all GPUs, one process for each. The matrix is the one NVIDIA ships for this card and number of GPUs, where it does."""
    size = ["--dat", f"./hpl-linux-x86_64/sample-dat/{hpl_file(step, gpus)}"] if hpl_file(step, gpus) else ["--mem_per_gpu", str(step["mem_gib"])]
    env = "".join(f"-e {k}={quote(str(v))} " for k, v in step["env"].items())
    inside = f"for i in $(seq {step['repeats']}); do echo \"@@ run $i\"; mpirun --bind-to none -np {gpus} ./hpl.sh --no-multinode {' '.join(size)} || exit $?; done"
    device = "all" if step["gpus"] == "all" else '"device=' + ",".join(map(str, range(gpus))) + '"'
    return f"{docker} {HPC_RUN} --gpus {quote(device)} {env}{quote(step['image'])} bash -c {quote(inside)} </dev/null 2>&1\n"


def hpl_file(step: Dict[str, Any], gpus: int) -> str:
    """NVIDIA has these for 1, 2, 4 and 8 GPUs in one machine."""
    return f"{step['sample']}-{gpus}GPU{'s' if gpus > 1 else ''}.dat" if step["sample"] and gpus in (1, 2, 4, 8) else ""


def cmax_script(step: Dict[str, Any], docker: str) -> str:
    """ClusterMAX's audit reads the machine itself, so it runs outside a container, as the login user. It needs jq and two Python packages: all of it
    goes into a folder that is removed at the end. Its own report folder is in there too."""
    return f"""d=$(mktemp -d /tmp/labagent-cmax.XXXXXX) || exit 1
trap 'rm -rf "$d"' EXIT
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null || {{ echo 'needs Python 3.10 or newer on the machine' >&2; exit 1; }}
mkdir "$d/lib" "$d/bin" "$d/home" || exit 1
{docker} run --rm --label labagent=bench -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$d/lib":/w {PIP} pip install -q --no-cache-dir --disable-pip-version-check --target /w clustermax=={step['version']} </dev/null >&2 || exit 1
c=$({docker} create {JQ} </dev/null) && {docker} cp "$c:/jq" - | tar -xO >"$d/bin/jq" && chmod +x "$d/bin/jq" || exit 1
{docker} rm "$c" >/dev/null
where=--vm; if command -v systemd-detect-virt >/dev/null 2>&1 && [ "$(systemd-detect-virt --vm)" = none ]; then where=--standalone; fi
HOME="$d/home" PATH="$d/bin:$PATH" PYTHONPATH="$d/lib" timeout 600 python3 -m cmax.cli audit $where -y </dev/null 2>&1
echo "@@ rc $?"
"""


def burn_state_script(docker: str) -> str:
    return f"{docker} inspect -f '{{{{.State.Running}}}}' {BOX}\n"


def cleanup_script(docker: str) -> str:
    return f"{docker} rm -f {BOX} >/dev/null 2>&1\n{docker} rm -f {AIPERF_BOX} >/dev/null 2>&1; true\n"


# ---- reading what they print ------------------------------------------------------------------------------------------------------------

def _tail(text: str, n: int = 12) -> str:
    return "\n".join([l for l in text.splitlines() if l.strip()][-n:])[-2000:]


def _cause(log: str) -> str:
    """The first error in a server's log. The last lines of a crash only say that something else failed first."""
    m = re.search(r"\b((?:\w+\.)*\w+Error: .+)", re.sub(r"\x1b\[[0-9;]*m", "", log))
    return m.group(1).strip()[:400] if m else ""


def _kv(text: str) -> Dict[str, str]:
    return dict(l.split("=", 1) for l in text.splitlines() if "=" in l)     # type: ignore[misc]


# What DCGM measured on the way to its pass or fail. It writes these as sentences, one GPU at a time.
DIAG_NUMBERS = [("power_w_average", r"average power usage: ([\d.]+) W"), ("power_w_max", r"max power: ([\d.]+) W"), ("to_gpu_gb_s", r"Host to GPU bandwidth:\s*([\d.]+) GB/s"),
                ("from_gpu_gb_s", r"GPU to Host bandwidth:\s*([\d.]+) GB/s"), ("both_ways_gb_s", r"bidirectional bandwidth:\s*([\d.]+) GB/s")]


def read_diag(rc: int, out: str) -> Dict[str, Any]:
    """Each test's result. A test that DCGM skipped is named, because it did not check anything. DCGM names its top-level key differently
    between versions, so look for the test list wherever it is."""
    try:
        doc = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except ValueError:
        return {"status": "fail", "summary": f"DCGM gave no readable result (exit code {rc})", "tests": {}, "messages": []}
    tests: Dict[str, str] = {}
    said: List[str] = []
    setup: List[str] = []
    measured: Dict[int, Dict[str, Any]] = {}

    def walk(x: Any) -> None:
        if isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            if isinstance(x.get("name"), str) and isinstance(x.get("results"), list):
                found = [str(r.get("status", "")).lower() for r in x["results"] if isinstance(r, dict)]
                if isinstance(x.get("test_summary"), dict):
                    found.append(str(x["test_summary"].get("status", "")).lower())
                for r in x["results"]:
                    if isinstance(r, dict) and isinstance(r.get("entity_id"), int) and isinstance(r.get("info"), list):
                        text = "\n".join(map(str, r["info"]))
                        got = {k: float(m.group(1)) for k, m in ((k, re.search(p, text)) for k, p in DIAG_NUMBERS) if m}
                        if got:
                            measured.setdefault(r["entity_id"], {"gpu": r["entity_id"]}).update(got)
                    said.extend(f"{x['name']}: {w['warning']}" for w in (r.get("warnings") or [] if isinstance(r, dict) else []) if isinstance(w, dict) and w.get("warning"))
                tests[x["name"]] = next((s for s in ("fail", "warn", "pass", "skip") if s in found), "unknown")
                codes = [w.get("error_id") for r in x["results"] if isinstance(r, dict) for w in r.get("warnings") or [] if isinstance(w, dict)]
                if tests[x["name"]] == "fail" and codes and set(codes) == {PERSISTENCE}:
                    tests[x["name"]] = "warn"                   # a setting of the machine, not a broken GPU, and labagent changes no settings
                    setup.append("persistence mode is off")
            else:
                for y in x.values():
                    walk(y)
    walk(doc)
    if tests.get("nvbandwidth") == "skip":                      # DCGM leaves it out unless asked, on every card. The nvbandwidth step runs it
        tests["nvbandwidth"] = "off"
    by = {s: [n for n, v in tests.items() if v == s] for s in ("fail", "warn", "pass", "skip")}
    if by["fail"]:
        status, text = "fail", f"failed: {', '.join(by['fail'])}"
    elif (rc != 0 and not setup) or not by["pass"]:
        status, text = "fail", f"no test passed or DCGM stopped early (exit code {rc})"
    else:
        status, text = ("warn" if by["warn"] else "ok"), f"{len(by['pass'])} test{'s' if len(by['pass']) != 1 else ''} passed" + (f", warnings: {', '.join(by['warn'])}" if by["warn"] else "") + (f" ({setup[0]})" if setup else "")
    return {"status": status, "summary": text + (f". Not run on this GPU: {', '.join(by['skip'])}" if by["skip"] else ""), "tests": tests, "measured": [measured[g] for g in sorted(measured)], "messages": said[:20]}


def read_nvbandwidth(out: str) -> Dict[str, Any]:
    """Numbers per GPU, and for each pair of GPUs. A test that NVIDIA waives (pairs, on a machine with one GPU) is no failure."""
    try:
        tests = json.loads(out[out.index("{"):out.rindex("}") + 1])["nvbandwidth"]["testcases"]
        by = {t["name"]: t for t in tests}
    except (ValueError, KeyError, TypeError):
        return {"status": "fail", "summary": "nvbandwidth gave no readable result", "gpus": [], "pairs": []}
    number = lambda x: float(x) if re.fullmatch(r"[0-9.]+", str(x)) else None      # noqa: E731  # N/A: a GPU with itself
    bad = [n for n, t in by.items() if t.get("status") not in ("Passed", "Waived")] + [n for n in BANDWIDTH if n not in by or by[n].get("status") == "Waived"]
    gpus: Dict[int, Dict[str, Any]] = {}
    for name, key in BANDWIDTH.items():
        for row in by.get(name, {}).get("bandwidth_matrix") or []:
            for i, x in enumerate(row):
                if number(x) is not None:
                    gpus.setdefault(i, {"gpu": i})[key] = round(number(x), 1)
    pairs = []
    for name, how in BETWEEN.items():
        rows = by.get(name, {}).get("bandwidth_matrix") or []
        both = rows[:2 * len(rows[0])] if rows else []           # the two-way test prints each direction and then their sum, all in one table
        got = [number(x) for row in both for x in row if number(x) is not None]
        if got:
            pairs.append({"how": how, "pairs": len(got), "slowest_gb_s": round(min(got), 1), "median_gb_s": round(statistics.median(got), 1), "fastest_gb_s": round(max(got), 1)})
    if bad or not gpus:
        return {"status": "fail", "summary": f"did not pass: {', '.join(dict.fromkeys(bad)) or 'no GPU was measured'}", "gpus": list(gpus.values()), "pairs": pairs}
    uneven = [k for k in ("to_gpu_gb_s", "from_gpu_gb_s") if len(gpus) > 1 and min(g.get(k, 0) for g in gpus.values()) < LINK_PCT / 100 * max(g.get(k, 0) for g in gpus.values())]
    pair = [p["how"] for p in pairs if p["slowest_gb_s"] < LINK_PCT / 100 * p["fastest_gb_s"]]
    notes = ["one GPU has less than half the CPU link speed of another"] * bool(uneven) + ["one pair of GPUs has less than half the speed of another"] * bool(pair)
    return {"status": "warn" if notes else "ok", "summary": ". ".join(notes) or "every test passed", "gpus": [gpus[i] for i in sorted(gpus)], "pairs": pairs}


def read_nccl(rc: int, out: str, want: Tuple[str, ...] = ("all_reduce",)) -> Dict[str, Any]:
    """One line for each message size: size, count, type, op, root, then time, algorithm speed, bus speed and wrong values, for separate and shared
    buffers. all-to-all and send-receive do not check shared buffers and print N/A there. `sizes` are those of the first test."""
    parts = re.split(r"^@@ (\w+)\n", out, flags=re.M)
    texts = dict(zip(parts[1::2], parts[2::2])) if len(parts) > 1 else {want[0]: out}
    rows: Dict[str, List[Dict[str, Any]]] = {}
    wrong = 0
    for name, text in texts.items():
        for line in text.splitlines():
            w = line.split()
            if len(w) == 13 and w[0].isdigit() and w[1].isdigit():
                try:
                    row = {"bytes": int(w[0]), "time_us": float(w[5]), "bus_gb_s": float(w[7])}
                    wrong += int(w[8]) + (0 if w[12] == "N/A" else int(w[12]))
                except ValueError:
                    continue
                rows.setdefault(name, []).append(row)
    v = re.search(r"nccl-tests version (\S+).*nccl-library=(\d+)", out)
    best = {n: max(r["bus_gb_s"] for r in got) for n, got in rows.items()}
    doc: Dict[str, Any] = {"results": [], "sizes": rows.get(want[0], []), "wrong": wrong, "best_bus_gb_s": best.get(want[0]),
                           "tests": [{"name": n, "best_bus_gb_s": best[n], "largest_bytes": rows[n][-1]["bytes"], "largest_bus_gb_s": rows[n][-1]["bus_gb_s"]} for n in rows]}
    if v:
        doc.update(test_version=v.group(1), nccl=".".join(str(int(x)) for x in (v.group(2)[:-4], v.group(2)[-4:-2], v.group(2)[-2:])))
    missing = [n for n in want if n not in rows]
    if rc != 0 or missing or wrong:
        return {**doc, "status": "fail", "summary": f"{wrong} wrong values" if wrong else f"the test stopped early (exit code {rc})" + (f", no result for: {', '.join(missing)}" if missing else "")}
    return {**doc, "status": "ok", "summary": "every value correct, up to " + ", ".join(f"{best[n]} GB/s" + (f" ({n.replace('_', '-')})" if len(want) > 1 else "") for n in want) + " for each GPU"}


def read_stream(rc: int, out: str, gpus: int) -> Dict[str, Any]:
    """MB/s, as NVIDIA prints it. Anything else than one full table for each GPU is a failure, never a guess."""
    parts = re.split(r"^@@ gpu (\d+)\n", out, flags=re.M)
    rows = []
    for i, text in zip(parts[1::2], parts[2::2]):
        got = {k.lower() + "_gb_s": round(float(v) / 1000, 1) for k, v in re.findall(r"^(Copy|Scale|Add|Triad):\s+(\d+\.\d+)\s+\d", text, re.M)}
        if len(got) == 4 and re.search(r"^Function\s+Rate \(MB/s\)", text, re.M):
            rows.append({"gpu": int(i), **got})
    v = re.search(r"NVIDIA-STREAM (\S+)", out)
    doc: Dict[str, Any] = {"gpus": rows, "version": v.group(1) if v else ""}
    if rc != 0 or len(rows) != gpus:
        return {**doc, "status": "fail", "summary": f"NVIDIA STREAM gave a result for {len(rows)} of {gpus} GPUs (exit code {rc})"}
    speed = [r["triad_gb_s"] for r in rows]
    uneven = (max(speed) - min(speed)) / (max(speed) or 1) * 100 > BURN_UNEVEN_PCT
    return {**doc, "status": "warn" if uneven else "ok", "summary": ("uneven GPUs: " if uneven else "") + (f"{min(speed):,} to {max(speed):,} GB/s (triad)" if len(rows) > 1 else f"{speed[0]:,} GB/s (triad)")}


def read_hpl(rc: int, out: str, repeats: int) -> Dict[str, Any]:
    """The result line of HPL: variant, N, NB, P, Q, seconds, Gflops ( per GPU). A speed counts only when HPL's own check of the answer passed."""
    runs, bad = [], 0
    for text in re.split(r"^@@ run \d+\n", out, flags=re.M)[1:]:
        m = re.search(r"^W[RC]\S*\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+e[+-]\d+)\s+\(\s*([\d.]+e[+-]\d+)\)", text, re.M)
        checked = re.findall(r"^\|\|Ax-b\|\|\S*=\s*\S+\s+\.+ (PASSED|FAILED)", text, re.M)
        bad += "FAILED" in checked
        if m and checked == ["PASSED"]:
            runs.append({"n": int(m[1]), "nb": int(m[2]), "p": int(m[3]), "q": int(m[4]), "seconds": float(m[5]), "tflops": round(float(m[6]) / 1000, 4), "tflops_per_gpu": round(float(m[7]) / 1000, 4)})
    v = re.search(r"HPL-NVIDIA\s+(\d\S*)|NVIDIA HPL\s+v?(\d\S*)", out)
    doc: Dict[str, Any] = {"runs": runs, "version": next((x for x in v.groups() if x), "") if v else ""}
    if rc != 0 or bad or len(runs) != repeats:
        return {**doc, "status": "fail", "summary": "HPL computed a wrong answer (its residual check failed)" if bad else f"HPL finished {len(runs)} of {repeats} runs (exit code {rc})"}
    speed = [x["tflops"] for x in runs]
    mid = statistics.median(speed)
    doc.update(tflops=round(mid, 4), tflops_per_gpu=round(statistics.median(x["tflops_per_gpu"] for x in runs), 4), spread_pct=round((max(speed) - min(speed)) / (mid or 1) * 100, 1))
    loose = doc["spread_pct"] > SPREAD_PCT
    return {**doc, "status": "warn" if loose else "ok", "summary": f"{doc['tflops']:,} TFLOPS in 64-bit, {doc['tflops_per_gpu']} for each GPU, answer checked" + (f". The runs differ by {doc['spread_pct']}%" if loose else "")}


def read_cmax(out: str) -> Optional[Dict[str, int]]:
    """How many checks ended how: the last line of ClusterMAX's report."""
    m = re.findall(r"^(\d+) failed, (\d+) warnings?, (\d+) passed, (\d+) skipped", out, re.M)
    return dict(zip(("failed", "warnings", "passed", "skipped"), map(int, m[-1]))) if m else None


def compare_key(facts: Dict[str, Any], test_id: str) -> Optional[str]:
    """Only results with the same key are apples to apples: the exact card (NVIDIA's name tells SXM from PCIe), how many, their power limit, ECC and the test."""
    gpus = facts.get("gpus") or []
    if not gpus or len({(g["name"], g.get("power_limit_w"), g["ecc"]) for g in gpus}) != 1:
        return None                                             # mixed cards or settings compare with nothing
    g = gpus[0]
    words = [f"{len(gpus)}x", g["name"].replace("NVIDIA", ""), f"{g['power_limit_w']}w" if g.get("power_limit_w") else "", {"Enabled": "ecc", "Disabled": "no-ecc"}.get(g["ecc"], ""), test_id]
    return re.sub(r"[^a-z0-9]+", "-", " ".join(words).lower()).strip("-")


def _too_slow(d: Dict[str, Any]) -> List[str]:
    """Under half of NVIDIA's peak and not at the power limit: something is wrong. At the power limit it is how the card is built, and the report says so."""
    out = []
    for key, what in (("tflops_32bit", "32-bit matrix math"), ("tflops_bf16", "bf16 matrix math"), ("memory_gb_s", "GPU memory")):
        got = d["against_spec"].get(key)
        if got and got["pct"] < SPEC_PCT and "power limit" not in ((d.get("under_load") or {}).get(key) or {}).get("slowed_by", []):
            out.append(f"slow GPU {d['gpu']}: {what} reaches {got['pct']}% of NVIDIA's figure")
    held = sorted({n for load in (d.get("under_load") or {}).values() for n in load["slowed_by"]} - {"power limit"})
    return out + ([f"GPU {d['gpu']} was slowed by: {', '.join(held)}"] if held else [])


def read_system(out: str, gpu: bool = True) -> Dict[str, Any]:
    """Numbers, not grades: only a GPU that does not work is a failure. A test that could not run, a slow PCIe link and uneven GPUs are warnings."""
    tests: Dict[str, Any] = {}
    gpus: List[Dict[str, Any]] = []
    errors, notes, refused, done = [], [], [], False
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        done = done or bool(d.get("done"))
        name = d.pop("test", None)
        if not name:
            continue
        if d.get("error"):
            (errors if name in ("gpu", "links") else notes).append(f"{name} test did not run: {d['error']}")
        elif name == "gpu":
            gpus.append(d)
            d["against_spec"] = specs.compare(d.get("name") or "", d)
            for load in (d.get("under_load") or {}).values():
                why = load.pop("reasons", 0)
                load["slowed_by"] = [n for bit, n in {0x04: "power limit", **THROTTLE}.items() if why & bit]
            notes += _too_slow(d)
            if d.get("pcie_max_gb_s") and min(d["to_gpu_gb_s"], d["from_gpu_gb_s"]) < d["pcie_max_gb_s"] * LINK_PCT / 100:
                notes.append(f"slow link to GPU {d['gpu']}: {min(d['to_gpu_gb_s'], d['from_gpu_gb_s'])} GB/s, and {d['pcie']} can carry {d['pcie_max_gb_s']}")
        else:
            tests[name] = d
            # A website that says "too many requests" tells nothing about this machine: named in the report, but no warning.
            notes += [f"not measured: {x}" for x in d.get("not_measured", []) if not REFUSED.search(x)]
            refused += [x.split(":")[0].replace("_mbit_s", "").replace("_", " ") for x in d.get("not_measured", []) if REFUSED.search(x)]
    if gpu and not gpus and not errors:
        errors.append("no GPU was measured")
    if not done:
        errors.append("the test ended early")
    speed = [g["tflops_bf16"] for g in gpus]
    if len(speed) > 1 and (max(speed) - min(speed)) / (max(speed) or 1) * 100 > SYSTEM_UNEVEN_PCT:
        notes.append(f"uneven GPUs: {min(speed)} to {max(speed)} TFLOPS")
    return {"status": "fail" if errors else "warn" if notes else "ok", "summary": ". ".join(errors + notes + [f"the test website refused, so not measured: {', '.join(refused)}"] * bool(refused)) or "every test ran", "tests": tests, "gpus": gpus}


def _timeline(per: Dict[int, Dict[str, List[Any]]], points: int = 8) -> List[Dict[str, Any]]:
    """How heat, power, clock and speed moved: the hottest GPU, and the mean of the others' values, in equal parts of the test."""
    seen = [s for g in per.values() for s in g["seen"] if s.get("t") is not None]
    if not seen:
        return []
    end, out = max(s["t"] for s in seen) + 0.001, []
    for k in range(points):
        inside = lambda x: end * k / points <= x["t"] < end * (k + 1) / points      # noqa: E731,B023
        now, work = [s for s in seen if inside(s)], [w["tflops"] for g in per.values() for w in g["work"] if w["tflops"] and inside(w)]
        if now:
            out.append({"minute": round(end * (k + 1) / points / 60, 1), "temperature_c": max(s["celsius"] for s in now), "power_w": round(statistics.mean(s["watts"] for s in now)),
                        "clock_mhz": round(statistics.mean(s["mhz"] for s in now)), "tflops": round(statistics.mean(work), 1) if work else None})
    return out


def read_burn(out: str, minutes: int) -> Dict[str, Any]:
    """Wrong results, a lost GPU or an early end are failures. Heat limits, slowing down and uneven GPUs are warnings."""
    per: Dict[int, Dict[str, List[Any]]] = {}
    errors, done = [], False
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        done = done or bool(d.get("done"))
        if d.get("error"):
            errors.append((f"GPU {d['gpu']}: " if "gpu" in d else "") + str(d["error"]))
        elif "gpu" in d:
            g = per.setdefault(d["gpu"], {"work": [], "seen": [], "sent": []})
            if "products" in d:
                g["work"].append(d)
            elif "watts" in d:
                g["seen"].append(d)
            elif "bad_copies" in d:
                g["sent"].append(d)
    rows, notes = [], []
    for i, g in sorted(per.items()):
        speed = [w["tflops"] for w in g["work"] if w["tflops"]]
        part = max(1, len(speed) // 10)
        row: Dict[str, Any] = {"gpu": i, "tflops": round(statistics.median(speed), 1) if speed else None,
                               "drop_pct": round((1 - statistics.median(speed[-part:]) / statistics.median(speed[:part])) * 100, 1) if len(speed) > 1 else None,
                               "wrong_results": sum(w["bad_products"] for w in g["work"]), "wrong_memory_blocks": sum(w["bad_memory_blocks"] for w in g["work"])}
        if g["seen"]:
            row.update(power_w=round(statistics.median(s["watts"] for s in g["seen"])), temperature_c_max=max(s["celsius"] for s in g["seen"]),
                       clock_mhz=round(statistics.median(s["mhz"] for s in g["seen"])),
                       temperature_c_start=g["seen"][0]["celsius"], temperature_c_end=round(statistics.median(s["celsius"] for s in g["seen"][-max(1, len(g["seen"]) // 10):])),
                       memory_temperature_c_max=max((s["memory_celsius"] for s in g["seen"] if s.get("memory_celsius")), default=None),
                       power_limit_w=max((s["limit_watts"] for s in g["seen"] if s.get("limit_watts")), default=None),
                       slowed_by=[name for bit, name in THROTTLE.items() if any(s["reasons"] & bit for s in g["seen"])])
            row["power_pct"] = round(row["power_w"] / row["power_limit_w"] * 100) if row["power_limit_w"] else None
            if row["power_pct"] is not None and row["power_pct"] < BURN_LOAD_PCT:
                notes.append(f"GPU {i} used only {row['power_pct']}% of its power limit, so this was not a full load")
        if g["sent"]:
            rates = [x["copy_gb_s"] for x in g["sent"] if x["copy_gb_s"]]
            row.update(sent_to=g["sent"][0]["to"], sent_gb_s=round(statistics.median(rates), 1) if rates else None, wrong_copies=sum(x["bad_copies"] for x in g["sent"]))
            if row["wrong_copies"]:
                errors.append(f"data sent from GPU {i} to GPU {row['sent_to']} arrived wrong")
        rows.append(row)
        if row["wrong_results"] or row["wrong_memory_blocks"]:
            errors.append(f"GPU {i} computed {row['wrong_results']} wrong results and lost {row['wrong_memory_blocks']} memory blocks")
        if row.get("slowed_by"):
            notes.append(f"GPU {i} was slowed by: {', '.join(row['slowed_by'])}")
        if (row["drop_pct"] or 0) > BURN_DROP_PCT:
            notes.append(f"GPU {i} lost {row['drop_pct']}% speed during the test")
    speeds = [r["tflops"] for r in rows if r["tflops"] is not None]
    if len(speeds) > 1 and max(speeds) and (max(speeds) - min(speeds)) / max(speeds) * 100 > BURN_UNEVEN_PCT:
        notes.append(f"uneven GPUs: {min(speeds)} to {max(speeds)} TFLOPS")
    if not errors and not (done and speeds):
        errors.append("the burn test ended early")
    text = ". ".join(errors or notes) or f"{minutes} minutes of matrix math on every GPU, no wrong results"
    return {"status": "fail" if errors else "warn" if notes else "ok", "summary": text, "gpus": rows, "timeline": _timeline(per)}


def read_gpu(text: str) -> Optional[Dict[str, Any]]:
    """Power and heat while the GPUs were busy: the benchmark client needs some seconds to start, and those would lower the average."""
    power: Dict[str, List[float]] = {}
    temp, mem = [], []
    for line in text.splitlines():
        w = [x.strip() for x in line.split(",")]
        try:
            i, watts, deg, util, used = w[0], float(w[1]), float(w[2]), float(w[3]), float(w[4])
        except (IndexError, ValueError):
            continue
        temp.append(deg)
        mem.append(used)
        if util > 0:
            power.setdefault(i, []).append(watts)
    if not power:
        return None
    return {"power_w_mean_all_gpus": round(sum(statistics.mean(v) for v in power.values()), 1), "temperature_c_max": max(temp), "memory_used_mib_max": max(mem)}


def read_load(out: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    m = re.search(r"^@@ result\n(.*?)\n@@ gpu\n?(.*)\Z", out, re.S | re.M)
    if not m:
        raise BenchError("the benchmark was cut short on the machine")
    try:
        raw = json.loads(m.group(1))
    except ValueError:
        raise BenchError("the benchmark's result file is not readable")
    return raw, read_gpu(m.group(2))


def read_aiperf(raw: Dict[str, Any]) -> Dict[str, Any]:
    """AIPerf's result under the names `vllm bench serve` uses. Its inter-token latency is the mean per request without the first token: vLLM's TPOT."""
    get = lambda name, stat="avg": (raw.get(name) or {}).get(stat)      # noqa: E731
    if raw.get("was_cancelled") or raw.get("is_complete") is False:
        raise BenchError("AIPerf did not finish its run")
    # completed_request_count includes the failed ones, request_count does not.
    out = {"completed": int(get("request_count") or 0), "failed": int(get("error_request_count") or 0),
           "output_throughput": get("output_token_throughput"), "total_token_throughput": get("total_token_throughput"), "request_throughput": get("request_throughput")}
    for ours, name, stats in (("ttft", "time_to_first_token", ("p50", "p95", "p99")), ("tpot", "inter_token_latency", ("p50", "p95")), ("e2el", "request_latency", ("p50", "p95"))):
        out.update({f"{p}_{ours}_ms": get(name, p) for p in stats})
    if raw.get("good_request_fraction"):
        out["good_fraction"] = get("good_request_fraction")
    return out


def summarize(work: Dict[str, Any], users: int, requests: int, runs: List[Dict[str, Any]], gpu: List[Optional[Dict[str, Any]]], price: Optional[float]) -> Dict[str, Any]:
    """The median of the repeats, how far apart they were, and what a million output tokens cost."""
    row: Dict[str, Any] = {"workload": work["name"], "input_tokens": work["input_tokens"], "output_tokens": work["output_tokens"], "concurrency": users,
                           "requests": requests, "repeats": len(runs)}
    row["failed_requests"] = sum(max(int(r.get("failed") or 0), requests - int(r.get("completed") or 0)) for r in runs)
    for name, key in METRICS.items():
        got = [float(r[key]) for r in runs if isinstance(r.get(key), (int, float))]
        row[name] = round(statistics.median(got), 2) if len(got) == len(runs) else None
    good = [float(r["good_fraction"]) for r in runs if isinstance(r.get("good_fraction"), (int, float))]
    if good and len(good) == len(runs):
        row["good_pct"] = round(statistics.median(good) * 100, 1)
    speed = [float(r.get("output_throughput") or 0) for r in runs]
    mid = statistics.median(speed)
    row["spread_pct"] = round((max(speed) - min(speed)) / mid * 100, 1) if len(runs) > 1 and mid else None
    seen = [g for g in gpu if g]
    if seen:
        row["power_w"] = round(statistics.median(g["power_w_mean_all_gpus"] for g in seen), 1)
        row["temperature_c_max"] = max(g["temperature_c_max"] for g in seen)
    row["usd_per_million_output_tokens"] = round(price / (mid * 3600) * 1e6, 3) if price and mid else None
    row["status"] = "fail" if row["failed_requests"] or not mid else "warn" if (row["spread_pct"] or 0) > SPREAD_PCT else "ok"
    return row


# ---- running them -----------------------------------------------------------------------------------------------------------------------

class Bench:
    """`run(script, timeout) -> (rc, out, err)` runs a bash script on the machine. Everything outside goes through it, `sleep` and `clock`."""

    def __init__(self, profile: Dict[str, Any], run: Callable[[str, int], Tuple[int, str, str]], log: Callable[[str], None], price: Optional[float] = None,
                 force: bool = False, token: str = "", sleep=time.sleep, clock=time.monotonic,
                 minimums: Callable[[], Optional[Dict[str, Any]]] = lambda: None, my_keys: Tuple[str, ...] = (), watch: Optional[Callable[[], None]] = None,
                 fit: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None, save: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.save = save                                        # called with the result so far after every step
        self.watch, self.recording, self.times = watch, None, []      # type: ignore[assignment]  # watch: called when Grafana is up. None: no metrics
        self.minimums, self.my_keys, self.fit = minimums, my_keys, fit      # fit: the profile again, now for the machine that was found
        self.private: Dict[str, str] = {}                       # file name -> text, for the owner only
        self.findings, self.table = None, None                  # type: ignore[assignment]  # private: never part of what play() returns
        self.profile, self._run, self.log, self.price, self.force, self.token = profile, run, log, price, force, token
        self.sleep, self.clock, self.raw = sleep, clock, {}      # type: ignore[assignment]
        self.room_seen = self.fetching = False
        self.pod_image: Optional[str] = None                    # set on a rented container: the image it was started from
        self.docker, self.facts = "docker", {}                  # type: ignore[assignment]

    def _must(self, script: str, what: str, timeout: int) -> str:
        rc, out, err = self._run(script, timeout)
        if rc != 0:
            raise BenchError(f"{what} failed (exit code {rc}):\n{_tail(err or out)}")
        return out

    def _check(self) -> Dict[str, Any]:
        return check.evaluate(check.parse(self._must(check.script(), "the host check", 420)), self.profile["needs"].get("disk_gb", check.MIN_DISK_GB))

    def play(self) -> Dict[str, Any]:
        """Always returns what was measured, also when a step fails: `error` then says why."""
        doc: Dict[str, Any] = {"status": "ok", "error": None, "steps": []}
        self.doc = doc
        try:
            self.log("check: read the machine's state")
            before = doc["host"] = self._check()
            self.facts = before["facts"]
            bad = [f"{c['id']}: {c['summary']}" for c in before["checks"] if c["status"] == "fail"]
            if bad and not self.force:
                raise BenchError("the machine is not ready (see: labagent audit). " + ". ".join(bad))
            for c in before["checks"]:
                if c["status"] == "warn":
                    self.log(f"  warning: {c['id']}: {c['summary']}")
            if (self.facts.get("docker") or {}).get("access") == "root":
                self.docker = "sudo -n docker"
            if self.facts.get("container") and not self.facts.get("docker"):
                self._pod(doc)
            if self.fit:
                self.profile = self.fit(self.facts)
                doc.update(profile=self.profile, test_id=profiles.fingerprint(self.profile))
                have = profiles.card_vars(self.facts)
                self.log(f"  settings for {have['gpu_count']} x {have['gpu_name'] or 'no GPU'}: " + (f"cards/{have['card']}.yaml" if have["card"] else f"by memory, {have['gpu_memory_gb']} GB (no file for this card)"))
            self._suit(doc)
            self._room()
            if self.watch:
                self._record(doc)
            for i, step in enumerate(self.profile["steps"]):
                out: Dict[str, Any] = {"use": step["use"], "status": "ok"}
                doc["steps"].append(out)
                goes_on = step.get("on_failure") == "continue"
                self.times.append((step["use"], self.clock()))
                begin = self.clock()
                try:
                    self._can(step)
                    getattr(self, "_" + step["use"])(step, out, i)
                except DoesNotFit as e:
                    out.update(status="skip", summary=str(e))
                    self.log(f"  skipped: {e}")
                except BenchError as e:
                    out["status"] = "fail"
                    if not goes_on:
                        raise
                    out["summary"] = str(e).splitlines()[0].rstrip(":")
                    self.raw[f"{i}-{step['use']}-error.txt"] = str(e) + "\n"
                    self.log(f"  failed: {e}\n  going on with the next step")
                finally:
                    out["seconds"] = round(self.clock() - begin)        # with the downloads, which `pull_seconds` shows apart
                    if self.save:
                        self.save(doc)                                  # a lost connection or a closed laptop must not cost what is done
                if goes_on:
                    continue
                if out["status"] == "fail" and not self.force:
                    raise BenchError(f"step {step['use']} failed: {out.get('summary', 'see the result')}")
            models = [s for s in doc["steps"] if s["use"] in ("vllm", "agentx")]
            if models and all(s["status"] == "skip" for s in models):
                raise BenchError("no model of this profile fits on this machine. " + models[0]["summary"])
            self.log("check: look for GPU errors the load caused")
            doc["after"] = self._after(before, self._check())
        except ValueError as e:                                 # BenchError, or the check's CollectError
            doc["error"] = str(e)
        finally:
            if self.fetching:
                self._stop_fetch()
            if self.watch:
                self._recorded(doc)
        states = [s["status"] for s in doc["steps"]] + [doc.get("after", {}).get("status", "ok")]
        doc["status"] = "failed" if doc["error"] or "fail" in states else "ok"
        return doc

    def _pod(self, doc: Dict[str, Any]) -> None:
        """A rented container has no Docker. pod.py takes the same commands there and starts the programs as plain processes."""
        code = Path(__file__).with_name("pod.py").read_text(encoding="utf-8")
        said = self._must(f"""set -e
mkdir -p {POD}
cat >{POD}/pod.py <<'LABAGENT_POD'
{code}LABAGENT_POD
printf '#!/bin/sh\\nexec python3 {POD}/pod.py "$@"\\n' >{POD}/docker
chmod 755 {POD}/docker
echo "image=$({POD}/docker own-image)"
""", "preparing the container", 60)
        self.docker, self.pod_image = f"{POD}/docker", _kv(said).get("image", "")
        doc["pod"] = {"image": self.pod_image}
        self.log(f"  this machine is a container (image {self.pod_image or 'unknown'}): programs start in it directly, and tests that need another image are skipped")

    def _can(self, step: Dict[str, Any]) -> None:
        """A container runs its own image only. A test that cannot run says so: it never counts as passed."""
        image = step.get("image")
        if self.pod_image is None or step["use"] in ("fetch", "fetched", "security", "shell"):
            return
        if step["use"] == "cmax" or image != self.pod_image or step.get("client") in ("aiperf", "both"):
            raise DoesNotFit("not run: this cloud rents containers, and this test needs Docker or another image than the container's own")

    def _record(self, doc: Dict[str, Any]) -> None:
        """Start the exporter, Prometheus and Grafana. The bench is what matters: without them it goes on."""
        gpu = "NVIDIA's exporter" if self.pod_image is None else "the readings of nvidia-smi"
        self.log(f"metrics: start {gpu}, the node exporter, Prometheus and Grafana (about 1 GB to download the first time)")
        doc["metrics"] = {"status": "unknown", "every_s": metrics.EVERY_S, "images": metrics.IMAGES if self.pod_image is None else {**metrics.IMAGES, "exporter": "nvidia-smi"}}
        try:
            said = _kv(self._must(metrics.start_script(self.docker), "starting the metrics", 1200))
            now = int(said["now"])
        except (ValueError, KeyError) as e:
            self.log(f"  warning: no metrics in this run. {e}")
            return
        if said.get("missing"):
            self.log(f"  warning: no dashboard for {said['missing'].strip()}: the download failed or the file changed. The readings are recorded all the same")
        if said.get("device_only"):
            self.log("  warning: no profiling readings (tensor cores, PCIe traffic): NVIDIA's exporter did not start with them")
        self.recording = (now, self.clock())
        self.watch()

    def _recorded(self, doc: Dict[str, Any]) -> None:
        """Copy the readings here and remove the containers."""
        try:
            if self.recording:
                self.log("metrics: copy the readings and remove the containers")
                begin, zero = self.recording
                at = [(n, begin + round(c - zero)) for n, c in self.times] + [("", begin + round(self.clock() - zero))]
                steps = [(n, a, b) for (n, a), (_, b) in zip(at, at[1:])]
                rows = metrics.read(self._must(metrics.read_script(self.docker, begin), "reading the metrics", 300))
                if rows:
                    gpus = self.facts.get("gpus") or []
                    self.raw["metrics.csv"] = metrics.table(rows, begin, steps)
                    picture = metrics.chart(rows, begin, steps, f"{len(gpus)} x {gpus[0]['name']}" if gpus else "GPU")
                    if picture:
                        self.raw["metrics.svg"] = picture
                    doc["metrics"].update(status="ok", readings=len(rows))
                else:
                    self.log("  warning: Prometheus had no readings")
        except ValueError as e:
            self.log(f"  warning: could not copy the metrics. {e}")
        try:
            self._run(metrics.stop_script(self.docker), 120)
        except ValueError:
            self.log(f"  warning: the metrics containers may still run. On the machine: {self.docker} rm -f -v " + " ".join(f"labagent-{n}" for n in metrics.IMAGES))

    def _suit(self, doc: Dict[str, Any]) -> None:
        """The machine keeps its driver: the test uses an image that fits it. Another image is another test, so the result gets the id of what ran."""
        branch = str(self.facts.get("driver") or "").split(".")[0]
        if not branch.isdigit() or int(branch) >= check.CUDA13_BRANCH or not any(s.get("image") == VLLM_IMAGE for s in self.profile["steps"]):
            return
        if int(branch) < check.MIN_BRANCH and not self.force:
            raise BenchError(f"driver {self.facts['driver']} is too old for this test: it needs R{check.MIN_BRANCH} or newer")
        self.profile = profiles.for_cuda12(self.profile)
        doc.update(profile=self.profile, test_id=profiles.fingerprint(self.profile))
        self.log(f"  driver {self.facts['driver']} runs CUDA 12, so this run uses {VLLM_CUDA12}")

    def _room(self) -> None:
        """Say no before downloading gigabytes that cannot fit."""
        need = self.profile["needs"].get("vram_gb")
        gpus = self.facts.get("gpus") or []
        card, count = self.profile["needs"].get("card"), self.profile["needs"].get("gpus")
        if card and profiles.card_vars(self.facts)["card"] != card or count and len(gpus) != count:
            raise BenchError(f"this profile is for {count or 'any number of'} x {card or 'any card'}, and this machine has {len(gpus)} x {gpus[0]['name'] if gpus else 'no GPU'}")
        for s in self.profile["steps"]:
            if s["use"] in ("vllm", "agentx", "burn") and gpus and not s.get("needs"):
                n = self._gpus(s) if s["use"] != "burn" else len(gpus)
                have = sum(g["memory_mib"] or 0 for g in gpus[:n]) * 1024 ** 2 / 1e9
                if need and have < need:
                    raise BenchError(f"this profile needs {need} GB of GPU memory and {n} GPU{'s' if n > 1 else ''} here have {have:.0f} GB")

    def _gpus(self, step: Dict[str, Any]) -> int:
        have = len(self.facts.get("gpus") or [])
        n = have if step["gpus"] == "all" else step["gpus"]
        if not have or n > have:
            raise BenchError(f"the profile wants {n or 'some'} GPUs and this machine shows {have}")
        return n

    def _after(self, a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        get = lambda d, i: next(c for c in d["checks"] if c["id"] == i)      # noqa: E731
        new = []
        if get(b, "xid")["status"] == "warn" and get(b, "xid")["summary"] != get(a, "xid")["summary"]:
            new.append(get(b, "xid")["summary"])
        errors = lambda d: sum(g["ecc_errors"] or 0 for g in d["facts"]["gpus"])      # noqa: E731
        if errors(b) > errors(a):
            new.append("new uncorrected memory errors")
        soft = []
        for key, what in (("ecc_corrected", "corrected memory errors"), ("pcie_replays", "PCIe replays")):
            grown = sum(max((y.get(key) or 0) - (x.get(key) or 0), 0) for x, y in zip(a["facts"]["gpus"], b["facts"]["gpus"]))
            if grown:
                soft.append(f"{grown} {what} during the test")
        if len(b["facts"]["gpus"]) < len(a["facts"]["gpus"]):
            new.append("a GPU disappeared")
        unread = get(b, "xid")["status"] == "unknown"
        return {"status": "fail" if new else "warn" if soft else "unknown" if unread else "ok",
                "summary": ". ".join(new + soft) or ("no new memory errors, but the kernel log could not be read" if unread else "no new GPU errors")}

    def _until(self, script: str, minutes: int, what: str, limit: int) -> str:
        """Ask every 15 seconds while the answer is `true`, and return the answer that is not. A detached test runs on without us, so a dropped
        connection gets about 10 minutes to come back."""
        began = said = self.clock()
        lost = 0
        while True:
            try:
                state = self._must(script, f"looking at the {what}", 120).strip()
                lost = 0
            except ValueError:
                lost, state = lost + 1, "true"
                if lost > 20:
                    raise
            if state != "true":
                return state
            now = self.clock()
            if now - began > limit * 60:
                raise BenchError(f"the {what} did not stop when its time was up ({limit} minutes)")
            if now - said >= 300:
                said = now
                self.log(f"  {round((now - began) / 60)} min" + (f" of {minutes}" if minutes else ""))
            self.sleep(30 if lost else 15)

    def _diag(self, step, out, i) -> None:
        power = step["use"] == "power"
        out.update({"minutes": step["minutes"]} if power else {"level": step["level"]}, image=step["image"])
        self._image(step, out)
        try:
            self.log(f"power: NVIDIA DCGM's power test on every GPU for {step['minutes']} minutes" if power else f"diag: NVIDIA DCGM level {step['level']}, {DIAG_TIME[step['level']]}")
            self._must(diag_start_script(step, self.docker), "starting DCGM", 180)
            if self._until(diag_state_script(self.docker), step.get("minutes", 0), "DCGM diagnostics", step["minutes"] + 30 if power else step["timeout_min"]) != "done":
                raise BenchError("the DCGM container stopped before the diagnostics were done")
            text = self._must(diag_result_script(self.docker), "reading DCGM's result", 120)
        finally:
            self._clean(step["use"])
        self.raw[f"{i}-{step['use']}.txt"] = text
        m = re.match(r"@@ rc (\d+)\n(.*)\n@@ err\n?", text, re.S)
        out.update(read_diag(int(m.group(1)), m.group(2)) if m else {"status": "fail", "summary": "DCGM's result was cut short", "tests": {}, "messages": []})
        for line in out.pop("messages"):                        # may name a bus address: shown and in raw/, not in the publishable result
            self.log(f"  {line[:300]}")
        if power and set(out["tests"].values()) == {"skip"}:
            raise DoesNotFit("DCGM does not run its power test on this card")
        if power and out["status"] == "ok":
            out["summary"] = f"DCGM held every GPU at its power target for {step['minutes']} minutes"
        self.log(f"  {out['status']}: {out['summary']}")

    _power = _diag

    def _cuda13(self, what: str) -> None:
        branch = str(self.facts.get("driver") or "").split(".")[0]
        if branch.isdigit() and int(branch) < check.CUDA13_BRANCH:
            raise DoesNotFit(f"{what} in a CUDA 13 image, which needs driver R{check.CUDA13_BRANCH}")

    def _against(self, out: Dict[str, Any], found: Dict[str, float]) -> None:
        """Next to a published result of the same card, when the card's file has one. Well under it is a warning: worth a look, not proof of a fault."""
        ref = profiles.reference(self.facts)
        rows = [{"what": k, "measured": v, "reference": ref[k]["value"], "pct": round(v / ref[k]["value"] * 100), "source": ref[k]["source"]} for k, v in found.items() if v and k in ref]
        if rows:
            out["against"] = rows
        low = [f"{x['what'].replace('_', ' ')} is {x['pct']}% of a published {x['reference']:,}" for x in rows if x["measured"] < x["reference"] * REFERENCE_PCT / 100]
        if low and out["status"] == "ok":
            out.update(status="warn", summary=out["summary"] + ". Slower than a healthy machine: " + ", ".join(low))

    def _hpc(self, step, out, i, script: str, say: str, minutes: int) -> Tuple[int, str]:
        """One program of NVIDIA's HPC benchmarks."""
        self._cuda13("NVIDIA's HPC benchmarks come")
        self._image(step, out)
        out["image"] = step["image"]
        self.log(f"{step['use']}: {say}")
        try:
            rc, text, err = self._run(script, minutes * 60)
        finally:
            self._clean(step["use"])
        self.raw[f"{i}-{step['use']}.txt"] = text + err
        return rc, text

    def _stream(self, step, out, i) -> None:
        gpus = self.facts.get("gpus") or []
        rc, text = self._hpc(step, out, i, stream_script(step, self.docker, len(gpus)), "NVIDIA STREAM, the speed of each GPU's memory", 30)
        out.update(read_stream(rc, text, len(gpus)))
        for g in out["gpus"]:
            g["against_spec"] = specs.compare(gpus[g["gpu"]]["name"], {"memory_gb_s": g["triad_gb_s"]})
        self._against(out, {"stream_triad_gb_s": min((g["triad_gb_s"] for g in out["gpus"]), default=0)})
        self.log(f"  {out['status']}: {out['summary']}")

    def _hpl(self, step, out, i) -> None:
        n = self._gpus(step)
        out.update(gpu_count=n, input=hpl_file(step, n) or f"{step['mem_gib']} GiB for each GPU")
        rc, text = self._hpc(step, out, i, hpl_script(step, self.docker, n), f"NVIDIA HPL, 64-bit math over {n} GPU{'s' if n > 1 else ''}, {step['repeats']} times", 45)
        out.update(read_hpl(rc, text, step["repeats"]))
        self._against(out, {"hpl_tflops_per_gpu": out.get("tflops_per_gpu", 0)})
        self.log(f"  {out['status']}: {out['summary']}")

    def _security(self, step, out, i) -> None:
        """Findings stay out of the result, and neither they nor a failure to read them stop the run."""
        self.log("security: read versions, open ports, logins and leftovers")
        try:
            text = self._must(security.script(), "the security check", 420)
            parts = check.parse(text)
        except ValueError as e:
            out.update(status="unknown", summary="the security check could not run")
            self.log(f"  warning: {e}")
            return
        self.table = self.minimums()
        self.findings = security.evaluate(parts, self.table, self.my_keys)
        out["summary"] = "done, the findings are in a private file"
        self.log(f"  {security.verdict(self.findings)}")

    def _nvbandwidth(self, step, out, i) -> None:
        self._image(step, out)
        out["image"] = step["image"]
        branch = str(self.facts.get("driver") or "").split(".")[0]
        cuda = 12 if branch.isdigit() and int(branch) < check.CUDA13_BRANCH else 13
        self.log("nvbandwidth: NVIDIA's test of the links between CPU and GPUs, about a minute")
        try:
            rc, text, err = self._run(nvbandwidth_script(step, self.docker, cuda), 1800)
        finally:
            self._clean("nvbandwidth")
        self.raw[f"{i}-nvbandwidth.txt"] = text + err
        out.update(read_nvbandwidth(text))
        if rc != 0 and out["status"] != "fail":
            out.update(status="fail", summary=f"nvbandwidth ended with exit code {rc}")
        self.log(f"  {out['status']}: {out['summary']}")

    def _nccl(self, step, out, i) -> None:
        gpus = len(self.facts.get("gpus") or [])
        out["image"] = step["image"]
        if gpus < 2:
            raise DoesNotFit("NVIDIA's NCCL test needs two GPUs or more")
        if step["image"] == profiles.PYTORCH:
            self._cuda13("NVIDIA's NCCL test comes")
        self._image(step, out)
        self.log(f"nccl: NVIDIA's NCCL tests over {gpus} GPUs ({', '.join(step['tests'])}), a few minutes")
        try:
            rc, text, err = self._run(nccl_script(step, self.docker, gpus), 3600)
        finally:
            self._clean("nccl")
        self.raw[f"{i}-nccl.txt"] = text + err
        out.update(read_nccl(rc, text, tuple(step["tests"])), gpu_count=gpus)
        # The published results are at 16 GiB, and the speed still climbs at 1 GiB: a shorter test would make a healthy machine look slow
        self._against(out, {f"nccl_{t['name']}_gb_s": t["best_bus_gb_s"] for t in out["tests"] if t["largest_bytes"] >= NCCL_REFERENCE_BYTES})
        self.log(f"  {out['status']}: {out['summary']}")

    def _cmax(self, step, out, i) -> None:
        """Like the security step: what it finds is for the owner and the provider, and does not stop the run."""
        out["version"] = step["version"]
        self.log(f"cmax: SemiAnalysis's ClusterMAX audit {step['version']}, read only")
        try:
            text = self._must(cmax_script(step, self.docker), "ClusterMAX's audit", 1200)
        except ValueError as e:
            out.update(status="unknown", summary="ClusterMAX's audit could not run")
            self.log(f"  warning: {e}")
            return
        n = read_cmax(text)
        self.private["clustermax.txt"] = text
        out.update(status="ok" if n else "unknown", summary="done, the findings are in a private file" if n else "ClusterMAX's audit did not finish")
        self.log("  " + (", ".join(f"{v} {k}" for k, v in n.items()) + ". Many checks are about clusters. The list is private: clustermax.txt" if n else "warning: it did not finish, see clustermax.txt"))

    def _shell(self, step, out, i) -> None:
        self.log(f"shell: {step['name']}")
        rc, text, err = self._run(step["run"] + "\n", step["timeout_min"] * 60)
        self.raw[f"{i}-{step['name']}.txt"] = text + err
        out.update(name=step["name"], exit_code=rc, status="ok" if rc == 0 else "fail", summary=f"{step['name']} ended with exit code {rc}")

    def _system(self, step, out, i) -> None:
        out.update(image=step["image"])
        began = self.clock()
        self._image(step, out)
        out["image_seconds"] = None if out.pop("image_cached") else round(self.clock() - began)
        try:
            self.log("system: speed of the CPU, memory, disk and network" + (", and the GPUs with PyTorch" if step["gpu"] else "") + ", about 3 minutes")
            self._must(system_script(step, self.docker), "starting the system test", 180)
            self._until(burn_state_script(self.docker), 0, "system test", 30 + step["seconds"])
            text = self._must(f"{self.docker} logs {BOX} 2>&1\n", "reading the system test's result", 300)
        finally:
            self._clean("system")
        self.raw[f"{i}-system.txt"] = text
        out.update(read_system(text, step["gpu"]))
        self.log(f"  {out['status']}: {out['summary']}")

    def _image(self, step, out) -> None:
        """Pull the image, after a look at the room for it."""
        d, use = self.docker, step["use"]
        got = _kv(self._must(prepare_script(step, d), "preparing Docker", 120))
        need, free = self.profile["needs"].get("disk_gb"), int(got.get("free_kb") or 0) * 1024 / 1e9
        own = (step.get("needs") or {}).get("disk_gb")
        if own and not self.force and free < own + (0 if got.get("cached") == "yes" else VLLM_GB):
            raise DoesNotFit(f"{step['model']} needs {own} GB of disk{'' if got.get('cached') == 'yes' else f' and the image {VLLM_GB} GB'}, and {free:.0f} GB are free")
        if step["use"] == "system":
            out["image_cached"] = got.get("cached") == "yes"
        first, self.room_seen = not self.room_seen, True        # the need is for the whole profile: what came since then is part of it
        if need and first and free < need and got.get("cached") != "yes":
            raise BenchError(f"{free:.0f} GB free where Docker keeps its files, and this profile needs {need} GB. Set vllm.cache to a folder on a bigger disk "
                             "for the model, or move Docker's data folder")
        self.log(f"{use}: get the image {step['image']}" + (" (already there)" if got.get("cached") == "yes" else f" (about {SIZES.get(use, 10)} GB)"))
        begin = self.clock()
        digests = self._must(pull_script(step, d), "pulling the image", 5400).split()
        if got.get("cached") != "yes":
            out["pull_seconds"] = round(self.clock() - begin)
        out["image_digest"] = digests[0].split("@")[-1] if digests else ""

    def _clean(self, use: str) -> None:
        self.log(f"{use}: remove the container (what was downloaded stays)")
        try:
            self._run(cleanup_script(self.docker), 120)
        except ValueError:                                      # a lost connection: keep the first error, and say what is left behind
            self.log(f"  warning: could not remove it. On the machine: {self.docker} rm -f {BOX}")

    def _burn(self, step, out, i) -> None:
        out.update(image=step["image"], minutes=step["minutes"])
        self._image(step, out)
        try:
            self.log(f"burn: matrix math on every GPU for {step['minutes']} minutes")
            self._must(burn_script(step, self.docker), "starting the burn test", 180)
            self._until(burn_state_script(self.docker), step["minutes"], "burn test", step["minutes"] + 15)
            text = self._must(f"{self.docker} logs {BOX} 2>&1\n", "reading the burn test's result", 300)
        finally:
            self._clean("burn")
        self.raw[f"{i}-burn.txt"] = text
        out.update(read_burn(text, step["minutes"]))
        self.log(f"  {out['status']}: {out['summary']}")

    def _vllm(self, step, out, i) -> None:
        d, n = self.docker, self._gpus(step)
        out.update(model=step["model"], image=step["image"], gpus=n, args=step["args"], goodput=step["goodput"], results=[])
        self._fits(step, n)
        self._image(step, out)
        try:
            self.log(f"vllm: download and load {step['model']} on {n} GPU{'s' if n > 1 else ''}")
            began = self.clock()
            script = serve_script(step, d, n, bool(self.token))
            self._must((f"HF_TOKEN={quote(self.token)}\n" if self.token else "") + script, "starting vLLM", 180)
            self._wait(step, began)
            out["start_seconds"] = round(self.clock() - began)
            v = _kv(self._must(versions_script(step, d), "reading versions", 120))
            out["vllm_version"], shots = v.get("vllm", ""), v.get("snapshots", "").split()
            out["model_revision"] = step["revision"] if step["revision"] in shots else v.get("main") or step["revision"]
            self.log(f"  ready after {out['start_seconds']} s")
            for client in CLIENTS[step["client"]]:
                if client == "aiperf":
                    self._aiperf_image(step, out)
                for work in step["workloads"]:
                    for users in work.get("concurrency") or step["concurrency"]:
                        self._level(step, out, i, work, users, client)
        finally:
            self._clean("vllm")
        if any(r["status"] == "fail" for r in out["results"]):
            out.update(status="fail", summary="some requests failed")

    def _fits(self, step, n: int) -> None:
        have = sum(g["memory_mib"] or 0 for g in self.facts["gpus"][:n]) * 1024 ** 2 / 1e9
        if have < step["needs"].get("vram_gb", 0) and not self.force:
            raise DoesNotFit(f"{step['model']} needs {step['needs']['vram_gb']} GB of GPU memory, and {n} GPU{'s' if n > 1 else ''} here have {have:.0f} GB")

    def _with_token(self, script: str) -> str:
        return (f"HF_TOKEN={quote(self.token)}\n" if self.token else "") + script

    def _fetch(self, step, out, i) -> None:
        """Start the big downloads and go on with tests that use neither the disk nor the network."""
        later = self.profile["steps"][i + 1:]
        models = [s for s in later if s["use"] in ("agentx", "vllm")]
        images = [s["image"] for s in later if s.get("image")]
        need, free = self.profile["needs"].get("disk_gb"), int(_kv(self._must(prepare_script({"image": models[0]["image"], "cache": models[0]["cache"]}, self.docker), "preparing Docker", 120)).get("free_kb") or 0) * 1024 / 1e9
        if need and free < need and not self.force:
            raise BenchError(f"{free:.0f} GB free where Docker keeps its files, and this profile needs {need} GB. Rent the machine with a bigger disk")
        self.room_seen = True
        out.update(models=[m["model"] for m in models], summary="started, and it goes on during the next steps")
        self.log(f"fetch: download {', '.join(m['model'] for m in models)} in the background")
        self.fetching = True
        self._must(self._with_token(agentx.fetch_script(images, models, self.docker)), "starting the download", 120)

    def _fetched(self, step, out, i) -> None:
        self.log("fetched: wait until the download is done")
        began = self.clock()
        state = self._until(agentx.fetch_state_script(), 0, "download", step["timeout_min"])
        text = self._must(agentx.fetch_result_script(), "reading the download's result", 120)
        self.raw[f"{i}-fetched.txt"] = text
        rc, models, log = agentx.read_fetch(text)
        out.update(waited_seconds=round(self.clock() - began), downloads=models)
        if state != "done" or rc:
            raise BenchError(f"the download failed ({ {1: 'an image', 2: 'the model', 3: 'the load generator', 4: 'an image'}.get(rc, 'it stopped')}):\n{_tail(log)}")
        self._stop_fetch()
        out["summary"] = ". ".join(f"{m['model']}: {m['gb']:,.0f} GB in {m['seconds'] / 60:.0f} minutes" + (f", {m['mbit_s'] / 1000:.1f} Gbit/s" if m["mbit_s"] else "") for m in models)
        self.log(f"  {out['summary']}")

    def _stop_fetch(self) -> None:
        self.fetching = False
        try:
            self._run(agentx.fetch_stop_script(self.docker), 180)
        except ValueError:
            self.log(f"  warning: the download may still run. On the machine: {self.docker} rm -f {agentx.FETCH}")

    def _agentx(self, step, out, i) -> None:
        """AgentX: a new server for every number of users, so no run starts with the cache of the one before."""
        d, n = self.docker, self._gpus(step)
        out.update(model=step["model"], model_revision=step["revision"], image=step["image"], gpus=n, args=step["args"], env=step["env"], harness=step["harness"], dataset=step["dataset"], prices=step["prices"], results=[])
        self._fits(step, n)
        self._image(step, out)
        self.log("agentx: prepare the load generator")
        self._must(agentx.build_script(agentx.client_image(step["harness"]), d), "installing AgentX", 1800)
        if step["accuracy"]:
            self._must(agentx.build_script(agentx.EVAL_IMAGE, d), "installing the accuracy check", 1800)
            self._accuracy(step, out, i, n)
            self._keep()
        for point in step["points"]:
            users, args = point["users"], point.get("args") or {}
            self.log(f"agentx: {users} coding agents at once, {point['minutes']} minutes and the warm-up before it")
            try:
                ready = self._serve(step, n, args)
                port, dp = 8000, agentx.ranks(step, args)
                if step["router"] and dp > 1:
                    self._must(agentx.router_script(step, d, dp), "starting the router", 300)
                    port = 8080
                got, export = self._client(step, agentx.client_image(step["harness"]), agentx.load_command(step, users, point["minutes"], port), point["minutes"], f"{i}-agentx-{users}")
            except BenchError as e:                             # one number of users that fails must not cost the others
                self.log(f"  failed: {e}")
                self.raw[f"{i}-agentx-{users}-error.txt"] = str(e) + "\n"
                out["results"].append(agentx.failed(point, str(e).splitlines()[0].rstrip(":")))
                continue
            finally:
                self._stop_agentx()
            if export:
                self.raw[f"{i}-agentx-{users}.json"] = export
            row = agentx.row(step, point, got, n, ready, self.price if step["cost"] else None, self.raw.get(f"{i}-agentx-{users}.txt", ""))
            out["results"].append(row)
            self._keep()
            speed = [f"{row['output_tok_s']} output tokens/s, {row.get('user_tok_s_p50')} for each user, first token {row.get('ttft_ms_p50')} ms (p50)"] if row.get("output_tok_s") else []
            self.log(f"  {row['status']}: " + ". ".join(speed + ([row["note"]] if row.get("note") else [])))
        bad = [r for r in out["results"] if r["status"] == "fail"]
        if bad:
            out.update(status="fail", summary=". ".join(f"{r['concurrency']} users: {r['note']}" for r in bad))
        elif (out.get("accuracy") or {}).get("status") == "fail":
            out.update(status="fail", summary=out["accuracy"]["summary"])
        elif step["revision"] and step["points"]:
            self._against(out, {f"{agentx.key(step['model'])}_{r['concurrency']}_users_output_tok_s_per_gpu": r["output_tok_s_per_gpu"] for r in out["results"] if r["minutes"] >= agentx.FULL_MINUTES})

    def _keep(self) -> None:
        if self.save:
            self.save(self.doc)

    def _serve(self, step, n: int, args: Dict[str, Any]) -> int:
        """Start the server and wait. Returns the seconds it took: how long a customer waits for a cold start."""
        began = self.clock()
        self._must(self._with_token(agentx.serve_script(step, self.docker, n, _flags, args, bool(self.token))), "starting vLLM", 180)
        self._wait(step, began)
        ready = round(self.clock() - began)
        self.log(f"  the server is ready after {ready} s")
        return ready

    def _client(self, step, image: str, command: List[str], minutes: int, name: str) -> Tuple[Dict[str, Any], str]:
        d = self.docker
        self._must(agentx.run_script(step, d, image, command), "starting the load", 180)
        state = self._until(agentx.state_script(d), minutes, "load generator", minutes * 2 + 90)        # the warm-up may take up to 30 minutes
        if state == "server-stopped":
            tail = self._run(f"{d} logs --tail 60 {agentx.SERVER} 2>&1\n", 120)[1]
            self.raw[f"{name}-server.txt"] = tail
            raise BenchError(f"the server stopped under the load. Its last lines:\n{_tail(tail, 25)}")
        text = self._must(agentx.result_script(d), "reading the result", 600)
        got, export = agentx.read(text)
        self.raw[f"{name}.txt"] = text.partition("\n@@ export\n")[0]
        if got is None:
            raise BenchError(f"the load generator ended without a result. Its last lines:\n{_tail(text, 25)}")
        return got, export

    def _accuracy(self, step, out, i, n: int) -> None:
        """Fast and wrong is worth nothing: school math on the same server settings, with real tokens."""
        self.log(f"agentx: accuracy check, {step['accuracy']['questions']} questions of GSM8K")
        try:
            self._serve(step, n, step["accuracy"].get("args") or {})
            got, _ = self._client(step, agentx.EVAL_IMAGE, agentx.eval_command(step), 0, f"{i}-accuracy")
            out["accuracy"] = agentx.read_score(got, step)
        except BenchError as e:
            out["accuracy"] = {"test": "GSM8K", "status": "unknown", "summary": str(e).splitlines()[0].rstrip(":")}
            self.raw[f"{i}-accuracy-error.txt"] = str(e) + "\n"
        finally:
            self._stop_agentx()
        self.log(f"  {out['accuracy']['status']}: {out['accuracy']['summary']}")

    def _stop_agentx(self) -> None:
        try:
            self._run(agentx.stop_script(self.docker), 300)
        except ValueError:
            self.log(f"  warning: could not remove the containers. On the machine: {self.docker} rm -f {agentx.CLIENT} {agentx.ROUTER} {agentx.SERVER}")

    def _aiperf_image(self, step, out) -> None:
        self.log(f"aiperf: get the image {step['aiperf_image']} (0.5 GB)")
        digests = self._must(pull_script({"image": step["aiperf_image"]}, self.docker), "pulling the AIPerf image", 1800).split()
        out.update(aiperf_image=step["aiperf_image"], aiperf_digest=digests[0].split("@")[-1] if digests else "")

    def _wait(self, step, began: float) -> None:
        said = began
        while True:
            state = self._must(ready_script(self.docker), "asking vLLM whether it is ready", 120)
            first, _, rest = state.partition("\n")
            if first == "ready":
                return
            if first == "stopped":
                self.raw[f"vllm-stopped-{sum(n.startswith('vllm-stopped') for n in self.raw) + 1}.txt"] = rest
                raise BenchError("vLLM stopped while loading the model. " + (f"The first error: {_cause(rest)}" if _cause(rest) else f"Its last lines:\n{_tail(rest, 25)}"))
            if self.clock() - began > step["start_timeout_min"] * 60:
                raise BenchError(f"vLLM was not ready after {step['start_timeout_min']} minutes. For a big model raise vllm.start_timeout_min")
            if self.clock() - said >= 60:
                said = self.clock()
                self.log(f"  still loading, {round((said - began) / 60)} min")
            self.sleep(10)

    def _level(self, step, out, i, work, users: int, client: str) -> None:
        runs, gpu, count = [], [], requests_for(step, users)
        for k in range(step["repeats"]):
            self.log(f"{client}: {work['name']}, {users} at once, {count} requests, run {k + 1} of {step['repeats']}")
            raw, g = read_load(self._must(aiperf_script(step, self.docker, work, users, out["model_revision"]) if client == "aiperf" else
                                          load_script(step, self.docker, work, users), "the benchmark", 7200))
            self.raw[f"{i}-{'aiperf-' if client == 'aiperf' else ''}{work['name']}-c{users}-run{k + 1}.json"] = json.dumps(raw, indent=2)
            runs.append(read_aiperf(raw) if client == "aiperf" else raw)
            gpu.append(g)
        row = {"client": client, **summarize(work, users, count, runs, gpu, self.price if step["cost"] else None)}
        out["results"].append(row)
        self.log(f"  {row['output_tok_s']} output tokens/s, first token {row['ttft_ms_p50']} ms (p50)")


def _plan_agentx(s: Dict[str, Any], n: int) -> List[Tuple[str, str]]:
    image, d = agentx.client_image(s["harness"]), "docker"
    parts = [("agentx: image", pull_script(s, d)), ("agentx: the load generator", agentx.build_script(image, d))]
    if s["accuracy"]:
        parts += [("agentx: the accuracy check", agentx.build_script(agentx.EVAL_IMAGE, d)), ("agentx: server for the accuracy check", agentx.serve_script(s, d, n, _flags, s["accuracy"].get("args") or {})),
                  ("agentx: accuracy", agentx.run_script(s, d, agentx.EVAL_IMAGE, agentx.eval_command(s)))]
    for p in s["points"]:
        args = p.get("args") or {}
        routed = s["router"] and agentx.ranks(s, args) > 1
        parts += [(f"agentx: a new server for {p['users']} users", agentx.stop_script(d) + agentx.serve_script(s, d, n, _flags, args))]
        parts += [("agentx: router", agentx.router_script(s, d, agentx.ranks(s, args)))] if routed else []
        parts += [(f"agentx: {p['users']} users, {p['minutes']} minutes", agentx.run_script(s, d, image, agentx.load_command(s, p["users"], p["minutes"], 8080 if routed else 8000)))]
    return parts + [("agentx: result and clean up", agentx.result_script(d) + agentx.stop_script(d))]


def plan(profile: Dict[str, Any], record: bool = False, gpus: int = 1) -> str:
    """Every command of the profile, for --dry-run. Whether docker needs sudo is known only on the machine."""
    parts = [("check (read only)", "# labagent/host/collect.sh: the same as `labagent audit`\n")]
    if record:
        parts.append(("metrics: start", metrics.start_script("docker")))
    for s in profile["steps"]:
        use = s["use"]
        if use in ("diag", "power"):
            parts += [(f"{use}: prepare", prepare_script(s, "docker")), (f"{use}: image", pull_script(s, "docker")),
                      (f"diag: start DCGM level {s['level']}" if use == "diag" else f"power: {s['minutes']} minutes", diag_start_script(s, "docker")), (f"{use}: is it done? (asked until it is)", diag_state_script("docker")),
                      (f"{use}: result", diag_result_script("docker")), (f"{use}: clean up", cleanup_script("docker"))]
        elif use in ("stream", "hpl"):
            n = gpus if s.get("gpus", "all") == "all" else s["gpus"]
            parts += [(f"{use}: prepare", prepare_script(s, "docker")), (f"{use}: image", pull_script(s, "docker")), (f"{use}: run", {"stream": stream_script, "hpl": hpl_script}[use](s, "docker", n))]
        elif s["use"] == "nvbandwidth":
            parts += [("nvbandwidth: prepare", prepare_script(s, "docker")), ("nvbandwidth: image", pull_script(s, "docker")), ("nvbandwidth: run", nvbandwidth_script(s, "docker"))]
        elif s["use"] == "nccl":
            parts += [("nccl: prepare (skipped with one GPU)", prepare_script(s, "docker")), ("nccl: image", pull_script(s, "docker")), ("nccl: run", nccl_script(s, "docker", max(gpus, 2)))]
        elif s["use"] == "cmax":
            parts.append(("cmax (read only)", cmax_script(s, "docker")))
        elif s["use"] == "shell":
            parts.append((f"shell {s['name']}", s["run"] + "\n"))
        elif s["use"] == "security":
            parts.append(("security (read only)", security.script()))
        elif s["use"] == "system":
            parts += [("system: prepare", prepare_script(s, "docker")), ("system: image", pull_script(s, "docker")), ("system: speed tests", system_script(s, "docker")),
                      ("system: clean up", cleanup_script("docker"))]
        elif use == "fetch":
            later = profile["steps"][profile["steps"].index(s) + 1:]
            parts.append(("fetch: download in the background", agentx.fetch_script([x["image"] for x in later if x.get("image")], [x for x in later if x["use"] in ("agentx", "vllm")], "docker")))
        elif use == "fetched":
            parts += [("fetched: is it done? (asked until it is)", agentx.fetch_state_script()), ("fetched: result and clean up", agentx.fetch_result_script() + agentx.fetch_stop_script("docker"))]
        elif use == "agentx":
            parts += _plan_agentx(s, gpus if s["gpus"] == "all" else s["gpus"])
        elif s["use"] == "burn":
            parts += [("burn: prepare", prepare_script(s, "docker")), ("burn: image", pull_script(s, "docker")),
                      (f"burn: {s['minutes']} minutes", burn_script(s, "docker")), ("burn: clean up", cleanup_script("docker"))]
        else:
            n = gpus if s["gpus"] == "all" else s["gpus"]
            parts += [("vllm: prepare", prepare_script(s, "docker")), ("vllm: image", pull_script(s, "docker")),
                      (f"vllm: start (--tensor-parallel-size is the number of GPUs: {s['gpus']})", serve_script(s, "docker", n))]
            for client in CLIENTS[s["client"]]:
                if client == "aiperf":
                    parts.append(("aiperf: image", pull_script({"image": s["aiperf_image"]}, "docker")))
                for w in s["workloads"]:
                    for c in w.get("concurrency") or s["concurrency"]:
                        parts.append((f"{client}: {w['name']}, {c} at once, {s['repeats']} times",
                                      aiperf_script(s, "docker", w, c, s["revision"]) if client == "aiperf" else load_script(s, "docker", w, c)))
            parts.append(("vllm: clean up", cleanup_script("docker")))
    parts.append(("check again, for new GPU errors", "# the same as the first\n"))
    if record:
        parts += [("metrics: copy the readings (0 is the start time)", metrics.read_script("docker", 0)), ("metrics: clean up", metrics.stop_script("docker"))]
    return "\n".join(f"### {i}. {t}\n{body}" for i, (t, body) in enumerate(parts, 1))
