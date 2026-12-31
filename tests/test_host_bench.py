"""`labagent audit`. The real scripts are run by bash on the made-up machine of test_host_check.py, with a stub docker. No GPU, no network."""
import io
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from labagent import cli, instances
from labagent.console import Console, strip_ansi
from labagent.engine import save_state
from labagent.host import bench, metrics, profile, report
from labagent.host import cli as host_cli
from tests.test_host_check import Machine, shared_stub  # noqa: F401  (shared_stub is a fixture)

pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
RESULT = {"completed": 10, "failed": 0, "output_throughput": 40.0, "total_token_throughput": 200.0, "request_throughput": 0.2, "p50_ttft_ms": 90.0,
          "p95_ttft_ms": 120.0, "p99_ttft_ms": 130.0, "p50_tpot_ms": 25.0, "p95_tpot_ms": 26.0, "p50_e2el_ms": 6400.0, "p95_e2el_ms": 6500.0}


def _spread(p50):
    return {"unit": "ms", "avg": p50, "p50": p50, "p95": p50 * 2, "p99": p50 * 3, "count": 10}


# The layout of a real run of AIPerf 0.15.0, shortened.
AIPERF = {"schema_version": "1.7", "aiperf_version": "0.15.0", "was_cancelled": False, "is_complete": True, "request_count": {"unit": "requests", "avg": 1000.0},
          "completed_request_count": {"unit": "requests", "avg": 1000.0}, "output_token_throughput": {"unit": "tokens/sec", "avg": 44.0},
          "total_token_throughput": {"unit": "tokens/sec", "avg": 210.0}, "request_throughput": {"unit": "requests/sec", "avg": 0.3},
          "time_to_first_token": _spread(80.0), "inter_token_latency": _spread(22.0), "request_latency": _spread(6000.0)}


def nvb(n=1, status="Passed", pair=250.0, **slow):
    """What nvbandwidth 0.10.0 -j prints. One GPU: as on a real L4, where NVIDIA waives the tests between GPUs."""
    row = lambda name, x: {"name": name, "status": status, "bandwidth_matrix": [[str(slow.get(name, x))] * n]}      # noqa: E731
    pairs = [[("N/A" if i == j else str(pair)) for j in range(n)] for i in range(n)]
    tests = [row(k, v) for k, v in zip(bench.BANDWIDTH, (27.0404, 26.401, 22.9903, 22.6703, 115.489, 876.308))]
    tests += [{"name": k, "status": "Passed", "bandwidth_matrix": pairs} if n > 1 else {"name": k, "status": "Waived"} for k in bench.BETWEEN]
    return json.dumps({"nvbandwidth": {"version": "v0.10.0", "testcases": tests}})


# The layout of a real run of NVIDIA's image 26.01 on an L4. The bus speeds are made up: with one GPU they are 0.
NCCL = """# nccl-tests version 2.17.8 nccl-headers=22902 nccl-library=22902
# Collective test starting: all_reduce_perf
#  Rank  0 Group  0 Pid    115 on d9bd42c34bc1 device  0 [0000:07:00] NVIDIA H100
#       size         count      type   redop    root     time   algbw   busbw  #wrong     time   algbw   busbw  #wrong
     8388608       2097152     float     sum      -1    67.72  123.88  210.00       0     0.52   15992    0.00       0
    67108864      16777216     float     sum      -1   579.57  115.79  390.50       0     0.59  113937    0.00       0
# Out of bounds values : 0 OK
"""
DATA = Path(__file__).with_name("data")
# Real logs of an H100, from https://github.com/KempnerInstitute/nvidia-hpc-benchmarks (Apache-2.0), shortened (lines left out, the residual cut to 9 digits). The lines "@@" are labagent's.
STREAM, HPL = (DATA / "stream-h100.txt").read_text(), (DATA / "hpl-h100-1gpu.txt").read_text()
MATRIX = "name: matrix\nmetrics: true\nneeds: {vram_gb: 8, disk_gb: 50}\nsteps:\n  - {use: diag, level: 4}\n  - {use: burn, image: 'vllm/vllm-openai:v0.36.0', minutes: 15}\n"
CMAX = "FAIL     Software / Perf  [software.perf.installed]\n         Observed: false\n\n4 failed, 13 warnings, 14 passed, 50 skipped\nrun 'cmax audit -vv'\n@@ rc 0\n"


def dcgm(**tests):
    """What `dcgmi diag -j` prints, in the layout of its guide."""
    rows = [{"name": n, "results": [{"entity_group": "GPU", "entity_id": 0, "status": s, **({"warnings": [{"warning": "GPU 0 at 0000:01:00.0 is bad", "error_id": 1}]} if s == "Fail" else {})}],
             "test_summary": {"status": s}} for n, s in tests.items()]
    return json.dumps({"DCGM Diagnostic": {"test_categories": [{"category": "Hardware", "tests": rows}]}})


def system_log(done=True, gpus=1, drop=(), more=(), **gpu):
    """What system_test.py prints on a healthy A6000."""
    one = {"to_gpu_gb_s": 25.1, "from_gpu_gb_s": 26.0, "memory_gb_s": 650.0, "tflops_32bit": 36.0, "tflops_bf16": 70.0, "pcie": "Gen4 x16", "pcie_max_gb_s": 31.5, **gpu}
    lines = [{"test": "tools", "fio": "fio-3.36", "sysbench": "sysbench 1.0.20"}, {"test": "cpu", "model": "AMD EPYC", "threads": 6, "events_s_one_thread": 1200, "events_s_all_threads": 7000},
             {"test": "memory", "read_gb_s": 60.0, "write_gb_s": 40.0},
             {"test": "disk", "write_mb_s": 900, "read_mb_s": 2000, "random_read_iops": 150000, "random_read_ms_p99": 1.2, "random_write_iops": 90000, "random_write_ms_p99": 2.0},
             {"test": "network", "https_request_ms": 20, "download_mbit_s": 4000, "upload_mbit_s": 900, "hugging_face_mbit_s": 3000},
             {"test": "software", "import_torch_s": 4.0, "torch": "2.12", "cuda": "13.2", "nccl": "2.32.3", "vllm": "0.36.0"}]
    lines = [x for x in lines if x["test"] not in drop] + [{"test": "gpu", "gpu": i, **one} for i in range(gpus)] + list(more)
    return "a warning\n" + "\n".join(json.dumps(x) for x in lines + ([{"done": True}] if done else [])) + "\n"


class Box(Machine):
    """One healthy A6000 with Docker, and a vLLM that starts at once."""

    def __init__(self, tmp, shared):
        super().__init__(tmp, shared)
        for t in ("mktemp", "rm", "dirname", "sleep", "tar", "date", "mkdir"):
            os.symlink(shutil.which(t), self.bin / t)
        self.gpus, self.switches, self.fm, self.device, self.name = 1, 0, "inactive", "2230", "NVIDIA RTX A6000"
        self.row = "{i}, {name}, {driver}, 49140, 1, Disabled, [N/A], [N/A], 16, 16"
        self.log, self.state_text, self.result, self.exec_rc, self.lost_on, self.scripts = tmp / "docker.log", "true", dict(RESULT), 0, None, []
        self.diag, self.diag_rc, self.diag_state = dcgm(memory="Pass", targeted_power="Pass", pulse_test="Skip"), 0, "true"
        self.aiperf = json.loads(json.dumps(AIPERF))
        self.nvb, self.nccl, self.nccl_rc, self.cmax, self.burn_ends = nvb(), NCCL, 0, CMAX, "only-with-a-model-after-it"
        self.system, self.broken = system_log(), "nothing-is-broken"
        self.logs = "CUDA out of memory\n"
        self.stream, self.hpl, self.matrix = STREAM, HPL * 3, str(tmp / "matrix.yaml")
        Path(self.matrix).write_text(MATRIX)                    # a profile of your own with labagent's matrix math: no built-in one uses it
        self.grafana_rc, self.range_rc, self.range = 0, 0, lambda t: {"data": {"result": [{"metric": {"gpu": "0"}, "values": [[t, "40"], [t + 5, "71"]]}]}}

    def build(self):
        super().build()
        smi = (self.bodies / "nvidia-smi").read_text()
        self.stub("nvidia-smi", "case \"$*\" in *power.draw*) echo '0, 20.0, 40, 0, 40000'; echo '0, 280.0, 71, 98, 42000'; exit 0;; esac\n" + smi)
        info = (self.bodies / "docker").read_text()
        (self.bodies / "diag.json").write_text(self.diag)
        (self.bodies / "system").write_text(self.system)
        (self.bodies / "logs").write_text(self.logs)
        (self.bodies / "nvb.json").write_text(self.nvb)
        (self.bodies / "nccl.txt").write_text(self.nccl)
        (self.bodies / "stream.txt").write_text(self.stream)
        (self.bodies / "hpl.txt").write_text(self.hpl)
        (self.bodies / "range.json").write_text(json.dumps(self.range(int(time.time()))))
        (self.bodies / "aiperf.json").write_text(json.dumps(self.aiperf))
        (self.bodies / "result.json").write_text(json.dumps(self.result))
        self.stub("docker", f"""echo "$*" >>'{self.log}'
case "$*" in
  *query_range*GPU_TEMP*|*query_range*BOARD_POWER_WATTS*) cat "$BODIES/range.json"; exit {self.range_rc};;
  *query_range*) echo '{{"status":"success","data":{{"result":[]}}}}';;
  *"query?query"*) echo '{{"value":[1,"2"]}}';;
  create*labagent-grafana*) exit {self.grafana_rc};;
  "ps -aq --filter label=labagent=metrics"*) echo oldm;;
  *DockerRootDir*) echo /;;
  "run -d"*SYSTEM_SECONDS*) : >"$BODIES/is_system";;
  "run -d"*BURN_MINUTES*{self.burn_ends}*) : >"$BODIES/is_burn";;
  "run -d"*cloud-native/dcgm*) : >"$BODIES/is_diag";;
  *plugins/cuda*/nvbandwidth*) cat "$BODIES/nvb.json";;
  *stream-gpu-test.sh*) cat "$BODIES/stream.txt";;
  *hpl.sh*) cat "$BODIES/hpl.txt";;
  *_perf*) cat "$BODIES/nccl.txt"; exit {self.nccl_rc};;
  "run -d"*{self.broken}*) echo 'no such model' >&2; exit 1;;
  *"rm -f labagent-bench") rm -f "$BODIES/is_diag" "$BODIES/is_system" "$BODIES/is_burn";;
  *"cat /tmp/diag.rc") echo {self.diag_rc};;
  *"cat /tmp/diag.json") cat "$BODIES/diag.json";;
  info*) {info};;
  "ps -aq"*) echo old1;;
  "image inspect -f"*) echo 'vllm/vllm-openai@sha256:abc';;
  "image inspect"*) exit 1;;
  *--env-file*) cat >'{self.log}.env';;
  inspect*) if [ -e "$BODIES/is_system" ] || [ -e "$BODIES/is_burn" ]; then echo false; elif [ -e "$BODIES/is_diag" ]; then echo {self.diag_state}; else echo {self.state_text}; fi;;
  logs*) if [ -e "$BODIES/is_system" ]; then cat "$BODIES/system"; else cat "$BODIES/logs"; fi;;
  *"run --name labagent-aiperf"*) [ {self.exec_rc} = 0 ] || echo 'client broke' >&2; exit {self.exec_rc};;
  "cp labagent-aiperf:"*) tar -cf - -C "$BODIES" aiperf.json;;
  *"cat /tmp/labagent.json"*) cat "$BODIES/result.json";;
  *"bench serve"*) [ {self.exec_rc} = 0 ] || echo 'client broke' >&2; exit {self.exec_rc};;
  *importlib*) echo 0.36.0;;
  *snapshots*) case "$*" in *" ls "*) echo b968826d9c46dd6066d109eabc6255188de91218;; esac;;
  *refs/main*) echo feedbeef;;
esac""")
        self.stub("df", "echo 'Filesystem 1024-blocks Used Available Capacity Mounted'\necho '/dev/sda1 9 9 %d 50%% /'" % self.free_kb)

    def ssh(self, *a):
        inner, box = super().ssh(*a), self

        class Runner:
            def run(self, command, stdin=None, timeout=900):
                box.scripts.append(stdin)
                if box.lost_on and box.lost_on in (stdin or ""):
                    return 255, "", "Connection reset"
                if "cmax.cli" in (stdin or ""):                 # not run here: it installs from PyPI
                    return (0, box.cmax, "") if box.cmax else (1, "", "needs Python 3.10 or newer on the machine")
                rc, out, err = inner.run(command, stdin, timeout)
                return rc, out.replace("Welcome to Ubuntu!\n", "", 1), err
        return Runner()


@pytest.fixture
def m(tmp_path, monkeypatch, shared_stub):  # noqa: F811
    monkeypatch.setenv("LABAGENT_HOME", str(tmp_path / "home"))
    for k in ("LABAGENT_SSH_KEY_FILE", "HF_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(host_cli.security, "fetch", lambda cache: None)            # no network in tests
    monkeypatch.setattr(host_cli, "__version__", "0.4.8")                          # a released one: a report of any other is a draft
    monkeypatch.setattr(host_cli, "_my_keys", lambda given: ())
    return Box(tmp_path, shared_stub)


def go(m, tmp_path, *flags):
    m.build()
    out = tmp_path / "out"
    args = cli.parser().parse_args(["host", "bench", "ubuntu@192.0.2.1", "--output", str(out), *flags])
    now = [0.0]
    rc = host_cli.run_bench(args, ssh=m.ssh, sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    doc = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
    return rc, doc, out


FAST = ("--param", "vllm.client=vllm", "--param", "vllm.concurrency=1", "--param", "vllm.repeats=2")


def test_a_full_run_on_one_a6000_writes_a_result_and_a_report(m, tmp_path, capsys):
    rc, doc, out = go(m, tmp_path, *FAST, "--provider", "Example Cloud", "--price", "0.53")
    assert rc == 0 and doc["status"] == "ok" and doc["error"] is None
    diag, vllm = doc["steps"]
    assert diag["status"] == "ok" and diag["tests"]["targeted_power"] == "pass" and "Not run on this GPU: pulse_test" in diag["summary"]
    row, = vllm["results"]
    assert (row["output_tok_s"], row["ttft_ms_p50"], row["failed_requests"], row["spread_pct"], row["repeats"]) == (40.0, 90.0, 0, 0.0, 2)
    assert row["power_w"] == 280.0 and row["temperature_c_max"] == 71              # the idle sample is not in the power average
    assert row["usd_per_million_output_tokens"] == round(0.53 / (40 * 3600) * 1e6, 3) == 3.681
    assert vllm["image_digest"] == "sha256:abc" and vllm["vllm_version"] == "0.36.0" and vllm["model_revision"].startswith("b968826d")
    md = (out / "report.md").read_text()
    assert "# Qwen3-8B on RTX A6000: vLLM benchmark" in md and "3.681" in md
    top = yaml.safe_load(md.split("---\n")[1])
    assert top["slug"] == "qwen3-8b-on-rtx-a6000-example-cloud" and top["gpu"] == "RTX A6000" and top["provider"] == "Example Cloud"
    assert "40 output tokens per second with 1 user, first token in 90 ms, $3.681 per million" in top["description"]
    assert top["draft"] is True and top["draft_reason"] == "fewer than 3 repeats"
    assert "labagent audit user@address --profile qwen3-8b --param vllm.client=vllm --param vllm.concurrency=1 --param vllm.repeats=2" in md
    shown = capsys.readouterr().out
    assert "No fault found" in shown and "Passed" not in shown and "$/1M out" in shown and "3.681" in shown and "Example Cloud" in shown
    assert "|--" not in shown and "**" not in shown and "sha256" not in shown      # a table for people, not Markdown
    assert max(map(len, shown.splitlines())) <= 110
    assert len(list((out / "raw").glob("*run*.json"))) == 2
    for text in (md, (out / "result.json").read_text()):
        assert "192.0.2.1" not in text and "GPU-secret" not in text                # publishable


def test_the_server_never_uses_a_prefix_cache_and_the_container_is_removed(m, tmp_path):
    go(m, tmp_path, *FAST)
    log = m.log.read_text()
    assert "--no-enable-prefix-caching" in log and "--tensor-parallel-size 1" in log and "--max-model-len 8192" in log
    assert "rm -f old1" in log and log.rstrip().splitlines()[-1].startswith(("rm -f labagent-bench", "info"))
    assert log.count("rm -f labagent-bench\n") == 2                               # DCGM's container, then vLLM's


def test_a_model_that_does_not_load_shows_vllms_own_last_lines_and_cleans_up(m, tmp_path, capsys):
    m.state_text = "false"
    rc, doc, _ = go(m, tmp_path, *FAST)
    assert rc == 1 and doc["status"] == "failed" and "CUDA out of memory" in doc["error"]
    said = capsys.readouterr()
    assert "rm -f labagent-bench" in m.log.read_text() and "Did not finish" in said.out and "CUDA out of memory" in said.err


def test_failed_requests_make_the_run_fail(m, tmp_path):
    m.result["completed"], m.result["failed"] = 7, 3
    rc, doc, _ = go(m, tmp_path, *FAST)
    assert rc == 1 and doc["steps"][1]["results"][0]["failed_requests"] == 6


def test_a_broken_client_and_a_lost_connection_keep_the_first_error(m, tmp_path):
    m.exec_rc = 3
    assert "client broke" in go(m, tmp_path, *FAST)[1]["error"]
    m.lost_on = "bench"
    shutil.rmtree(tmp_path / "out")
    rc, doc, _ = go(m, tmp_path, *FAST)
    assert rc == 1 and "connection to the machine was lost" in doc["error"]


def test_a_machine_that_is_not_ready_stops_before_docker_is_touched(m, tmp_path):
    m.toolkit = None
    rc, doc, _ = go(m, tmp_path, *FAST)
    assert rc == 1 and "not ready" in doc["error"] and doc["steps"] == [] and " run " not in m.log.read_text()


def test_too_little_gpu_memory_or_disk_stops_before_the_download(m, tmp_path):
    m.row = m.row.replace("49140", "16376")
    assert "needs 24 GB of GPU memory" in go(m, tmp_path, *FAST)[1]["error"]
    m.row, m.free_kb = m.row.replace("16376", "49140"), 20_000_000
    shutil.rmtree(tmp_path / "out")
    assert "needs 60 GB" in go(m, tmp_path, *FAST)[1]["error"] and "pull" not in m.log.read_text()


def test_more_gpus_than_the_machine_has(m, tmp_path):
    assert "wants 4 GPUs and this machine shows 1" in go(m, tmp_path, *FAST, "--param", "vllm.gpus=4")[1]["error"]


def test_docker_that_needs_sudo(m, tmp_path):
    m.build()
    body = (m.bodies / "docker").read_text()
    build = m.build
    m.build = lambda: (build(), m.stub("docker", '[ -n "$ROOT" ] || exit 1\n' + body))
    assert go(m, tmp_path, *FAST)[0] == 0
    assert any("sudo -n docker run" in (s or "") for s in m.scripts)


def test_a_hugging_face_token_is_on_no_command_line_and_in_no_file(m, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_madeup")
    rc, _, out = go(m, tmp_path, *FAST)
    assert rc == 0 and (tmp_path / "docker.log.env").read_text() == "HF_TOKEN=hf_madeup\n"
    said = capsys.readouterr()
    everything = m.log.read_text() + said.out + said.err + "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert "hf_madeup" not in everything


def test_new_gpu_errors_after_the_load_fail_the_run(m, tmp_path):
    m.build()
    n = m.bodies / "n"
    build = m.build
    m.build = lambda: (build(), m.stub("dmesg", f"[ -n \"$ROOT\" ] || exit 1\n[ -e '{n}' ] && echo 'NVRM: Xid (PCI:0000:01:00): 79, x'; : >'{n}'"))
    rc, doc, _ = go(m, tmp_path, *FAST)
    assert rc == 1 and doc["after"]["status"] == "fail" and "Xid 79" in doc["after"]["summary"] and doc["steps"][1]["results"]


def test_a_shell_step_runs_and_its_failure_stops_the_profile(m, tmp_path):
    f = tmp_path / "mine.yaml"
    f.write_text("name: mine\nsteps:\n  - {use: shell, name: hello, run: 'echo hi; uname -s'}\n  - {use: shell, name: broken, run: exit 4}\n  - {use: shell, name: never, run: 'true'}\n")
    rc, doc, out = go(m, tmp_path, "--profile", str(f))
    assert rc == 1 and [(s["name"], s["status"]) for s in doc["steps"]] == [("hello", "ok"), ("broken", "fail")]
    assert (out / "raw" / "0-hello.txt").read_text().startswith("hi\n")


def test_an_output_folder_with_files_in_it_is_never_overwritten(m, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("mine")
    assert go(m, tmp_path)[0] == 2 and m.calls == []


def test_dry_run_logs_in_nowhere_and_prints_valid_bash(m, tmp_path, capsys):
    assert go(m, tmp_path, "--dry-run")[0] == 0 and m.calls == []
    text = capsys.readouterr().out
    assert "docker run -d" in text and "dcgmi diag -r 2" in text
    assert subprocess.run(["bash", "-n"], input=text, text=True, capture_output=True).returncode == 0


# ---- burn-in ----

def burn_log(speeds=(30.0, 30.0, 29.8), bad=0, memory=0, reasons=4, done=True, gpus=1, more=()):
    lines = []
    for g in range(gpus):
        lines += [{"gpu": g, "start": True}] + [{"gpu": g, "t": 10.0 * k, "tflops": s, "products": 80, "bad_products": bad, "bad_memory_blocks": memory} for k, s in enumerate(speeds)]
        lines.append({"gpu": g, "watts": 298.0, "celsius": 83.0, "mhz": 1500.0, "reasons": reasons})
    return "a warning from PyTorch\n" + "\n".join(json.dumps(x) for x in [*lines, *more] + ([{"done": True}] if done else [])) + "\n"


def test_a_burn_run_reports_every_gpu_and_removes_its_container(m, tmp_path):
    m.state_text, m.logs = "false", burn_log()
    rc, doc, out = go(m, tmp_path, "--profile", m.matrix)
    step = doc["steps"][1]
    assert rc == 0 and step["status"] == "ok" and step["gpus"][0]["power_w"] == 298 and step["gpus"][0]["temperature_c_max"] == 83
    log = m.log.read_text()
    assert "BURN_MINUTES=15" in log and log.count("rm -f labagent-bench\n") == 2
    md = (out / "report.md").read_text()
    assert "Matrix math for 15 minutes" in md and "Under 75% of the target is a fault | no fault found |" in md and "| pulse test | - | not run on this GPU |" in md and "no wrong results" in md and "RTX A6000: 15-minute burn-in test" in md and "192.0.2.1" not in md


def test_the_burn_profile_runs_dcgm_level_4_from_nvidias_image_and_installs_nothing(m, tmp_path):
    m.state_text, m.logs = "false", burn_log()
    assert go(m, tmp_path, "--profile", "burn")[0] == 0
    log, scripts = m.log.read_text(), "".join(s or "" for s in m.scripts)
    assert "dcgmi diag -r 4 -j" in log and "nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04 -n -b 127.0.0.1" in log
    assert log.index("dcgmi diag -r 4") < log.index("dcgmi diag -r targeted_power -p 'targeted_power.test_duration=900;targeted_power.is_allowed=true' -j") and "BURN" not in log and "apt-get" not in scripts
    for name in ("burn", "burn-long"):
        assert profile.load(name)["steps"][0]["level"] == 4


@pytest.mark.parametrize("change, why", [
    ({"diag": dcgm(memory="Pass", targeted_power="Fail"), "diag_rc": 226}, "failed: targeted_power"), ({"diag": "nothing useful", "diag_rc": 1}, "no readable result"),
    ({"diag": dcgm(memory="Skip")}, "no test passed"), ({"diag_rc": 253}, "stopped early"), ({"diag_state": "false"}, "stopped before the diagnostics were done")])
def test_dcgm_that_does_not_pass_stops_the_burn_run_and_is_never_a_skip(m, tmp_path, capsys, change, why):
    for k, v in change.items():
        setattr(m, k, v)
    rc, doc, out = go(m, tmp_path, "--profile", m.matrix)
    assert rc == 1 and why in doc["error"] and [s["status"] for s in doc["steps"]] == ["fail"]
    assert "BURN_MINUTES" not in m.log.read_text() and m.log.read_text().count("rm -f labagent-bench\n") == 1
    if doc["steps"][0].get("tests", {}).get("targeted_power") == "fail":
        assert "0000:01:00.0" in capsys.readouterr().err                          # shown to you, but not in what gets published
        assert "0000:01:00.0" not in (out / "result.json").read_text() + (out / "report.md").read_text()


def test_wrong_results_fail_the_burn_run(m, tmp_path):
    m.state_text, m.logs = "false", burn_log(bad=1)
    rc, doc, _ = go(m, tmp_path, "--profile", m.matrix)
    assert rc == 1 and "computed 3 wrong results" in doc["error"]


@pytest.mark.parametrize("log, status, why", [
    (burn_log(), "ok", "no wrong results"), (burn_log(memory=1), "fail", "memory blocks"), (burn_log(done=False), "fail", "ended early"), ("", "fail", "ended early"),
    (burn_log(more=[{"gpu": 0, "error": "RuntimeError: uncorrectable ECC"}]), "fail", "uncorrectable ECC"),
    (burn_log(reasons=0x44), "warn", "hardware thermal limit"), (burn_log(speeds=(30.0, 28.0, 20.0)), "warn", "lost 33.3% speed")])
def test_what_a_burn_log_means(log, status, why):
    r = bench.read_burn(log, 15)
    assert r["status"] == status and why in r["summary"]


def test_one_slow_gpu_among_others_is_a_warning():
    log = burn_log(gpus=2, done=False) + burn_log(speeds=(20.0, 20.0)).replace('"gpu": 0', '"gpu": 2')
    assert "uneven GPUs: 20.0 to 30.0" in bench.read_burn(log, 15)["summary"]


def test_a_dropped_connection_does_not_end_the_burn_test(m, tmp_path):
    m.state_text, m.logs = "false", burn_log()
    real, drops = m.ssh, [3]

    def ssh(*a):
        inner = real(*a)

        class Runner:
            def run(self, command, stdin=None, timeout=900):
                if "State.Running" in (stdin or "") and drops[0]:
                    drops[0] -= 1
                    return 255, "", "timed out"
                return inner.run(command, stdin, timeout)
        return Runner()
    m.ssh = ssh
    assert go(m, tmp_path, "--profile", m.matrix)[0] == 0 and drops == [0]


def test_a_burn_test_that_never_stops_is_ended(m, tmp_path):
    m.state_text = "true"
    m.build()
    d = bench.Bench(profile.load(m.matrix), lambda s, t: (0, "true\n" if "State.Running" in s else "free_kb=900000000\n", ""), lambda _: None, sleep=lambda s: now.__setitem__(0, now[0] + 600), clock=lambda: now[0])
    now = [0.0]
    with pytest.raises(bench.BenchError, match="did not stop"):
        d._burn(d.profile["steps"][1], {}, 0)


def test_the_saved_ttl_is_none_of_the_benchs_business(m, tmp_path, capsys):
    m.state_text, m.logs = "false", burn_log()
    m.build()
    instances.record("demo", "vm", "gpu-notebooks", {"cloud": "shadeform", "ttl": "1m"}, ttl_minutes=1)
    save_state("gpu-notebooks", "demo", {"ip": "192.0.2.1", "ssh_user": "ubuntu", "host_id": "h1"})
    args = cli.parser().parse_args(["host", "bench", "demo", "--profile", "burn", "--output", str(tmp_path / "out")])
    assert host_cli.run_bench(args, ssh=m.ssh, sleep=lambda s: None) == 0
    said = capsys.readouterr().err
    assert "--ttl" not in said and "minutes left" not in said


# ---- profiles, without a machine ----

@pytest.mark.parametrize("name", profile.names())
def test_built_in_profiles_pin_the_image_and_the_model(name):
    doc = profile.load(name)
    assert doc["name"] == name and doc["description"] and (doc["needs"] or all(s["use"] == "security" or s["needs"] and s["on_failure"] == "continue" for s in doc["steps"]))
    for s in doc["steps"]:
        if s["use"] == "vllm":
            assert len(s["revision"]) == 40
        if "image" in s:
            assert not s["image"].endswith(("latest", "nightly"))


def test_overrides_change_the_test_id_and_a_name_does_not():
    base = profile.load("qwen3-8b")
    same = {**base, "name": "other", "description": "x"}
    assert profile.fingerprint(base) == profile.fingerprint(same) == profile.fingerprint(profile.load("qwen3-8b", params=["vllm.cache=/data/hf"]))
    other = profile.load("qwen3-8b", model="Qwen/Qwen3-4B", params=["vllm.concurrency=1,8", "vllm.args.dtype=half"])
    step = other["steps"][1]
    assert (step["model"], step["revision"], step["concurrency"], step["args"]["dtype"]) == ("Qwen/Qwen3-4B", "", [1, 8], "half")
    assert other["needs"] == {} and profile.fingerprint(other) != profile.fingerprint(base)


@pytest.mark.parametrize("params, why", [
    (["vllm.concurrency=0"], "at least 1"), (["vllm.nope=1"], "unknown setting"), (["concurrency=1"], "STEP.SETTING"), (["shell.run=x"], "STEP.SETTING"),
    (["vllm.args.api-key=x"], "set by the bench"), (["vllm.args.max-model-len=100"], "longer than"), (["vllm.image=-v"], "not usable"),
    (["vllm.cache=/a:/b"], "not usable"), (["diag.level=9"], "1 to 4"), (["vllm.repeats=true"], "whole number")])
def test_bad_settings_are_refused_with_the_reason(params, why):
    with pytest.raises(profile.ProfileError, match=why):
        profile.load("qwen3-8b", params=params)


def test_only_a_full_commit_is_used_as_the_tokenizer_folder():
    step, work = profile.load("smoke")["steps"][-1], {"input_tokens": 1, "output_tokens": 2}
    assert "--tokenizer /hf/hub/models--Qwen--Qwen3-0.6B/snapshots/" in bench.load_script(step, "docker", work, 1)
    assert "--tokenizer" not in bench.load_script({**step, "revision": "main"}, "docker", work, 1)


def test_special_characters_in_a_flag_reach_vllm_as_one_word():
    step = profile.load("smoke", params=["vllm.args.x='a b; $(id)'"])["steps"][-1]
    assert "--x 'a b; $(id)'" in bench.serve_script(step, "docker", 1)
    assert """--gpus '"device=0,1"'""" in bench.serve_script({**step, "gpus": 2}, "docker", 2)


def test_dcgm_results_in_both_layouts_and_none_at_all():
    new = {"DCGM Diagnostic": {"test_categories": [{"category": "Hardware", "tests": [
        {"name": "memory", "results": [{"entity_id": 0, "status": "Pass"}], "test_summary": {"status": "Pass"}},
        {"name": "pcie", "results": [{"entity_id": 0, "status": "Skip"}]}]}]}}
    assert bench.read_diag(0, "noise\n" + json.dumps(new))["summary"] == "1 test passed. Not run on this GPU: pcie"
    new["DCGM Diagnostic"]["test_categories"][0]["tests"][1]["results"].append({"status": "Fail"})
    assert bench.read_diag(226, json.dumps(new))["status"] == "fail"
    assert bench.read_diag(1, "no host engine")["status"] == "fail" and bench.read_diag(0, "")["status"] == "fail"


def test_unsteady_repeats_are_a_warning_and_the_median_is_reported():
    runs = [{**RESULT, "output_throughput": v} for v in (40, 41, 60)]
    row = bench.summarize({"name": "chat", "input_tokens": 1, "output_tokens": 2}, 1, 10, runs, [None] * 3, None)
    assert row["output_tok_s"] == 41 and row["spread_pct"] == 48.8 and row["status"] == "warn" and row["usd_per_million_output_tokens"] is None


def test_the_table_lines_up_fits_80_columns_and_hides_empty_columns():
    plain = Console(io.StringIO(), "never")
    row = lambda users, speed, **k: {"workload": "chat", "input_tokens": 1024, "output_tokens": 256, "concurrency": users, "repeats": 3, "output_tok_s": speed,      # noqa: E731
                                     "ttft_ms_p50": 25.5, "ttft_ms_p95": 1026.4, "tpot_ms_p50": 2.76, "power_w": 2150.4, "spread_pct": 1.2, "failed_requests": 0,
                                     "usd_per_million_output_tokens": 0.459, "status": "ok", **k}
    doc = {"steps": [{"use": "vllm", "model": "a/b", "gpus": 1, "results": [row(1, 40.0), row(128, 12882.4, spread_pct=7.4, status="warn")]}], "error": None,
           "status": "ok", "profile": {"name": "x"}, "test_id": "1"}
    lines = report.text(doc, plain).splitlines()
    at = next(i for i, l in enumerate(lines) if "Users" in l)
    table = lines[at:at + 5]
    assert len({len(l) for l in table}) == 1 and len(table[0]) <= 80 and "12,882.4" in table[4]
    assert "warning: the runs with 128 users differ by 7.4%" in lines[at + 5]
    for r in doc["steps"][0]["results"]:
        r.update(spread_pct=None, usd_per_million_output_tokens=None)
    assert "Spread" not in report.text(doc, plain) and "Cost" not in report.text(doc, plain)
    assert strip_ansi(report.text(doc, Console(io.StringIO(), "always"))) == report.text(doc, plain)


def test_only_a_complete_repeated_result_is_not_a_draft():
    step = {"use": "vllm", "model": "a/B-1", "gpus": 8, "results": [{"output_tok_s": 9.0, "status": "ok", "repeats": 3, "workload": "chat", "input_tokens": 1, "output_tokens": 2,
            "concurrency": 1, "ttft_ms_p50": 1500.0, "ttft_ms_p95": None, "tpot_ms_p50": 1.0, "usd_per_million_output_tokens": None, "spread_pct": 1.0, "failed_requests": 0}]}
    doc = {"steps": [step], "error": None, "status": "ok", "provider": 'Cloud: "X" | Y', "started_at": "2026-01-01T00:00:00+00:00", "profile": {"name": "x"}, "test_id": "1", "labagent": "0"}
    top = yaml.safe_load(report.markdown(doc).split("---\n")[1])
    assert top["draft"] is False and "draft_reason" not in top and top["provider"] == 'Cloud: "X" | Y' and "first token in 1.5 s" in top["description"]
    for change in ({"provider": None}, {"status": "failed"}, {"steps": []}):
        assert report.page({**doc, **change})["draft"] is True


def test_a_report_of_a_run_that_never_reached_the_gpu():
    doc = {"steps": [], "error": "no login", "status": "failed", "started_at": "2026-01-01T00:00:00+00:00", "profile": {"name": "x"}, "test_id": "1", "labagent": "0"}
    assert "did not finish" in report.markdown(doc) and "Did not finish" in report.text(doc, Console(io.StringIO(), "never"))


# ---- the speed of the machine, several models, several profiles ----

def test_smoke_measures_every_part_of_the_machine_and_a_tiny_model(m, tmp_path, capsys):
    m.system = system_log(gpus=0)
    rc, doc, out = go(m, tmp_path, "--profile", "smoke", "--provider", "Example Cloud")
    assert rc == 0 and [s["use"] for s in doc["steps"]] == ["security", "diag", "nvbandwidth", "system", "vllm"]
    md, shown = (out / "report.md").read_text(), capsys.readouterr().out
    for part in ("AMD EPYC", "2,000 MB/s read", "150,000 IOPS", "4,000 Mbit/s down", "3,000 Mbit/s", "60.0 GB/s read", "CUDA 13.2", "1,200 events/s"):
        assert part in md and part in " ".join(shown.split()), part
    assert "SYSTEM_SKIP=gpu " in m.log.read_text() and "27.0" in md and max(map(len, shown.splitlines())) <= 110
    outside = [s.split("python3 -c")[0] for s in m.scripts if s and "apt-get -s" not in s]      # -s only simulates: tests/test_host_security.py guards that script
    assert len(outside) > 5 and not any("apt-get" in s for s in outside)                        # installs only inside the container


@pytest.mark.parametrize("log, status, why", [
    (system_log(), "ok", "every test ran"), (system_log(done=False), "fail", "ended early"), ("", "fail", "no GPU was measured"),
    (system_log(to_gpu_gb_s=6.0), "warn", "slow link to GPU 0: 6.0 GB/s, and Gen4 x16 can carry 31.5"),
    (system_log(gpus=0, more=[{"test": "gpu", "error": "PyTorch finds no GPU"}]), "fail", "PyTorch finds no GPU"),
    (system_log(drop=("disk",), more=[{"test": "disk", "error": "fio ended with 1"}]), "warn", "disk test did not run: fio ended with 1"),
    (system_log(more=[{"test": "gpu", "gpu": 1, "to_gpu_gb_s": 25.0, "from_gpu_gb_s": 25.0, "memory_gb_s": 650.0, "tflops_32bit": 20.0, "tflops_bf16": 40.0}]), "warn", "uneven GPUs")])
def test_what_a_system_log_means(log, status, why):
    got = bench.read_system(log)
    assert got["status"] == status and why in got["summary"]


def l4(**k):
    """What a real L4 gave on 2026-12-29. The clock and power are made up."""
    load = {"power_w": 72, "power_limit_w": 72, "clock_mhz": 900, "clock_max_mhz": 2040, "temperature_c": 60, "reasons": 4, **k}
    return system_log(name="NVIDIA L4", memory_gb_s=230.2, tflops_32bit=11.5, tflops_bf16=60.9, under_load={"tflops_32bit": load, "tflops_bf16": dict(load)})


def test_a_gpu_is_compared_with_nvidias_figures_and_the_power_limit_explains_a_low_one():
    got = bench.read_system(l4())
    spec = got["gpus"][0]["against_spec"]
    assert got["status"] == "ok" and [spec[k]["pct"] for k in ("tflops_32bit", "tflops_bf16", "memory_gb_s")] == [38, 50, 77]
    md, shown = "\n".join(report._system({**got, "use": "system"})), " ".join(report._against_spec(got["gpus"][0]))
    assert "38% of 30.3" in md and "nvidia.com/en-us/data-center/l4/" in md and "900 of 2,040 MHz, 72 of 72 W" in shown and "Held back by: power limit" in shown
    slow = bench.read_system(l4(reasons=0))
    assert slow["status"] == "warn" and "slow GPU 0: 32-bit matrix math reaches 38%" in slow["summary"] and "bf16" not in slow["summary"]
    hot = bench.read_system(l4(reasons=4 | 0x40))
    assert hot["status"] == "warn" and "slowed by: hardware thermal limit" in hot["summary"]
    other = bench.read_system(system_log(name="NVIDIA Something New"))
    assert other["status"] == "ok" and "no confirmed NVIDIA figures for NVIDIA Something New" in report._against_spec(other["gpus"][0])[0]
    assert report._against_spec({"gpu": 0}) == []                                           # a result from an older labagent


def test_the_sampler_reads_what_nvidia_smi_says_during_the_load(tmp_path, monkeypatch):
    """The function runs in the container. Here it gets an nvidia-smi that knows only the old name of the field."""
    source = (Path(bench.__file__).with_name("system_test.py")).read_text(encoding="utf-8")
    space = {"subprocess": __import__("subprocess"), "FAKE": 0}
    for name in ("sh", "watched"):
        exec(compile("def " + name + source.split("def " + name)[1].split("\n\n\n")[0], name, "exec"), space)
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\ncase \"$*\" in *event_reasons*) exit 6;; *-lms*) while :; do echo '71.6, 72.00, 915, 2040, 58, 0x0000000000000004'; /bin/sleep 0.05; done;; *) echo 0;; esac\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    got, state = space["watched"](0, lambda: time.sleep(0.6) or 11.5)
    assert got == 11.5 and state == {"power_w": 72, "power_limit_w": 72, "clock_mhz": 915, "clock_max_mhz": 2040, "temperature_c": 58, "reasons": 4}
    smi.write_text("#!/bin/sh\nexit 1\n")
    assert space["watched"](0, lambda: 3) == (3, {})
    assert "--memory-scope=local" in source


def test_smoke_gives_no_cost_and_an_unreleased_labagent_makes_a_draft(m, tmp_path):
    rc, doc, out = go(m, tmp_path, "--profile", "smoke", "--price", "0.44", "--provider", "Example")
    page = (out / "report.md").read_text()
    assert all(r["usd_per_million_output_tokens"] is None for s in doc["steps"] for r in s.get("results", []))
    assert "per 1M" not in page and "per million" not in page and "$0.44 per hour" in page and "pip install labagent==0.4.8" in page
    doc["labagent"] = "0.4.9.dev0"
    assert "unreleased" in report.page(doc)["draft_reason"] and "git+https://github.com/labagent-dev/labagent" in report.markdown(doc)
    prof = profile.load("llm")
    assert all(s["cost"] for s in prof["steps"] if s["use"] == "vllm")
    assert profile.fingerprint(prof) == profile.fingerprint({**prof, "steps": [{**s, "cost": False} for s in prof["steps"]]})


def seen(t, watts=298.0, celsius=70.0, limit=300.0, gpu=0):
    return {"gpu": gpu, "watts": watts, "celsius": celsius, "mhz": 1500.0, "reasons": 4, "t": t, "limit_watts": limit, "memory_celsius": None, "fan_pct": 60.0}


def test_the_burn_shows_heat_over_time_and_says_when_it_was_not_a_full_load():
    got = bench.read_burn(burn_log(more=[seen(t, celsius=40.0 + t) for t in (0.0, 10.0, 20.0, 30.0)]), 15)
    assert got["status"] == "ok" and got["gpus"][0]["power_pct"] == 99 and got["gpus"][0]["memory_temperature_c_max"] is None
    assert [p["temperature_c"] for p in got["timeline"]] == [40.0, 50.0, 60.0, 70.0] and got["timeline"][0]["tflops"] == 30.0
    weak = bench.read_burn(burn_log(more=[seen(t, watts=150.0) for t in range(5)]), 15)
    assert weak["status"] == "warn" and "used only 50% of its power limit" in weak["summary"]
    assert bench.read_burn(burn_log(more=[seen(0.0, limit=None)]), 15)["status"] == "ok"           # a GPU that does not say its limit


def test_data_that_arrives_wrong_between_gpus_is_a_failure():
    sent = [{"gpu": 0, "to": 1, "copy_gb_s": 20.0, "bad_copies": 0}, {"gpu": 1, "to": 0, "copy_gb_s": 22.0, "bad_copies": 1}]
    got = bench.read_burn(burn_log(gpus=2, more=sent), 15)
    assert got["status"] == "fail" and got["summary"] == "data sent from GPU 1 to GPU 0 arrived wrong" and got["gpus"][0]["sent_gb_s"] == 20.0


def test_a_model_that_does_not_fit_is_skipped_and_the_others_run(m, tmp_path, capsys):
    m.result["completed"] = 1000
    rc, doc, out = go(m, tmp_path, "--profile", "llm", "--provider", "Example Cloud", "--price", "0.53")
    assert rc == 0 and [s["status"] for s in doc["steps"]] == ["ok", "ok", "ok", "skip"]
    assert "openai/gpt-oss-120b needs 79 GB of GPU memory, and 1 GPU here have 52 GB" == doc["steps"][3]["summary"]
    assert "gpt-oss-120b" not in m.log.read_text()
    md = (out / "report.md").read_text()
    top = yaml.safe_load(md.split("---\n")[1])
    assert top["title"] == "RTX A6000 at Example Cloud: LLM inference benchmarks" and top["slug"] == "rtx-a6000-llm-benchmarks-example-cloud" and top["draft"] is False
    assert "## Models compared" in md and "| gpt-oss-20b | 44.0 |" in md and "not run: openai/gpt-oss-120b needs" in md
    assert max(map(len, capsys.readouterr().out.splitlines())) <= 110


def test_a_model_that_fails_does_not_stop_the_others_but_the_run_did_not_pass(m, tmp_path):
    m.broken, m.result["completed"] = "gpt-oss-20b", 1000
    rc, doc, out = go(m, tmp_path, "--profile", "llm")
    assert rc == 1 and doc["status"] == "failed" and [s["status"] for s in doc["steps"]] == ["fail", "ok", "ok", "skip"]
    assert "gpt-oss-20b did not run" in (out / "report.md").read_text() and "no such model" in (out / "raw" / "0-vllm-error.txt").read_text() and doc["after"]["status"] == "ok"


def test_too_little_disk_skips_and_no_model_at_all_is_an_error(m, tmp_path):
    m.free_kb = 30 * 10 ** 6
    rc, doc, _ = go(m, tmp_path, "--profile", "llm")
    assert rc == 1 and "no model of this profile fits" in doc["error"] and "GB are free" in doc["steps"][0]["summary"]


def test_several_profiles_make_one_run_with_one_report(m, tmp_path):
    prof = profile.load("smoke,burn,llm")
    assert prof["name"] == "smoke-burn-llm" and prof["needs"] == {"vram_gb": 8, "disk_gb": 45}
    assert [s["use"] for s in prof["steps"]] == ["security", "diag", "nvbandwidth", "system", "vllm", "diag", "power"] + ["vllm"] * 4
    assert [s["model"] for s in profile.load("smoke,llm", model="Qwen/Qwen3-4B")["steps"] if s["use"] == "vllm"] == ["Qwen/Qwen3-4B"]
    with pytest.raises(profile.ProfileError, match="no profile"):
        profile.load("smoke,nope")


def test_both_programs_find_injected_problems_on_a_cpu():
    """Needs PyTorch, which labagent does not install: runs only where it is there."""
    torch_python = os.environ.get("LABAGENT_TORCH_PYTHON")
    if not torch_python:
        pytest.skip("set LABAGENT_TORCH_PYTHON to a Python with PyTorch")
    code = (bench.Path(bench.__file__).with_name("burn_gpu.py")).read_text(encoding="utf-8")
    env = {**os.environ, "BURN_CPU": "2", "BURN_SIZE": "128", "BURN_EVERY": "0.5", "BURN_MINUTES": "0.03"}
    clean = subprocess.run([torch_python, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout
    got = bench.read_burn(clean, 1)                             # a busy computer may give a warning about speed, never a wrong result
    assert got["status"] != "fail" and got["gpus"][0]["sent_gb_s"] > 0 and not any(report._wrong(g) for g in got["gpus"])
    broken = code.replace("b.copy_(a, non_blocking=True)", "b.copy_(a, non_blocking=True); b[7] ^= 1 if i else 0")
    assert broken != code
    bad = subprocess.run([torch_python, "-c", broken], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout
    assert "data sent from GPU 1 to GPU 0 arrived wrong" in bench.read_burn(bad, 1)["summary"]


# ---- NVIDIA AIPerf as the load generator ----

def test_both_load_generators_measure_the_same_server(m, tmp_path, capsys):
    rc, doc, out = go(m, tmp_path, *FAST, "--param", "vllm.client=both")
    assert rc == 0, doc["error"]
    a, b = doc["steps"][1]["results"]
    assert (a["client"], a["output_tok_s"], b["client"], b["output_tok_s"]) == ("vllm", 40.0, "aiperf", 44.0)
    assert (b["ttft_ms_p50"], b["ttft_ms_p99"], b["tpot_ms_p95"], b["e2e_ms_p50"], b["power_w"], b["failed_requests"]) == (80.0, 240.0, 44.0, 6000.0, 280.0, 0)
    md, shown = (out / "report.md").read_text(), capsys.readouterr().out
    assert "measured with NVIDIA AIPerf" in md and "aiperf:0.15.0" in md and "chat, AIPerf" in shown
    assert "40 output tokens per second" in md.split("---\n")[1]                       # the headline is from the first tool, not the better one
    log = m.log.read_text()
    assert log.count("run -d --name labagent-bench") == 2 and "--network container:labagent-bench" in log    # DCGM and one server
    assert log.count(" -p ") == log.count(" -p 127.0.0.1:19800:8000 ") == 1             # only this machine can reach it: Prometheus reads the server there
    line = next(l for l in log.splitlines() if "run --name labagent-aiperf" in l)
    assert "/snapshots/b968826d9c46dd6066d109eabc6255188de91218" in line and "--concurrency 1 --request-count 10" in line and "ignore_eos:true temperature:0" in line
    assert len(list((out / "raw").glob("*aiperf*run*.json"))) == 2


def test_aiperf_alone_and_its_failures(m, tmp_path):
    rc, doc, out = go(m, tmp_path, *FAST, "--param", "vllm.client=aiperf")
    assert rc == 0 and [r["client"] for r in doc["steps"][1]["results"]] == ["aiperf"] and "bench serve" not in m.log.read_text()
    assert "Load: `vllm bench serve`" not in (out / "report.md").read_text()
    m.aiperf["was_cancelled"] = True
    shutil.rmtree(out)
    rc, doc, _ = go(m, tmp_path, *FAST, "--param", "vllm.client=aiperf")
    assert rc == 1 and "AIPerf did not finish" in doc["error"]
    m.aiperf.update(was_cancelled=False, completed_request_count={"avg": 10.0}, request_count={"avg": 7.0}, error_request_count={"avg": 3.0})
    shutil.rmtree(out)
    rc, doc, _ = go(m, tmp_path, *FAST, "--param", "vllm.client=aiperf")
    assert rc == 1 and doc["steps"][1]["results"][0]["failed_requests"] == 6


def test_the_client_is_part_of_the_test_id_and_the_unused_image_is_not():
    base = profile.fingerprint(profile.load("qwen3-8b", params=["vllm.client=vllm"]))
    assert base == profile.fingerprint(profile.load("qwen3-8b", params=["vllm.client=vllm", "vllm.aiperf_image=x:1"])) != profile.fingerprint(profile.load("qwen3-8b", params=["vllm.client=both"]))
    with pytest.raises(profile.ProfileError, match="vllm, aiperf or both"):
        profile.load("qwen3-8b", params=["vllm.client=genai-perf"])


def test_a_very_slow_machine_is_still_a_measured_one():
    assert bench.read_burn(burn_log(speeds=(0.04, 0.04)), 1)["status"] == "ok"


def test_metrics_are_recorded_next_to_the_burn_and_saved(m, tmp_path, capsys):
    m.state_text, m.logs = "false", burn_log()
    rc, doc, out = go(m, tmp_path, "--profile", m.matrix)                   # by itself: the profile says so
    err, log = capsys.readouterr().err, m.log.read_text()
    assert rc == 0 and doc["metrics"]["status"] == "ok" and "127.0.0.1:3000:127.0.0.1:13000" in err
    rows = (out / "metrics.csv").read_text().splitlines()
    assert rows[0].startswith("seconds,time_utc,step,gpu,temperature_c") and len(rows) == 3 and ",71," in rows[2]
    assert (out / "metrics.svg").read_text().startswith("<svg") and "Prometheus" in (out / "report.md").read_text()
    assert log.count("rm -f -v oldm") == 2 and log.index("create --name labagent-grafana") < log.index("cloud-native/dcgm") < log.index("query_range")
    assert " -p " not in log and "0.0.0.0" not in log                       # nothing is open to the network
    script = next(s for s in m.scripts if "create --name labagent-grafana" in (s or ""))
    assert all(f"get {name} {url} {digest}" in script for name, url, digest in metrics.DASHBOARDS) and "job_name: vllm" in script
    # The dashboards cannot be fetched here: a warning, and the readings are recorded all the same
    assert "no dashboard for nvidia-dcgm vllm" in err and "could not open the tunnel" in err


def test_the_csv_has_the_units_its_columns_name():
    say = lambda key, v: f"@@ {key}\n" + json.dumps({"data": {"result": [{"metric": {"gpu": "0"}, "values": [[1000, v]]}]}}) + "\n"      # noqa: E731
    rows = metrics.read(say("clock_mhz", "2.52e+09") + say("gpu_busy_pct", "0.97") + say("memory_used_mib", "1073741824") + say("pcie_to_gpu_gb_s", "25000000000"))
    got = rows[(1000, 0)]
    assert [round(got[k], 3) for k in ("clock_mhz", "gpu_busy_pct", "memory_used_mib", "pcie_to_gpu_gb_s")] == [2520, 97, 1024, 25]


def test_the_profile_decides_about_metrics_and_a_flag_wins(m, tmp_path, capsys):
    m.state_text, m.logs = "false", burn_log()
    rc, doc, out = go(m, tmp_path, "--profile", m.matrix, "--no-metrics")
    assert rc == 0 and "metrics" not in doc and doc["profile"]["metrics"] is False and "labagent-grafana" not in m.log.read_text()
    assert [profile.load(n)["metrics"] for n in ("burn", "smoke", "llm", "smoke,burn,llm", "smoke,llm")] == [True, False, False, True, False]
    for flags, there in ((["burn"], True), (["burn", "--no-metrics"], False), (["smoke"], False), (["smoke", "--metrics"], True)):
        for command in (["audit"], ["host", "bench", "demo"]):
            capsys.readouterr()
            assert cli.main([*command, "--dry-run", "--profile", *flags]) == 0
            assert ("labagent-grafana" in capsys.readouterr().out) is there, (command, flags)
    own = tmp_path / "own.yaml"
    own.write_text("name: own\nmetrics: sometimes\nsteps:\n  - {use: security}\n")
    with pytest.raises(profile.ProfileError, match="true or false"):
        profile.load(str(own))


@pytest.mark.parametrize("what", ["grafana_rc", "range_rc"])
def test_trouble_with_the_metrics_never_costs_the_bench(m, tmp_path, what):
    m.state_text, m.logs = "false", burn_log()
    setattr(m, what, 1)
    if what == "range_rc":
        m.range = lambda t: "broken"
    rc, doc, out = go(m, tmp_path, "--profile", m.matrix, "--metrics")
    assert rc == 0 and doc["status"] == "ok" and doc["metrics"]["status"] == "unknown" and not (out / "metrics.csv").exists()
    assert m.log.read_text().count("rm -f -v oldm") == 2


def test_the_metrics_chart_shows_every_step_and_the_spread_of_several_gpus():
    rows = {(1000 + 5 * k, g): {"temperature_c": 40.0 + k + g, "power_w": 300.0} for k in range(60) for g in range(2)}
    steps = [("diag", 1000, 1150), ("burn", 1150, 1300)]
    svg = metrics.chart(rows, 1000, steps, "2 x <GPU>")
    assert "2 x &lt;GPU&gt;" in svg and ">diag<" in svg and ">burn<" in svg and svg.count("<polyline") == 2 and svg.count("<polygon") == 2
    assert metrics.table(rows, 1000, steps).splitlines()[-1].split(",")[2:4] == ["burn", "1"]
    assert metrics.chart({}, 1000, [], "x") is None


def test_what_dcgm_measured_is_in_the_result_and_the_report(m, tmp_path, capsys):
    """The sentences are from a real level 4 run on an RTX A6000."""
    said = {"targeted_power": ["GPU 0 max power: 299.9 W average power usage: 290.4 W"],
            "pcie": ["GPU to Host bandwidth:\t\t12.92 GB/s", "Host to GPU bandwidth:\t\t11.77 GB/s", "bidirectional bandwidth:\t18.01 GB/s", "GPU to Host latency:\t\t2.372 us"]}
    rows = [{"name": n, "results": [{"entity_group": "GPU", "entity_id": 0, "status": "Pass", "info": i}], "test_summary": {"status": "Pass"}} for n, i in said.items()]
    m.diag, m.state_text, m.logs = json.dumps({"DCGM Diagnostic": {"test_categories": [{"category": "x", "tests": rows}]}}), "false", burn_log()
    rc, doc, out = go(m, tmp_path, "--profile", m.matrix)
    assert rc == 0 and doc["steps"][0]["measured"] == [{"gpu": 0, "power_w_average": 290.4, "power_w_max": 299.9, "to_gpu_gb_s": 11.77, "from_gpu_gb_s": 12.92, "both_ways_gb_s": 18.01}]
    page = (out / "report.md").read_text()
    assert "11.77" in page and "Hottest GPU 83 C at 298 W" in page and "From GPU" in strip_ansi(capsys.readouterr().out)


def test_an_older_driver_gets_the_cuda_12_image_and_another_test_id(m, tmp_path, capsys):
    """An RTX 4090 with driver 570 failed on the CUDA 13 image: "unsatisfied condition: cuda>=13.2"."""
    m.driver, m.result["completed"] = "570.195.03", 1000
    rc, doc, out = go(m, tmp_path, "--profile", "smoke")
    used = m.log.read_text()
    assert rc == 0 and [s["status"] for s in doc["steps"]][1:] == ["ok"] * 4, doc["error"]
    assert profile.VLLM_CUDA12 in used and profile.VLLM_IMAGE not in used
    assert {s["image"] for s in doc["steps"][3:]} == {s["image"] for s in doc["profile"]["steps"][3:]} == {profile.VLLM_CUDA12}
    assert doc["test_id"] == profile.fingerprint(doc["profile"]) != profile.fingerprint(profile.load("smoke"))
    assert all("NVIDIA_DISABLE_REQUIRE=1" in l for l in used.splitlines() if l.startswith("run -d") and "vllm/" in l) and "so this run uses" in capsys.readouterr().err


def test_a_new_driver_keeps_the_image_and_an_image_of_your_own_is_left_alone(m, tmp_path):
    m.result["completed"] = 1000
    assert go(m, tmp_path, "--profile", "smoke")[1]["test_id"] == profile.fingerprint(profile.load("smoke"))
    mine = profile.load("smoke", params=["vllm.image=me/vllm:1", "system.image=me/vllm:1"])
    assert profile.for_cuda12(mine) == mine and "NVIDIA_DISABLE_REQUIRE" not in bench.serve_script(mine["steps"][-1], "docker", 1)


def test_a_driver_too_old_for_cuda_12_stops_before_the_download(m, tmp_path):
    m.driver = "515.86.01"
    rc, doc, out = go(m, tmp_path, "--profile", "smoke")
    assert rc == 1 and "too old for this test: it needs R525" in doc["error"] and "pull" not in (m.log.read_text() if m.log.exists() else "")


def test_every_built_in_profile_uses_the_image_that_has_a_cuda_12_twin():
    for name in profile.names():
        assert {s["image"] for s in profile.load(name)["steps"] if s["use"] in ("vllm", "system", "burn")} <= {profile.VLLM_IMAGE}, name


# ---- the official tools: nvbandwidth, NCCL tests, ClusterMAX, and the profile to publish ----

CORE = ("--profile", "core,inference", "--param", "vllm.concurrency=1", "--param", "vllm.repeats=1", "--param", "vllm.requests_per_user=1", "--no-metrics")


def h100(m, n=1):
    m.gpus, m.name, m.device, m.free_kb = n, "NVIDIA H100 80GB HBM3", "2330", 900 * 10 ** 6
    m.burn_ends = ""
    m.switches, m.fm = (4, "active") if n >= 8 else (0, "inactive")
    m.row = "{i}, {name}, {driver}, 81559, 1, Enabled, 0, [N/A], 16, 16, 700.00, 0"
    m.nvb, m.system = nvb(n), system_log(gpus=0)
    m.stream = "".join(STREAM.replace("@@ gpu 0", f"@@ gpu {i}") for i in range(n))


def test_core_runs_every_official_tool_and_says_what_it_compares_with(m, tmp_path, capsys):
    h100(m)
    m.aiperf["good_request_fraction"] = {"unit": "ratio", "avg": 0.975}
    m.logs = burn_log()
    rc, doc, out = go(m, tmp_path, *CORE)
    assert rc == 0, doc["error"]
    by = {s["use"]: s for s in doc["steps"]}
    assert [s["use"] for s in doc["steps"]] == ["security", "cmax", "diag", "nvbandwidth", "stream", "hpl", "system", "power", "vllm", "vllm"]
    assert by["stream"]["gpus"][0]["triad_gb_s"] == 3127.1 and by["stream"]["gpus"][0]["against_spec"]["memory_gb_s"]["pct"] == 93
    assert (by["hpl"]["tflops_per_gpu"], by["hpl"]["version"], by["hpl"]["input"]) == (42.08, "25.4.0", "HPL-1GPU.dat")
    assert by["hpl"]["against"][0]["pct"] == 100 and by["power"]["minutes"] == 60 and by["diag"]["level"] == 2 and by["nvbandwidth"]["gpus"][0]["to_gpu_gb_s"] == 27.0
    assert doc["compare_id"] == f"1x-h100-80gb-hbm3-700w-ecc-{doc['test_id']}"
    assert by["vllm"]["results"][0]["good_pct"] == 97.5
    line = next(l for l in m.log.read_text().splitlines() if "run --name labagent-aiperf" in l)
    assert "--goodput time_to_first_token:2000 inter_token_latency:100" in line and "--warmup-request-count 1" in line
    md, shown = (out / "report.md").read_text(), capsys.readouterr().out
    assert "97.5%" in md and "not a ClusterMAX rating" in md and "KempnerInstitute" in md and "NVIDIA HPL" in shown and "nvbandwidth" in md and doc["compare_id"] in md and "NVIDIA nvbandwidth" in shown
    private = out / "clustermax.txt"
    assert private.read_text() == CMAX and private.stat().st_mode & 0o77 == 0
    for public in ("report.md", "result.json"):
        assert "software.perf" not in (out / public).read_text() and "13 warnings" not in (out / public).read_text()


def test_eight_gpus_get_the_nccl_test_and_a_failure_there_stops_the_run(m, tmp_path):
    h100(m, 8)
    m.logs = burn_log(gpus=8)
    rc, doc, out = go(m, tmp_path, *CORE)
    assert rc == 0, doc["error"]
    n = next(s for s in doc["steps"] if s["use"] == "nccl")
    assert (n["best_bus_gb_s"], n["test_version"], n["nccl"], n["gpu_count"]) == (390.5, "2.17.8", "2.29.2", 8)
    assert "--gpus all nvcr.io/nvidia/hpc-benchmarks:26.11 bash -c" in m.log.read_text() and "mpirun --bind-to none -np 8 ./hpl.sh --no-multinode --dat ./hpl-linux-x86_64/sample-dat/HPL-8GPUs.dat" in m.log.read_text()
    assert "-g 8 -b 1M -e 16G -f 2 -c 1" in m.log.read_text() and "390.5" in (out / "report.md").read_text().replace("391", "390.5")
    assert next(s for s in doc["steps"] if s["use"] == "nvbandwidth")["pairs"][0]["pairs"] == 56
    shutil.rmtree(out)
    m.nccl = NCCL.replace("390.50       0", "390.50       3")
    rc, doc, _ = go(m, tmp_path, *CORE)
    assert rc == 1 and "9 wrong values" in doc["error"]              # three in each of the three tests


@pytest.mark.parametrize("rc, out, status", [(0, NCCL, "ok"), (1, NCCL, "fail"), (0, "no lines", "fail")])
def test_what_an_nccl_log_means(rc, out, status):
    assert bench.read_nccl(rc, out)["status"] == status


@pytest.mark.parametrize("out, status, why", [
    (nvb(), "ok", "every test passed"), (nvb(status="Failed"), "fail", "did not pass"), (nvb(status="Waived"), "fail", "did not pass"), ("nothing", "fail", "no readable"),
    (nvb(2), "ok", "every"), ('{"nvbandwidth": {"testcases": []}}', "fail", "did not pass")])
def test_what_an_nvbandwidth_result_means(out, status, why):
    got = bench.read_nvbandwidth(out)
    assert got["status"] == status and why in got["summary"]


def test_a_slow_pair_of_gpus_is_a_warning():
    doc = json.loads(nvb(4))
    doc["nvbandwidth"]["testcases"][-2]["bandwidth_matrix"][0][1] = "60.0"
    got = bench.read_nvbandwidth(json.dumps(doc))
    assert got["status"] == "warn" and got["pairs"][0]["slowest_gb_s"] == 60.0


def test_an_older_driver_gets_the_cuda_12_nvbandwidth_and_no_nccl(m, tmp_path):
    h100(m, 2)
    m.driver, m.logs = "570.124.06", burn_log(gpus=2)
    rc, doc, _ = go(m, tmp_path, *CORE)
    assert rc == 0, doc["error"]
    assert "plugins/cuda12/nvbandwidth" in m.log.read_text() and all("CUDA 13" in s["summary"] for s in doc["steps"] if s["use"] in ("nccl", "stream", "hpl"))


def test_a_clustermax_audit_that_cannot_run_does_not_stop_the_test(m, tmp_path):
    h100(m)
    m.cmax, m.logs = "", burn_log()
    rc, doc, out = go(m, tmp_path, *CORE)
    assert rc == 0 and doc["steps"][1]["status"] == "unknown" and not (out / "clustermax.txt").exists()


def test_only_the_same_card_power_limit_ecc_and_test_compare():
    one = {"name": "NVIDIA H100 80GB HBM3", "power_limit_w": 700, "ecc": "Enabled"}
    key = lambda *g, t="abc": bench.compare_key({"gpus": list(g)}, t)      # noqa: E731
    assert len({key(one), key(one, one), key({**one, "power_limit_w": 500}), key({**one, "ecc": "Disabled"}), key({**one, "name": "NVIDIA H100 PCIe"}), key(one, t="x")}) == 6
    assert key(one, {**one, "power_limit_w": 500}) is None and key() is None


def test_corrected_errors_and_pcie_replays_during_the_test_are_a_warning():
    b = bench.Bench(profile.load("smoke"), None, print)
    host = lambda **k: {"checks": [{"id": "xid", "status": "ok", "summary": ""}], "facts": {"gpus": [{"ecc_errors": 0, "ecc_corrected": 1, "pcie_replays": 0, **k}]}}      # noqa: E731
    assert b._after(host(), host())["status"] == "ok"
    got = b._after(host(), host(ecc_corrected=4, pcie_replays=2))
    assert got["status"] == "warn" and "3 corrected memory errors" in got["summary"] and "2 PCIe replays" in got["summary"]


def test_a_website_that_refuses_says_nothing_about_the_machine():
    lines = lambda why: system_log(drop=("network",), more=[{"test": "network", "hugging_face_mbit_s": 3000, "not_measured": [f"download_mbit_s: {why}"]}])      # noqa: E731
    got = bench.read_system(lines("HTTP Error 429: Too Many Requests"))
    assert got["status"] == "ok" and "refused, so not measured: download" in got["summary"]
    assert bench.read_system(lines("timed out"))["status"] == "warn"


@pytest.mark.parametrize("params, why", [(["gpu_count=2", "nccl.max_bytes=lots"], "512M"), (["gpu_count=2", "nccl.tests=[x]"], "all_reduce"), (["hpl.sample=../x"], "input files"), (["hpl.env={a: 1}"], "NAME"),
                                         (["card=nvidia-b300"], "no card"), (["gpu_count=0"], "1 to 99"), (["power.minutes=0"], "at least 1"), (["cmax.version=1;id"], "PyPI"), (["nvbandwidth.image=-v"], "not usable"),
                                         (["vllm.client=vllm"], "AIPerf"), (["vllm.goodput={ttft_ms: 1}"], "tpot_ms")])
def test_bad_settings_of_the_official_tools_are_refused(params, why):
    with pytest.raises(profile.ProfileError, match=why):
        profile.load("core,inference", params=params)


def test_persistence_mode_that_is_off_is_a_warning_and_a_real_failure_stays_one():
    """As on a real L4: DCGM fails its software test and ends with code 226, although every hardware test passed."""
    doc = json.loads(dcgm(software="Fail", memory="Pass"))
    tests = doc["DCGM Diagnostic"]["test_categories"][0]["tests"]
    tests[0]["results"][0]["warnings"][0]["error_id"] = 29
    got = bench.read_diag(226, json.dumps(doc))
    assert got["status"] == "warn" and got["tests"]["software"] == "warn" and "persistence mode is off" in got["summary"]
    tests[0]["results"][0]["warnings"].append({"warning": "bad", "error_id": 1})
    assert bench.read_diag(226, json.dumps(doc))["status"] == "fail"
    assert bench.read_diag(226, dcgm(software="Fail", memory="Pass"))["status"] == "fail"


def test_nvbandwidth_that_dcgm_leaves_out_by_default_is_not_blamed_on_the_gpu():
    got = bench.read_diag(0, dcgm(memory="Pass", nvbandwidth="Skip", pulse_test="Skip"))
    assert got["tests"]["nvbandwidth"] == "off" and got["summary"].endswith("Not run on this GPU: pulse_test")


def test_what_is_done_is_saved_after_every_step(m, tmp_path, monkeypatch):
    """A connection that is lost, or a computer that is closed, must not cost the steps before it."""
    h100(m)
    seen = []
    real = bench.Bench._hpl

    def closed(self, step, out, i):
        folder = tmp_path / "out"
        seen.append((json.loads((folder / "unfinished.json").read_text()), (folder / "raw" / "4-stream.txt").read_text()))
        real(self, step, out, i)
    monkeypatch.setattr(bench.Bench, "_hpl", closed)
    rc, _, out = go(m, tmp_path, *CORE)
    assert rc == 0 and [s["use"] for s in seen[0][0]["steps"]] == ["security", "cmax", "diag", "nvbandwidth", "stream"] and "Triad" in seen[0][1]
    assert not (out / "unfinished.json").exists()


def test_the_report_says_what_was_found_and_what_counts_as_good():
    steps = [{"use": "diag", "level": 2, "status": "warn", "summary": "2 tests passed, warnings: software (persistence mode is off)", "tests": {"software": "warn", "memory": "pass", "pcie": "pass"}},
             {"use": "nvbandwidth", "status": "ok", "summary": "every test passed"}, {"use": "stream", "status": "ok", "summary": "264.2 GB/s (triad)"},
             {"use": "hpl", "status": "ok", "summary": "0.4111 TFLOPS in 64-bit"}, {"use": "power", "minutes": 60, "status": "fail", "summary": "GPU 0 stayed under its power target"}]
    said = ["\n".join(report._outcome(s)) for s in steps]
    assert said[0] == "**Needs a look.** DCGM ran 3 tests and found no fault in the hardware. To look at: software (persistence mode is off).\n"
    assert "What counts as good" in said[1] and "31.5 GB/s" in said[1] and "under 16" in said[3]
    assert said[4].startswith("**Fault found.** GPU 0 stayed under its power target.") and "75%" in said[4]
    assert not any("passed" in x or "**ok**" in x for x in said)


def test_a_server_that_crashes_names_its_first_error():
    """The lines are from a real crash: the last ones only point back."""
    log = ("(Worker pid=448) ERROR [multiproc_executor.py:1091] TypeError: FlashAttentionImpl.__init__() got an unexpected keyword argument 'layer_idx'\n"
           "Exception: WorkerProc initialization failed\n\x1b[0;36mRuntimeError: Engine core initialization failed. See root cause above.\x1b[0m\n")
    assert bench._cause(log) == "TypeError: FlashAttentionImpl.__init__() got an unexpected keyword argument 'layer_idx'"
    assert bench._cause("killed\n") == ""


def test_the_sum_of_both_directions_is_not_a_faster_pair_of_gpus():
    """nvbandwidth prints three tables in one for its two-way test: there, back and the sum. On a healthy 8x B200 that looked like a slow pair (2026-12-30)."""
    n = lambda v: [["N/A", v], [v, "N/A"]]                      # noqa: E731
    tests = [{"name": k, "status": "Passed", "bandwidth_matrix": [["55.5", "55.6"]]} for k in bench.BANDWIDTH]
    one, two = bench.BETWEEN
    tests += [{"name": one, "status": "Passed", "bandwidth_matrix": n("768.0")}, {"name": two, "status": "Passed", "bandwidth_matrix": n("762.1") + n("763.9") + n("1526.0")}]
    got = bench.read_nvbandwidth(json.dumps({"nvbandwidth": {"testcases": tests}}))
    assert got["status"] == "ok" and got["pairs"][1]["fastest_gb_s"] == 763.9
    tests[-1]["bandwidth_matrix"][0][1] = "300.0"               # a pair that really is slow is still found
    assert bench.read_nvbandwidth(json.dumps({"nvbandwidth": {"testcases": tests}}))["status"] == "warn"
