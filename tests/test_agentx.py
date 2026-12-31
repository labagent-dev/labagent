"""AgentX on a whole machine, and the download in the background. No machine and no network: `run` answers like one."""
import json
import shlex
import shutil
import subprocess

import pytest
import yaml

from labagent.host import agentx, agentx_run, bench, profile, report

NODE = """name: node
needs: {disk_gb: 700}
steps:
  - {use: fetch}
  - {use: power, minutes: 1}
  - {use: fetched}
  - use: agentx
    image: vllm/vllm-openai:x
    model: org/Big-Model
    revision: 0123456789abcdef0123456789abcdef01234567
    needs: {vram_gb: 1400}
    args: {data-parallel-size: 8, speculative-config: {rejection_sample_method: synthetic}}
    env: {VLLM_RPC_TIMEOUT: 600000}
    accuracy: {questions: 200, at_least: 0.9, args: {speculative-config: {rejection_sample_method: block}}}
    points: [{users: 512, minutes: 60, args: {kv-cache-memory: 42949672960}}, {users: 64, minutes: 20}]
    prices: {input: 0.05, cached: 0.018, output: 0.24, source: example.com, date: "2026-12-30"}
"""
GOT = {"exit_code": 0, "requests": 75000, "failed": 0, "cancelled": 3, "warmup_requests": 5120, "seconds": 3629.8, "input_tok_s": 2970000.0, "output_tok_s": 21685.0, "requests_s": 21.0, "ttft_ms_p50": 1719.0, "ttft_ms_p90": 3344.0,
       "ttft_ms_p95": 5258.0, "tpot_ms_p50": 5.22, "tpot_ms_p90": 6.74, "e2e_ms_p50": 4000.0, "power_w": 6491.0, "temperature_c_max": 66.0, "cpu_busy_pct": 31.0, "cached_pct": 96.0, "tokens_per_step": 3.51}


def load(tmp_path, text=NODE):
    p = tmp_path / "node.yaml"
    p.write_text(text, encoding="utf-8")
    return profile.load(str(p), facts=profile.assumed("nvidia-b200", 8))


def step(tmp_path):
    return load(tmp_path)["steps"][-1]


# ---- the numbers, by InferenceX's definitions ----

def record(start, end, tokens=(1000, 100), phase="profiling", **meta):
    return json.dumps({"metadata": {"benchmark_phase": phase, "request_start_ns": int(start * 1e9), "request_end_ns": int(end * 1e9), **meta},
                       "metrics": {"input_sequence_length": {"value": tokens[0], "unit": "tokens"}, "output_sequence_length": {"value": tokens[1]}, "time_to_first_token": {"value": 200.0},
                                   "inter_token_latency": {"value": 5.0}, "request_latency": {"value": 700.0}}})


def test_only_real_requests_inside_the_run_count():
    lines = [record(0, 50, phase="warmup"), record(100, 105), record(101, 110, (3000, 300)), record(102, 104, was_cancelled=True), record(103, 104, error={"type": "x"}), record(104, 105, context_overflow_skip=True), ""]
    samples = [{"t": 90, "cpu": (0, 0), "gpu": [[9, 9, 9]]},
               {"t": 101, "cpu": (10, 100), "gpu": [[700.0, 50.0, 90.0], [800.0, 61.0, 100.0]], "server": {"prefix_cache_hits": 100, "prefix_cache_queries": 200, "spec_decode_num_drafts": 10, "spec_decode_num_accepted_tokens": 10}},
               {"t": 109, "cpu": (40, 200), "gpu": [[700.0, 52.0, 90.0], [800.0, 63.0, 100.0]], "server": {"prefix_cache_hits": 1060, "prefix_cache_queries": 1200, "spec_decode_num_drafts": 110, "spec_decode_num_accepted_tokens": 261, "num_requests_waiting": 4}}]
    got = agentx_run.summarize(lines, samples)
    assert (got["requests"], got["failed"], got["cancelled"], got["warmup_requests"], got["seconds"]) == (2, 1, 2, 1, 10.0)
    assert (got["input_tok_s"], got["output_tok_s"], got["ttft_ms_p50"], got["tpot_ms_p90"]) == (400.0, 40.0, 200.0, 5.0)
    assert (got["power_w"], got["temperature_c_max"], got["cpu_busy_pct"], got["cached_pct"], got["tokens_per_step"], got["num_requests_waiting_max"]) == (1500.0, 63.0, 30.0, 96.0, 3.51, 4)
    assert agentx_run.summarize([], [])["requests"] == 0


def test_the_percentile_and_the_counters_of_all_ranks():
    assert agentx_run.percentile([1, 2, 3, 4], 50) == 2.5 and agentx_run.percentile([7], 99) == 7
    text = 'vllm:prefix_cache_hits_total{engine="0"} 5.0\nvllm:prefix_cache_hits_total{engine="1"} 7.0\nvllm:prefix_cache_hits_created{engine="0"} 1.7e9\nother 1\nvllm:num_requests_running{engine="0"} 3.0\n'
    assert agentx_run.server(text) == {"prefix_cache_hits": 12.0, "num_requests_running": 3.0}
    assert agentx_run.cpu("cpu  10 0 5 80 5 0 0 0 0 0\ncpu0 1") == (15, 100)


def test_a_row_has_the_money_and_says_what_is_wrong(tmp_path):
    s = step(tmp_path)
    r = agentx.row(s, s["points"][0], GOT, 8, 500, 63.92)
    assert r["status"] == "ok" and r["output_tok_s_per_gpu"] == 2710.6 and r["user_tok_s_p50"] == 191.6 and r["usd_per_million_output_tokens"] == 0.819
    assert r["sales_usd_hour"] == round((2970000 * .04 * .05 + 2970000 * .96 * .018 + 21685 * .24) * 3600 / 1e6, 2) and r["break_even_pct"] == round(63.92 / r["sales_usd_hour"] * 100)
    assert agentx.row(s, s["points"][0], {**GOT, "failed": 20000}, 8, 500, None)["status"] == "fail"
    assert "load generator may have been the limit" in agentx.row(s, s["points"][0], {**GOT, "cpu_busy_pct": 93.0}, 8, 500, None)["note"]
    empty = agentx.row(s, s["points"][0], {"exit_code": 1, "requests": 0, "failed": 0}, 8, 500, 63.92)
    assert empty["status"] == "fail" and "exit code 1" in empty["note"] and empty["usd_per_million_output_tokens"] is None


@pytest.mark.parametrize("score, status", [(0.95, "ok"), (0.5, "fail")])
def test_a_low_score_is_a_fault(tmp_path, score, status):
    got = agentx.read_score({"scores": {"gsm8k": {"exact_match,strict-match": score - .1, "exact_match,flexible-extract": score, "alias": "gsm8k"}}}, step(tmp_path))
    assert got["status"] == status and got["score"] == score
    assert agentx.read_score({}, step(tmp_path))["status"] == "unknown"


def test_a_failed_run_names_the_cause(tmp_path):
    """The line is from a real run on 2 x L40."""
    log = ("19:50:10.680 ERROR    Failed to handle command profile_configure with hook @on_command > TimingManager._profile_configure_command: Dataset configuration failed: "
           "DatasetLoaderError: No eligible traces after filter-then-cap. Smallest trace requires 44048 tokens (command_handler_mixin.py:125)\n19:50:10.681 INFO     bye\n")
    r = agentx.row(step(tmp_path), {"users": 4, "minutes": 60}, {"exit_code": 1}, 2, 119, None, log)
    assert r["status"] == "fail" and "exit code 1: DatasetLoaderError: No eligible traces" in r["note"] and "44048 tokens. no request" in r["note"] and ".py" not in r["note"]


# ---- the settings ----

@pytest.mark.parametrize("old, new, says", [
    ("revision: 0123456789abcdef0123456789abcdef01234567", "revision: main", "40 characters"),
    ("env: {VLLM_RPC_TIMEOUT: 600000}", "env: {HF_TOKEN: x}", "never holds a secret"),
    ("{users: 64, minutes: 20}", "{users: 512, minutes: 20}", "same number of users"),
    ("{users: 64, minutes: 20}", "{users: 64}", "users and minutes"),
    ("at_least: 0.9", "at_least: 90", "a share"),
    ("env: {VLLM_RPC_TIMEOUT: 600000}", "max_context: 32768", "44,048"),
    ("args: {data-parallel-size: 8,", "args: {data-parallel-size: 8, port: 1,", "set by the bench"),
    ("  - {use: fetched}\n", "", "one fetched step after it"),
])
def test_a_wrong_setting_is_refused_before_the_login(tmp_path, old, new, says):
    with pytest.raises(profile.ProfileError, match=says):
        load(tmp_path, NODE.replace(old, new))


def test_the_prices_and_the_download_do_not_change_the_test_id(tmp_path):
    a = profile.fingerprint(load(tmp_path))
    assert a == profile.fingerprint(load(tmp_path, NODE.replace("output: 0.24", "output: 0.99"))) == profile.fingerprint(load(tmp_path, NODE.replace("  - {use: fetch}\n", "").replace("  - {use: fetched}\n", "")))
    assert a != profile.fingerprint(load(tmp_path, NODE.replace("minutes: 60", "minutes: 30")))


def test_the_commands_are_those_of_inferencex(tmp_path):
    s = step(tmp_path)
    serve = agentx.serve_script(s, "docker", 8, bench._flags, s["points"][0]["args"], token=True)
    assert "--data-parallel-size 8" in serve and "--kv-cache-memory 42949672960" in serve and "-e VLLM_RPC_TIMEOUT=600000" in serve and "-v labagent-vllm:/root/.cache" in serve and "prefix-caching" not in serve and "$HF_TOKEN" in serve.split("|")[0]
    full, short, check = (agentx.load_command(s, 512, m, 8080) for m in (60, 20, 5))
    assert "--warmup-requests-per-lane" not in full and short[short.index("--warmup-requests-per-lane") + 1] == "1" and "--unsafe-override" in check and "--unsafe-override" not in short
    assert full[full.index("--tokenizer") + 1] == "/hf/hub/models--org--Big-Model/snapshots/0123456789abcdef0123456789abcdef01234567"
    assert "--intra-node-data-parallel-size 8" in agentx.router_script(s, "docker", 8)
    assert agentx.key("deepseek-ai/DeepSeek-V4.1-Flash") + "_512_users_output_tok_s_per_gpu" in profile.reference(profile.assumed("nvidia-b200", 8))


def test_the_accuracy_task_does_not_stop_a_model_that_thinks(tmp_path):
    """lm-eval's own task stops at "Question:". On a real run that cut off 28 of 50 answers of a model that thinks first."""
    s = step(tmp_path)
    run = agentx.run_script(s, "docker", agentx.EVAL_IMAGE, agentx.eval_command(s))
    env = next(w for w in shlex.split(run) if w.startswith("TASK="))
    task = yaml.safe_load(env[5:])
    assert task["task"] == "gsm8k" and task["generation_kwargs"]["until"] == ["</s>", "<|im_end|>"] and "/tmp/gsm8k.yaml" in run
    assert "TASK=" not in agentx.run_script(s, "docker", "x", agentx.load_command(s, 4, 5, 8080))


# ---- a whole run ----

class Node:
    """Answers the scripts of one run, and remembers them."""

    def __init__(self, **say):
        self.scripts, self.say, self.now = [], {"fetch": f"@@ rc 0\norg/Big-Model {510.313372e9:.0f} 3140\n@@ log\n", "clients": iter([{"exit_code": 0, "scores": {"gsm8k": {"exact_match,strict-match": 0.95}}}, GOT, GOT]), "state": "false", **say}, 0.0

    def run(self, script, timeout):
        self.scripts.append(script)
        self.now += 1
        if "free_kb" in script:
            return 0, "free_kb=900000000\ncached=no\n", ""
        if "@@ log" in script:
            return 0, self.say["fetch"], ""
        if 'elif kill -0' in script:
            return 0, "done\n", ""
        if "@@ export" in script:
            return 0, "log\n@@ agentx " + json.dumps(next(self.say["clients"])) + "\n@@ export\n{}\n", ""
        if "server-stopped" in script:
            return 0, self.say["state"] + "\n", ""
        if "echo waiting" in script:
            return 0, "ready\n", ""
        return 0, "x@sha256:abc\n", ""


def play(tmp_path, node, only=("fetch", "fetched", "agentx")):
    prof = load(tmp_path)
    prof["steps"] = [s for s in prof["steps"] if s["use"] in only]
    said = []
    b = bench.Bench(prof, node.run, said.append, 63.92, sleep=lambda s: None, clock=lambda: node.now)
    b.facts = profile.assumed("nvidia-b200", 8)
    b.doc, outs = {"steps": []}, []
    for i, s in enumerate(prof["steps"]):
        out = {"use": s["use"], "status": "ok"}
        outs.append(out)
        getattr(b, "_" + s["use"])(s, out, i)
    return b, outs, said


def test_the_model_comes_in_the_background_and_every_load_gets_a_new_server(tmp_path):
    node = Node()
    b, (fetch, fetched, got), _ = play(tmp_path, node)
    assert fetched["downloads"] == [{"model": "org/Big-Model", "gb": 510.3, "seconds": 3140, "mbit_s": 1300}] and not b.fetching
    starts = [s for s in node.scripts if "--entrypoint vllm" in s]
    assert len(starts) == 3 and '"block"' in starts[0] and '"synthetic"' in starts[1] and "kv-cache-memory" in starts[1] and "kv-cache-memory" not in starts[2]
    assert got["status"] == "ok" and got["accuracy"]["score"] == 0.95 and [r["concurrency"] for r in got["results"]] == [512, 64]
    doc = {"status": "ok", "error": None, "started_at": "2026-12-30T00:00:00+00:00", "steps": [fetch, fetched, got], "host": None, "provider": "Example Cloud", "test_id": "t", "labagent": "0.4.8", "price_usd_hour": 63.92,
           "profile": {"name": "node"}}
    md = report.markdown(doc)
    assert "21,685" in md and "Load that pays the rent" in md and "unofficial run" in md.lower() and "95% of 200 math questions right" in md and "510 GB" in md
    assert "Pass" not in md and "agentx" in report.not_publishable(doc)[0]
    from labagent.console import Console
    import io
    assert "AgentX: org/Big-Model" in report.text(doc, Console(io.StringIO(), "never"))


def test_a_server_that_dies_costs_one_point_and_not_the_run(tmp_path):
    node = Node(state="server-stopped")
    b, (_, _, got), said = play(tmp_path, node)
    assert got["status"] == "fail" and [r["status"] for r in got["results"]] == ["fail", "fail"] and "the server stopped under the load" in got["summary"] and got["accuracy"]["status"] == "unknown"
    assert node.scripts[-1] == agentx.stop_script("docker")
    report.markdown({"status": "failed", "error": None, "started_at": "2026-12-30", "steps": [got], "host": None, "test_id": "t", "labagent": "0.4.8"})


def test_a_download_that_fails_stops_the_run_and_says_why(tmp_path):
    with pytest.raises(bench.BenchError, match="(?s)the model.*no space left"):
        play(tmp_path, Node(fetch="@@ rc 2\n@@ log\nno space left on device\n"))


# ---- the script of the background download, for real, with a docker that only writes down what it was asked ----

@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_the_download_goes_on_by_itself_and_its_token_is_on_no_command_line(tmp_path):
    home, bin_, asked = tmp_path / "home", tmp_path / "bin", tmp_path / "asked"
    home.mkdir(), bin_.mkdir()
    (bin_ / "docker").write_text(f'#!/bin/bash\necho "$*" >>{asked}\ncase "$*" in *env-file*) cat >{tmp_path}/env; echo 5000000000;; "image inspect"*) exit 1;; esac\n', encoding="utf-8")
    (bin_ / "setsid").write_text('#!/bin/bash\nexec "$@"\n', encoding="utf-8")
    for f in bin_.iterdir():
        f.chmod(0o755)
    s = step(tmp_path)
    env = {"HOME": str(home), "PATH": f"{bin_}:/usr/bin:/bin"}
    sh = lambda script: subprocess.run(["bash", "-s"], input=script, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)      # noqa: E731
    assert sh("HF_TOKEN=hf_secret\n" + agentx.fetch_script([s["image"], "nccl:1"], [s], "docker")).returncode == 0
    for _ in range(100):
        state = sh("sleep 0.1\n" + agentx.fetch_state_script()).stdout.strip()
        if state != "true":
            break
    assert state == "done", sh(agentx.fetch_result_script()).stdout
    rc, models, _ = agentx.read_fetch(sh(agentx.fetch_result_script()).stdout)
    assert rc == 0 and models[0]["gb"] == 5.0 and (tmp_path / "env").read_text(encoding="utf-8") == "HF_TOKEN=hf_secret\n" and "hf_secret" not in asked.read_text(encoding="utf-8")
    assert "pull -q nccl:1" in asked.read_text(encoding="utf-8") and "cc-traces-weka-062126" in asked.read_text(encoding="utf-8") and "commit labagent-build-agentx labagent/agentx:1.0.15" in asked.read_text(encoding="utf-8")
    sh(agentx.fetch_stop_script("docker"))
    assert not (home / ".labagent-fetch").exists()
