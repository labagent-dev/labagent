"""The `agentx` step: SemiAnalysis's AgentX over the whole machine, with the server settings of its InferenceX benchmark, and the `fetch` step that
downloads a large model in the background. Only scripts, readers and the checks of the settings: bench.py runs them.

AgentX replays 393 recorded sessions of coding agents. Each of the N users goes on with its own session, so most of a prompt is already in the server's
cache, as in real use. A cache must not be warm from the run before: every number of users gets a new server.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from shlex import quote
from typing import Any, Dict, List, Optional, Tuple

from labagent.host import metrics

SERVER, CLIENT, ROUTER, FETCH = "labagent-bench", "labagent-client", "labagent-router", "labagent-fetch"
PYTHON = "python:3.12-slim"
# The versions InferenceX uses for this model. pyarrow 27 cannot read the recorded sessions (their requirements.txt says so).
HARNESS, ROUTER_VERSION, LM_EVAL = "1.0.15", "0.1.14", "0.4.13"
DATASETS = {"semianalysis_cc_traces_weka_062126": "semianalysisai/cc-traces-weka-062126",
            "semianalysis_cc_traces_weka_062126_256k": "semianalysisai/cc-traces-weka-062126-256k"}
FULL_MINUTES = 60               # InferenceX publishes runs of an hour. Its own short mode is 20 minutes with one warm-up request for each user
MIN_MINUTES = 15                # AgentX calls anything shorter not valid
SHORTEST = 44048                # tokens of the shortest recorded session, as AgentX itself says (2026-12-30)
MAX_FAILED = 0.10               # InferenceX's own limit
CPU_BUSY_PCT = 80               # above this the load generator, on the same machine, may be what limits the result
DEFAULTS: Dict[str, Any] = {"revision": "", "gpus": "all", "args": {}, "env": {}, "router": True, "dataset": "semianalysis_cc_traces_weka_062126", "harness": HARNESS, "max_context": 0,
                            "points": [{"users": 1, "minutes": 60}], "accuracy": {}, "prices": {}, "start_timeout_min": 60, "cache": "labagent-hf", "needs": {}, "cost": True, "on_failure": "stop"}
OWN = ("model", "revision", "host", "port", "api-key", "hf-token", "served-model-name")
DIR = '"$HOME/.labagent-fetch"'


def check(s: Dict[str, Any], error, count, needs, name, ref) -> None:
    """The settings of one step. The helpers are profile.py's."""
    for k in ("image", "model"):
        if not isinstance(s[k], str) or not ref.fullmatch(s[k]):
            raise error(f"agentx.{k} is not usable: {s[k]!r}")
    if not (isinstance(s["cache"], str) and re.fullmatch(r"/?[A-Za-z0-9][A-Za-z0-9._/-]*", s["cache"])):
        raise error(f"agentx.cache is not usable: {s['cache']!r}")
    s["revision"], s["needs"], s["harness"] = str(s["revision"] or ""), needs(s["needs"]), str(s["harness"])
    if s["revision"] and not re.fullmatch(r"[0-9a-f]{40}", s["revision"]):
        raise error("agentx.revision is the 40 characters of a commit: a run must be repeatable")
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)+", s["harness"]):
        raise error("agentx.harness is a version of agentx-harness on PyPI, in quotes")
    if s["dataset"] not in DATASETS:
        raise error(f"agentx.dataset is one of: {', '.join(DATASETS)}")
    if s["gpus"] != "all":
        count("agentx", "gpus", s["gpus"])
    count("agentx", "start_timeout_min", s["start_timeout_min"])
    count("agentx", "max_context", s["max_context"], 0)
    if 0 < s["max_context"] < SHORTEST:
        raise error(f"agentx.max_context: AgentX leaves out longer sessions, it does not cut them, and the shortest one needs {SHORTEST:,} tokens. Use a model with a longer context")
    for k in ("router", "cost"):
        if not isinstance(s[k], bool):
            raise error(f"agentx.{k} is true or false")
    if s["on_failure"] not in ("stop", "continue"):
        raise error("agentx.on_failure is stop or continue")
    if not isinstance(s["env"], dict) or not all(re.fullmatch(r"[A-Z][A-Z0-9_]*", str(k)) and not re.search("TOKEN$|KEY|SECRET|PASSWORD", str(k)) for k in s["env"]):
        raise error("agentx.env is a list of NAME: value pairs, and never holds a secret")

    def args(a: Any) -> Dict[str, Any]:
        a = a or {}
        if not isinstance(a, dict) or not all(re.fullmatch(r"[a-z][a-z0-9._-]*", str(k)) for k in a):
            raise error("agentx args is a list of flag: value pairs, without the dashes")
        for k in a:
            if k in OWN:
                raise error(f"agentx args: {k} is set by the bench itself")
        return a
    s["args"] = args(s["args"])
    if not isinstance(s["points"], list) or not s["points"]:
        raise error("agentx.points is a list of {users, minutes}, each with its own args if it needs them")
    for p in s["points"]:
        if not isinstance(p, dict) or not {"users", "minutes"} <= set(p) <= {"users", "minutes", "args"}:
            raise error("every agentx point has users and minutes, and may have args")
        count("agentx.points", "users", p["users"])
        count("agentx.points", "minutes", p["minutes"])
        args(p.get("args"))
    if len({p["users"] for p in s["points"]}) != len(s["points"]):
        raise error("two agentx points have the same number of users")
    a = s["accuracy"] = s["accuracy"] or {}
    if a:
        if not isinstance(a, dict) or not {"questions", "at_least"} <= set(a) <= {"questions", "at_least", "users", "args"}:
            raise error("agentx.accuracy takes questions, at_least (0 to 1), users and args")
        count("agentx.accuracy", "questions", a["questions"])
        a.setdefault("users", 32)
        count("agentx.accuracy", "users", a["users"])
        if isinstance(a["at_least"], bool) or not isinstance(a["at_least"], (int, float)) or not 0 < a["at_least"] <= 1:
            raise error("agentx.accuracy.at_least is a share: 0.9")
        args(a.get("args"))
    m = s["prices"] = s["prices"] or {}
    if m and (not isinstance(m, dict) or set(m) != {"input", "cached", "output", "source", "date"} or any(isinstance(m[k], bool) or not isinstance(m[k], (int, float)) or m[k] < 0 for k in ("input", "cached", "output"))):
        raise error("agentx.prices takes input, cached and output in dollars for a million tokens, and source and date")
    m.update({k: str(m[k]) for k in ("source", "date") if k in m})


def key(model: str) -> str:
    """deepseek-ai/DeepSeek-V4.1-Flash -> agentx_deepseek_v4_1_flash: the name of its published results in a card's file."""
    return "agentx_" + re.sub(r"[^a-z0-9]+", "_", model.split("/")[-1].lower())


def snapshot(step: Dict[str, Any]) -> str:
    return f"/hf/hub/models--{step['model'].replace('/', '--')}/snapshots/{step['revision']}" if step["revision"] else step["model"]


# ---- the images of the clients: made on the machine from PyPI, once -------------------------------------------------------------------------

def client_image(harness: str) -> str:
    return f"labagent/agentx:{harness}"


EVAL_IMAGE = f"labagent/lm-eval:{LM_EVAL}"


def build_script(image: str, docker: str) -> str:
    """The load generator has its own Python packages, so it never touches those of the server."""
    kind, version = image.split("/")[1].split(":")
    want = [f"agentx-harness=={version}", f"vllm-router=={ROUTER_VERSION}", "datasets>=4.7.0", "pyarrow<27"] if kind == "agentx" else [f"lm-eval[api]=={version}"]
    box = f"labagent-build-{kind}"
    return f"""if ! {docker} image inspect {image} >/dev/null 2>&1; then
  {docker} rm -f {box} >/dev/null 2>&1
  {docker} run --name {box} --label labagent=fetch {PYTHON} pip install -q --no-cache-dir --disable-pip-version-check {' '.join(quote(w) for w in want)} </dev/null >&2 && {docker} commit {box} {image} >/dev/null
  rc=$?; {docker} rm -f {box} >/dev/null 2>&1; [ $rc = 0 ] || exit $rc
fi
"""


# ---- the download in the background ----------------------------------------------------------------------------------------------------------

CACHE = "labagent-vllm"         # what vLLM compiled and tuned for this GPU. Without it every start of DeepSeek tuned for 10 minutes again. The first start is still a cold one


def fetch_script(images: List[str], models: List[Dict[str, Any]], docker: str) -> str:
    """Goes on without us, also when the connection drops. HF_TOKEN, if there is one, is in the environment and goes through a pipe: never on a command line or the disk."""
    lines = ["d=" + DIR, 'end() { echo "$1" >"$d/rc.new"; mv "$d/rc.new" "$d/rc"; exit "$1"; }']
    first = [m["image"] for m in models]
    for i in dict.fromkeys(first):
        lines.append(f"{docker} pull -q {quote(i)} </dev/null || end 1")
    lines.append("(" + "; ".join([f"{docker} pull -q {quote(i)} </dev/null" for i in dict.fromkeys(images) if i not in first] or ["true"]) + ") & others=$!")
    for m in models:
        what = quote(m["model"]) + (f" --revision {m['revision']}" if m["revision"] else "")
        inside = f"hf download {what} >/dev/null && du -sLb /hf/hub/models--{m['model'].replace('/', '--')}/snapshots/* | awk '{{s+=$1}} END {{print s}}'"
        lines += ["a=$(date +%s)", f"n=$(printf 'HF_TOKEN=%s\\n' \"$HF_TOKEN\" | {docker} run --rm --name {FETCH} --label labagent=fetch --env-file /dev/stdin -e HF_HOME=/hf -e HF_HUB_DISABLE_PROGRESS_BARS=1 "
                  f"-v {quote(m['cache'])}:/hf --entrypoint bash {quote(m['image'])} -c {quote(inside)}) || end 2", f"echo \"{m['model']} $n $(($(date +%s)-a))\" >>\"$d/models\""]
    for m in [m for m in models if m.get("dataset")]:
        lines += ["( " + build_script(client_image(m["harness"]), docker).strip() + " ) || end 3",
                  f"{docker} run --rm --name {FETCH} --label labagent=fetch -e HF_HOME=/hf -v {quote(m['cache'])}:/hf {client_image(m['harness'])} hf download --repo-type dataset {DATASETS[m['dataset']]} </dev/null >/dev/null || end 3"]
        if m["accuracy"]:
            lines.append("( " + build_script(EVAL_IMAGE, docker).strip() + " ) || end 3")
    lines += ["wait $others || end 4", "end 0"]
    body = "\n".join(lines)
    return f"""set -e
d={DIR}
mkdir -p "$d"; rm -f "$d"/*
cat >"$d/run.sh" <<'LABAGENT_END'
{body}
LABAGENT_END
export HF_TOKEN
nohup setsid bash "$d/run.sh" >"$d/log" 2>&1 </dev/null &
echo $! >"$d/pid"
"""


def fetch_state_script() -> str:
    return f"""d={DIR}
if [ -s "$d/rc" ]; then echo done; elif kill -0 "$(cat "$d/pid")" 2>/dev/null; then echo true; else echo stopped; fi
"""


def fetch_result_script() -> str:
    return f"""d={DIR}
echo "@@ rc $(cat "$d/rc" 2>/dev/null)"
cat "$d/models" 2>/dev/null
echo '@@ log'; tail -n 25 "$d/log"
"""


def fetch_stop_script(docker: str) -> str:
    return f"""d={DIR}
if [ -s "$d/pid" ]; then kill -TERM -- "-$(cat "$d/pid")" 2>/dev/null; fi
old=$({docker} ps -aq --filter label=labagent=fetch)
if [ -n "$old" ]; then {docker} rm -f $old >/dev/null 2>&1; fi
rm -rf "$d"; true
"""


def read_fetch(text: str) -> Tuple[int, List[Dict[str, Any]], str]:
    m = re.match(r"@@ rc (\d+)\n(.*?)@@ log\n?(.*)", text, re.S)
    if not m:
        return 1, [], text
    rows = [l.split() for l in m.group(2).splitlines() if len(l.split()) == 3]
    out = [{"model": a, "gb": round(int(b) / 1e9, 1), "seconds": int(c), "mbit_s": round(int(b) * 8 / 1e6 / int(c)) if int(c) >= 30 else None} for a, b, c in rows if b.isdigit() and c.isdigit()]
    return int(m.group(1)), out, m.group(3)


# ---- one number of users ----------------------------------------------------------------------------------------------------------------------

def serve_script(step: Dict[str, Any], docker: str, gpus: int, flags, args: Dict[str, Any], token: bool = False) -> str:
    device = "all" if step["gpus"] == "all" else '"device=' + ",".join(map(str, range(gpus))) + '"'
    words = ["serve", step["model"], "--host", "0.0.0.0", "--port", "8000", *(["--revision", step["revision"]] if step["revision"] else []), *flags({**step["args"], **args})]
    env = "".join(f"-e {k}={quote(str(v))} " for k, v in step["env"].items())
    pre, stdin = ('printf \'HF_TOKEN=%s\\n\' "$HF_TOKEN" | ', " --env-file /dev/stdin") if token else ("", "")
    return (f"{pre}{docker} run -d --name {SERVER} --label labagent=bench {metrics.PUBLISH} --gpus {quote(device)} --ipc=host --ulimit memlock=-1 --ulimit nofile=1048576{stdin} -e NVIDIA_DISABLE_REQUIRE=1 {env}"
            f"-e HF_HOME=/hf -v {quote(step['cache'])}:/hf -v {CACHE}:/root/.cache --entrypoint vllm {quote(step['image'])} {' '.join(quote(w) for w in words)}\n")


def ranks(step: Dict[str, Any], args: Dict[str, Any]) -> int:
    n = {**step["args"], **args}.get("data-parallel-size", 1)
    return n if isinstance(n, int) else 1


def router_script(step: Dict[str, Any], docker: str, dp: int) -> str:
    """vLLM's own router in front of the ranks. It keeps each session on one GPU, which is where its cache is."""
    return f"""{docker} rm -f {ROUTER} >/dev/null 2>&1
{docker} run -d --name {ROUTER} --label labagent=bench --network container:{SERVER} --ulimit nofile=1048576 {client_image(step['harness'])} vllm-router --worker-urls http://127.0.0.1:8000 --host 127.0.0.1 --port 8080 --policy consistent_hash --intra-node-data-parallel-size {dp} --prometheus-host 127.0.0.1 --prometheus-port 18000 --request-timeout-secs 14400 --disable-retries >/dev/null
for i in $(seq 60); do
  if {docker} exec {ROUTER} python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health', timeout=5)" >/dev/null 2>&1; then echo ready; exit 0; fi
  sleep 2
done
{docker} logs --tail 30 {ROUTER} >&2; exit 1
"""


def load_command(step: Dict[str, Any], users: int, minutes: int, port: int) -> List[str]:
    """What InferenceX runs (infx/bench/agentic/replay.py)."""
    return ["agentx", "profile", "--url", f"http://127.0.0.1:{port}", "--model", step["model"], "--tokenizer", snapshot(step), "--tokenizer-trust-remote-code",
            "--concurrency", str(users), "--benchmark-duration", str(minutes * 60), *(["--warmup-requests-per-lane", "1"] if minutes < FULL_MINUTES else []),
            *(["--max-context-length", str(step["max_context"])] if step["max_context"] else []), "--server-metrics", "http://127.0.0.1:8000/metrics",
            "--output-artifact-dir", "/tmp/out", *(["--unsafe-override"] if minutes < MIN_MINUTES else []), "--public-dataset", step["dataset"]]


def eval_command(step: Dict[str, Any]) -> List[str]:
    """GSM8K with EleutherAI's lm-evaluation-harness, as InferenceX does for its accuracy check."""
    a = step["accuracy"]
    model = f"model={step['model']},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent={a['users']},max_retries=5,timeout=1800,tokenized_requests=False,eos_string=</s>"
    return ["lm_eval", "--model", "local-chat-completions", "--apply_chat_template", "--tasks", "/tmp/gsm8k.yaml", "--limit", str(a["questions"]), "--output_path", "/tmp/out",
            "--model_args", model, "--gen_kwargs", "max_tokens=16384,temperature=0"]


def run_script(step: Dict[str, Any], docker: str, image: str, command: List[str]) -> str:
    """Detached: an hour of load must survive a dropped connection."""
    code = Path(__file__).with_name("agentx_run.py").read_text(encoding="utf-8")
    task = f"-e TASK={quote(Path(__file__).with_name('gsm8k.yaml').read_text(encoding='utf-8'))} " if command[0] == "lm_eval" else ""
    return (f"{docker} rm -f {CLIENT} >/dev/null 2>&1\n{docker} run -d --name {CLIENT} --label labagent=bench --network container:{SERVER} --gpus all -e NVIDIA_DRIVER_CAPABILITIES=utility --ulimit nofile=1048576 "
            f"-e HF_HOME=/hf -e OPENAI_API_KEY=none -v {quote(step['cache'])}:/hf -e METRICS=http://127.0.0.1:8000/metrics {task}-e RUN={quote(json.dumps(command))} {image} python3 -c {quote(code)}\n")


def state_script(docker: str) -> str:
    """`true` while both run. A server that died must end the wait, not leave the clients knocking for an hour."""
    return f"""c=$({docker} inspect -f '{{{{.State.Running}}}}' {CLIENT} 2>/dev/null); s=$({docker} inspect -f '{{{{.State.Running}}}}' {SERVER} 2>/dev/null)
if [ "$c" = true ] && [ "$s" != true ]; then echo server-stopped; else echo "${{c:-gone}}"; fi
"""


def result_script(docker: str) -> str:
    return f"""{docker} logs --tail 60 {CLIENT} 2>&1
echo '@@ export'
{docker} cp {CLIENT}:/tmp/out - 2>/dev/null | tar -xO --wildcards '*profile_export_aiperf.json' 2>/dev/null; true
"""


def stop_script(docker: str) -> str:
    return f"{docker} rm -f {CLIENT} {ROUTER} {SERVER} >/dev/null 2>&1; true\n"


# ---- reading ----------------------------------------------------------------------------------------------------------------------------------

def read(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    log, _, export = text.partition("\n@@ export\n")
    m = re.search(r"^@@ agentx (\{.*\})$", log, re.M)
    return (json.loads(m.group(1)) if m else None), export.strip()


EMPTY: Dict[str, Any] = {k: None for k in ("output_tok_s", "ttft_ms_p50", "tpot_ms_p50", "spread_pct", "usd_per_million_output_tokens")}      # what every result row has


def failed(point: Dict[str, Any], why: str) -> Dict[str, Any]:
    return {"client": "agentx", "workload": "coding-agents", "concurrency": point["users"], "minutes": point["minutes"], "repeats": 1, **EMPTY, "failed_requests": 0, "status": "fail", "note": why}


def reason(log: str) -> str:
    """The last error AgentX names itself, without where in its code it is."""
    found = re.findall(r"^.*\bERROR\b.*?\b(\w+Error: .+?)(?: \(\w+\.py:\d+\))?$", log, re.M)
    return found[-1][:400] if found else ""


def row(step: Dict[str, Any], point: Dict[str, Any], got: Dict[str, Any], gpus: int, start_seconds: int, price: Optional[float], log: str = "") -> Dict[str, Any]:
    """One line of the result. The names are those of the vllm step, so the database can hold both."""
    done, bad = got.get("requests") or 0, got.get("failed") or 0
    out_s, in_s = got.get("output_tok_s") or 0, got.get("input_tok_s") or 0
    r: Dict[str, Any] = {"client": "agentx", "workload": "coding-agents", "concurrency": point["users"], "minutes": point["minutes"], "repeats": 1, "start_seconds": start_seconds, **EMPTY,
                         **{k: v for k, v in got.items() if k not in ("exit_code", "failed", "scores")}, "failed_requests": bad}
    if out_s:
        r.update(total_tok_s=round(in_s + out_s, 1), output_tok_s_per_gpu=round(out_s / gpus, 1), total_tok_s_per_gpu=round((in_s + out_s) / gpus, 1))
        if got.get("tpot_ms_p50"):
            r.update(user_tok_s_p50=round(1000 / got["tpot_ms_p50"], 1), user_tok_s_p90=round(1000 / got["tpot_ms_p90"], 1))
        if got.get("power_w"):
            r["output_tok_per_joule"] = round(out_s / got["power_w"], 2)
        if price:
            r["usd_per_million_output_tokens"] = round(price / (out_s * 3600) * 1e6, 3)
            r["usd_per_million_tokens"] = round(price / ((in_s + out_s) * 3600) * 1e6, 4)
        if step["prices"] and got.get("cached_pct") is not None:
            p, share = step["prices"], got["cached_pct"] / 100
            r["sales_usd_hour"] = round((in_s * (1 - share) * p["input"] + in_s * share * p["cached"] + out_s * p["output"]) * 3600 / 1e6, 2)
            if price and r["sales_usd_hour"]:
                r["break_even_pct"] = round(price / r["sales_usd_hour"] * 100)
    why = []
    if got.get("exit_code"):
        why.append(f"AgentX ended with exit code {got['exit_code']}" + (f": {reason(log)}" if reason(log) else ""))
    if not out_s:
        why.append("no request was completed")
    if bad and bad / (done + bad) > MAX_FAILED:
        why.append(f"{bad} of {done + bad} requests failed")
    soft = []
    if bad and not why:
        soft.append(f"{bad} of {done + bad} requests failed")
    if (got.get("cpu_busy_pct") or 0) > CPU_BUSY_PCT:
        soft.append(f"the CPUs were {got['cpu_busy_pct']:.0f}% busy, so the load generator may have been the limit")
    if point["minutes"] < MIN_MINUTES:
        soft.append(f"shorter than the {MIN_MINUTES} minutes AgentX asks for: a check of the setup, not a result")
    r["status"] = "fail" if why else "warn" if soft else "ok"
    if why or soft:
        r["note"] = ". ".join(why or soft)
    return r


def read_score(got: Dict[str, Any], step: Dict[str, Any]) -> Dict[str, Any]:
    task = (got.get("scores") or {}).get("gsm8k") or {}
    found = [v for k, v in task.items() if k.startswith("exact_match,") and isinstance(v, (int, float))]
    a = step["accuracy"]
    out: Dict[str, Any] = {"test": "GSM8K", "tool": f"lm-evaluation-harness {LM_EVAL}", "questions": a["questions"], "at_least": a["at_least"]}
    if not found:
        return {**out, "status": "unknown", "summary": "the accuracy check gave no score"}
    out["score"] = round(max(found), 3)
    good = out["score"] >= a["at_least"]
    return {**out, "status": "ok" if good else "fail", "summary": f"{out['score']:.0%} of {a['questions']} math questions right" + ("" if good else f", and {a['at_least']:.0%} is the least that counts as working")}
