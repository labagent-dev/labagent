"""Runs in the client's container on the GPU machine: start the load, watch the machine meanwhile, and print one line of JSON with the numbers.

The definitions are those of SemiAnalysis InferenceX (infx/results/agentic/request_metrics.py, Apache-2.0): warm-up and failed requests do not count, the
rates are all tokens over the time from the first request's start to the last one's end, and a user's speed is 1 / the time between tokens."""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

COUNTERS = ("prefix_cache_hits", "prefix_cache_queries", "generation_tokens", "prompt_tokens", "spec_decode_num_accepted_tokens", "spec_decode_num_drafts")
GAUGES = ("num_requests_running", "num_requests_waiting")


def percentile(data, p):
    s = sorted(data)
    k = (len(s) - 1) * p / 100
    f = int(k)
    return s[f] if f + 1 >= len(s) else s[f] + (k - f) * (s[f + 1] - s[f])


def server(text):
    """vLLM's counters, added up over its data-parallel ranks."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{")[0].split(" ")[0]
        name = name[:-6] if name.endswith("_total") else name
        if name in COUNTERS + GAUGES:
            try:
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return out


def cpu(text):
    """(busy, all) ticks of the whole machine: a container sees the /proc/stat of its host."""
    t = [int(x) for x in text.splitlines()[0].split()[1:9]]
    return sum(t) - t[3] - t[4], sum(t)


def sample(url):
    s = {"t": time.time()}
    try:
        s["cpu"] = cpu(Path("/proc/stat").read_text(encoding="utf-8"))
        rows = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", timeout=20).stdout
        s["gpu"] = [[float(x) for x in r.split(",")] for r in rows.splitlines() if r.strip()]
    except Exception as e:                                      # one lost sample is not a reason to stop
        s["error"] = str(e)[:200]
    try:
        s["server"] = server(urllib.request.urlopen(url, timeout=10).read().decode("utf-8", "replace"))
    except Exception as e:
        s["error"] = str(e)[:200]
    return s


def numbers(record, *keys):
    m = record.get("metrics") or {}
    out = []
    for k in keys:
        v = m.get(k)
        v = v.get("value") if isinstance(v, dict) else v
        out.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None)
    return out


def summarize(lines, samples):
    """`lines`: AgentX's profile_export.jsonl, one request on each."""
    warm = failed = cancelled = 0
    first, last, rows = None, None, []
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        meta = r.get("metadata") or {}
        if meta.get("benchmark_phase") not in (None, "profiling"):
            warm += 1
            continue
        if meta.get("error") or r.get("error"):
            failed += 1
            continue
        if any(meta.get(k) not in (None, False) for k in ("was_failed", "was_cancelled", "context_overflow_skip")):
            cancelled += 1
            continue
        rows.append(numbers(r, "input_sequence_length", "output_sequence_length", "time_to_first_token", "inter_token_latency", "request_latency"))
        a, b = meta.get("request_start_ns"), meta.get("request_end_ns")
        first, last = min(first or a, a) if a else first, max(last or b, b) if b else last
    out = {"requests": len(rows), "failed": failed, "cancelled": cancelled, "warmup_requests": warm}
    if not rows or not first or not last or last <= first:
        return out
    seconds = (last - first) / 1e9
    col = [[r[i] for r in rows if r[i] is not None] for i in range(5)]
    out.update(seconds=round(seconds, 1), input_tok_s=sum(col[0]) / seconds, output_tok_s=sum(col[1]) / seconds, requests_s=len(rows) / seconds)
    for name, values, points in (("input_tokens", col[0], (50, 90)), ("output_tokens", col[1], (50, 90)), ("ttft_ms", col[2], (50, 90, 95, 99)), ("tpot_ms", col[3], (50, 90, 95)), ("e2e_ms", col[4], (50, 90, 95))):
        values = [v for v in values if v > 0]
        out.update({f"{name}_p{p}": round(percentile(values, p), 3) for p in points} if values else {})
    seen = [s for s in samples if first / 1e9 <= s["t"] <= last / 1e9]
    gpu = [s["gpu"] for s in seen if s.get("gpu")]
    if gpu:
        out.update(power_w=sum(sum(g[0] for g in s) for s in gpu) / len(gpu), temperature_c_max=max(g[1] for s in gpu for g in s),
                   gpu_busy_pct=sum(sum(g[2] for g in s) / len(s) for s in gpu) / len(gpu))
    ticks = [s["cpu"] for s in seen if s.get("cpu")]
    busy = [(b[0] - a[0]) / (b[1] - a[1]) * 100 for a, b in zip(ticks, ticks[1:]) if b[1] > a[1]]
    if busy:
        out.update(cpu_busy_pct=sum(busy) / len(busy), cpu_busy_pct_max=max(busy))
    got = [s["server"] for s in seen if s.get("server")]
    if len(got) > 1:
        grown = {k: got[-1].get(k, 0) - got[0].get(k, 0) for k in COUNTERS}
        if grown["prefix_cache_queries"] > 0:
            out["cached_pct"] = grown["prefix_cache_hits"] / grown["prefix_cache_queries"] * 100
        if grown["spec_decode_num_drafts"] > 0:
            out["tokens_per_step"] = 1 + grown["spec_decode_num_accepted_tokens"] / grown["spec_decode_num_drafts"]
        out.update({f"{k}_max": max(s.get(k, 0) for s in got) for k in GAUGES})
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}


def main():
    command, out = json.loads(os.environ["RUN"]), Path("/tmp/out")
    out.mkdir(exist_ok=True)
    if os.environ.get("TASK"):
        Path("/tmp/gsm8k.yaml").write_text(os.environ["TASK"], encoding="utf-8")
    samples, stop = [], threading.Event()

    def watch():
        while not stop.is_set():
            samples.append(sample(os.environ["METRICS"]))
            stop.wait(10)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    rc = subprocess.run(command).returncode
    stop.set()
    watcher.join(30)
    (out / "samples.json").write_text(json.dumps(samples), encoding="utf-8")
    found = sorted(out.rglob("profile_export.jsonl"))
    doc = {"exit_code": rc}
    if found:
        with open(found[0], encoding="utf-8") as f:
            doc.update(summarize(f, samples))
    scores = sorted(out.rglob("results_*.json"))
    if scores:
        doc["scores"] = json.loads(scores[-1].read_text(encoding="utf-8")).get("results")
    print("\n@@ agentx " + json.dumps(doc), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
