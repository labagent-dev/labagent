"""A bench result as Markdown for a page, and as aligned text for a terminal. It holds no address, serial number or GPU UUID, so it can be published."""
from __future__ import annotations

import re
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import agentx


def _cell(v: Any) -> str:
    return "-" if v is None else f"{v:,.0f}" if isinstance(v, (int, float)) and abs(v) >= 100 else str(v)


def _usd(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.3f}" if v < 10 else f"{v:,.2f}"


def _line(cells: List[Any]) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"


def title(doc: Dict[str, Any]) -> str:
    gpus = (doc.get("host") or {}).get("facts", {}).get("gpus") or []
    models = [s["model"].split("/")[-1] for s in doc["steps"] if s["use"] in MODEL_STEPS and s.get("results")]
    return (f"{len(gpus)} x {gpus[0]['name']}" if gpus else "GPU machine") + (f": {', '.join(models)}" if models else "")


def _short(gpu: str) -> str:
    return re.sub(r"^NVIDIA\s+", "", gpu)


def _slug(*parts: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", " ".join(str(p) for p in parts if p).lower()).strip("-")


def _client(r: Dict[str, Any]) -> str:
    return r.get("client") or "vllm"


_TOOL = {"vllm": "vllm bench serve", "aiperf": "NVIDIA AIPerf"}


def _first_client(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Headline numbers come from one load generator: the best of two would favour the machine."""
    return [r for r in rows if _client(r) == _client(rows[0])]


def _best(step: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows = [r for r in _first_client(step.get("results") or []) if r["output_tok_s"] and r["status"] != "fail"]
    return max(rows, key=lambda r: r["output_tok_s"]) if rows else None


def _seconds(ms: Optional[float]) -> str:
    return "an unknown time" if ms is None else f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def _users(n: int) -> str:
    return "1 user" if n == 1 else f"{n} users at once"


# Steps that have not run on a real GPU yet: their commands and readers follow NVIDIA's documents, programs and published logs, and that is not enough
# to publish. After the first real run has been read line by line, take the step out here.
UNPROVEN = ("power", "stream", "hpl", "agentx")
MODEL_STEPS = ("vllm", "agentx")


def _unproven(doc: Dict[str, Any]) -> List[str]:
    return list(dict.fromkeys(s["use"] for s in doc["steps"] if s.get("status") != "skip" and (s["use"] in UNPROVEN or s["use"] == "nccl" and s.get("gpu_count", 0) > 1)))


def not_publishable(doc: Dict[str, Any]) -> List[str]:
    """Why this result should not become a public page yet. Thin or unrepeated results hurt a site more than they help."""
    why = [] if doc["status"] == "ok" else ["the run did not pass"]
    if "dev" in str(doc.get("labagent")):
        why.append("made with an unreleased labagent, so nobody can repeat it yet")
    if not doc.get("provider"):
        why.append("no provider named (--provider)")
    if any(s["use"] == "vllm" and any(r["repeats"] < 3 for r in s.get("results") or []) for s in doc["steps"]):
        why.append("fewer than 3 repeats")
    if any(r["minutes"] < agentx.MIN_MINUTES for s in doc["steps"] if s["use"] == "agentx" for r in s.get("results") or []):
        why.append(f"an AgentX run shorter than {agentx.MIN_MINUTES} minutes")
    if _unproven(doc):
        why.append(f"labagent's {', '.join(_unproven(doc))} step{'s have' if len(_unproven(doc)) > 1 else ' has'} not been verified on real hardware yet")
    if not any(s["use"] in ("burn", "system", "stream", "nvbandwidth") and s.get("gpus") or s.get("results") or s.get("runs") or s.get("measured") or s.get("sizes") for s in doc["steps"]):
        why.append("nothing was measured")
    return why


def page(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The front matter: what a website needs for the title, description, address and structured data of the page."""
    gpus = ((doc.get("host") or {}).get("facts") or {}).get("gpus") or []
    name = _short(gpus[0]["name"]) if gpus else "GPU machine"
    machine = f"{len(gpus)}x {name}" if len(gpus) > 1 else name
    runs = [s for s in doc["steps"] if s["use"] in MODEL_STEPS and s.get("model")]
    done = [s for s in runs if s.get("results")]
    many = len({s["model"] for s in runs}) > 1
    whole = any(s["use"] in ("system", "burn", "hpl", "power") for s in doc["steps"])        # more than a model: the page is about the machine
    if done:
        runs = done
    burns = [s for s in doc["steps"] if s["use"] in ("burn", "power")]
    model = runs[0]["model"].split("/")[-1] if runs else ""
    at, by = _best(runs[0]) if runs else None, f" at {doc['provider']}" if doc.get("provider") else ""
    if many:
        n = len({s["model"] for s in done})
        head = f"{machine}{by}: " + ("GPU server test and LLM benchmarks" if whole else "LLM inference benchmarks")
        about = f"{machine}{by}: " + (f"{n} language model{'s' if n != 1 else ''} measured with vLLM" if n else "no language model could be measured")
        tops = [(s["model"].split("/")[-1], _best(s)) for s in done]
        about += "".join(f"{': ' if i == 0 else ', '}{m} {b['output_tok_s']:,.0f} tokens per second" for i, (m, b) in enumerate([t for t in tops if t[1]]))
        model = ""
    elif model:
        coding = runs[0]["use"] == "agentx"
        head = f"{model} on {machine}: " + ("AgentX inference benchmark" if coding else "vLLM benchmark")
        about = f"{model} on {machine}{by}, measured with " + ("SemiAnalysis AgentX (unofficial run) and vLLM" if coding else f"vLLM {runs[0].get('vllm_version') or ''}".rstrip())
        if at:
            about += f": {at['output_tok_s']:,.0f} output tokens per second with {_users(at['concurrency'])}, first token in {_seconds(at['ttft_ms_p50'])}"
            if at["usd_per_million_output_tokens"] is not None:
                about += f", ${_usd(at['usd_per_million_output_tokens'])} per million output tokens"
    else:
        head = f"{machine}: " + (f"{burns[0]['minutes']}-minute burn-in test" if burns else "machine test")
        about = f"{machine}{by}: " + (burns[0].get("summary") or "burn-in test" if burns else "machine test")
        heat = [g for g in (burns[0].get("gpus") or [] if burns else []) if g.get("temperature_c_max") and g.get("power_w")]
        if heat and burns[0]["status"] == "ok":
            hot = max(heat, key=lambda g: g["temperature_c_max"])
            about += f". Hottest GPU {hot['temperature_c_max']:.0f} C at {hot['power_w']:.0f} W" + (f", {max(g['drop_pct'] or 0 for g in heat)}% speed lost" if all(g.get("drop_pct") is not None for g in heat) else "")
    why = not_publishable(doc)
    return {"title": head, "description": about + ".", "slug": _slug(model, "on" if model else "", machine, "" if model else "llm-benchmarks" if many else "burn-in" if burns else "test", doc.get("provider")),
            "date": doc["started_at"][:10], "draft": bool(why), **({"draft_reason": ", ".join(why)} if why else {}), "provider": doc.get("provider"),
            "gpu": name, "gpu_count": len(gpus), "models": [s["model"] for s in runs], "result": doc["status"], "test_id": doc["test_id"], "compare_id": doc.get("compare_id"),
            "price_usd_hour": doc.get("price_usd_hour"), "output_tokens_per_second": at["output_tok_s"] if at else None, "labagent": doc["labagent"]}


# What DCGM does in each test, and what makes it report a fault. From NVIDIA's DCGM user guide, read on 2026-12-30.
_DCGM = {
    "software": "Driver, libraries and settings are in place, and no memory row waits for a repair",
    "memory": "Fills the GPU memory with patterns and reads them back. One wrong value or uncorrectable error is a fault",
    "diagnostic": "Large matrix products on the whole GPU. Memory errors, overheating or a driver error are a fault",
    "pcie": "Copies data between CPU and GPU. Too many repeated transfers are a fault",
    "memory_bandwidth": "Reads and writes the GPU memory at full speed. Less than NVIDIA's minimum for the card is a fault",
    "targeted_stress": "Holds a set computing load. Falling short of it is a fault",
    "targeted_power": "Holds the card near its power limit. Under 75% of the target is a fault",
}
_FOUND = {"pass": "no fault found", "warn": "needs a look", "fail": "**fault found**", "skip": "not run on this GPU", "off": "off in DCGM by default"}
_CHECK = {"ok": "fine", "warn": "needs a look", "fail": "**fault found**", "unknown": "could not be read"}


def _limit(s: Dict[str, Any]) -> str:
    """What a good result means for this step: the limit it had to meet, or that nobody publishes one."""
    use = s["use"]
    if use == "nvbandwidth":
        return "There is no official limit. PCIe Gen4 x16 carries at most 31.5 GB/s each way and Gen5 x16 63 GB/s. About half of what the same card reaches elsewhere means a slot with half the lanes."
    if use == "stream":
        return "There is no official limit, and no program reaches the data sheet. A clearly lower number than the same card elsewhere is a warning."
    if use == "hpl":
        return "HPL checks its own answer: the scaled error must stay under 16. For the speed there is no limit. Cards made for AI inference are slow in 64-bit math by design."
    if use == "power":
        return "DCGM reports a fault when a GPU stays under 75% of its power target. A weak power supply or cooler shows up here."
    if use == "nccl":
        return "There is no official limit. Compare it with a published result of the same machine."
    if use == "burn":
        return "Every result is compared with the right answer. One wrong result is a fault. A GPU that slows down a lot as it warms up needs better cooling."
    return ""


def _outcome(s: Dict[str, Any]) -> List[str]:
    """What happened, in words, and what it had to meet. "ok" and "passed" say nothing to a reader."""
    said = (s.get("summary") or "").rstrip(".")
    if s["status"] == "ok" and s["use"] in ("nvbandwidth", "system"):
        said = "Every measurement finished"
    tests = s.get("tests") if s["use"] == "diag" else None
    if tests and s["status"] in ("ok", "warn"):
        ran = [k for k, v in tests.items() if v in ("pass", "warn")]
        look = said.partition("warnings: ")[2]
        said = f"DCGM ran {len(ran)} test{'s' if len(ran) != 1 else ''} and found no fault in the hardware" + (f". To look at: {look}" if look else "")
    said = said[:1].upper() + said[1:]
    lead = {"ok": "", "warn": "**Needs a look.** ", "fail": "**Fault found.** ", "failed": "**Fault found.** "}.get(s["status"], f"**{s['status'].capitalize()}.** ")
    return [f"{lead}{said}.", ""] + ([f"What counts as good: {_limit(s)}", ""] if _limit(s) else [])


def _inference(s: Dict[str, Any]) -> List[str]:
    out = [f"## {s['model'].split('/')[-1]} inference speed", ""]
    rows, best = s.get("results") or [], _best(s)
    if best and len(rows) > 1:
        first = next((r for r in _first_client(rows) if r["workload"] == best["workload"]), rows[0])
        if first is not best and first["output_tok_s"]:
            out += [f"With {_users(first['concurrency'])} the machine writes {_cell(first['output_tok_s'])} tokens per second and the first token arrives after "
                    f"{_seconds(first['ttft_ms_p50'])}. With {_users(best['concurrency'])} it writes {_cell(best['output_tok_s'])} tokens per second in total, "
                    f"{best['output_tok_s'] / first['output_tok_s']:.1f} times as much, and the first token takes {_seconds(best['ttft_ms_p50'])}.", ""]
    two = len({_client(r) for r in rows}) > 1
    for w, c in dict.fromkeys((r["workload"], _client(r)) for r in rows):
        mine = [r for r in rows if (r["workload"], _client(r)) == (w, c)]
        if two:
            out += [f"### {w.capitalize()}, measured with {_TOOL[c]}", ""]
        good = s.get("goodput") if any("good_pct" in r for r in mine) else None
        n, cost = mine[0]["repeats"], any(r["usd_per_million_output_tokens"] is not None for r in mine)
        out += [f"Each request has {mine[0]['input_tokens']:,} tokens in and {mine[0]['output_tokens']:,} out ({w}). " +
                (f"Every number is the median of {n} runs." if n > 1 else "One run."), "",
                _line(["Users at once", "Output tokens/s", "First token, p50 (ms)", "First token, p95 (ms)", "Per token, p50 (ms)", "Power (W)", *(["$ per 1M output tokens"] if cost else []),
                       "Spread", "Failed requests", *(["Fast enough"] if good else [])]), "|" + "---:|" * (8 + cost + bool(good))]
        out += [_line([r["concurrency"], _cell(r["output_tok_s"]), _cell(r["ttft_ms_p50"]), _cell(r["ttft_ms_p95"]), _cell(r["tpot_ms_p50"]), _cell(r.get("power_w")),
                       *([_usd(r["usd_per_million_output_tokens"])] if cost else []), "-" if r["spread_pct"] is None else f"{r['spread_pct']}%", r["failed_requests"], *([f"{r['good_pct']}%" if "good_pct" in r else "-"] if good else [])]) for r in mine] + [""]
        if good:
            out += [f"Fast enough: the share of requests with the first token within {good['ttft_ms']:,} ms and each next one within {good['tpot_ms']} ms on average.", ""]
    return out


def _fetched(s: Dict[str, Any]) -> List[str]:
    rows = s.get("downloads") or []
    return ["## Model download", "", _line(["Model", "Size", "Time", "Speed"]), "|---|---:|---:|---:|"] + [_line([m["model"], f"{m['gb']:,.0f} GB", _span(m["seconds"]), f"{m['mbit_s'] / 1000:.1f} Gbit/s" if m["mbit_s"] else "-"]) for m in rows] + [
        "", "From Hugging Face, while other tests ran on the machine.", ""] if rows else []


_AGENTX = [("Users at once", lambda r: r["concurrency"]), ("Run", lambda r: f"{r['minutes']} min"), ("Output tokens/s", lambda r: _cell(r["output_tok_s"])), ("For each GPU", lambda r: _cell(r.get("output_tok_s_per_gpu"))),
           ("Input tokens/s", lambda r: _cell(r.get("input_tok_s"))), ("Tokens/s for one user, p50", lambda r: _cell(r.get("user_tok_s_p50"))), ("First token, p50", lambda r: _wait_for(r, 50)),
           ("First token, p90", lambda r: _wait_for(r, 90)), ("First token, p95", lambda r: _wait_for(r, 95)), ("Failed requests", lambda r: r["failed_requests"])]
_COSTS = [("Users at once", lambda r: r["concurrency"]), ("GPU power (W)", lambda r: _cell(r.get("power_w"))), ("Output tokens per joule", lambda r: _cell(r.get("output_tok_per_joule"))), ("Prompt found in cache", lambda r: f"{r['cached_pct']:.0f}%" if r.get("cached_pct") is not None else "-"),
          ("$ per 1M output tokens", lambda r: _usd(r["usd_per_million_output_tokens"])), ("$ per 1M tokens, in and out", lambda r: f"{r['usd_per_million_tokens']:.4f}" if r.get("usd_per_million_tokens") else "-"),
          ("Sales per hour at full load", lambda r: f"${r['sales_usd_hour']:,.2f}" if r.get("sales_usd_hour") else "-"), ("Load that pays the rent", lambda r: f"{r['break_even_pct']}%" if r.get("break_even_pct") else "-"), ("Server start", lambda r: _span(r["start_seconds"]) if r.get("start_seconds") else "-")]


def _wait_for(r: Dict[str, Any], p: int) -> str:
    return _seconds(r[f"ttft_ms_p{p}"]) if r.get(f"ttft_ms_p{p}") else "-"


def _agentx(s: Dict[str, Any]) -> List[str]:
    rows, m, a = s.get("results") or [], s.get("prices") or {}, s.get("accuracy")
    n = s.get("gpus") or 1
    out = [f"## {s['model'].split('/')[-1]} on {n} GPU{'s' if n != 1 else ''}, used by coding agents", "",
           "Each user is a recorded session of a coding agent that sends its next request when the last one is answered. Prompts are long, and most of each one is already in the server's cache.", ""]
    best = _best(s)
    if best and best.get("user_tok_s_p50"):
        out += [f"With {best['concurrency']} users at once the machine writes {_cell(best['output_tok_s'])} tokens per second. Each user sees about {_cell(best['user_tok_s_p50'])} of them per second and waits {_seconds(best['ttft_ms_p50'])} for the first one.", ""]
    for table in (_AGENTX, _COSTS):
        out += [_line([k for k, _ in table]), "|" + "---:|" * len(table)] + [_line([f(r) for _, f in table]) for r in rows] + [""]
    out += [f"With {r['concurrency']} users: {r['note']}." + "\n" for r in rows if r.get("note")]
    if any(r.get("sales_usd_hour") for r in rows):
        out += [f"Sales: every token of the hour sold at ${m['input']} for a million input tokens, ${m['cached']} for cached ones and ${m['output']} for output ({m['source']}, {m['date']}). Nobody sells every token, so look at the load that pays the rent. Staff, network and margin are not in it.", ""]
    if a:
        out += [f"Accuracy: {a['summary']}" + (f" (GSM8K, {a['tool']}). At least {a['at_least']:.0%} is the limit InferenceX uses." if "tool" in a else "."), ""]
    return out + _reference(s)


def _agentx_how(s: Dict[str, Any]) -> List[str]:
    return [f"- Model: [{s['model']}](https://huggingface.co/{s['model']}), revision `{s.get('model_revision') or 'unknown'}`, on {s.get('gpus')} GPUs",
            f"- Load: [AgentX](https://github.com/SemiAnalysisAI/InferenceX) by SemiAnalysis, agentx-harness {s.get('harness')}, sessions `{agentx.DATASETS[s['dataset']]}`, on the machine itself. An unofficial run: SemiAnalysis did not make or check it",
            f"- Server: vLLM from `{s.get('image')}`, started again for every number of users. All settings are in result.json. Speculative tokens are accepted at a fixed rate where the settings say `synthetic`, because the recorded text is not real",
            "- Rates count all tokens from the first request's start to the last one's end, without the warm-up. Speed for one user is 1 / the time between tokens. Definitions are InferenceX's"]


def _compare(steps: List[Dict[str, Any]]) -> List[str]:
    """One line for each model, at its fastest load. Tokens per joule is speed for each watt."""
    rows = [(s, _best(s)) for s in steps if s["use"] == "vllm" and s.get("model")]
    if len(rows) < 2:
        return []
    out = ["## Models compared", "", _line(["Model", "Best output tokens/s", "At users", "Tokens/s for each user", "First token, p50", "Tokens per joule", "$ per 1M output tokens"]), "|---|" + "---:|" * 6]
    for s, b in rows:
        name = s["model"].split("/")[-1]
        out.append(_line([name, *([_cell(b["output_tok_s"]), f"{b['concurrency']} ({b['workload']})", _per_user(b), _seconds(b["ttft_ms_p50"]), _joule(b), _usd(b["usd_per_million_output_tokens"])]
                                  if b else ["not run: " + s.get("summary", "failed"), "-", "-", "-", "-", "-"])]))
    return out + [""]


def _per_user(r: Dict[str, Any]) -> str:
    return _fixed(1000 / r["tpot_ms_p50"], 1) if r.get("tpot_ms_p50") else "-"


def _joule(r: Dict[str, Any]) -> str:
    return _fixed(r["output_tok_s"] / r["power_w"], 2) if r.get("power_w") else "-"


def _facts(s: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The system step as (part, value) pairs, for the page and the terminal. What was not measured is left out."""
    t, out = s.get("tests") or {}, []
    v = lambda x: f"{x:,}"      # noqa: E731
    if "cpu" in t:
        c = t["cpu"]
        out.append(("CPU", (f"{c['model']}, " if c["model"] else "") + f"{c['threads']} threads. sysbench: {v(c['events_s_one_thread'])} events/s on one, {v(c['events_s_all_threads'])} on all"))
    if "memory" in t:
        out.append(("RAM speed", f"{v(t['memory']['read_gb_s'])} GB/s read, {v(t['memory']['write_gb_s'])} GB/s write"))
    if "disk" in t:
        d = t["disk"]
        out += [("Disk, in order", f"{v(d['read_mb_s'])} MB/s read, {v(d['write_mb_s'])} MB/s write" + (f". A 60 GB model loads in {60000 / d['read_mb_s'] / 60:.1f} min at best" if d["read_mb_s"] else "")),
                ("Disk, random 4K", f"{v(d['random_read_iops'])} IOPS read, {v(d['random_write_iops'])} IOPS write, 99% of reads within {d['random_read_ms_p99']} ms")]
    if "network" in t:
        n = t["network"]
        got = [f"{v(n[k])} Mbit/s {w}" for k, w in (("download_mbit_s", "down"), ("upload_mbit_s", "up")) if k in n]
        out.append(("Internet", (", ".join(got + [f"{n['https_request_ms']} ms for a small request"] * ("https_request_ms" in n)) or "refused") + " (Cloudflare)"))
        if "hugging_face_mbit_s" in n:
            out.append(("Hugging Face", f"{v(n['hugging_face_mbit_s'])} Mbit/s. A 60 GB model arrives in {60 * 8000 / max(n['hugging_face_mbit_s'], 1) / 60:.0f} min"))
    if "software" in t:
        w = t["software"]
        out.append(("Software", ", ".join(f"{k} {w[i]}" for k, i in (("CUDA", "cuda"), ("PyTorch", "torch"), ("NCCL", "nccl"), ("vLLM", "vllm")) if w.get(i)) + f" in the test container. PyTorch imports in {w['import_torch_s']} s"))
    if s.get("image_seconds"):
        out.append(("Image", f"vLLM pulled and unpacked in {s['image_seconds'] / 60:.1f} min"))
    if "links" in t:
        out.append(("GPU to GPU", ", ".join(f"{k}: {x} GB/s" for k, x in t["links"]["gb_s"].items())))
    return out


_DIAG = [("Power", "average W", "power_w_average"), ("Power", "highest W", "power_w_max"), ("CPU to GPU", "GB/s", "to_gpu_gb_s"), ("GPU to CPU", "GB/s", "from_gpu_gb_s"),
         ("Both ways", "GB/s", "both_ways_gb_s")]
_SPEEDS = [("Matrix math", "bf16 TFLOPS", "tflops_bf16"), ("Matrix math", "32-bit TFLOPS", "tflops_32bit"), ("GPU memory", "GB/s", "memory_gb_s"),
           ("CPU to GPU", "GB/s", "to_gpu_gb_s"), ("GPU to CPU", "GB/s", "from_gpu_gb_s"), ("PCIe limit", "GB/s", "pcie_max_gb_s")]


def _system(s: Dict[str, Any]) -> List[str]:
    out = ["## Speed of the machine", "", *_outcome(s)]
    if s.get("tests"):
        out += [_line(["Part", "Measured"]), "|---|---|"] + [_line(r) for r in _facts(s)] + [""]
    if s.get("gpus"):
        out += [_line(["GPU"] + [f"{a} ({b})" for a, b, _ in _SPEEDS]), "|" + "---:|" * (len(_SPEEDS) + 1)]
        out += [_line([g["gpu"]] + [_cell(g.get(k)) for _, _, k in _SPEEDS]) for g in s["gpus"]] + [""]
        lines = [f"- {x}" for g in s["gpus"] for x in _against_spec(g)]
        if lines:
            pages = sorted({g["against_spec"]["page"] for g in s["gpus"] if (g.get("against_spec") or {}).get("page")})
            out += ["Compared with NVIDIA's peak figures" + (f" ([source]({pages[0]}))" if pages else "") + ". No real program reaches a peak, so these percentages are for comparing machines with the same card, not a grade:", ""] + lines + [""]
    return out


def _against_spec(g: Dict[str, Any]) -> List[str]:
    """How close one GPU came to NVIDIA's peak figures, and what the clock and power were, in sentences."""
    spec, out = g.get("against_spec"), []
    if spec is None:
        return []                                               # a result from before this was measured
    parts = [f"{spec[k]['pct']}% of {spec[k]['spec']:,} {unit}" for k, unit in (("tflops_bf16", "bf16 TFLOPS"), ("tflops_32bit", "32-bit TFLOPS"), ("memory_gb_s", "GB/s memory")) if k in spec]
    out.append(f"GPU {g['gpu']} reaches " + ", ".join(parts) if parts else f"GPU {g['gpu']}: no confirmed NVIDIA figures for {g.get('name') or 'this card'} to compare with")
    for k, what in (("tflops_bf16", "bf16"), ("tflops_32bit", "32-bit")):
        x = (g.get("under_load") or {}).get(k)
        if x:
            out.append(f"GPU {g['gpu']}, {what} math: {x['clock_mhz']:,} of {x['clock_max_mhz']:,} MHz, {x['power_w']} of {x['power_limit_w']} W, {x['temperature_c']} C" + (f". Held back by: {', '.join(x['slowed_by'])}" if x["slowed_by"] else ""))
    return out


def _load(s: Dict[str, Any]) -> List[str]:
    used = {_client(r) for r in s["results"]}
    out = ["- Load: `vllm bench serve` with random prompts, run on the machine itself, so no network time is included"] if "vllm" in used else []
    if "aiperf" in used:
        out += [f"- Load: NVIDIA AIPerf with made-up prompts of the same length, run on the machine itself. Image: `{s.get('aiperf_image')}` (`{s.get('aiperf_digest') or 'digest unknown'}`)"]
    return out + (["- Two load generators send different prompts and take the time in different ways. Compare machines with the same one"] if len(used) > 1 else [])


def _burn(s: Dict[str, Any]) -> List[str]:
    out = [f"## Matrix math for {s['minutes']} minutes, every result checked", "", *_outcome(s)]
    if s.get("gpus"):
        out += [_line(["GPU", "Speed, 32-bit (TFLOPS)", "Speed lost", "Power (W)", "Share of power limit", "Hottest (C)", "Memory, hottest (C)", "Clock (MHz)", "To next GPU (GB/s)", "Wrong results"]), "|" + "---:|" * 10]
        out += [_line([g["gpu"], _cell(g["tflops"]), "-" if g["drop_pct"] is None else f"{g['drop_pct']}%", _cell(g.get("power_w")),
                       "-" if g.get("power_pct") is None else f"{g['power_pct']}%", _cell(g.get("temperature_c_max")), _cell(g.get("memory_temperature_c_max")),
                       _cell(g.get("clock_mhz")), _cell(g.get("sent_gb_s")), _wrong(g)]) for g in s["gpus"]] + [""]
    if s.get("timeline"):
        out += ["### Heat over time", "", _line(["Until minute", "Hottest GPU (C)", "Power per GPU (W)", "Clock (MHz)", "Speed (TFLOPS)"]), "|" + "---:|" * 5]
        out += [_line([p["minute"], _cell(p["temperature_c"]), _cell(p["power_w"]), _cell(p["clock_mhz"]), _cell(p["tflops"])]) for p in s["timeline"]] + [""]
    return out


_LINKS = [("CPU to GPU", "GB/s", "to_gpu_gb_s"), ("GPU to CPU", "GB/s", "from_gpu_gb_s"), ("CPU to GPU, both busy", "GB/s", "to_gpu_both_ways_gb_s"),
          ("GPU to CPU, both busy", "GB/s", "from_gpu_both_ways_gb_s"), ("Copy inside the GPU", "GB/s", "local_copy_gb_s"), ("Latency", "ns", "latency_ns")]


def _nvbandwidth(s: Dict[str, Any]) -> List[str]:
    out = ["## Link speed, measured with NVIDIA nvbandwidth", "", *_outcome(s)]
    if s.get("gpus"):
        out += [_line(["GPU"] + [f"{a} ({b})" for a, b, _ in _LINKS]), "|" + "---:|" * (len(_LINKS) + 1)] + [_line([g["gpu"]] + [_cell(g.get(k)) for _, _, k in _LINKS]) for g in s["gpus"]] + [""]
    if s.get("pairs"):
        out += [_line(["GPU to GPU", "Pairs", "Slowest (GB/s)", "Median (GB/s)", "Fastest (GB/s)"]), "|---|" + "---:|" * 4]
        out += [_line([p["how"], p["pairs"], _cell(p["slowest_gb_s"]), _cell(p["median_gb_s"]), _cell(p["fastest_gb_s"])]) for p in s["pairs"]] + [""]
    return out


def _nccl(s: Dict[str, Any]) -> List[str]:
    out = ["## All GPUs together, measured with NVIDIA's NCCL tests", "", *_outcome(s)]
    if len(s.get("tests") or []) > 1:
        out += [_line(["Test", "Best bus speed (GB/s)", "Largest message (MB)", "Bus speed there (GB/s)"]), "|---|" + "---:|" * 3]
        out += [_line([t["name"].replace("_", "-"), _cell(t["best_bus_gb_s"]), f"{t['largest_bytes'] / 2 ** 20:,.0f}", _cell(t["largest_bus_gb_s"])]) for t in s["tests"]] + [""] + _reference(s) + ["All-reduce by message size:", ""]
    if s.get("sizes"):
        out += [_line(["Message (MB)", "Time (us)", "Bus speed (GB/s)"]), "|" + "---:|" * 3] + [_line([f"{r['bytes'] / 2 ** 20:,.0f}", _cell(r["time_us"]), _cell(r["bus_gb_s"])]) for r in s["sizes"]] + [""]
    return out + ([] if len(s.get("tests") or []) > 1 else _reference(s))


def _agentx_name(what: str) -> str:
    m = re.search(r"^agentx_.*_(\d+)_users_", what)
    return f"AgentX with {m.group(1)} users, output tokens/s for each GPU" if m else ""


def _reference(s: Dict[str, Any]) -> List[str]:
    """Someone else's published numbers for the same card and number of GPUs. Other versions of the tools, so a guide and not a grade."""
    rows = s.get("against") or []
    names = {"hpl_tflops_per_gpu": "HPL, TFLOPS for each GPU", "stream_triad_gb_s": "STREAM triad, GB/s (slowest GPU)"}
    if not rows:
        return []
    return (["Next to a published result of the same card and number of GPUs. Their software versions differ, so this is a guide, not a grade:", "", _line(["", "Here", "Published", "Share"]), "|---|" + "---:|" * 3]
            + [_line([names.get(x["what"]) or _agentx_name(x["what"]) or x["what"].replace("nccl_", "NCCL ").replace("_gb_s", ", GB/s").replace("_", "-"), _cell(x["measured"]), f"[{_cell(x['reference'])}]({x['source']})", f"{x['pct']}%"]) for x in rows] + [""])


_STREAM = [("Copy", "GB/s", "copy_gb_s"), ("Scale", "GB/s", "scale_gb_s"), ("Add", "GB/s", "add_gb_s"), ("Triad", "GB/s", "triad_gb_s")]


def _stream(s: Dict[str, Any]) -> List[str]:
    out = ["## GPU memory speed, measured with NVIDIA STREAM", "", *_outcome(s)]
    if s.get("gpus"):
        out += [_line(["GPU"] + [f"{a} ({b})" for a, b, _ in _STREAM] + ["Triad, share of NVIDIA's peak"]), "|" + "---:|" * 6]
        out += [_line([g["gpu"]] + [_cell(g[k]) for _, _, k in _STREAM] + [f"{g['against_spec']['memory_gb_s']['pct']}%" if "memory_gb_s" in (g.get("against_spec") or {}) else "-"]) for g in s["gpus"]] + [""]
    return out + _reference(s)


def _hpl(s: Dict[str, Any]) -> List[str]:
    out = ["## 64-bit math over all GPUs, measured with NVIDIA HPL", "", *_outcome(s)]
    if s.get("runs"):
        out += [_line(["Run", "N", "NB", "P x Q", "Time (s)", "TFLOPS", "TFLOPS for each GPU"]), "|" + "---:|" * 7]
        out += [_line([i, f"{x['n']:,}", x["nb"], f"{x['p']} x {x['q']}", x["seconds"], x["tflops"], x["tflops_per_gpu"]]) for i, x in enumerate(s["runs"], 1)] + [""]
    return out + _reference(s)


def _wrong(g: Dict[str, Any]) -> int:
    return g["wrong_results"] + g["wrong_memory_blocks"] + g.get("wrong_copies", 0)


def markdown(doc: Dict[str, Any]) -> str:
    """A page for a website: YAML front matter, then the text. The GPU and provider are data, not links: only the site knows its own addresses."""
    top, f = page(doc), (doc.get("host") or {}).get("facts") or {}
    out = ["---", yaml.safe_dump(top, sort_keys=False, allow_unicode=True, width=10 ** 6).strip(), "---", "", f"# {top['title']}", ""]
    if doc["error"]:
        out += ["**This run did not finish.** " + doc["error"].splitlines()[0], ""]
    out += [top["description"], ""] + _compare(doc["steps"])
    for s in doc["steps"]:
        if s["use"] == "vllm" and s.get("model"):
            out += _inference(s) if s.get("results") else [] if s["status"] == "skip" else [f"## {s['model'].split('/')[-1]} did not run", "", f"{s.get('summary') or 'See the error above'}.", ""]
        elif s["use"] == "agentx" and s["status"] != "skip":
            out += _agentx(s) if s.get("results") else [f"## {str(s.get('model')).split('/')[-1]} did not run", "", f"{s.get('summary') or 'See the error above'}.", ""]
        elif s["use"] == "fetched":
            out += _fetched(s)
        elif s["use"] == "system":
            out += _system(s)
        elif s["use"] == "burn":
            out += _burn(s)
        elif s["use"] == "nvbandwidth":
            out += _nvbandwidth(s)
        elif s["use"] == "nccl" and s["status"] != "skip":
            out += _nccl(s)
        elif s["use"] in ("stream", "hpl") and s["status"] != "skip":
            out += {"stream": _stream, "hpl": _hpl}[s["use"]](s)
        elif s["use"] in ("diag", "power"):
            out += [f"## NVIDIA DCGM diagnostics, level {s.get('level')}" if s["use"] == "diag" else f"## {s['minutes']} minutes at rated power, with NVIDIA DCGM", "", *_outcome(s)]
            if s.get("tests"):
                out += [_line(["DCGM test", "What it does", "Result"]), "|---|---|---|"] + [_line([k.replace("_", " "), _DCGM.get(k, "-"), _FOUND.get(v, v)]) for k, v in s["tests"].items()] + [""]
            if s.get("measured"):
                out += ["What DCGM measured:", "", _line(["GPU"] + [f"{a} ({b})" for a, b, _ in _DIAG]), "|" + "---:|" * (len(_DIAG) + 1)]
                out += [_line([g["gpu"]] + [_cell(g.get(k)) for _, _, k in _DIAG]) for g in s["measured"]] + [""]
        elif s["use"] == "shell":
            out += [f"## {s.get('name')}", "", *_outcome(s)]
    if f:
        gpus = f.get("gpus") or []
        rows = [("GPU", f"{len(gpus)} x {gpus[0]['name']}, {round((gpus[0]['memory_mib'] or 0) / 1024)} GB each" if gpus else None), ("Provider", doc.get("provider")),
                ("Price", f"${doc['price_usd_hour']:.2f} per hour" if doc.get("price_usd_hour") else None), *_rent(doc), ("CPU and memory", f"{f['cpus']} CPUs, {f['memory_gb']} GB"),
                ("NVIDIA driver", f"{f['driver']} ({f['kernel_module'] or 'unknown'} kernel module)"),
                ("Operating system", f"{f['os'].capitalize()} {f['os_version']}, kernel {f['kernel']}")]
        out += ["## The machine", "", _line(["Part", "Value"]), "|---|---|"] + [_line([k, v]) for k, v in rows if v] + [""]
        checks = [c for c in doc["host"]["checks"] if c["status"] != "skip"] + ([{"id": "after the load", **doc["after"]}] if doc.get("after") else [])
        out += ["### Health checks", "", _line(["Check", "Result", "Detail"]), "|---|---|---|"] + [_line([c["id"], _CHECK.get(c["status"], c["status"]), c["summary"]]) for c in checks] + [""]
    out += ["## How it was measured", ""]
    for s in doc["steps"]:
        if s["use"] == "system":
            torch = " and PyTorch (GPU)" if s.get("gpus") else ""
            out += [f"- Speed of the machine: sysbench (CPU, RAM), fio with direct I/O (disk), 8 connections to Cloudflare and Hugging Face (network){torch}, started by labagent's own script in the container `{s.get('image')}`"]
        elif s["use"] == "vllm" and s.get("results"):
            flags = " ".join(f"--{k}" + ("" if v is True else f" {v}") for k, v in (s.get("args") or {}).items())
            out += [f"- Model: [{s['model']}](https://huggingface.co/{s['model']}), revision `{s.get('model_revision') or 'unknown'}`, on {s.get('gpus')} GPU{'s' if s.get('gpus') != 1 else ''}",
                    f"- Server: vLLM {s.get('vllm_version') or '(version unknown)'}" + (f" with `{flags}`" if flags else "") + ". Prefix caching is off, because repeated prompts would look faster than they are",
                    f"- Image: `{s.get('image')}` (`{s.get('image_digest') or 'digest unknown'}`)", *_load(s),
                    "- Power is the mean while the GPUs were busy. " + ("Cost is the hourly price divided by the output tokens at that load" if any(r["usd_per_million_output_tokens"] is not None for r in s["results"]) else "No cost per token: this run is too short for one, or no price was given")]
        elif s["use"] == "agentx" and s.get("results"):
            out += _agentx_how(s)
        elif s["use"] == "diag":
            out += [f"- Diagnostics: `dcgmi diag -r {s.get('level')}` from NVIDIA's image `{s.get('image')}` (`{s.get('image_digest') or 'digest unknown'}`)"]
        elif s["use"] == "power":
            out += [f"- Rated power: `dcgmi diag -r targeted_power` for {s['minutes']} minutes, from NVIDIA's image `{s.get('image')}` (`{s.get('image_digest') or 'digest unknown'}`)"]
        elif s["use"] in ("stream", "hpl"):
            what = f"NVIDIA HPL {s.get('version')} over {s.get('gpu_count')} GPU{'s' if s.get('gpu_count') != 1 else ''}, input `{s.get('input')}`, native 64-bit math" if s["use"] == "hpl" else f"NVIDIA STREAM {s.get('version')}"
            out += [f"- {what}, from NVIDIA's image `{s.get('image')}` (`{s.get('image_digest') or 'digest unknown'}`)" if s.get("image") else f"- NVIDIA {s['use'].upper()}: not run. {s.get('summary', '')}"]
        elif s["use"] == "nvbandwidth":
            out += [f"- Links: [nvbandwidth](https://github.com/NVIDIA/nvbandwidth), the program inside NVIDIA's DCGM image `{s.get('image')}` (`{s.get('image_digest') or 'digest unknown'}`)"]
        elif s["use"] == "nccl":
            ran = ", ".join("`" + t["name"] + "_perf`" for t in s.get("tests") or [])
            out += [f"- All GPUs together: {ran} of [nccl-tests](https://github.com/NVIDIA/nccl-tests) {s['test_version']} with NCCL {s['nccl']}, from NVIDIA's image `{s['image']}`" if s.get("test_version") else f"- NCCL test: not run. {s.get('summary', '')}"]
        elif s["use"] == "cmax":
            out += [f"- Settings and security: [ClusterMAX](https://github.com/SemiAnalysisAI/ClusterMAX) audit {s.get('version')} by SemiAnalysis, read only. {s.get('summary', '').capitalize()}. This is not a ClusterMAX rating"]
        elif s["use"] == "burn":
            out += [f"- Matrix math: PyTorch from `{s['image']}` repeats one matrix product on every GPU and compares each result, while most of the memory holds a known pattern. With several GPUs, each also sends data to the next one at the same time"]
    if (doc.get("metrics") or {}).get("status") == "ok":
        source = "`nvidia-smi`" if doc.get("pod") else "NVIDIA's DCGM exporter"
        out += [f"- {source}, Prometheus and Grafana ran next to the test and read every GPU each {doc['metrics']['every_s']} seconds"]
    if doc.get("pod"):
        left = list(dict.fromkeys(s["use"] for s in doc["steps"] if s["status"] == "skip"))
        out += [f"- This cloud rents containers, not whole machines. The programs ran in the container itself, which was started from `{doc['pod']['image']}`" +
                (f". Not run, because they need more rights or another image: {', '.join(left)}" if left else "")]
    out += [f"- Test id: `{doc['test_id']}`. Results with the same id ran the same test"]
    if doc.get("compare_id"):
        out += [f"- Comparison id: `{doc['compare_id']}`. Compare this result only with results that have the same one: the same card, number of GPUs, power limit, ECC setting and test"]
    if doc.get("reproduce"):
        out += ["", "Run the same test on your own GPU machine with [labagent](https://labagent.dev), which is open source:", "", "```bash", f"pip install labagent=={doc['labagent']}" if "dev" not in str(doc["labagent"]) else "pip install git+https://github.com/labagent-dev/labagent", doc["reproduce"], "```"]
    else:
        out += ["", f"Made with [labagent](https://labagent.dev) {doc['labagent']}."]
    return "\n".join(out + [""])


def _span(seconds: int) -> str:
    return f"{seconds} s" if seconds < 120 else f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.1f} h"


def _rent(doc: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Where it was rented, how long the launch took, and what this test cost."""
    r, rows = doc.get("rental") or {}, []
    if r:
        rows += [("Rented", ", ".join(str(r[k]) for k in ("instance_type", "region", "os_image") if r.get(k)) + (f", through {r['cloud'].capitalize()}" if r.get("vendor") != r["cloud"] else ""))]
        rows += [("Disk price", f"${r['disk_usd_hour']:.3f} per hour for {r['disk_gb']} GB")] if r.get("disk_usd_hour") else []
        t = r.get("launch_seconds") or {}
        rows += [("Time to launch", f"{_span(t['ssh'])} from the request to the first login (checked every {r.get('poll_seconds')} s)")] if t.get("ssh") is not None else []
    if doc.get("duration_seconds"):
        rows += [("Length of the test", _span(doc["duration_seconds"]) + (f", about ${doc['test_usd']:.2f} at the hourly price" if doc.get("test_usd") else ""))]
    return rows


# ---- the terminal ----

_TONE = {"ok": "green", "warn": "yellow", "unknown": "yellow", "fail": "red", "failed": "red", "skip": "gray"}


def _table(s, head: List[Tuple[str, str]], rows: List[List[str]]) -> List[str]:
    """Right-aligned columns with a two-line head (name, unit). A column with no value in any row is left out."""
    keep = [i for i in range(len(head)) if any(r[i] != "-" for r in rows)]
    wide = {i: max(len(x) for x in [*head[i], *(r[i] for r in rows)]) for i in keep}
    row = lambda cells: "  " + "  ".join(cells[i].rjust(wide[i]) for i in keep)      # noqa: E731
    units = row([h[1] for h in head])
    return [s(row([h[0] for h in head]), "bold")] + ([s(units, "gray")] if units.strip() else []) + [s("  " + "-" * (len(units) - 2), "gray")] + [row(r) for r in rows]


def _wrapped(text: str, indent: int, width: int) -> List[str]:
    return textwrap.wrap(text, max(width - indent, 30), subsequent_indent=" " * indent) or [""]


_TITLE = {"nvbandwidth": "NVIDIA nvbandwidth", "nccl": "NVIDIA NCCL tests", "cmax": "ClusterMAX audit", "stream": "NVIDIA STREAM", "hpl": "NVIDIA HPL"}


def text(doc: Dict[str, Any], con: Any) -> str:
    """The numbers and what needs attention. The digests and the full list of checks are in report.md."""
    s, f, width = con.s, (doc.get("host") or {}).get("facts") or {}, min(max(con.width, 60), 110)
    pair = lambda k, v: "\n".join(_wrapped(f"  {k:<10}{v}", 12, width + 12)).replace(f"  {k:<10}", "  " + s(f"{k:<10}", "gray"), 1)      # noqa: E731
    out = ["", s(title(doc), "bold"), ""]
    word = {"ok": "No fault found", "warn": "Finished, something needs a look", "failed": "Did not finish" if doc["error"] else "Fault found"}.get(doc["status"], doc["status"])
    out.append("  " + s(f"{'Result':<10}", "gray") + s(word, _TONE.get(doc["status"], "gray"), "bold"))
    about = [("Provider", doc.get("provider")), ("Price", f"${doc['price_usd_hour']:.2f} per hour" if doc.get("price_usd_hour") else None),
             ("Profile", f"{doc['profile']['name']} (test {doc['test_id']})")]
    if f:
        about += [("Machine", f"{f['cpus']} CPUs, {f['memory_gb']} GB RAM, {f['os']} {f['os_version']}, driver {f['driver']}")]
    out += [pair(k, v) for k, v in about if v]
    for step in doc["steps"]:
        out.append("")
        if step["use"] == "vllm" and not step.get("results"):
            out.append(s(f"Inference: {step.get('model')}", "bold") + "  " + s(step["status"], _TONE.get(step["status"], "gray")))
            out += _wrapped("  " + step["summary"], 2, width) if step.get("summary") else []
            continue
        if step["use"] == "vllm":
            out.append(s(f"Inference: {step.get('model')}", "bold") + s(f"  (vLLM {step.get('vllm_version') or '?'}, {step.get('gpus')} GPU{'s' if step.get('gpus') != 1 else ''})", "gray"))
            for name, tool in dict.fromkeys((r["workload"], _client(r)) for r in step.get("results", [])):
                rows = [r for r in step["results"] if (r["workload"], _client(r)) == (name, tool)]
                n = rows[0]["repeats"]
                out += [f"  {name}{', AIPerf' if tool == 'aiperf' else ''}: {rows[0]['input_tokens']:,} tokens in, {rows[0]['output_tokens']:,} out, " + (f"median of {n} runs" if n > 1 else "1 run"), ""]
                out += _table(s, [("Users", ""), ("Output", "tok/s"), ("TTFT", "p50 ms"), ("TTFT", "p95 ms"), ("Per token", "p50 ms"), ("Power", "W"),
                                  ("Cost", "$/1M out"), ("Spread", "%"), ("Failed", ""), ("In time", "%")],
                              [[str(r["concurrency"]), _fixed(r["output_tok_s"], 1), _fixed(r["ttft_ms_p50"], 1), _fixed(r["ttft_ms_p95"], 1), _fixed(r["tpot_ms_p50"], 2),
                                _fixed(r.get("power_w"), 0), _usd(r["usd_per_million_output_tokens"]), _fixed(r["spread_pct"], 1), str(r["failed_requests"]), _fixed(r.get("good_pct"), 1)] for r in rows])
                out += [s(f"  warning: the runs with {r['concurrency']} users differ by {r['spread_pct']}%", "yellow") for r in rows if r["status"] == "warn"] + [""]
            if out[-1] == "":
                out.pop()
            continue
        if step["use"] == "fetch":
            out.pop()
            continue
        name = f"AgentX: {step.get('model')}" if step["use"] == "agentx" else "Model download" if step["use"] == "fetched" else f"Burn-in: {step.get('minutes')} minutes" if step["use"] == "burn" else "Speed of the machine" if step["use"] == "system" else "Security check" if step["use"] == "security" else f"NVIDIA DCGM power test: {step.get('minutes')} minutes" if step["use"] == "power" else _TITLE[step["use"]] if step["use"] in _TITLE else step.get("name") or f"GPU diagnostics (DCGM level {step.get('level')})"
        out.append(s(name, "bold") + "  " + s(step["status"], _TONE.get(step["status"], "gray")))
        out += _wrapped("  " + step["summary"], 2, width) if step.get("summary") else []
        if step["use"] == "agentx":
            out += _wrapped(f"  Accuracy: {step['accuracy']['summary']}", 2, width) if step.get("accuracy") else []
            out += [""] + _table(s, [("Users", ""), ("Run", "min"), ("Output", "tok/s"), ("Each user", "tok/s"), ("TTFT", "p50 ms"), ("TTFT", "p95 ms"), ("Power", "W"), ("Cost", "$/1M out"), ("Cached", "%"), ("Failed", ""), ("CPU", "%")],
                                 [[str(r["concurrency"]), str(r["minutes"]), _fixed(r["output_tok_s"], 0), _fixed(r.get("user_tok_s_p50"), 0), _fixed(r["ttft_ms_p50"], 0), _fixed(r.get("ttft_ms_p95"), 0), _fixed(r.get("power_w"), 0),
                                   _usd(r["usd_per_million_output_tokens"]), _fixed(r.get("cached_pct"), 0), str(r["failed_requests"]), _fixed(r.get("cpu_busy_pct"), 0)] for r in step.get("results") or []])
            out += [y for r in step.get("results") or [] if r.get("note") for y in _wrapped(f"  {r['concurrency']} users: {r['note']}", 4, width)]
        if step["use"] == "stream" and step.get("gpus"):
            out += [""] + _table(s, [("GPU", "")] + [(a, b) for a, b, _ in _STREAM], [[str(g["gpu"])] + [_fixed(g[k], 1) for _, _, k in _STREAM] for g in step["gpus"]])
        for x in step.get("against") or []:
            out += _wrapped(f"  {x['what'].replace('_', ' ')}: {x['measured']:,}, {x['pct']}% of a published {x['reference']:,}", 4, width)
        if step["use"] in ("diag", "power") and step.get("measured"):
            short = {"CPU to GPU": "To GPU", "GPU to CPU": "From GPU"}
            out += [""] + _table(s, [("GPU", "")] + [(short.get(a, a), b) for a, b, _ in _DIAG], [[str(g["gpu"])] + [_fixed(g.get(k), 1) for _, _, k in _DIAG] for g in step["measured"]])
        if step["use"] == "nvbandwidth" and step.get("gpus"):
            short = ["To GPU", "From GPU", "To, both", "From, both", "Inside", "Latency"]
            out += [""] + _table(s, [("GPU", "")] + [(a, b) for a, (_, b, _) in zip(short, _LINKS)], [[str(g["gpu"])] + [_fixed(g.get(k), 1) for _, _, k in _LINKS] for g in step["gpus"]])
            out += [f"  GPU to GPU, {p['how']}: {p['slowest_gb_s']} to {p['fastest_gb_s']} GB/s over {p['pairs']} pairs" for p in step.get("pairs") or []]
        if step["use"] == "system" and step.get("tests"):
            out += [""] + ["\n".join(_wrapped(f"  {k:<17}{v}", 19, width + 19)).replace(f"  {k:<17}", "  " + s(f"{k:<17}", "gray"), 1) for k, v in _facts(step)]
        if step["use"] == "system" and step.get("gpus"):
            short = {"Matrix math": "Matmul", "GPU memory": "Memory", "CPU to GPU": "To GPU", "GPU to CPU": "From GPU", "PCIe limit": "PCIe max"}
            out += [""] + _table(s, [("GPU", "")] + [(short[a], b.replace("32-bit", "fp32")) for a, b, _ in _SPEEDS], [[str(g["gpu"])] + [_fixed(g.get(k), 1) for _, _, k in _SPEEDS] for g in step["gpus"]])
            lines = [x for g in step["gpus"] for x in _against_spec(g)]
            if lines:
                out += ["", s("  Compared with NVIDIA's peak figures (for comparing the same card, not a grade)", "gray")] + [y for x in lines for y in _wrapped("  " + x, 4, width)]
        if step.get("gpus") and step["use"] == "burn":
            out += [""] + _table(s, [("GPU", ""), ("Speed", "TFLOPS"), ("Speed lost", "%"), ("Power", "W"), ("Of limit", "%"), ("Hottest", "C"), ("Memory", "C"),
                                  ("Clock", "MHz"), ("To next", "GB/s"), ("Wrong", "results")],
                                 [[str(g["gpu"]), _fixed(g["tflops"], 1), _fixed(g["drop_pct"], 1), _fixed(g.get("power_w"), 0), _fixed(g.get("power_pct"), 0),
                                   _fixed(g.get("temperature_c_max"), 0), _fixed(g.get("memory_temperature_c_max"), 0), _fixed(g.get("clock_mhz"), 0), _fixed(g.get("sent_gb_s"), 1),
                                   str(_wrong(g))] for g in step["gpus"]])
            if step.get("timeline"):
                out += ["", "  Heat over time"] + _table(s, [("Until", "min"), ("Hottest", "C"), ("Power", "W"), ("Clock", "MHz"), ("Speed", "TFLOPS")],
                                                         [[str(p["minute"]), _fixed(p["temperature_c"], 0), _fixed(p["power_w"], 0), _fixed(p["clock_mhz"], 0), _fixed(p["tflops"], 1)] for p in step["timeline"]])
    if doc.get("host"):
        checks = doc["host"]["checks"] + ([{"id": "after load", **doc["after"]}] if doc.get("after") else [])
        n = {k: sum(c["status"] == k for c in checks) for k in _TONE}
        said = [f"{n['ok']} ok"] + [f"{n[k]} {w}" for k, w in (("fail", "failed"), ("warn", "warning" + ("s" if n["warn"] != 1 else "")), ("unknown", "not readable"), ("skip", "not applicable")) if n[k]]
        out += ["", s("Machine check", "bold") + "  " + ", ".join(said)]
        for c in checks:
            if c["status"] in ("fail", "warn", "unknown"):
                lead = f"  {c['status']:<8}{c['id']:<12}"
                lines = _wrapped(lead + c["summary"], len(lead), width + len(lead))
                out += [lines[0].replace(c["status"], s(c["status"], _TONE[c["status"]]), 1)] + lines[1:]
    if any(step.get("results") for step in doc["steps"]):
        out += ["", s("  TTFT is the time to the first token", "gray")]
    return "\n".join(out + [""])


def security_text(found: List[Dict[str, Any]], verdict: str, con: Any, saved: bool = True) -> str:
    """The private findings, for your terminal only."""
    s, width = con.s, min(max(con.width, 60), 110)
    out = [s("Security", "bold") + f"  {verdict}" + s("  (private)", "gray")]
    for f in found:
        if f["status"] in ("ok", "note"):
            continue
        lead = f"  {f['status']:<8}{f['id']:<14}"
        lines = _wrapped(lead + f["summary"], len(lead), width + len(lead))
        out += [lines[0].replace(f["status"], s(f["status"], "red" if f["status"] == "fix" else "yellow"), 1)] + lines[1:]
        if f["fix"]:
            out += [s(x, "cyan") for x in _wrapped(" " * len(lead) + "fix: " + f["fix"], len(lead) + 5, width + len(lead))]
    older = [f["id"] for f in found if f["status"] == "note"]
    if older:                                                   # one quiet line: an old version is normal, and the details are in the file
        out += [s(x, "gray") for x in _wrapped(f"  Newer versions exist for: {', '.join(older)}. {'Not needed for this test, details in security.md' if saved else 'Optional'}", 2, width)]
    return "\n".join(out + [""])


def _fixed(v: Any, digits: int) -> str:
    return "-" if v is None else f"{v:,.{digits}f}"
