#!/usr/bin/env python3
"""Every benchmark result on this computer as one SQLite database, for rankings.

    python scripts/bench_db.py                      # ~/.labagent/bench.db from ~/.labagent/bench-results and ~/.labagent/rentals
    sqlite3 ~/.labagent/bench.db "SELECT * FROM ranking WHERE metric = 'output_tok_s' AND gpu = 'NVIDIA L4'"

The JSON files are the source. The database is built from them again each time, so it can be deleted. Tables:
  rentals       one row per rented machine: where, price, seconds from the request to the first login, what the whole rental cost,
                and what had to be changed on it before the test (`stock` and `prepared`, written into the rental's file by hand)
  runs          one row per test: card, driver, machine, test id, compare id, length, cost, and `why_draft` when it should not be published
  steps         one row per step of a run: result, seconds, version and digest of the image
  measurements  one row per number: run, step, metric, value, the GPU, model, workload and users it belongs to, and `better` (higher, lower or empty)
  ranking       only publishable runs, ranked against runs with the same compare id: same card, GPU count, power limit, ECC and test
  ranking_all   the same with drafts, for a look before publishing
Findings of the security check and the ClusterMAX audit are private and never read here.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labagent.host import report  # noqa: E402

HIGHER = {"output_tok_s", "total_tok_s", "requests_s", "good_pct", "to_gpu_gb_s", "from_gpu_gb_s", "both_ways_gb_s", "to_gpu_both_ways_gb_s", "from_gpu_both_ways_gb_s", "local_copy_gb_s",
          "copy_gb_s", "scale_gb_s", "add_gb_s", "triad_gb_s", "tflops", "tflops_per_gpu", "best_bus_gb_s", "tflops_32bit", "tflops_bf16", "memory_gb_s",
          "input_tok_s", "output_tok_s_per_gpu", "total_tok_s_per_gpu", "user_tok_s_p50", "user_tok_s_p90", "output_tok_per_joule", "score", "mbit_s"}
LOWER = {"ttft_ms_p50", "ttft_ms_p95", "ttft_ms_p99", "tpot_ms_p50", "tpot_ms_p95", "e2e_ms_p50", "e2e_ms_p95", "usd_per_million_output_tokens", "latency_ns", "failed_requests", "temperature_c_max",
         "ttft_ms_p90", "tpot_ms_p90", "e2e_ms_p90", "usd_per_million_tokens", "start_seconds", "break_even_pct"}
NOT_RESULTS = {"gpu", "gpus", "gpu_count", "concurrency", "input_tokens", "output_tokens", "requests", "repeats", "spec", "pct", "seconds", "pull_seconds", "level", "minutes", "n", "nb", "p", "q", "run", "pcie_max_gb_s", "questions", "at_least"}

SCHEMA = """
CREATE TABLE rentals (id TEXT PRIMARY KEY, cloud TEXT, vendor TEXT, region TEXT, instance_type TEXT, os_image TEXT, gpu TEXT, gpu_count INT, disk_gb INT, usd_hour REAL, disk_usd_hour REAL,
  requested_at TEXT, active_seconds INT, ssh_seconds INT, poll_seconds INT, deleted_at TEXT, rented_seconds INT, estimated_usd REAL, billed_usd REAL, stock_driver TEXT, prepared TEXT, prepared_seconds INT);
CREATE TABLE runs (id TEXT PRIMARY KEY, rental_id TEXT, provider TEXT, started_at TEXT, seconds INT, test_usd REAL, usd_hour REAL, profile TEXT, test_id TEXT, compare_id TEXT, labagent TEXT, status TEXT, why_draft TEXT,
  gpu TEXT, gpu_count INT, gpu_memory_mib INT, power_limit_w REAL, ecc TEXT, driver TEXT, cpus INT, memory_gb INT, os TEXT, kernel TEXT);
CREATE TABLE steps (run_id TEXT, step INT, name TEXT, status TEXT, summary TEXT, seconds INT, pull_seconds INT, version TEXT, image TEXT, image_digest TEXT, PRIMARY KEY (run_id, step));
CREATE TABLE measurements (run_id TEXT, step INT, name TEXT, metric TEXT, value REAL, better TEXT, part TEXT, gpu_index INT, model TEXT, workload TEXT, users INT);
CREATE INDEX by_metric ON measurements (metric, run_id);
CREATE VIEW ranking_all AS
  WITH per_run AS (SELECT run_id, name, metric, better, part, model, workload, users, avg(value) AS value, min(value) AS lowest_gpu, max(value) AS highest_gpu
                   FROM measurements WHERE better <> '' GROUP BY run_id, step, name, metric, better, part, model, workload, users)
  SELECT r.compare_id, r.gpu, r.gpu_count, p.name AS step, p.part, p.metric, p.model, p.workload, p.users,
         rank() OVER (PARTITION BY r.compare_id, p.name, p.part, p.metric, p.model, p.workload, p.users ORDER BY CASE p.better WHEN 'lower' THEN p.value ELSE -p.value END) AS place,
         r.provider, p.value, p.lowest_gpu, p.highest_gpu, r.usd_hour, r.driver, r.id AS run_id, r.why_draft
  FROM per_run p JOIN runs r ON r.id = p.run_id WHERE r.compare_id IS NOT NULL;
"""
# The rank is worked out after the drafts are gone, so a draft never takes a place
PUBLIC = "CREATE VIEW ranking AS " + SCHEMA[SCHEMA.index("  WITH per_run"):].replace("WHERE r.compare_id IS NOT NULL", "WHERE r.compare_id IS NOT NULL AND r.why_draft = ''")


def numbers(node: Any, part: str = "", gpu: Optional[int] = None) -> Iterator[Tuple[str, str, Optional[int], float]]:
    """(part, metric, gpu, value) of every number in a step, however deep."""
    if isinstance(node, list):
        for x in node:
            if isinstance(x, dict):
                name = x.get("name") if isinstance(x.get("name"), str) and "gpu" not in x else None
                yield from numbers(x, ".".join(p for p in (part, name) if p), x.get("gpu") if isinstance(x.get("gpu"), int) else gpu)
    elif isinstance(node, dict):
        for k, v in node.items():
            if k in ("against_spec", "against", "timeline", "args", "env", "prices", "results"):
                continue
            if isinstance(v, (dict, list)):
                yield from numbers(v, part if k in ("gpus", "measured") else ".".join(p for p in (part, k) if p), gpu)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and k not in NOT_RESULTS:
                yield part, k, gpu, float(v)


def better(step: str, metric: str, part: str) -> str:
    if part.endswith(("tflops_32bit", "tflops_bf16")) or metric in ("spec", "pct"):       # power and clock during that load
        return ""
    if step == "system" and metric not in HIGHER | LOWER:
        return "lower" if any(w in metric for w in ("_ms", "_us", "latency", "import_")) else "higher" if any(w in metric for w in ("_s", "iops", "gbit", "events")) else ""
    return "higher" if metric in HIGHER else "lower" if metric in LOWER else ""


def insert(db: sqlite3.Connection, table: str, row: Dict[str, Any]) -> None:
    db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))


def add_run(db: sqlite3.Connection, run: str, d: Dict[str, Any]) -> None:
    f = (d.get("host") or {}).get("facts") or {}
    gpus = f.get("gpus") or [{}]
    g = gpus[0]
    insert(db, "runs", {"id": run, "rental_id": (d.get("rental") or {}).get("id"), "provider": d.get("provider"), "started_at": d["started_at"], "seconds": d.get("duration_seconds"), "test_usd": d.get("test_usd"),
                        "usd_hour": d.get("price_usd_hour"), "profile": d["profile"]["name"], "test_id": d["test_id"], "compare_id": d.get("compare_id"), "labagent": d.get("labagent"), "status": d["status"],
                        "why_draft": "; ".join(report.not_publishable(d)), "gpu": g.get("name"), "gpu_count": len(f.get("gpus") or []), "gpu_memory_mib": g.get("memory_mib"), "power_limit_w": g.get("power_limit_w"),
                        "ecc": g.get("ecc"), "driver": f.get("driver"), "cpus": f.get("cpus"), "memory_gb": f.get("memory_gb"), "os": f"{f.get('os')} {f.get('os_version')}", "kernel": f.get("kernel")})
    for i, s in enumerate(d["steps"]):
        insert(db, "steps", {"run_id": run, "step": i, "name": s["use"], "status": s.get("status"), "summary": s.get("summary"), "seconds": s.get("seconds"), "pull_seconds": s.get("pull_seconds"),
                             "version": s.get("vllm_version") or s.get("version") or s.get("test_version"), "image": s.get("image"), "image_digest": s.get("image_digest")})
        if s["use"] in ("security", "cmax") or s.get("status") in ("skip", "fail"):
            continue                                            # private, or nothing to rank
        rows: List[Dict[str, Any]] = [{"part": p, "metric": m, "gpu_index": gpu, "value": v, "better": better(s["use"], m, p)} for p, m, gpu, v in numbers(s)]
        for r in s.get("results") or []:
            rows += [{"part": r.get("client") or "vllm", "metric": m, "gpu_index": None, "value": v, "better": better("vllm", m, ""), "workload": r["workload"], "users": r["concurrency"]} for _, m, _, v in numbers(r)]
        for row in rows:
            insert(db, "measurements", {"run_id": run, "step": i, "name": s["use"], "model": s.get("model") or "", "workload": "", "users": 0, **row})


def build(home: Path, target: Path) -> Tuple[int, int, List[str]]:
    fresh, bad, counts = target.with_name(target.name + ".new"), [], [0, 0]
    fresh.unlink(missing_ok=True)
    db = sqlite3.connect(str(fresh))
    db.executescript(SCHEMA + PUBLIC)
    for i, (pattern, kind) in enumerate((("rentals/*.json", "rental"), ("bench-results/*/result.json", "run"))):
        for path in sorted(home.glob(pattern)):
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                with db:                                        # all of a file or nothing of it
                    if kind == "run":
                        add_run(db, path.parent.name, d)
                    else:
                        t = d.get("launch_seconds") or {}
                        insert(db, "rentals", {**{k: d.get(k) for k in ("id", "cloud", "vendor", "region", "instance_type", "os_image", "gpu", "gpu_count", "disk_gb", "usd_hour", "disk_usd_hour", "requested_at",
                                                                        "poll_seconds", "deleted_at", "rented_seconds", "estimated_usd", "billed_usd")}, "active_seconds": t.get("active"), "ssh_seconds": t.get("ssh"),
                                                "stock_driver": (d.get("stock") or {}).get("driver"), "prepared": (d.get("prepared") or {}).get("what"), "prepared_seconds": (d.get("prepared") or {}).get("seconds")})
                counts[i] += 1
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as e:
                bad.append(f"{path}: {type(e).__name__}: {e}")
    db.close()
    os.replace(fresh, target)
    return counts[0], counts[1], bad


def main() -> int:
    home = Path(os.environ.get("LABAGENT_HOME") or Path.home() / ".labagent")
    a = argparse.ArgumentParser(description="Build the benchmark database from the result files")
    a.add_argument("--home", type=Path, default=home)
    a.add_argument("--output", type=Path)
    args = a.parse_args()
    target = args.output or args.home / "bench.db"
    rentals, runs, bad = build(args.home, target)
    print(f"{target}: {runs} runs, {rentals} rentals")
    for b in bad:
        print(f"  not read: {b}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
