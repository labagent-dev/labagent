"""Launch times, the cost of a rental, and the database made from the result files."""
import copy
import json
import sqlite3

from labagent import rentals
from scripts import bench_db

STATE = {"cloud": "jarvislabs", "host_id": "424242", "hourly_cents": 44, "disk_gb": 200, "disk_usd_hour": 0.028, "gpu": "NVIDIA L4", "gpu_count": 1, "ip": "203.0.113.7",
         "launch": {"requested_at": "2026-12-30T10:00:00+00:00", "accepted_at": "2026-12-30T10:00:04+00:00", "active_at": "2026-12-30T10:01:30+00:00", "ssh_at": "2026-12-30T10:02:00+00:00", "poll_seconds": 10}}


def test_a_rental_keeps_times_and_cost_and_nothing_private(tmp_path, monkeypatch):
    monkeypatch.setenv("LABAGENT_HOME", str(tmp_path))
    r = rentals.of_state(STATE, {"instance_type": "L4", "region": "IN2"})
    assert r["launch_seconds"] == {"accepted": 4, "active": 90, "ssh": 120} and r["vendor"] == "jarvislabs"
    rentals.save(r)
    done = rentals.save({**r, "gpu": None}, deleted_at="2026-12-30T12:00:00+00:00")
    assert done["rented_seconds"] == 7200 and done["estimated_usd"] == 0.936 and done["gpu"] == "NVIDIA L4"
    text = next((tmp_path / "rentals").glob("*.json")).read_text()
    assert "203.0.113.7" not in text and "424242" not in text
    assert rentals.of_state({**STATE, "launch": {}}, {}) is None                 # found, not created here: no made-up start time
    assert rentals.cost({"usd_hour": None}, 100) is None


def result(provider, speed, ttft, status="ok", version="0.4.8"):
    row = {"client": "aiperf", "workload": "chat", "input_tokens": 1024, "output_tokens": 1024, "concurrency": 8, "requests": 80, "repeats": 3, "failed_requests": 0, "output_tok_s": speed, "ttft_ms_p50": ttft}
    return {"started_at": "2026-12-30T10:05:00+00:00", "labagent": version, "provider": provider, "price_usd_hour": 0.5, "profile": {"name": "llm"}, "test_id": "t", "compare_id": "c", "status": status,
            "host": {"facts": {"gpus": [{"name": "NVIDIA L4", "power_limit_w": 72}], "driver": "580.1", "os": "ubuntu", "os_version": "22.04"}},
            "steps": [{"use": "security", "status": "ok", "open_ports": 3}, {"use": "nvbandwidth", "status": "ok", "gpus": [{"gpu": 0, "to_gpu_gb_s": 27.0}, {"gpu": 1, "to_gpu_gb_s": 25.0}]},
                      {"use": "vllm", "status": "ok", "model": "m", "results": [row]}]}


def test_the_database_ranks_like_with_like_and_drafts_take_no_place(tmp_path):
    other = copy.deepcopy(result("Other card", 999, 1))
    other["compare_id"] = "d"
    for name, d in (("a", result("Slow", 50, 300)), ("b", result("Fast", 60, 400)), ("c", result("Draft", 90, 100, version="0.4.8.dev0")), ("d", other)):
        (tmp_path / "bench-results" / name).mkdir(parents=True)
        (tmp_path / "bench-results" / name / "result.json").write_text(json.dumps(d))
    (tmp_path / "bench-results" / "broken").mkdir()
    (tmp_path / "bench-results" / "broken" / "result.json").write_text("{")
    rentals_, runs, bad = bench_db.build(tmp_path, tmp_path / "x.db")
    assert (rentals_, runs, len(bad)) == (0, 4, 1)
    db = sqlite3.connect(str(tmp_path / "x.db"))
    ask = lambda q: db.execute(q).fetchall()                    # noqa: E731
    assert ask("SELECT place, provider FROM ranking WHERE metric = 'output_tok_s' AND compare_id = 'c' ORDER BY place") == [(1, "Fast"), (2, "Slow")]
    assert ask("SELECT place, provider FROM ranking WHERE metric = 'ttft_ms_p50' AND compare_id = 'c' ORDER BY place") == [(1, "Slow"), (2, "Fast")]
    assert ask("SELECT provider FROM ranking_all WHERE metric = 'output_tok_s' AND compare_id = 'c' AND place = 1") == [("Draft",)]
    assert ask("SELECT value, lowest_gpu FROM ranking WHERE metric = 'to_gpu_gb_s' AND provider = 'Fast'") == [(26.0, 25.0)]
    assert ask("SELECT count(*) FROM measurements WHERE name = 'security'") == [(0,)]


def test_the_clouds_own_cost_is_kept_and_an_error_does_not_stop_a_delete():
    from labagent.kinds.vm import GpuNotebooks

    class Cloud:
        def billing(self, host_id):
            raise RuntimeError("down")
    assert GpuNotebooks._bill(Cloud(), "1") == {} and GpuNotebooks._bill(object(), "1") == {}
