"""Do the settings fit the cards? And do the readers of NVIDIA's tools understand logs of real runs? No GPU, no network."""
import shutil
from pathlib import Path

import pytest
import yaml

from labagent.host import bench, profile, report
from tests.test_host_bench import CORE, HPL, STREAM, go, h100, m, nvb, shared_stub, system_log  # noqa: F401

DATA = Path(__file__).with_name("data")
GROUPS = yaml.safe_load((profile.CARDS / "_by-memory.yaml").read_text())
# From each model's config.json: layers x (heads x size, or DeepSeek's compressed 576) x bytes = what one token of an open request takes, in KB. And the weights in GB.
MODELS = {"Qwen/Qwen3-4B": (36 * 2 * 8 * 128 * 2 / 1e3, 8.1), "Qwen/Qwen3-8B": (36 * 2 * 8 * 128 * 2 / 1e3, 16.4), "openai/gpt-oss-120b": (36 * 2 * 8 * 64 * 2 / 1e3, 65.3),
          "nvidia/DeepSeek-R1-0528-NVFP4-v2": (61 * 576 * 2 / 1e3, 413.4)}
SMALLEST = {20: 17.1, 35: 24.1, 60: 42.9, 120: 85.5, 100000: 150.7}      # GB of the smallest common card of each group


def fits(step, gb, gpus=1):
    """Every user's request in GPU memory at once: vLLM takes 92% of the card, and 2 GB of that for its own work. The weights are spread over the GPUs."""
    per_token, weights = MODELS[step["model"]]
    room = gb * 0.92 - weights / gpus - 2
    return all(users * (w["input_tokens"] + w["output_tokens"]) * per_token / 1e6 <= room for w in step["workloads"] for users in w["concurrency"])


@pytest.mark.parametrize("group", GROUPS, ids=lambda g: str(g["up_to_gb"]))
def test_every_group_of_cards_gets_a_load_that_fits(group):
    gb, v = SMALLEST[group["up_to_gb"]], group["vars"]
    assert v["models"] and all(fits(s, gb) for s in v["models"] if s["needs"]["vram_gb"] <= gb)
    assert any(s["needs"]["vram_gb"] <= gb for s in v["models"])
    assert v["stream_elements"] * 64 < gb * 0.85e9 and (v["hpl_gb"] + 7) * 1.0737 < gb * 0.93


@pytest.mark.parametrize("card", profile.card_names())
@pytest.mark.parametrize("count", [1, 8])
def test_every_built_in_profile_works_for_every_card(card, count):
    facts, sent = profile.assumed(card, count), ""
    for name in profile.names():
        doc = profile.load(name, facts=facts)
        sent = str(doc["steps"])
        assert "{{" not in sent and not any({"when", "loop"} & set(s) for s in doc["steps"]), name
        assert not any(s["use"] == "burn" or s["use"] == "system" and s["gpu"] for s in doc["steps"]), f"{name} uses labagent's own GPU test where NVIDIA has one"
        assert all(s["client"] == "aiperf" for s in doc["steps"] if s["use"] == "vllm"), name
        for s in doc["steps"]:
            if s["use"] == "hpl":
                assert s["mem_gib"] * 1.0737 < profile.card_vars(facts)["gpu_memory_gb"] * 0.95


def test_the_card_decides_and_the_machine_around_it_does_not():
    a, b = profile.assumed("nvidia-h100"), {**profile.assumed("nvidia-h100"), "cpus": 252, "memory_gb": 2000}
    small, big = profile.load("core", facts=profile.assumed("nvidia-l4")), profile.load("core", facts=a)
    assert profile.fingerprint(big) == profile.fingerprint(profile.load("core", facts=b)) != profile.fingerprint(small)
    unknown = {"gpus": [{"name": "NVIDIA Something New", "memory_mib": 46068}], "cpus": 8, "memory_gb": 64}
    assert profile.card_vars(unknown)["card"] == "" and profile.load("core", facts=unknown)["steps"]
    assert [s["use"] for s in big["steps"]].count("nccl") == 0 and "nccl" in [s["use"] for s in profile.load("core", facts=profile.assumed("nvidia-h100", 2))["steps"]]


def test_a_profile_of_your_own_can_use_vars_when_and_loop(tmp_path):
    p = tmp_path / "own.yaml"
    p.write_text("name: own\nvars: {minutes: 5, long: '{{ gpu_count }}'}\nsteps:\n  - {use: power, minutes: '{{ minutes }}', when: gpu_memory_gb >= 80}\n"
                 "  - {use: diag, when: not card}\n  - {use: shell, name: a, run: 'echo {{ card }} {{ long }}', loop: [{name: b}, {name: c}]}\n")
    doc = profile.load(str(p), facts=profile.assumed("nvidia-b200", 8))
    assert [(s["use"], s.get("minutes") or s["run"]) for s in doc["steps"]] == [("power", 5), ("shell", "echo nvidia-b200 8"), ("shell", "echo nvidia-b200 8")]
    assert [s["use"] for s in profile.load(str(p), params=["card=nvidia-l4", "power.minutes=9"])["steps"]] == ["shell", "shell"]      # a setting for a step this card does not get
    for bad, why in (("when: gpu_count >> 2", "not usable"), ("when: nope", "not usable"), ("when: card >= 2", "word with a number"), ("loop: 3", "list of settings"), ("minutes: '{{ nope }}'", "is not set")):
        p.write_text("name: own\nsteps:\n  - use: power\n    " + bad + "\n")
        with pytest.raises(profile.ProfileError, match=why):
            profile.load(str(p))


# ---- logs of real runs ----

def test_hpl_reads_real_logs_and_a_speed_without_a_checked_answer_is_a_failure():
    one, four = HPL, (DATA / "hpl-h100-4gpu.txt").read_text()
    got = bench.read_hpl(0, one * 3, 3)
    assert got["status"] == "ok" and (got["tflops"], got["runs"][0]["n"], got["runs"][0]["seconds"], got["spread_pct"]) == (42.08, 92160, 12.4, 0.0)
    got = bench.read_hpl(0, four, 1)
    assert (got["tflops"], got["tflops_per_gpu"], got["runs"][0]["p"], got["runs"][0]["q"]) == (168.4, 42.1, 2, 2)
    assert bench.read_hpl(0, one.replace("4.208e+04", "4.111e+02"), 1)["tflops"] == 0.4111      # an L4 (measured 2026-12-30): one decimal would hide the difference between two of them
    wrong = bench.read_hpl(0, one * 2 + one.replace("PASSED", "FAILED"), 3)
    assert wrong["status"] == "fail" and "wrong answer" in wrong["summary"] and "tflops" not in wrong
    for rc, text in ((1, one * 3), (0, one * 2), (0, one.replace("PASSED", "") * 3), (0, one.replace("4.208e+04", "nan") * 3), (0, "")):
        assert bench.read_hpl(rc, text, 3)["status"] == "fail"
    slower = one.replace("4.208e+04", "3.600e+04")
    assert "differ by" in bench.read_hpl(0, one * 2 + slower, 3)["summary"]


def test_stream_reads_a_real_log_and_never_guesses():
    got = bench.read_stream(0, STREAM, 1)
    assert got == {"gpus": [{"gpu": 0, "copy_gb_s": 3071.1, "scale_gb_s": 3059.1, "add_gb_s": 3125.3, "triad_gb_s": 3127.1}], "version": "25.4.0", "status": "ok", "summary": "3,127.1 GB/s (triad)"}
    for rc, text, gpus in ((1, STREAM, 1), (0, STREAM, 2), (0, STREAM.replace("(MB/s)", "(GB/s)"), 1), (0, STREAM.replace("Triad:", "Tried:"), 1), (0, "", 1)):
        assert bench.read_stream(rc, text, gpus)["status"] == "fail"
    second = STREAM.replace("@@ gpu 0", "@@ gpu 1").replace("3127058.6779", "2500000.0000")
    assert bench.read_stream(0, STREAM + second, 2)["status"] == "warn"


# Two lines for each test, as a real 8x B200 node printed them (values published by MIT ORCD). all-to-all has N/A, because it cannot check a shared buffer.
B200_NCCL = """# nccl-tests version 2.17.8 nccl-headers=22902 nccl-library=22902
@@ all_reduce
  4294967296    1073741824     float     sum      -1   9549.8  449.74  787.05      0   9561.4  449.20  786.10      0
 17179869184    4294967296     float     sum      -1    37713  455.54  797.20      0    37713  455.54  797.19      0
@@ alltoall
  4294967296     134217728     float    none      -1   5922.7  725.17  634.52      0   5948.2  722.06  631.80    N/A
 17179869184     536870912     float    none      -1    23209  740.22  647.70      0    23182  741.10  648.46    N/A
"""


def test_nccl_reads_every_test_of_a_real_node():
    got = bench.read_nccl(0, B200_NCCL, ("all_reduce", "alltoall"))
    assert got["status"] == "ok" and [(t["name"], t["best_bus_gb_s"], t["largest_bytes"]) for t in got["tests"]] == [("all_reduce", 797.2, 2 ** 34), ("alltoall", 647.7, 2 ** 34)]
    assert bench.read_nccl(0, B200_NCCL.replace("647.70      0", "647.70      4"), ("all_reduce", "alltoall"))["summary"] == "4 wrong values"
    missing = bench.read_nccl(0, B200_NCCL, ("all_reduce", "alltoall", "sendrecv"))
    assert missing["status"] == "fail" and "no result for: sendrecv" in missing["summary"]


# ---- a full B200 node ----

def b200(m, n=8):       # noqa: F811
    h100(m, n)
    m.name, m.nccl, m.free_kb = "NVIDIA B200", "", 900 * 10 ** 6
    m.row = "{i}, {name}, {driver}, 183359, 1, Enabled, 0, [N/A], 16, 16, 1000.00, 0"


def test_the_b200_profile_refuses_any_other_machine(m, tmp_path):       # noqa: F811
    h100(m, 8)
    for name in ("b200-node",):
        rc, doc, out = go(m, tmp_path, "--profile", name)
        assert rc == 1 and "this profile is for 8 x nvidia-b200, and this machine has 8 x NVIDIA H100" in doc["error"] and doc["steps"] == []
        shutil.rmtree(out)
    assert not m.log.exists() or "pull" not in m.log.read_text()


def test_the_b200_node_uses_all_eight_gpus_and_nvidias_own_input(tmp_path):
    doc = profile.load("b200-node")
    by = {s["use"]: s for s in doc["steps"]}
    assert bench.hpl_file(by["hpl"], 8) == "HPL-B200-8GPUs.dat" and bench.hpl_file(by["hpl"], 3) == ""
    assert "--mem_per_gpu 150" in bench.hpl_script(by["hpl"], "docker", 3) and "seq 0 7" in bench.stream_script(by["stream"], "docker", 8)
    whole, = [s for s in doc["steps"] if s["use"] == "agentx"]
    assert whole["gpus"] == 8 and whole["needs"]["vram_gb"] < 8 * 192.3 and [p["users"] for p in whole["points"]] == [512, 64, 576]
    uses = [s["use"] for s in doc["steps"]]
    assert uses[0] == "fetch" and uses.index("nccl") < uses.index("fetched") < uses.index("nvbandwidth") < uses.index("hpl") < uses.index("agentx") and by["power"]["minutes"] == 15


def test_a_node_well_under_a_published_healthy_one_is_a_warning_and_names_the_source():
    b = bench.Bench(profile.load("b200-node"), None, print)
    b.facts = profile.assumed("nvidia-b200", 8)
    good, slow = {"status": "ok", "summary": "x"}, {"status": "ok", "summary": "x"}
    b._against(good, {"hpl_tflops_per_gpu": 34.0})
    b._against(slow, {"hpl_tflops_per_gpu": 28.0, "unknown": 1.0})
    assert good["status"] == "ok" and good["against"][0]["pct"] == 99 and slow["status"] == "warn" and "81% of a published 34.4" in slow["summary"]
    assert "github.com/mit-orcd" in "\n".join(report._reference(slow))
    b.facts = profile.assumed("nvidia-b200", 4)                 # no published numbers for four
    other = {"status": "ok", "summary": "x"}
    b._against(other, {"hpl_tflops_per_gpu": 1.0})
    assert other == {"status": "ok", "summary": "x"}


def test_a_step_never_seen_on_a_real_gpu_keeps_the_report_a_draft(m, tmp_path):       # noqa: F811
    h100(m)
    rc, doc, out = go(m, tmp_path, *CORE, "--param", "vllm.repeats=3", "--provider", "Example Cloud")
    top = yaml.safe_load((out / "report.md").read_text().split("---\n")[1])
    assert rc == 0 and top["draft"] is True and top["draft_reason"] == "labagent's stream, hpl, power steps have not been verified on real hardware yet"


def test_naming_a_card_is_for_a_dry_run_only(m, tmp_path, capsys):       # noqa: F811
    assert go(m, tmp_path, "--profile", "core", "--param", "card=nvidia-b200")[0] == 2 and "is for --dry-run" in capsys.readouterr().err
    assert go(m, tmp_path, "--profile", "core", "--param", "card=nvidia-b200", "--param", "gpu_count=8", "--dry-run")[0] == 0
    assert "# For 8 x NVIDIA B200" in capsys.readouterr().out
