"""pod.py: the few docker commands of the bench, on a rented container without Docker. It runs on Linux only, so here the parts that need no /proc."""
import json

import pytest

from labagent.host import bench, metrics, pod, report

IMAGE = "vllm/vllm-openai:cu134-x@sha256:" + "a" * 64


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(pod, "ROOT", tmp_path)
    monkeypatch.setattr(pod, "base_env", lambda: {"PATH": "/usr/bin:/bin", "LABAGENT_IMAGE": IMAGE})
    return tmp_path


def test_every_program_of_the_metrics_has_an_official_release():
    assert set(pod.PROGRAMS) == {metrics.IMAGES[k] for k in ("node", "prometheus", "grafana")} and metrics.IMAGES["exporter"].startswith(pod.EXPORTER)
    assert all(len(sha) == 64 for _, sha, _ in pod.PROGRAMS.values()) and set(pod.READINGS) <= {f.dcgm for f in metrics.FIELDS}


def test_only_the_pods_own_image_runs(root, capsys):
    assert pod.main(["pull", "-q", IMAGE]) == 0
    assert pod.main(["image", "inspect", "-f", "x", IMAGE]) == 0
    assert capsys.readouterr().out.split()[-1] == "vllm/vllm-openai@sha256:" + "a" * 64
    with pytest.raises(pod.Refused, match="cannot run nvcr.io/nvidia/hpc"):
        pod.main(["pull", "-q", "nvcr.io/nvidia/hpc-benchmarks:26.11"])
    with pytest.raises(pod.Refused, match="--privileged"):
        pod.options(["--privileged", IMAGE])


def test_a_token_is_never_written_to_the_box(root, tmp_path):
    f = tmp_path / "env"
    f.write_text("HF_TOKEN=hf_secret\n", encoding="utf-8")
    name, box, secret, opt = pod.make(["-d", "--name", "b", "--label", "labagent=bench", "--gpus", '"device=0"', "--ipc=host", "--env-file", str(f), "-e", "A=1", "--entrypoint", "vllm", IMAGE, "serve", "m"])
    assert secret == {"HF_TOKEN": "hf_secret"} and "hf_secret" not in (root / "boxes" / "b" / "box.json").read_text(encoding="utf-8")
    assert box["command"] == ["vllm", "serve", "m"] and box["env"] == {"A": "1", "CUDA_VISIBLE_DEVICES": "0"} and "-d" in opt
    with pytest.raises(pod.Refused, match="already in use"):
        pod.make(["--name", "b", IMAGE])


def test_readings_have_the_names_and_units_of_nvidias_exporter():
    rows = [["0", "GPU-1", "NVIDIA H100", "1980", "[N/A]"], ["1", "GPU-2", "NVIDIA H100", "900", "61"]]
    text = pod.exposition(["DCGM_FI_DEV_SM_CLOCK_HERTZ", "DCGM_FI_DEV_MEMORY_TEMP_CELSIUS"], rows)
    assert 'DCGM_FI_DEV_SM_CLOCK_HERTZ{gpu="0",UUID="GPU-1",modelName="NVIDIA H100"} 1980000000' in text
    assert text.count("MEMORY_TEMP") == 1                       # a card without the reading has none, not a zero


def test_a_test_that_a_container_cannot_run_is_never_a_pass():
    b = bench.Bench({"steps": [], "needs": {}}, lambda s, t: (0, f"image={IMAGE}\n", ""), lambda s: None)
    b._can({"use": "diag", "image": "nvcr.io/x"})               # a normal machine: no limits
    doc = {}
    b._pod(doc)
    assert b.docker == "/opt/labagent/docker" and doc == {"pod": {"image": IMAGE}}
    b._can({"use": "agentx", "image": IMAGE})
    for bad in ({"use": "diag", "image": "nvcr.io/x"}, {"use": "cmax"}, {"use": "vllm", "image": IMAGE, "client": "aiperf"}):
        with pytest.raises(bench.DoesNotFit, match="not run"):
            b._can(bad)
    assert "sudo" not in bench.prepare_script({"image": IMAGE}, b.docker) and "/opt/labagent/df" not in bench.prepare_script({"image": IMAGE}, b.docker)
