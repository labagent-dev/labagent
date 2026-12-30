"""Bench profiles: a YAML file with ordered steps, like a small playbook. Loading, overriding and checking one. No ssh here."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

DIR = Path(__file__).with_name("profiles")
DCGM = "nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04"      # NVIDIA's image, with the test programs for CUDA 12 and 13
AIPERF = "nvcr.io/nvidia/ai-dynamo/aiperf:0.15.0"               # NVIDIA's load generator, 0.5 GB
# The vLLM image of the built-in profiles, and the newest one vLLM publishes for CUDA 12: older drivers (R525 to R575) get that one instead.
VLLM_IMAGE, VLLM_CUDA12 = "vllm/vllm-openai:v0.36.0", "vllm/vllm-openai:v0.32.0-cu129"
PYTORCH = "nvcr.io/nvidia/pytorch:26.01-py3"                   # NVIDIA's image that has its NCCL tests built in, for CUDA 13
CMAX = "0.3.0"                                                 # SemiAnalysis's ClusterMAX audit, from PyPI
CLIENTS = {"vllm": ("vllm",), "aiperf": ("aiperf",), "both": ("vllm", "aiperf")}     # who sends the requests and takes the time
VLLM = {"client": "vllm", "aiperf_image": AIPERF, "gpus": "all", "args": {}, "revision": "", "repeats": 3, "requests_per_user": 8, "min_requests": 10, "warmups": 4, "warmups_per_user": 0, "goodput": {}, "seed": 0,
        "start_timeout_min": 60, "cache": "labagent-hf", "needs": {}, "cost": True, "on_failure": "stop", "workloads": [{"name": "chat", "input_tokens": 1024, "output_tokens": 256}], "concurrency": [1, 8, 32]}
DEFAULTS: Dict[str, Dict[str, Any]] = {"diag": {"level": 2, "image": DCGM, "timeout_min": 240}, "vllm": VLLM, "shell": {"timeout_min": 30},
                                       "security": {}, "system": {"seconds": 10, "disk_gb": 4, "network": True, "cache": "labagent-hf"}, "burn": {"minutes": 15, "memory": 0.85},
                                       "nvbandwidth": {"image": DCGM}, "nccl": {"image": PYTORCH, "max_bytes": "4G"}, "cmax": {"version": CMAX}}
REQUIRED = {"diag": (), "vllm": ("image", "model"), "shell": ("name", "run"), "burn": ("image",), "system": ("image",), "security": (), "nvbandwidth": (), "nccl": (), "cmax": ()}
# Flags the bench sets itself, or that would put a secret on a command line and in the published result.
OWN_FLAGS = ("model", "revision", "tensor-parallel-size", "host", "port", "seed", "served-model-name", "api-key", "hf-token",
             "enable-prefix-caching", "no-enable-prefix-caching")
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*")             # an image, a model id or a revision: never looks like an option


SYSTEM_VERSION = 2      # raise it when system_test.py measures something in another way: old and new results then get different test ids


class ProfileError(ValueError):
    """The profile cannot be used, and why."""


def names() -> List[str]:
    return sorted(p.stem for p in DIR.glob("*.yaml"))


def source(name: str) -> str:
    """The text of a built-in profile (by name) or of a file (by path)."""
    if name in names():
        return (DIR / f"{name}.yaml").read_text(encoding="utf-8")
    p = Path(name).expanduser()
    if not p.is_file():
        raise ProfileError(f"no profile {name!r}. Built in: {', '.join(names())}. Or give the path of a YAML file")
    return p.read_text(encoding="utf-8")


def _read(name: str) -> Dict[str, Any]:
    try:
        doc = yaml.safe_load(source(name))
    except yaml.YAMLError as e:
        raise ProfileError(f"{name} is not valid YAML: {str(e).splitlines()[0]}")
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list) or not all(isinstance(s, dict) for s in doc["steps"]):
        raise ProfileError(f"{name} needs a list of `steps`, each with `use:`")
    return doc


def _join(names_: List[str]) -> Dict[str, Any]:
    """Several profiles as one run with one report: smoke,burn,llm."""
    docs = [check(_read(n)) for n in names_]
    needs = {k: max(d["needs"][k] for d in docs if k in d["needs"]) for k in ("vram_gb", "disk_gb") if any(k in d["needs"] for d in docs)}
    return {"name": "-".join(d["name"] for d in docs), "description": ". Then: ".join(d["description"] for d in docs), "needs": needs,
            "metrics": any(d["metrics"] for d in docs), "steps": [s for d in docs for s in d["steps"]]}


def load(name: str, model: Optional[str] = None, params: Optional[List[str]] = None) -> Dict[str, Any]:
    parts = [n.strip() for n in name.split(",") if n.strip()]
    doc = _join(parts) if len(parts) > 1 else _read(name)
    vllm = [s for s in doc["steps"] if s.get("use") == "vllm"]
    if model:
        if not vllm:
            raise ProfileError("--model needs a profile with a vllm step")
        s = vllm[-1]                                            # one model, so one step: the last is the real test when smoke comes first
        doc["steps"] = [x for x in doc["steps"] if x.get("use") != "vllm" or x is s]
        if s.get("model") != model:
            s.update(model=model, revision="", needs={})        # the pinned revision and the size belong to the other model
            doc["needs"] = {}
    for item in params or []:
        key, eq, value = item.partition("=")
        use, dot, field = key.partition(".")
        hit = [s for s in doc["steps"] if s.get("use") == use]
        if not (eq and dot and field) or not hit:
            raise ProfileError(f"--param {item!r}: write STEP.SETTING=VALUE for a step of this profile, e.g. vllm.concurrency=1,8")
        try:
            v = yaml.safe_load(value)
        except yaml.YAMLError:
            raise ProfileError(f"--param {item!r}: the value is not valid YAML")
        for s in hit:
            if field.startswith("args."):
                s["args"] = {**(s.get("args") or {}), field[5:]: v}
            elif field == "concurrency":
                s[field] = [yaml.safe_load(x) for x in value.strip("[] ").split(",")]
            else:
                s[field] = v
    return check(doc)


def _count(step: str, key: str, v: Any, least: int = 1) -> None:
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise ProfileError(f"{step}.{key} must be a whole number of at least {least}, not {v!r}")


def check(doc: Dict[str, Any]) -> Dict[str, Any]:
    unknown = set(doc) - {"name", "description", "needs", "metrics", "steps"}
    if unknown:
        raise ProfileError(f"unknown setting in the profile: {', '.join(sorted(map(str, unknown)))}")
    if not _NAME.fullmatch(str(doc.get("name", ""))):
        raise ProfileError("the profile needs a `name` of lower-case letters, digits, dots and dashes")
    needs = _needs(doc.get("needs"))
    if not isinstance(doc.get("metrics", False), bool):
        raise ProfileError("`metrics` is true or false")
    steps = []
    for raw in doc["steps"]:
        use = raw.get("use")
        if use not in DEFAULTS:
            raise ProfileError(f"unknown step {use!r}. Steps: {', '.join(DEFAULTS)}")
        extra = set(raw) - {"use"} - set(DEFAULTS[use]) - set(REQUIRED[use])
        if extra:
            raise ProfileError(f"unknown setting in the {use} step: {', '.join(sorted(map(str, extra)))}")
        for k in REQUIRED[use]:
            if not isinstance(raw.get(k), str) or not raw[k].strip():
                raise ProfileError(f"the {use} step needs `{k}`")
        s = {**copy.deepcopy(DEFAULTS[use]), **raw}
        {"diag": _diag, "vllm": _vllm, "shell": _shell, "burn": _burn, "system": _system, "security": lambda s: None, "nvbandwidth": _tool, "nccl": _tool, "cmax": _tool}[use](s)
        steps.append(s)
    if not steps:
        raise ProfileError("the profile has no steps")
    return {"name": doc["name"], "description": str(doc.get("description") or ""), "needs": needs, "metrics": doc.get("metrics", False), "steps": steps}


def _needs(needs: Any) -> Dict[str, int]:
    needs = needs or {}
    if not isinstance(needs, dict) or set(needs) - {"vram_gb", "disk_gb"}:
        raise ProfileError("`needs` takes vram_gb and disk_gb")
    for k, v in needs.items():
        _count("needs", k, v)
    return needs


def _system(s) -> None:
    for k in ("image", "cache"):
        if not isinstance(s[k], str) or not (_REF.fullmatch(s[k]) or (k == "cache" and re.fullmatch(r"/[A-Za-z0-9._/-]+", s[k]))):
            raise ProfileError(f"system.{k} is not usable: {s[k]!r}")
    _count("system", "seconds", s["seconds"])
    _count("system", "disk_gb", s["disk_gb"])
    if not isinstance(s["network"], bool):
        raise ProfileError("system.network is true or false")


def _diag(s) -> None:
    _count("diag", "level", s["level"])
    if s["level"] > 4:
        raise ProfileError("diag.level is 1 to 4")
    _count("diag", "timeout_min", s["timeout_min"])
    if not isinstance(s["image"], str) or not _REF.fullmatch(s["image"]):
        raise ProfileError(f"diag.image is not usable: {s['image']!r}")


def _tool(s) -> None:
    """The steps that run one official program: its image or version, and nccl's largest message."""
    if "image" in s and not (isinstance(s["image"], str) and _REF.fullmatch(s["image"])):
        raise ProfileError(f"{s['use']}.image is not usable: {s['image']!r}")
    if s["use"] == "nccl" and not re.fullmatch(r"[1-9][0-9]*[KMG]", str(s["max_bytes"])):
        raise ProfileError("nccl.max_bytes is a size such as 512M or 4G")
    if s["use"] == "cmax" and not re.fullmatch(r"[0-9]+(\.[0-9]+)+", str(s["version"])):
        raise ProfileError("cmax.version is a version of clustermax on PyPI, in quotes: \"0.3.0\"")


def _shell(s) -> None:
    if not _NAME.fullmatch(s["name"]):
        raise ProfileError("shell.name takes lower-case letters, digits, dots and dashes")
    _count("shell", "timeout_min", s["timeout_min"])


def _burn(s) -> None:
    if not _REF.fullmatch(s["image"]):
        raise ProfileError(f"burn.image is not usable: {s['image']!r}")
    _count("burn", "minutes", s["minutes"])
    if isinstance(s["memory"], bool) or not isinstance(s["memory"], (int, float)) or not 0 < s["memory"] <= 0.95:
        raise ProfileError("burn.memory is the share of GPU memory to fill, above 0 and up to 0.95")


def _vllm(s) -> None:
    if s["client"] not in CLIENTS:
        raise ProfileError("vllm.client is vllm, aiperf or both")
    for k in ("image", "aiperf_image", "model", "cache"):
        if not isinstance(s[k], str) or not (_REF.fullmatch(s[k]) or (k == "cache" and re.fullmatch(r"/[A-Za-z0-9._/-]+", s[k]))):
            raise ProfileError(f"vllm.{k} is not usable: {s[k]!r}")
    s["revision"], s["needs"] = str(s["revision"] or ""), _needs(s["needs"])
    if not isinstance(s["cost"], bool):
        raise ProfileError("vllm.cost is true or false")
    if s["on_failure"] not in ("stop", "continue"):
        raise ProfileError("vllm.on_failure is stop or continue")
    if s["revision"] and not _REF.fullmatch(s["revision"]):
        raise ProfileError(f"vllm.revision is not usable: {s['revision']!r}")
    if s["gpus"] != "all":
        _count("vllm", "gpus", s["gpus"])
    for k in ("repeats", "requests_per_user", "min_requests", "start_timeout_min"):
        _count("vllm", k, s[k])
    good = s["goodput"] = s["goodput"] or {}
    if not isinstance(good, dict) or good and (set(good) != {"ttft_ms", "tpot_ms"} or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in good.values())):
        raise ProfileError("vllm.goodput takes ttft_ms and tpot_ms, the slowest answer that still counts as good")
    if good and s["client"] == "vllm":
        raise ProfileError("vllm.goodput is measured by AIPerf: set client to aiperf or both")
    for k in ("warmups", "warmups_per_user", "seed"):
        _count("vllm", k, s[k], 0)
    s["args"] = s["args"] or {}
    if not isinstance(s["args"], dict):
        raise ProfileError("vllm.args is a list of flag: value pairs, e.g. {max-model-len: 8192}")
    for k in s["args"]:
        if not re.fullmatch(r"[a-z][a-z0-9._-]*", str(k)):
            raise ProfileError(f"vllm.args: {k!r} is not a flag name (write it without the dashes)")
        if k.replace("_", "-") in OWN_FLAGS:
            raise ProfileError(f"vllm.args: {k} is set by the bench itself")
    if not isinstance(s["concurrency"], list) or not s["concurrency"]:
        raise ProfileError("vllm.concurrency is a list, e.g. [1, 8, 32]")
    for c in s["concurrency"]:
        _count("vllm", "concurrency", c)
    if not isinstance(s["workloads"], list) or not s["workloads"]:
        raise ProfileError("vllm.workloads is a list of {name, input_tokens, output_tokens}")
    for w in s["workloads"]:
        if not isinstance(w, dict) or set(w) != {"name", "input_tokens", "output_tokens"} or not _NAME.fullmatch(str(w["name"])):
            raise ProfileError("every vllm workload needs name, input_tokens and output_tokens")
        _count("vllm.workloads", "input_tokens", w["input_tokens"])
        _count("vllm.workloads", "output_tokens", w["output_tokens"], 2)      # with one token there is no time per output token
        limit = s["args"].get("max-model-len")
        if isinstance(limit, int) and w["input_tokens"] + w["output_tokens"] > limit:
            raise ProfileError(f"workload {w['name']} is longer than max-model-len {limit}")
    if len({w["name"] for w in s["workloads"]}) != len(s["workloads"]):
        raise ProfileError("two vllm workloads have the same name")


def for_cuda12(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The same profile for a driver that cannot run CUDA 13. An image you chose yourself stays."""
    return {**doc, "steps": [{**s, "image": VLLM_CUDA12} if s.get("image") == VLLM_IMAGE else s for s in doc["steps"]]}


def fingerprint(doc: Dict[str, Any]) -> str:
    """Two results with the same fingerprint ran the same test, whatever the profile was called. Where files are cached and what is skipped does not matter."""
    steps = [{k: v for k, v in s.items() if k not in ("cache", "start_timeout_min", "timeout_min", "needs", "cost", "on_failure") and not (k == "aiperf_image" and s["client"] == "vllm")} for s in doc["steps"]]
    steps = [{k: v for k, v in s.items() if v or k not in ("warmups_per_user", "goodput")} for s in steps]      # settings that came later: unused, they change nothing
    steps = [{**s, "version": SYSTEM_VERSION} if s["use"] == "system" else s for s in steps]
    return hashlib.sha256(json.dumps(steps, sort_keys=True).encode()).hexdigest()[:12]
