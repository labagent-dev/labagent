"""Is this machine ready to benchmark? Turns the facts collect.sh printed into a list of checks. No I/O here, so every rule is easy to test.

A check is `ok`, `warn` (it works, but numbers may mislead), `fail` (fix it first), `unknown` (could not be read: never reported as ok) or
`skip` (does not apply to this machine). Any `fail` means the machine is not ready.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CUDA13_BRANCH = 580             # every CUDA 13 build runs from this driver branch on, and every CUDA 12 build from the next line's
MIN_BRANCH = 525                # (docs.nvidia.com/deploy/cuda-compatibility, minor version compatibility, read 2026-12-29)
STANDALONE_FM = 620             # from this driver branch on, Fabric Manager has its own version number
MIN_DISK_GB = 100
DRIVER_DOCS = "https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/"
FABRIC_DOCS = "https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/"
TOOLKIT_DOCS = "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"

# PCI device ids, from the table in github.com/NVIDIA/open-gpu-kernel-modules (read 2026-12-28). They name a GPU whose driver does not work.
NAMES = {"2901": "B200", "2909": "B200", "3182": "B300", "2941": "GB200", "31c2": "GB300", "31c3": "GB300", "2342": "GH200", "2348": "GH200",
         "2335": "H200", "233b": "H200 NVL", "2330": "H100 SXM", "2331": "H100 PCIe", "2321": "H100 NVL", "20b2": "A100 SXM 80GB",
         "20b0": "A100 SXM 40GB", "20b5": "A100 PCIe 80GB", "2b85": "RTX 5090"}
BLACKWELL = ("29", "2b", "2c", "2d", "2e", "2f", "31")          # the first two digits of every Blackwell id in that table
GRACE_HOPPER = ("2342", "2348")
NVLINK5_HGX = ("2901", "2909", "3182")                          # B200 and B300: Fabric Manager also needs the NVLink 5 packages


class CollectError(ValueError):
    """The collector's output is not complete, so nothing can be concluded from it."""


def script() -> str:
    return Path(__file__).with_name("collect.sh").read_text(encoding="utf-8")


def parse(text: str) -> Dict[str, Tuple[int, str]]:
    """{section: (exit code, text)}. A login banner before the first section is ignored."""
    out: Dict[str, Tuple[int, str]] = {}
    name, body = None, []                                       # type: Optional[str], List[str]
    for line in text.splitlines():
        if line == "@@ done":
            return out
        if name is None and line.startswith("@@ "):
            name, body = line[3:].strip(), []
        elif name is not None and re.fullmatch(r"@@rc \d+", line):
            out[name] = (int(line[5:]), "\n".join(body).strip("\n"))
            name = None
        elif name is not None:
            body.append(line)
    raise CollectError("the check was cut short on the machine" + (f" while reading '{name}'" if name else ""))


def _kv(text: str) -> Dict[str, str]:
    return dict(l.split("=", 1) for l in text.splitlines() if "=" in l)     # type: ignore[misc]


def _int(text: Any) -> Optional[int]:
    m = re.match(r"\s*(\d+)", str(text))
    return int(m.group(1)) if m else None


def _branch(version: str) -> Optional[int]:
    return _int(version.split(".")[0]) if version else None


def _last(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-1][:200] if lines else "no output"


def facts_of(sections: Dict[str, Tuple[int, str]]) -> Dict[str, Any]:
    """The machine as plain data. No serial numbers, UUIDs or addresses, so it can be published with a result."""
    get = lambda n: sections.get(n, (127, ""))                  # noqa: E731
    o, m, fs = _kv(get("os")[1]), _kv(get("module")[1]), _kv(get("fabric_service")[1])
    pci = []
    for line in get("pci")[1].splitlines():
        w = line.split()
        if len(w) == 4:
            pci.append({"device": w[1].lower().replace("0x", ""), "class": w[2].lower().replace("0x", ""), "driver": w[3]})
    smi_rc, smi_text = get("smi")
    gpus = []
    for line in smi_text.splitlines() if smi_rc == 0 else []:
        w = [x.strip() for x in line.split(",")]
        if len(w) >= 10 and w[0].isdigit():
            gpus.append({"index": int(w[0]), "name": w[1], "driver": w[2], "memory_mib": _int(w[3]), "used_mib": _int(w[4]), "ecc": w[5],
                         "ecc_errors": _int(w[6]), "mig": w[7], "pcie_width": _int(w[8]), "pcie_width_max": _int(w[9])})
            if len(w) >= 12:
                gpus[-1].update(power_limit_w=_int(w[10].split(".")[0]), ecc_corrected=_int(w[11]))
    replays = get("replays")[1].split()
    if len(replays) == len(gpus):
        for g, n in zip(gpus, replays):
            g["pcie_replays"] = _int(n)
    version = m.get("version", "")
    licence = m.get("license", "")
    flavour = ("open" if "Open Kernel Module" in version else "proprietary") if version else ("open" if "GPL" in licence else "proprietary" if licence else "")
    found = re.search(r"\s(\d+\.\d+(?:\.\d+)?)\s", version + " ")
    d_rc, d_text = get("docker")
    d = _kv(d_text)
    info = d.get("info", "").split()
    t = re.search(r"\d+\.\d+\.\d+", get("toolkit")[1])
    return {
        "os": o.get("id", ""), "os_version": o.get("version", ""), "kernel": o.get("kernel", ""), "arch": o.get("arch", ""),
        "cpus": _int(o.get("cpus", "")), "memory_gb": round((_int(o.get("mem_kb", "")) or 0) / 1024 ** 2), "container": o.get("container") == "yes",
        "reboot_required": o.get("reboot") == "yes",
        "pci_gpus": [p for p in pci if p["class"].startswith("03")], "nvswitches": sum(p["class"].startswith("0680") for p in pci),
        "driver": gpus[0]["driver"] if gpus else (found.group(1) if found else ""), "kernel_module": flavour,
        "module_loaded": m.get("loaded") == "yes", "nouveau": m.get("nouveau") == "yes", "secure_boot": "enabled" in m.get("secureboot", "").lower(),
        "gpus": gpus, "fabric_manager": {"service": fs.get("active", ""), "version": fs.get("version", "")},
        "docker": {"version": info[0] if info else "", "nvidia_runtime": "nvidia" in info[1:], "access": d.get("access", "")} if d_rc == 0 else None,
        "container_toolkit": t.group(0) if t else "",
    }


def _pci_name(device: str) -> str:
    return NAMES.get(device, f"PCI device {device}")


def _needs_open(device: str) -> bool:
    return device.startswith(BLACKWELL) or device in GRACE_HOPPER


def evaluate(sections: Dict[str, Tuple[int, str]], min_disk_gb: int = MIN_DISK_GB) -> Dict[str, Any]:
    f = facts_of(sections)
    checks: List[Dict[str, str]] = []

    def add(cid: str, status: str, summary: str, fix: str = "") -> None:
        checks.append({"id": cid, "status": status, "summary": summary, **({"fix": fix} if fix else {})})

    _system(f, add)
    _pci_and_driver(f, sections, add)
    if f["gpus"]:
        _gpus(f, add)
        _fabric(f, sections, add)
        _nvlink(f, sections, any(c["id"] == "fabric" and c["status"] == "ok" for c in checks), add)
    else:
        for cid in ("gpu-health", "fabric", "nvlink"):
            add(cid, "skip", "needs a working driver first")
    _xid(sections, add)
    _docker(f, sections, add)
    _disk(f, sections, min_disk_gb, add)
    if "speed" in sections:
        _speed(f, sections, add)
    return {"ready": not any(c["status"] == "fail" for c in checks), "checks": checks, "facts": f}


def _system(f, add) -> None:
    name = f"{f['os'] or 'unknown OS'} {f['os_version']}".strip()
    text = f"{name}, kernel {f['kernel']}, {f['cpus'] or '?'} CPUs, {f['memory_gb']} GB RAM" + (", inside a container" if f["container"] else "")
    if f["reboot_required"]:
        add("system", "warn", text + ". A reboot is pending, so the running kernel or driver may not be the installed one", "sudo reboot")
    else:
        add("system", "ok", text)


def _pci_and_driver(f, sections, add) -> None:
    pci, gpus, inside = f["pci_gpus"], f["gpus"], f["container"]
    seen = ", ".join(f"{sum(p['device'] == d for p in pci)} x {_pci_name(d)}" for d in sorted({p["device"] for p in pci}))
    needs_open = any(_needs_open(p["device"]) for p in pci)
    rc, text = sections.get("smi", (127, ""))
    install = f"Install the open driver: {DRIVER_DOCS}" if not inside else "A container uses its host's driver: ask the cloud"
    if not pci and not gpus:
        add("gpus", "fail", "no NVIDIA GPU on the PCI bus", "Ask the cloud: no driver can fix a GPU the machine does not have")
        add("driver", "skip", "no GPU to drive")
        return
    if not gpus:
        add("gpus", "fail", f"the PCI bus has {seen}, but nvidia-smi shows none")
        if needs_open and f["kernel_module"] == "proprietary":
            add("driver", "fail", f"{f['driver'] or 'the'} driver has the proprietary kernel module, and this GPU works only with the open one", install)
        elif rc == 127 and not f["module_loaded"]:
            add("driver", "fail", "no NVIDIA driver is installed" + (" (the nouveau driver is loaded)" if f["nouveau"] else ""), install)
        elif rc in (124, 137):
            add("driver", "fail", "nvidia-smi did not answer within 60 seconds", "Look at the kernel log: sudo dmesg | grep NVRM")
        elif not f["module_loaded"]:
            why = " Secure Boot is on, which blocks an unsigned module." if f["secure_boot"] else " nouveau is loaded in its place." if f["nouveau"] else ""
            add("driver", "fail", f"the NVIDIA kernel module is not loaded.{why} nvidia-smi said: {_last(text)}", "sudo modprobe nvidia, then sudo dmesg | tail")
        else:
            add("driver", "fail", f"driver {f['driver'] or '(version unknown)'} is loaded but finds no usable GPU. nvidia-smi said: {_last(text)}",
                "Look at the kernel log: sudo dmesg | grep NVRM")
        return
    names = sorted({g["name"] for g in gpus})
    count = f"{len(gpus)} x {names[0]}" if len(names) == 1 else ", ".join(names)
    if not inside and pci and len(pci) != len(gpus):             # a container sees the host's whole PCI bus but only its own GPUs
        add("gpus", "fail", f"the PCI bus has {len(pci)} GPUs, but nvidia-smi shows {len(gpus)}", "Look at the kernel log: sudo dmesg | grep NVRM")
    elif len(names) > 1:
        add("gpus", "warn", f"different GPU models in one machine: {count}")
    else:
        add("gpus", "ok", f"{count}, {round((gpus[0]['memory_mib'] or 0) / 1024)} GB each")
    branch, kind = _branch(f["driver"]), f"{f['kernel_module']} kernel module" if f["kernel_module"] else "kernel module type unknown"
    if branch is not None and branch < MIN_BRANCH:
        add("driver", "warn", f"driver {f['driver']} ({kind}) is older than R{MIN_BRANCH}, too old for CUDA 12 containers",
            install)
    else:
        add("driver", "ok", f"driver {f['driver']}, {kind}" + (f". Runs CUDA 12 containers, CUDA 13 needs R{CUDA13_BRANCH}" if branch is not None and branch < CUDA13_BRANCH else ""))


def _gpus(f, add) -> None:
    gpus = f["gpus"]
    pick = lambda test: ", ".join(str(g["index"]) for g in gpus if test(g))      # noqa: E731
    errors = pick(lambda g: g["ecc_errors"])
    if errors:
        add("gpu-health", "fail", f"uncorrected memory errors on GPU {errors} since the driver loaded", "Reset the GPU or reboot. If they come back, ask for another machine")
        return
    notes = []
    for test, text in ((lambda g: (g["used_mib"] or 0) > 1024, "memory already in use on GPU {}, so something else is running"),
                       (lambda g: g["mig"] == "Enabled", "MIG is on for GPU {}, so a job sees a slice, not the whole GPU"),
                       (lambda g: g["ecc"] == "Disabled", "ECC is off on GPU {}, so compare only with results that also have it off"),
                       (lambda g: g["pcie_width"] and g["pcie_width_max"] and g["pcie_width"] < g["pcie_width_max"], "narrow PCIe link on GPU {}")):
        hit = pick(test)
        if hit:
            notes.append(text.format(hit))
    if notes:
        add("gpu-health", "warn", ". ".join(notes))
    elif all(g["ecc_errors"] is None for g in gpus):
        add("gpu-health", "ok", "idle, full PCIe width (this GPU reports no ECC counters)")
    else:
        add("gpu-health", "ok", "idle, no uncorrected memory errors, full PCIe width")


def _fabric(f, sections, add) -> None:
    """The GPU's own report (Fabric State) decides, because in a VM the fabric may be run by the host. The service is the fallback (A100 has no state)."""
    states = re.findall(r"State\s*:\s*(.+)", sections.get("fabric_state", (127, ""))[1])
    status = re.findall(r"Status\s*:\s*(.+)", sections.get("fabric_state", (127, ""))[1])
    known = [s.strip() for s in states if s.strip().upper() not in ("N/A", "[N/A]", "NOT SUPPORTED")]
    bad = [s.strip() for s in status if s.strip().upper() not in ("N/A", "[N/A]", "SUCCESS", "NOT SUPPORTED")]
    fm = f["fabric_manager"]
    five = any(p["device"] in NVLINK5_HGX for p in f["pci_gpus"])
    fix = f"Install Fabric Manager{' and the NVLink 5 packages' if five else ''} for this driver, then start nvidia-fabricmanager: {FABRIC_DOCS}"
    branch = _branch(f["driver"])
    if fm["service"] == "active" and fm["version"] and branch and branch < STANDALONE_FM and fm["version"] != f["driver"]:
        add("fabric", "fail", f"Fabric Manager {fm['version']} does not match driver {f['driver']}", fix)
    elif known and all(s == "Completed" for s in known) and not bad:
        add("fabric", "ok", "NVLink fabric is set up on every GPU")
    elif known:
        add("fabric", "fail", f"NVLink fabric is not ready (state {', '.join(sorted(set(known)))}{', status ' + ', '.join(sorted(set(bad))) if bad else ''}): CUDA will not start", fix)
    elif f["nvswitches"] and fm["service"] == "active":
        add("fabric", "ok", f"Fabric Manager {fm['version']} is running".replace("  ", " "))
    elif f["nvswitches"] and not f["container"]:
        add("fabric", "fail", f"this machine has {f['nvswitches']} NVSwitches, but Fabric Manager is not running", fix)
    elif len(f["gpus"]) >= 8 and five:
        add("fabric", "unknown", "nvidia-smi gives no fabric state, and this GPU model normally has one")
    else:
        add("fabric", "skip", "no NVSwitch fabric to set up")


def _nvlink(f, sections, fabric_ok: bool, add) -> None:
    rc, text = sections.get("nvlink", (127, ""))
    if len(f["gpus"]) < 2:
        add("nvlink", "skip", "one GPU")
        return
    # With NVSwitches every link must be up. PCIe cards joined by a bridge (or by nothing) leave some links inactive, and that is normal.
    switched = bool(f["nvswitches"] or fabric_ok or any(p["device"] in NVLINK5_HGX for p in f["pci_gpus"]))
    up: List[int] = []
    down = 0
    for line in text.splitlines():
        if re.match(r"GPU \d+:", line):
            up.append(0)
        elif up and re.search(r"Link \d+:", line):
            if "GB/s" in line:
                up[-1] += 1
            else:
                down += 1
    if rc != 0:
        add("nvlink", "unknown", f"nvidia-smi could not read the links: {_last(text)}")
    elif not switched and not any(up):
        add("nvlink", "skip", "no NVLink between these GPUs: traffic between them uses PCIe")
    elif not switched and len(set(up)) > 1:
        add("nvlink", "warn", f"links up per GPU: {', '.join(map(str, up))}, so some pairs of GPUs are faster than others")
    elif switched and (down or not any(up) or len(set(up)) > 1):
        add("nvlink", "fail", f"links up per GPU: {', '.join(map(str, up)) or 'none'}" + (f". {down} inactive" if down else ""), "Look at the kernel log: sudo dmesg | grep NVRM")
    else:
        add("nvlink", "ok", f"{up[0]} links up on each GPU")


def _xid(sections, add) -> None:
    rc, text = sections.get("xid", (126, ""))
    codes = sorted({int(c) for c in re.findall(r"Xid \([^)]*\):\s*(\d+)", text)})
    if rc != 0:
        add("xid", "unknown", "cannot read the kernel log (needs root or passwordless sudo)")
    elif codes:
        add("xid", "warn", f"GPU errors in the kernel log since boot: Xid {', '.join(map(str, codes))}", "What each code means: https://docs.nvidia.com/deploy/xid-errors/")
    else:
        add("xid", "ok", "no GPU errors in the kernel log since boot")


def _docker(f, sections, add) -> None:
    rc, d = sections.get("docker", (127, ""))[0], f["docker"]
    if f["container"]:
        add("docker", "skip", "this is a container: run the benchmark in it directly")
    elif rc == 127:
        add("docker", "fail", "Docker is not installed", "https://docs.docker.com/engine/install/ubuntu/")
    elif not d:
        add("docker", "fail", "Docker is installed but does not answer (not running, or this user may not use it)", "sudo systemctl start docker")
    elif not f["container_toolkit"]:
        add("docker", "fail", f"Docker {d['version']} is running, but the NVIDIA Container Toolkit is not installed, so containers get no GPU", TOOLKIT_DOCS)
    elif not d["nvidia_runtime"]:
        add("docker", "warn", f"Docker {d['version']} and Container Toolkit {f['container_toolkit']}, but the nvidia runtime is not registered",
            "sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker")
    else:
        add("docker", "ok", f"Docker {d['version']}, Container Toolkit {f['container_toolkit']}, nvidia runtime registered" +
            (" (this user needs sudo for docker)" if d["access"] == "root" else ""))


def _disk(f, sections, min_gb: int, add) -> None:
    best, where = -1, ""
    for line in sections.get("disk", (1, ""))[1].splitlines():
        m = re.match(r"\S+\s+(?:[a-z]\S*\s+)?\d+\s+\d+\s+(\d+)\s+\d+%\s+(/.*)$", line)
        if m and not m.group(2).startswith("/boot") and int(m.group(1)) > best:
            best, where = int(m.group(1)), m.group(2)
    if best < 0:
        add("disk", "unknown", "cannot read the free disk space")
        return
    gb = int(best * 1024 / 1e9)
    f["disk_free_gb"], f["disk_mount"] = gb, where
    add("disk", "ok" if gb >= min_gb else "warn", f"{gb} GB free on {where}" + ("" if gb >= min_gb else f", less than the {min_gb} GB asked for"))


def _speed(f, sections, add) -> None:
    rc, text = sections["speed"]
    w = text.split()
    size = float(w[1]) if len(w) == 3 and re.fullmatch(r"[\d.]+", w[1]) else 0
    if size < 1e6 or w[0] != "200":                             # curl ends with 28 when the 8 seconds are up: that is the normal case
        add("download", "unknown", "could not download from huggingface.co" + (" (curl is not installed)" if rc == 127 else ""))
        return
    mb = round(float(w[2]) / 1e6)
    f["download_mb_s"] = mb
    add("download", "ok" if mb >= 50 else "warn", f"{mb} MB/s from huggingface.co, one stream (100 GB takes about {max(1, round(1e5 / max(mb, 1) / 60))} min)")
