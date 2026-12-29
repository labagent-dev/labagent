"""`labagent host check`. The real collect.sh is run by bash against a made-up Linux machine (a folder for /sys, /proc and /etc, and stub commands),
through the same runner interface ssh uses. Nothing here logs in anywhere."""
import json
import os
import shutil
import subprocess

import pytest

from labagent import cli, instances
from labagent.engine import save_state
from labagent.host import check
from labagent.host import cli as host_cli

pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
TOOLS = ("bash", "sed", "awk", "grep", "cat", "head", "tail", "tr", "uname", "getconf", "readlink")
OPEN = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {v}  Release Build  (builder)"
PROPRIETARY = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  {v}  Mon Sep  1 00:00:00 UTC 2025"


class Machine:
    """A healthy 8 x H200 server. Each test breaks one thing."""

    def __init__(self, tmp, shared):
        self.root, self.bin, self.bodies, self.shared = tmp / "root", tmp / "bin", tmp / "bodies", shared
        self.bin.mkdir()
        self.bodies.mkdir()
        for t in TOOLS:
            os.symlink(shutil.which(t), self.bin / t)
        self.gpus, self.device, self.name, self.driver, self.version = 8, "2335", "NVIDIA H200", "580.95.05", OPEN
        self.pci_gpus, self.switches, self.smi_gpus = None, 4, None
        self.links, self.link_lines, self.state, self.status = 18, None, "Completed", "Success"
        self.fm, self.fm_version, self.dmesg, self.root_ok = "active", None, "", True
        self.docker, self.runtimes, self.toolkit, self.free_kb = "28.1.1", "io.containerd.runc.v2 nvidia runc", "1.20.3", 2_000_000_000
        self.row = "{i}, {name}, {driver}, 143771, 1, Enabled, 0, Disabled, 16, 16"
        self.smi, self.speed, self.files, self.calls = True, None, {}, []

    def _w(self, path, text):
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def stub(self, name, body):
        (self.bodies / name).write_text(body)
        if not (self.bin / name).exists():
            os.symlink(self.shared, self.bin / name)

    def build(self):
        self._w("etc/os-release", 'NAME="Ubuntu"\nVERSION_ID="24.04"\nID=ubuntu\nID_LIKE=debian\n')
        self._w("proc/meminfo", "MemTotal:       1056000000 kB\nMemFree: 1 kB\n")
        n = self.gpus if self.pci_gpus is None else self.pci_gpus
        for i in range(n + self.switches):
            gpu = i < n
            d = f"sys/bus/pci/devices/0000:{i:02x}:00.0"
            self._w(d + "/vendor", "0x10de\n")
            self._w(d + "/device", f"0x{self.device}\n" if gpu else "0x22a3\n")
            self._w(d + "/class", "0x030200\n" if gpu else "0x068000\n")
        self._w("sys/bus/pci/devices/0000:ff:00.0/vendor", "0x8086\n")
        if self.driver:
            self._w("sys/module/nvidia/x", "")
            self._w("proc/driver/nvidia/version", self.version.format(v=self.driver) + "\nGCC version: 13\n")
        for path, text in self.files.items():
            self._w(path, text)
        if self.driver and self.smi:
            shown = self.gpus if self.smi_gpus is None else self.smi_gpus
            rows = "\n".join(self.row.format(i=i, name=self.name, driver=self.driver) for i in range(shown))
            links = "\n".join(f"GPU {i}: {self.name} (UUID: GPU-secret-{i})\n" + "\n".join(
                self.link_lines or [f"\t Link {k}: 26.562 GB/s" for k in range(self.links)]) for i in range(shown))
            fabric = f"GPU 0\n    Fabric\n        State                             : {self.state}\n        Status                            : {self.status}\n    Processes : None"
            self.stub("nvidia-smi", f"""case "$*" in
  *--query-gpu*) {"cat <<'X'" if shown else "echo 'No devices were found'; exit 6 <<'X'"}
{rows}
X
  ;;
  -q) cat <<'X'
{fabric}
X
  ;;
  nvlink*) cat <<'X'
{links}
X
  ;;
esac""")
        self.stub("id", "echo 1000")
        if self.root_ok:
            self.stub("sudo", 'shift; ROOT=1 "$@"')
        self.stub("dmesg", f"[ -n \"$ROOT\" ] || exit 1\ncat <<'X'\n{self.dmesg}\nX")
        self.stub("systemctl", f"echo {self.fm}")
        if self.fm == "active":
            self.stub("nv-fabricmanager", f"echo 'Fabric Manager version is : {self.fm_version or self.driver}'")
        if self.docker:
            self.stub("docker", f"echo '{self.docker} {self.runtimes}'" if self.docker != "down" else "echo 'Cannot connect' >&2; exit 1")
        if self.toolkit:
            self.stub("nvidia-ctk", f"echo 'NVIDIA Container Toolkit CLI version {self.toolkit}'")
        self.stub("df", f"echo 'Filesystem Type 1024-blocks Used Available Capacity Mounted on'\necho '/dev/sda1 ext4 9 9 50000000 50% /'\n"
                        f"echo '/dev/nvme0n1 xfs 9 9 {self.free_kb} 1% /mnt/data disk'\necho '/dev/sda2 vfat 9 9 9000000000 1% /boot/efi'")
        if self.speed:
            self.stub("curl", f"echo '{self.speed}'; exit 28")

    def ssh(self, *a):
        machine = self
        machine.calls.append(a)

        class Runner:
            def run(self, command, stdin=None, timeout=900):
                env = {"PATH": str(machine.bin), "HOST_ROOT": str(machine.root), "BODIES": str(machine.bodies)}
                r = subprocess.run([shutil.which("bash"), "-c", command], input=stdin, capture_output=True, text=True, env=env, timeout=60)
                return r.returncode, "Welcome to Ubuntu!\n" + r.stdout, r.stderr
        return Runner()


@pytest.fixture(scope="session")
def shared_stub(tmp_path_factory):
    """One executable behind every stub command: macOS inspects each new executable the first time it runs, which made these tests slow."""
    p = tmp_path_factory.mktemp("stub") / "stub"
    p.write_text("#!" + shutil.which("bash") + '\n. "$BODIES/${0##*/}"\n')
    p.chmod(0o755)
    return p


@pytest.fixture
def m(tmp_path, monkeypatch, shared_stub):
    monkeypatch.setenv("LABAGENT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LABAGENT_SSH_KEY_FILE", raising=False)
    return Machine(tmp_path, shared_stub)


def run(m, *flags):
    m.build()
    args = cli.parser().parse_args(["host", "check", "ubuntu@192.0.2.1", *flags])
    doc = check.evaluate(check.parse(host_cli.collect(args.target, speed=args.speed, ssh=m.ssh)), args.min_disk)
    return doc, {c["id"]: c for c in doc["checks"]}


def bad(by):
    return {k: c["status"] for k, c in by.items() if c["status"] not in ("ok", "skip")}


def test_a_healthy_h200_server_is_ready_with_every_check_ok(m):
    doc, by = run(m)
    assert doc["ready"] and {c["status"] for c in by.values()} == {"ok"}, by
    assert "8 x NVIDIA H200, 140 GB each" in by["gpus"]["summary"] and "open kernel module" in by["driver"]["summary"]
    assert by["nvlink"]["summary"] == "18 links up on each GPU" and by["disk"]["summary"].endswith("on /mnt/data disk")
    assert doc["facts"]["memory_gb"] == 1007 and doc["facts"]["nvswitches"] == 4


def test_plain_ubuntu_names_the_gpu_and_says_what_is_missing(m):
    m.driver, m.docker, m.toolkit, m.fm = "", "", "", "inactive"
    m.files["sys/module/nouveau/x"] = ""
    doc, by = run(m)
    assert not doc["ready"] and bad(by) == {"gpus": "fail", "driver": "fail", "docker": "fail"}
    assert "8 x H200" in by["gpus"]["summary"] and "no NVIDIA driver is installed (the nouveau" in by["driver"]["summary"]
    assert by["fabric"]["status"] == by["nvlink"]["status"] == "skip"


def test_a_b200_with_the_proprietary_module_is_diagnosed(m):
    """lspci shows 8 GPUs, nvidia-smi says "No devices were found"."""
    m.device, m.version, m.smi_gpus, m.switches = "2901", PROPRIETARY, 0, 0
    _, by = run(m)
    assert "8 x B200" in by["gpus"]["summary"] and "only with the open one" in by["driver"]["summary"] and "580.95.05" in by["driver"]["summary"]


def test_the_same_failure_with_the_open_module_does_not_blame_the_module(m):
    m.device, m.smi_gpus = "2901", 0
    _, by = run(m)
    assert by["driver"]["status"] == "fail" and "No devices were found" in by["driver"]["summary"] and "open one" not in by["driver"]["summary"]


def test_an_h200_may_use_the_proprietary_module(m):
    m.version = PROPRIETARY
    doc, by = run(m)
    assert doc["ready"] and doc["facts"]["kernel_module"] == "proprietary"


@pytest.mark.parametrize("change,cid,status,words", [
    (dict(smi_gpus=7), "gpus", "fail", "8 GPUs, but nvidia-smi shows 7"),
    (dict(gpus=0, switches=0, driver=""), "gpus", "fail", "no NVIDIA GPU"),
    (dict(driver="515.86.01"), "driver", "warn", "older than R525"),
    (dict(state="In Progress", status="N/A"), "fabric", "fail", "In Progress"),
    (dict(state="Completed", status="Failure"), "fabric", "fail", "Failure"),
    (dict(state="N/A", status="N/A", fm="inactive"), "fabric", "fail", "4 NVSwitches"),
    (dict(state="N/A", status="N/A"), "fabric", "ok", "Fabric Manager 580.95.05 is running"),
    (dict(fm_version="580.82.07"), "fabric", "fail", "does not match driver"),
    (dict(fm_version="2.0.1", driver="620.85.02"), "fabric", "ok", "every GPU"),
    (dict(link_lines=["\t Link 0: 26.562 GB/s", "\t Link 1: <inactive>"]), "nvlink", "fail", "8 inactive"),
    (dict(dmesg="[1.0] NVRM: Xid (PCI:0000:01:00): 79, pid=1, GPU has fallen off the bus."), "xid", "warn", "Xid 79"),
    (dict(root_ok=False), "xid", "unknown", "cannot read"),
    (dict(docker=""), "docker", "fail", "not installed"),
    (dict(docker="down"), "docker", "fail", "does not answer"),
    (dict(toolkit=""), "docker", "fail", "Toolkit is not installed"),
    (dict(runtimes="runc"), "docker", "warn", "not registered"),
    (dict(free_kb=60_000_000), "disk", "warn", "less than the 100 GB"),
    (dict(row="{i}, {name}, {driver}, 143771, 1, Enabled, 3, Disabled, 16, 16"), "gpu-health", "fail", "uncorrected"),
    (dict(row="{i}, {name}, {driver}, 143771, 90000, Enabled, 0, Disabled, 16, 16"), "gpu-health", "warn", "already in use"),
    (dict(row="{i}, {name}, {driver}, 143771, 1, Enabled, 0, Enabled, 16, 16"), "gpu-health", "warn", "MIG is on"),
    (dict(row="{i}, {name}, {driver}, 143771, 1, Disabled, [N/A], Disabled, 8, 16"), "gpu-health", "warn", "narrow PCIe"),
    (dict(files={"var/run/reboot-required": ""}), "system", "warn", "reboot is pending"),
])
def test_one_broken_thing_changes_one_check(m, change, cid, status, words):
    for k, v in change.items():
        setattr(m, k, v)
    doc, by = run(m)
    assert by[cid]["status"] == status and words in by[cid]["summary"], by[cid]
    assert doc["ready"] == (status != "fail")
    if change.keys() != {"gpus", "switches", "driver"}:
        assert set(bad(by)) <= {cid}, by


def test_pcie_cards_without_a_bridge_are_not_a_fault(m):
    m.gpus, m.device, m.name, m.switches, m.state, m.status, m.fm = 2, "2331", "NVIDIA H100 PCIe", 0, "N/A", "N/A", "inactive"
    m.link_lines = ["\t Link 0: <inactive>", "\t Link 1: <inactive>"]
    doc, by = run(m)
    assert doc["ready"] and by["nvlink"]["status"] == "skip" and by["fabric"]["status"] == "skip" and not bad(by)


def test_a_pod_sees_the_hosts_pci_bus_but_only_its_own_gpu(m):
    m.pci_gpus, m.gpus, m.docker, m.toolkit, m.fm = 8, 1, "", "", "inactive"
    m.files[".dockerenv"] = ""
    doc, by = run(m)
    assert doc["ready"] and not bad(by) and by["docker"]["status"] == "skip" and "inside a container" in by["system"]["summary"]


def test_docker_that_needs_sudo_is_found(m):
    m.build()
    m.stub("docker", "[ -n \"$ROOT\" ] || exit 1\necho '28.1.1 nvidia runc'")
    by = {c["id"]: c for c in check.evaluate(check.parse(host_cli.collect("u@192.0.2.1", ssh=m.ssh)))["checks"]}
    assert by["docker"]["status"] == "ok" and "needs sudo" in by["docker"]["summary"]


def test_speed_runs_only_when_asked(m):
    m.speed = "200 960000000 120000000"
    assert "download" not in run(m)[1]
    doc = check.evaluate(check.parse(host_cli.collect("u@192.0.2.1", speed=True, ssh=m.ssh)))
    by = {c["id"]: c for c in doc["checks"]}
    assert by["download"]["status"] == "ok" and "120 MB/s" in by["download"]["summary"] and "14 min" in by["download"]["summary"]
    m.stub("curl", "echo '000 0 0'; exit 6")
    by = {c["id"]: c for c in check.evaluate(check.parse(host_cli.collect("u@192.0.2.1", speed=True, ssh=m.ssh)))["checks"]}
    assert by["download"]["status"] == "unknown"


def test_a_cut_off_run_is_an_error_not_a_pass():
    with pytest.raises(check.CollectError, match="reading 'smi'"):
        check.parse("@@ os\nid=ubuntu\n@@rc 0\n@@ smi\n0, NVIDIA")


def test_the_script_only_reads():
    code = "\n".join(l for l in check.script().splitlines() if not l.lstrip().startswith("#"))
    for word in ("apt", "docker run", "docker pull", "modprobe", "systemctl start", "systemctl enable", "tee ", "rm ", "mkdir", "nvidia-smi -r", "configure"):
        assert word not in code, word
    assert not [l for l in code.splitlines() if ">" in l.replace("2>/dev/null", "").replace(">/dev/null", "").replace("2>&1", "")], "writes to a file"


# ---- the command ----

def call(m, monkeypatch, *argv):
    from labagent.kinds import remote
    monkeypatch.setattr(remote, "SshRunner", m.ssh)
    return cli.main(["host", "check", *argv])


def test_the_text_the_json_and_the_exit_codes(m, monkeypatch, capsys, tmp_path):
    m.build()
    out = tmp_path / "r.json"
    assert call(m, monkeypatch, "ubuntu@192.0.2.1", "--output", str(out)) == 0
    text = capsys.readouterr().out
    assert "ubuntu@192.0.2.1" in text and text.rstrip().endswith("Ready")
    doc = json.loads(out.read_text())
    assert doc["ready"] is True and doc["command"] == "host check" and out.stat().st_mode & 0o777 == 0o600
    assert "GPU-secret" not in out.read_text() and "192.0.2.1" not in json.dumps(doc["facts"])
    m.stub("docker", "exit 1")
    assert call(m, monkeypatch, "ubuntu@192.0.2.1", "--json") == 1
    assert json.loads(capsys.readouterr().out)["ready"] is False
    assert call(m, monkeypatch, "ubuntu@192.0.2.1") == 1
    text = capsys.readouterr().out
    assert "Not ready: 1 to fix" in text and "fix: sudo systemctl start docker" in text


@pytest.mark.parametrize("target", ["-oProxyCommand=x@h", "ubuntu@-oProxyCommand=x", "ubuntu@h;id", "@h", "a b@h", "nosuch"])
def test_a_bad_target_is_refused_before_ssh(m, monkeypatch, capsys, target):
    assert call(m, monkeypatch, "--", target) == 2
    assert m.calls == [] and "error:" in capsys.readouterr().err


def test_an_instance_name_uses_its_saved_address(m, monkeypatch, capsys):
    m.build()
    instances.record("demo", "vm", "gpu-notebooks", {"cloud": "shadeform"})
    assert call(m, monkeypatch, "demo") == 2 and "no ssh address" in capsys.readouterr().err
    save_state("gpu-notebooks", "demo", {"ip": "192.0.2.7", "ssh_user": "shadeform", "ssh_port": 2222, "host_id": "h1"})
    assert call(m, monkeypatch, "demo") == 0
    assert m.calls[-1][:4] == ("192.0.2.7", "shadeform", 2222, None) and m.calls[-1][4].endswith("demo-h1.known_hosts")


def test_keys_are_tried_in_order_and_only_after_a_refusal(m, monkeypatch, capsys, tmp_path):
    from labagent.compute.keys import default_key_file
    own = default_key_file()
    os.makedirs(os.path.dirname(own))
    open(own, "w").close()
    tried = []

    def refusing(message):
        class Ssh:
            def __init__(self, host, user, port, key, known):
                tried.append(key)

            def run(self, *a, **k):
                return 255, "", message
        return Ssh
    with pytest.raises(host_cli.HostError, match="Permission denied.*ssh-key add --to u@192.0.2.1"):
        host_cli.collect("u@192.0.2.1", ssh=refusing("banner\nu@192.0.2.1: Permission denied (publickey)."))
    assert tried == [own, None]
    tried.clear()
    with pytest.raises(host_cli.HostError, match="timed out"):
        host_cli.collect("u@192.0.2.1", ssh=refusing("connect to host 192.0.2.1 port 22: Operation timed out"))
    assert tried == [own]
    assert call(m, monkeypatch, "u@192.0.2.1", "--key", str(tmp_path / "none")) == 2 and "no key file" in capsys.readouterr().err


def test_a_driver_that_runs_cuda_12_is_fine(m):
    m.driver = "570.195.03"
    doc, by = run(m)
    assert doc["ready"] and by["driver"]["status"] == "ok" and "CUDA 13 needs R580" in by["driver"]["summary"]
