"""The security step. The real security.sh is run by bash on a made-up machine; the rules are also tried on hand-written facts. No network."""
import base64
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
from datetime import datetime, timezone

import pytest

from labagent.console import Console
from labagent.host import cli as host_cli
from labagent.host import check, report, security
from tests.test_host_bench import go, m, shared_stub  # noqa: F401  (fixtures)

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc)
MINE = "SHA256:mine"


def cve(name, abi, day, priority="critical", status="released"):
    return {"cve": name, "priority": priority, "kernels": {"linux-hwe-6.8": {"abi": abi, "status": status, "fixAvailability": {"available": f"2026-12-{day:02}T16:01:30.261471"}}}}


TABLE = {"refreshed": "2026-12-28T07:38:59Z", "gracePeriodDays": 3, "components": {
    "nvidiaDriver": {"branches": {"580": "580.196.11", "595": "595.112.13"}, "retiredBranches": {"570": 1}, "advisory": "https://nvidia.example.com"},
    "nvidiaContainerToolkit": {"minimum": "1.19.1"}, "docker": {"minimum": "29.10.2"},
    "runc": {"ladder": {"1.2": "1.2.8", "1.3": "1.3.6", "1.5": "1.5.0-rc.3"}}, "containerd": {"ladder": {"1.7": "1.7.36", "2.4": "2.4.2"}},
    "ubuntuJammy": {"kernelCves": {"a": cve("CVE-1", 163, 23), "b": cve("CVE-2", 170, 28), "c": cve("CVE-3", 140, 1), "d": cve("CVE-4", 160, 2, "high")}}}}
GOOD = {"os": "id=ubuntu\nversion=22.04\nkernel=6.8.0-163-generic\nkernel_source=linux-signed-hwe-6.8\nvirt=kvm", "versions": "driver=595.112.13\ntoolkit=1.20.0\ndocker=29.10.2\ncontainerd=2.4.2\nrunc=1.3.6",
        "updates": "list_age_days=0", "reboot": "flag=no\ninstalled=6.8.0-163-generic", "ports": "tcp LISTEN 0 128 0.0.0.0:22 0.0.0.0:* users:((\"sshd\",pid=1,fd=3))\ntcp LISTEN 0 9 127.0.0.1:631 0.0.0.0:*\nudp UNCONN 0 0 10.0.0.4%eth0:68 0.0.0.0:*",
        "firewall": "-P INPUT ACCEPT", "sshd": "port 22\npermitrootlogin prohibit-password\npasswordauthentication no\nkbdinteractiveauthentication no\nusepam yes",
        "accounts": "root 0 L /root\nubuntu 1000 L /home/ubuntu", "keys": "/home/ubuntu 256 SHA256:mine me (ED25519)", "leftovers": "", "docker_socket": "mode=660", "bmc": ""}


def found(table=TABLE, **change):
    parts = {k: (0, v) for k, v in {**GOOD, **change}.items() if v is not None}
    return {f["id"]: f for f in security.evaluate(parts, table, [MINE], NOW)}


def test_a_machine_in_order_has_no_findings():
    got = found()
    assert {f["status"] for f in got.values()} == {"ok"} and security.verdict(list(got.values())) == "no known problems found in these checks"


@pytest.mark.parametrize("change, name, status, why", [
    ({"versions": "driver=595.91.07"}, "driver", "note", "missing security fixes that are in 595.112.13"), ({"versions": "driver=570.9"}, "driver", "note", "no security fixes any more"),
    ({"versions": "driver=700.1"}, "driver", "unknown", "not in the version table"), ({"versions": "docker=29.9.3"}, "docker", "note", "29.10.2"),
    ({"versions": "docker=27.1\ndistro_docker.io=yes"}, "docker", "unknown", "distribution's own package"),
    ({"versions": "runc=1.2.7"}, "runc", "note", "1.2.8"), ({"versions": "runc=1.9.0"}, "runc", "unknown", "newer than the version table"), ({"versions": "runc=1.1.0"}, "runc", "fix", "CVE-2024-21626: a container can take over"),
    ({"versions": "runc=1.1.0\ndistro_runc=yes"}, "runc", "unknown", "distribution's own package"),
    ({"versions": "toolkit=1.17.7"}, "toolkit", "fix", "CVE-2025-23266"), ({"versions": "toolkit=1.17.8"}, "toolkit", "note", "1.19.1"),
    ({"os": GOOD["os"].replace("-163-", "-149-")}, "kernel", "note", "2 problems rated high or critical by Ubuntu, 1 of them critical (CVE-1). The first of these fixes came out on 2026-12-02"),
    ({"os": GOOD["os"].replace("-163-", "-149-") + "\nlivepatch=yes"}, "kernel", "note", "Livepatch"), ({"os": "id=debian\nversion=12\nkernel=6.1.0-9-amd64"}, "kernel", "unknown", "not in the version table"),
    ({"updates": "inst=openssl\ninst=openssl\ninst=curl"}, "updates", "note", "2 security updates are waiting: curl, openssl"), ({"updates": "list_age_days=90"}, "updates", "note", "90 days old"), ({"updates": None}, "updates", "unknown", "could not"),
    ({"reboot": "flag=no\ninstalled=6.8.0-163-generic\ninstalled=6.8.0-170-generic"}, "restart", "note", "6.8.0-170-generic is installed"), ({"reboot": "flag=yes"}, "restart", "note", "need a restart"),
    ({"reboot": "flag=no\ninstalled=6.8.0-9999-aws"}, "restart", "ok", "no restart"),
    ({"sshd": GOOD["sshd"].replace("passwordauthentication no", "passwordauthentication yes")}, "ssh", "look", "password logins"),
    ({"sshd": GOOD["sshd"] + "\npermitemptypasswords yes"}, "ssh", "fix", "empty password"), ({"sshd": None}, "ssh", "unknown", "needs root"),
    ({"sshd": GOOD["sshd"] + "\nauthorizedkeyscommand /opt/agent"}, "ssh_other", "look", "authorizedkeyscommand"),
    ({"ports": GOOD["ports"] + "\ntcp LISTEN 0 1 *:9100 *:* users:((\"node_exporter\",pid=2,fd=3))"}, "ports", "look", "9100/tcp (node_exporter)"),
    ({"ports": GOOD["ports"] + "\ntcp LISTEN 0 1 [::]:9100 [::]:*", "firewall": "-P INPUT DROP"}, "ports", "ok", "firewall is on"),
    ({"ports": GOOD["ports"] + "\ntcp LISTEN 0 1 0.0.0.0:2375 0.0.0.0:* users:((\"dockerd\",pid=2,fd=3))"}, "docker_port", "fix", "owns the machine"),
    ({"accounts": "root 0 L /root\ntoor 0 L /root"}, "accounts_root", "fix", "toor"), ({"accounts": "root 0 L /root\nops 1001 P /home/ops"}, "accounts", "look", "Has a password: ops"),
    ({"keys": GOOD["keys"] + "\n/root 256 SHA256:other ops laptop (RSA)"}, "ssh_keys", "look", "1 ssh key that is not on your computer can log in: ops laptop (RSA) SHA256:other"), ({"keys": None}, "ssh_keys", "unknown", "needs root"),
    ({"leftovers": "/root/.aws/credentials\n/root/.bash_history"}, "leftovers", "look", "/root/.aws/credentials and a command history"),
    ({"docker_socket": "mode=666"}, "docker_socket", "look", "same as root"), ({"bmc": "device=ipmi0"}, "bmc", "look", "/dev/ipmi0")])
def test_every_problem_is_found_and_what_cannot_be_read_is_never_ok(change, name, status, why):
    got = found(**change)[name]
    assert got["status"] == status and why in got["summary"], got


def test_an_ordinary_rented_machine_with_old_versions_has_nothing_to_fix():
    """The versions of a rented RTX 4090, 2026-12-29: a working machine that is some months behind."""
    got = list(found(versions="driver=570.195.03\ntoolkit=1.18.1\ndocker=29.1.4\ncontainerd=2.2.1\nrunc=1.3.4", os=GOOD["os"].replace("-163-", "-90-"), reboot="flag=no",
                     updates="\n".join(f"inst=p{i}" for i in range(254))).values())
    assert sorted(security.notes(got)) == ["containerd", "docker", "driver", "kernel", "runc", "toolkit", "updates"]
    assert not [f for f in got if f["status"] in ("fix", "look")] and security.verdict(got).startswith("nothing critical, 7 optional updates")
    shown = report.security_text(got, security.verdict(got), Console(io.StringIO(), "never"))
    assert "Newer versions exist for: " in shown and "fix:" not in shown and "CVE" not in shown and len(shown.splitlines()) <= 5, shown
    assert "570.195.03" in security.markdown(got, {"date": "2026-12-29", "machine": "1 x GPU"}, TABLE)          # the provider still gets every detail


def test_a_critical_hole_is_found_without_the_version_table():
    assert found(table=None, versions="toolkit=1.16.1\nrunc=1.3.4")["toolkit"]["status"] == "fix"


def test_without_the_version_table_nothing_is_called_up_to_date():
    got = found(table=None)
    assert got["versions"]["status"] == "unknown" and "driver" not in got and "kernel" not in got


def test_a_key_file_gives_the_fingerprint_ssh_keygen_shows(tmp_path):
    blob = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + bytes(32)
    f = tmp_path / "k.pub"
    f.write_text(f"ssh-ed25519 {base64.b64encode(blob).decode()} me")
    (tmp_path / "bad.pub").write_text("nonsense")
    got = security.my_keys([f, tmp_path / "bad.pub", tmp_path / "none.pub"])
    assert got == ["SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")]
    if shutil.which("ssh-keygen"):
        assert got[0] in subprocess.run(["ssh-keygen", "-lf", str(f)], capture_output=True, text=True, encoding="utf-8").stdout


def test_the_script_changes_nothing_and_opens_no_secret():
    code = "\n".join(l for l in security.script().splitlines() if not l.lstrip().startswith("#"))
    for word in ("rm ", "tee ", "chmod", "install ", "systemctl", "curl", "wget", "nmap", "ping", "docker run", "cat ", " apt-get update"):
        assert word not in code, word
    assert "apt-get -s" in code and ">>" not in code


def test_the_findings_are_private_and_never_in_the_published_files(m, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(host_cli.security, "fetch", lambda cache: TABLE)
    for t in ("ssh-keygen", "date", "stat", "id"):
        if not (m.bin / t).exists():
            os.symlink(shutil.which(t), m.bin / t)
    m.stub("ss", "echo 'tcp LISTEN 0 1 0.0.0.0:9100 0.0.0.0:* users:((\"secretagent\",pid=2,fd=3))'")
    m.files["etc/passwd"] = "root:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1::/:/usr/sbin/nologin\nops:x:1001:1001::/home/ops:/bin/bash\n"
    m.files["home/ops/.aws/credentials"] = "TOPSECRETVALUE"
    m.build()
    parts = check.parse(m.ssh("x", "y", 22, None, None).run("bash -s", stdin=security.script())[1])
    assert "/home/ops" in parts["accounts"][1] and "daemon" not in parts["accounts"][1] and "secretagent" in parts["ports"][1]
    rc, doc, out = go(m, tmp_path, "--profile", "security", "--provider", "Example Cloud")
    assert rc == 0 and doc["steps"][0]["status"] == "ok"
    private, public = (out / "security.md").read_text(), (out / "report.md").read_text() + (out / "result.json").read_text()
    assert "secretagent" in private and "Private: for the provider" in private and "Example Cloud" in private
    assert "secretagent" not in public and "TOPSECRETVALUE" not in private + public + json.dumps(parts)
    assert stat.S_IMODE((out / "security.md").stat().st_mode) == stat.S_IMODE((out / "security.json").stat().st_mode) == 0o600
    shown = capsys.readouterr()
    assert "secretagent" in shown.out and "PRIVATE" in shown.err


def test_a_security_check_that_cannot_run_does_not_stop_the_others(m, tmp_path):  # noqa: F811
    m.result["completed"], m.lost_on = 1000, "canonical-livepatch"
    rc, doc, out = go(m, tmp_path, "--profile", "smoke")
    assert rc == 0 and [s["status"] for s in doc["steps"]] == ["unknown", "ok", "ok", "ok", "ok"] and not (out / "security.md").exists()
