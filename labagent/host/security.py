"""Known security problems of a machine, from what security.sh printed. Reading only, and private: the findings are for you and the provider, so they
go into files of their own and never into report.md or result.json.

A finding is `fix` (a hole that lets someone take the machine over: see CRITICAL, and Docker or a login open to anyone), `look` (only you or the
provider can tell whether it is right), `note` (an older version, or an update that waits: normal, and no reason to stop), `ok` or `unknown` (could
not be read: never reported as ok).
The minimum versions come from SemiAnalysis' ClusterMAX table (Apache-2.0), fetched by this computer, not by the machine."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

MINIMUMS = "https://semianalysisai.github.io/ClusterMAX/minimum-versions.json"
RELEASES = {"22.04": "ubuntuJammy", "24.04": "ubuntuNoble", "26.04": "ubuntuResolute"}
WORD = {"fix": "to fix", "look": "to look at", "unknown": "not checked", "note": "optional", "ok": "ok"}
# The only old versions that are a must-fix. Keep this list short: a public, easy attack that takes over the whole machine, not merely "a newer
# version has fixes". Fixed versions read from the GitHub advisory and NVD on 2026-12-29.
CRITICAL = {"toolkit": ("1.17.8", "CVE-2025-23266", "https://github.com/advisories/GHSA-vmg3-7v43-9g23"),
            "runc": ("1.1.12", "CVE-2024-21626", "https://github.com/opencontainers/runc/security/advisories/GHSA-xr7r-f8xq-vfvv")}


def script() -> str:
    return Path(__file__).with_name("security.sh").read_text(encoding="utf-8")


def fetch(cache: Path) -> Optional[Dict[str, Any]]:
    """The version table: fresh, else the last one that was fetched, else None."""
    try:
        with urllib.request.urlopen(urllib.request.Request(MINIMUMS, headers={"User-Agent": "labagent"}), timeout=20) as r:
            body = r.read(8 * 2 ** 20)
        table = json.loads(body)
        if isinstance(table.get("components"), dict):
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(body)
            return table
    except (OSError, ValueError, AttributeError):
        pass
    try:
        return json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def my_keys(files: Iterable[Path]) -> List[str]:
    """The fingerprints of public key files, as ssh-keygen shows them."""
    out = []
    for f in files:
        try:
            blob = base64.b64decode(f.read_text(encoding="utf-8").split()[1], validate=True)
        except (OSError, ValueError, IndexError):
            continue
        out.append("SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("="))
    return out


def _numbers(v: str) -> Tuple[int, ...]:
    m = re.match(r"v?(\d+(?:\.\d+)*)", v or "")
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def _old(v: str, least: str) -> bool:
    a, b = _numbers(v), _numbers(least)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) < b + (0,) * (n - len(b))


def _kv(text: str) -> Dict[str, str]:
    return dict(l.split("=", 1) for l in text.splitlines() if "=" in l)     # type: ignore[misc]


def _when(text: Any) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(re.sub(r"\.\d+", "", str(text)).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _critical(v: Dict[str, str]) -> List[Dict[str, Any]]:
    """Needs no version table, so it also works offline. The distribution's own packages are left out: their numbers do not show their fixes."""
    return [{"id": key, "status": "fix", "summary": f"{name} {v[key]} has {cve}: a container can take over the whole machine",
             "fix": f"Update {name} to {least} or newer ({link})"}
            for key, name in (("toolkit", "NVIDIA Container Toolkit"), ("runc", "runc")) for least, cve, link in [CRITICAL[key]]
            if _numbers(v.get(key, "")) and _old(v[key], least) and not v.get("distro_" + key)]


def _versions(v: Dict[str, str], table: Dict[str, Any]) -> List[Dict[str, Any]]:
    out, parts = [], table["components"]
    add = lambda i, status, text, fix=None: out.append({"id": i, "status": status, "summary": text, "fix": fix})      # noqa: E731
    if v.get("driver"):
        have, d = v["driver"], parts.get("nvidiaDriver") or {}
        branch, link = have.split(".")[0], d.get("advisory", "")
        least = (d.get("branches") or {}).get(branch)
        if least and _old(have, least):
            add("driver", "note", f"NVIDIA driver {have} is missing security fixes that are in {least}", f"Update the driver to {least} or newer ({link})")
        elif least:
            add("driver", "ok", f"NVIDIA driver {have} has the fixes of NVIDIA's latest bulletin for branch {branch}")
        elif branch in (d.get("retiredBranches") or {}):
            add("driver", "note", f"NVIDIA driver {have}: branch {branch} gets no security fixes any more", f"Move to branch {', '.join(d.get('branches') or [])} ({link})")
        else:
            add("driver", "unknown", f"NVIDIA driver {have}: branch {branch} is not in the version table")
    for key, name, part in (("toolkit", "NVIDIA Container Toolkit", "nvidiaContainerToolkit"), ("docker", "Docker", "docker"), ("containerd", "containerd", "containerd"), ("runc", "runc", "runc")):
        have, d = v.get(key), parts.get(part) or {}
        if not have:
            continue
        if v.get("distro_" + {"docker": "docker.io"}.get(key, key)):
            add(key, "unknown", f"{name} {have} is the distribution's own package, so its number says nothing about fixes. See updates")
            continue
        ladder = d.get("ladder") or {}
        line = ".".join(map(str, _numbers(have)[:2]))
        least = d.get("minimum") or ladder.get(line)
        if not least and ladder:
            newest = max(ladder, key=_numbers)
            least = None if _numbers(line) > _numbers(newest) else ladder[newest]
            if least is None:
                add(key, "unknown", f"{name} {have} is newer than the version table")
                continue
        if not least:
            add(key, "unknown", f"{name} {have} is not in the version table")
        elif _old(have, least):
            add(key, "note", f"{name} {have} is missing security fixes that are in {least}", f"Update {name} to {least} or newer ({d.get('advisory', '')})")
        else:
            add(key, "ok", f"{name} {have} has the known fixes")
    return out


def _kernel(o: Dict[str, str], table: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """Ubuntu only: its table names the first fixed build of every kernel package. A fix younger than the table's grace period does not count."""
    have, source = o.get("kernel", ""), o.get("kernel_source", "").replace("linux-signed", "linux")
    groups = ((table["components"].get(RELEASES.get(o.get("version", ""), "")) or {}).get("kernelCves") or {}) if o.get("id") == "ubuntu" else {}
    build = re.match(r"\d+\.\d+\.\d+-(\d+)", have)
    rows = [(g.get("cve", ""), g.get("priority", ""), g["kernels"][source]) for g in groups.values() if source in (g.get("kernels") or {})]
    if not build or not rows:
        return {"id": "kernel", "status": "unknown", "summary": f"kernel {have}: its package is not in the version table", "fix": None}
    grace, missing, least, dates = timedelta(days=int(table.get("gracePeriodDays") or 0)), [], 0, []
    for cve, priority, k in rows:
        since = _when((k.get("fixAvailability") or {}).get("available"))
        if k.get("status") == "released" and isinstance(k.get("abi"), int) and k["abi"] > int(build.group(1)) and not (since and now - since < grace):
            missing.append((priority != "critical", cve))
            least = max(least, k["abi"])
            dates += [since] if since else []
    if not missing:
        return {"id": "kernel", "status": "ok", "summary": f"kernel {have} has every released fix in the version table", "fix": None}
    critical = [c for low, c in missing if not low]
    # The date matters: a machine that is days behind is not a neglected one.
    text = (f"kernel {have} is missing fixes for {len(missing)} problem{'s' if len(missing) != 1 else ''} rated high or critical by Ubuntu" + (f", {len(critical)} of them critical ({', '.join(sorted(critical)[:3])})" if critical else "")
            + (f". The first of these fixes came out on {min(dates):%Y-%m-%d}" if dates else "") + ". Not every one matters on a GPU machine"
            + (". Livepatch is installed and may cover some of them" if o.get("livepatch") else ""))
    return {"id": "kernel", "status": "note", "summary": text, "fix": f"sudo apt update && sudo apt full-upgrade, then restart. The fixes are in build {least} or newer"}


def _listeners(text: str) -> List[Tuple[str, int, str]]:
    """(tcp or udp, port, program) of what listens on more than this machine itself."""
    out = set()
    for line in text.splitlines():
        w = line.split()
        if len(w) < 5 or w[0] not in ("tcp", "udp"):
            continue
        host, _, port = w[4].rpartition(":")
        host = host.strip("[]").split("%")[0]
        if not port.isdigit() or host.startswith(("127.", "::ffff:127.")) or host == "::1":
            continue
        who = re.search(r'users:\(\("([^"]+)"', line)
        out.add((w[0], int(port), who.group(1) if who else "unknown program"))
    return sorted(out, key=lambda x: (x[1], x[0]))


def evaluate(parts: Dict[str, Tuple[int, str]], table: Optional[Dict[str, Any]], mine: Iterable[str] = (), now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    now, out = now or datetime.now(timezone.utc), []
    get = lambda n: parts.get(n, (127, ""))      # noqa: E731
    add = lambda i, status, text, fix=None: out.append({"id": i, "status": status, "summary": text, "fix": fix})      # noqa: E731
    o = _kv(get("os")[1])

    have = _kv(get("versions")[1])
    out += _critical(have)
    if table:
        out += [f for f in _versions(have, table) if f["id"] not in {c["id"] for c in out}] + [_kernel(o, table, now)]
    else:
        add("versions", "unknown", "the table of minimum versions could not be downloaded")

    rc, text = get("updates")
    waiting = sorted({l[5:] for l in text.splitlines() if l.startswith("inst=")})
    age = _kv(text).get("list_age_days", "")
    stale = f". The package list is {age} days old, so there may be more" if age.isdigit() and int(age) > 7 else ""
    if rc:
        add("updates", "unknown", "waiting updates could not be read (apt only)")
    elif waiting:
        add("updates", "note", f"{len(waiting)} security update{'s are' if len(waiting) != 1 else ' is'} waiting: {', '.join(waiting[:6])}{' ...' if len(waiting) > 6 else ''}{stale}", "sudo apt update && sudo apt upgrade")
    else:
        add("updates", "note" if stale else "ok", "no security update is waiting" + stale, "sudo apt update, then look again" if stale else None)

    flag = _kv(get("reboot")[1]).get("flag")
    kind = lambda k: re.sub(r"^[\d.]+-\d+-?", "", k)      # noqa: E731
    build = lambda k: tuple(int(x) for x in re.findall(r"\d+", k)[:4])      # noqa: E731
    run = o.get("kernel", "")
    newer = [l[10:] for l in get("reboot")[1].splitlines() if l.startswith("installed=") and kind(l[10:]) == kind(run) and build(l[10:]) > build(run)]
    if newer:
        add("restart", "note", f"kernel {max(newer, key=build)} is installed, but {run} is still running", "Restart the machine")
    elif flag == "yes":
        add("restart", "note", "installed updates need a restart", "Restart the machine")
    else:
        add("restart", "ok" if flag else "unknown", "no restart is waiting" if flag else "could not be read")

    rc, text = get("sshd")
    ssh: Dict[str, str] = {}
    for line in text.splitlines():
        k, _, v = line.partition(" ")
        ssh.setdefault(k.lower(), v.strip())
    if rc or "passwordauthentication" not in ssh:
        add("ssh", "unknown", "the ssh server's settings could not be read (needs root)")
    else:
        bad = []
        if ssh.get("permitemptypasswords") == "yes":
            bad.append("logins with an empty password are allowed")
        if ssh["passwordauthentication"] == "yes" or (ssh.get("kbdinteractiveauthentication") == "yes" and ssh.get("usepam") == "yes"):
            bad.append("password logins are allowed, so passwords can be guessed")
        if ssh.get("permitrootlogin") == "yes":
            bad.append("root can log in with every method")
        other = [k for k in ("authorizedkeyscommand", "trustedusercakeys") if ssh.get(k, "none") != "none"]
        if other:
            add("ssh_other", "look", f"logins are also decided by {' and '.join(other)}, not only by the key files", "Ask the provider who can log in this way")
        add("ssh", "fix" if ssh.get("permitemptypasswords") == "yes" else "look" if bad else "ok", ". ".join(bad) or "only key logins", "In /etc/ssh/sshd_config: PasswordAuthentication no, KbdInteractiveAuthentication no, PermitRootLogin prohibit-password" if bad else None)

    rc, text = get("ports")
    if rc:
        add("ports", "unknown", "the open ports could not be read")
    else:
        own = {int(l.split()[1]) for l in parts.get("sshd", (0, ""))[1].splitlines() if re.fullmatch(r"port \d+", l.strip().lower())} or {22}
        # udp 68 and 546 are DHCP: every cloud machine has them.
        heard = [x for x in _listeners(text) if not (x[0] == "tcp" and x[1] in own) and not (x[0] == "udp" and x[1] in (68, 546))]
        api = [x for x in heard if x[2] == "dockerd" or (x[0] == "tcp" and x[1] in (2375, 2376))]
        wall = get("firewall")[1]
        guarded = "Status: active" in wall or re.search(r"^-P INPUT (DROP|REJECT)", wall, re.M)
        if api:
            add("docker_port", "fix", f"Docker's control port {api[0][1]} listens on the network. Without certificates, anyone who reaches it owns the machine", "Remove tcp:// from Docker's hosts setting")
        rest = [x for x in heard if x not in api]
        if rest:
            shown = ", ".join(f"{p}/{proto} ({who})" for proto, p, who in rest[:8]) + (" ..." if len(rest) > 8 else "")
            add("ports", "ok" if guarded else "look", f"besides ssh, {len(rest)} port{'s listen' if len(rest) != 1 else ' listens'} on the network: {shown}. "
                + ("The machine's firewall is on" if guarded else "The machine has no firewall of its own. One at the provider cannot be seen from here"),
                None if guarded else "Close what is not needed, or block it with a firewall")
        elif not api:
            add("ports", "ok", "only ssh listens on the network")

    rc, text = get("accounts")
    people = [l.split() for l in text.splitlines() if len(l.split()) >= 3]
    if rc or not people:
        add("accounts", "unknown", "the accounts could not be read")
    else:
        zero = [p[0] for p in people if p[1] == "0" and p[0] != "root"]
        word = [p[0] for p in people if len(p) > 3 and p[2] == "P"]
        if zero:
            add("accounts_root", "fix", f"{', '.join(zero)} has the same power as root", "Remove the account or give it another number")
        add("accounts", "look" if word else "ok", f"can log in: {', '.join(p[0] for p in people)}" + (f". Has a password: {', '.join(word)}" if word else ". None has a password"),
            "Ask the provider why it has a password and who knows it" if word else None)

    rc, text = get("keys")
    known = set(mine)
    found = [(l.split()[0], next((w for w in l.split() if w.startswith("SHA256:")), ""), " ".join(l.split()[3:])) for l in text.splitlines() if "SHA256:" in l]
    if rc:
        add("ssh_keys", "unknown", "the ssh keys of the accounts could not be read (needs root)")
    else:
        strange = sorted({(f, who) for _, f, who in found if f not in known})
        ours = len({f for _, f, _ in found if f in known})
        if strange:
            add("ssh_keys", "look", f"{len(strange)} ssh key{'s that are' if len(strange) != 1 else ' that is'} not on your computer can log in: " + "; ".join(f"{who or 'no name'} {f}" for f, who in strange[:6]),
                "Is it a key you gave the cloud? If not, ask the provider whose it is and remove it from authorized_keys")
        else:
            add("ssh_keys", "ok", f"only your own key{'s' if ours != 1 else ''} can log in ({ours} found)")

    rc, text = get("leftovers")
    files = [l.strip() for l in text.splitlines() if l.strip().startswith("/")]
    secrets, history = [f for f in files if not f.endswith(".bash_history")], [f for f in files if f.endswith(".bash_history")]
    if rc:
        add("leftovers", "unknown", "the home folders could not be read (needs root)")
    elif files:
        add("leftovers", "look", " and ".join([f"files that hold logins or keys: {', '.join(secrets)}"] * bool(secrets) + [f"a command history: {', '.join(history)}"] * bool(history)) + ". Not opened",
            "If you did not make them, they were left in the image: tell the provider")
    else:
        add("leftovers", "ok", "no login files or command history from someone else")

    rc, text = get("docker_socket")
    mode = _kv(text).get("mode", "")
    if not rc and mode:
        open_ = mode[-1:] in "2367"
        add("docker_socket", "look" if open_ else "ok", "every account can control Docker, which is the same as root" if open_ else "Docker is limited to root and its group",
            "sudo chmod 660 /var/run/docker.sock" if open_ else None)

    devices = [l[7:] for l in get("bmc")[1].splitlines() if l.startswith("device=")]
    if devices:
        add("bmc", "look", f"the server's management controller can be reached from here (/dev/{devices[0]}). A change made there can outlive your rental",
            "The provider should block it, or reset the controller between customers")
    else:
        add("bmc", "ok", "the server's management controller is not visible from here" + (" (virtual machine)" if o.get("virt") not in (None, "", "none") else ""))
    order = list(WORD)
    return sorted(out, key=lambda f: order.index(f["status"]))


def verdict(found: List[Dict[str, Any]]) -> str:
    n = {k: sum(f["status"] == k for f in found) for k in WORD}
    n["note"] = len(notes(found))
    bad = [f"{n[k]} {WORD[k]}" for k in ("fix", "look", "unknown") if n[k]] + [f"{n['note']} optional update{'s' if n['note'] != 1 else ''}"] * bool(n["note"])
    return ", ".join(["nothing critical"] * (not n["fix"]) + bad + [f"{n['ok']} ok"]) if bad else "no known problems found in these checks"


def notes(found: List[Dict[str, Any]]) -> List[str]:
    return [f["id"] for f in found if f["status"] == "note"]


def markdown(found: List[Dict[str, Any]], about: Dict[str, Any], table: Optional[Dict[str, Any]]) -> str:
    """For the provider. It names no address: add the instance yourself."""
    cell = lambda t: str(t or "").replace("|", "\\|").replace("\n", " ")      # noqa: E731
    out = [f"# Security check{': ' + about['provider'] if about.get('provider') else ''}", "", "**Private: for the provider, not for publishing.**", "",
           f"Checked {about['date']}. {about['machine']}. Result: {verdict(found)}.", "", "| Result | Check | Found | What to do |", "|---|---|---|---|"]
    out += [f"| {WORD[f['status']]} | {f['id']} | {cell(f['summary'])} | {cell(f['fix'])} |" for f in found]
    out += ["", "## What this is", "", "Settings and versions were read on the rented machine itself. Nothing was changed, no attack was tried, no file with a secret was opened, and no other machine was contacted. "
            "It is not a complete security review: no finding means that these checks found nothing.", "",
            "**To fix** is kept for holes that let someone take the machine over. **Optional** means that a newer version with fixes exists: normal on a rented machine, and worth doing at the next image update."]
    if table:
        out += ["", f"Minimum versions: [ClusterMAX]({MINIMUMS}) by SemiAnalysis, refreshed {str(table.get('refreshed', ''))[:10] or 'on an unknown date'}."]
    return "\n".join(out + [""])
