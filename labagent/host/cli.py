"""`labagent audit|bench TARGET`: log in to a GPU machine, say whether it is ready, measure it. `check` changes nothing on it."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from shlex import quote
from typing import Any, Dict, List, Optional, Tuple

from .. import __version__
from ..console import Console
from ..engine import StepError, state_dir
from . import bench, check, metrics, profile, report, security, tunnel

TIMEOUT_S = 420                 # more than all of collect.sh's own limits that can realistically add up
_MARK = {"ok": ("ok", "green"), "warn": ("warn", "yellow"), "fail": ("fail", "red"), "unknown": ("skip", "yellow"), "skip": ("skip", "gray")}


class HostError(ValueError):
    """The machine could not be checked, and why."""


def add_parsers(sub) -> None:
    h = sub.add_parser("host", help="Any GPU machine you can ssh to: is it ready, and how fast is it?")
    hv = h.add_subparsers(dest="verb", required=True, metavar="{check,bench,profiles}")
    c = hv.add_parser("check", help="Read the driver, NVLink fabric, GPU errors, Docker and disk of a machine. Installs and changes nothing on it")
    _login_flags(c)
    c.add_argument("--min-disk", type=int, default=check.MIN_DISK_GB, metavar="GB", help=f"Warn when less than this is free (default {check.MIN_DISK_GB})")
    c.add_argument("--speed", action="store_true", help="Also time a download from huggingface.co on the machine: 8 seconds, nothing is kept")
    c.add_argument("--json", action="store_true", help="JSON instead of text")
    c.add_argument("--output", metavar="FILE", help="Write the JSON to FILE")
    c.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="Colour: auto = only on a terminal, never with NO_COLOR set")


    b = hv.add_parser("bench", help="Run a benchmark profile: speed of the machine, burn-in or language models with vLLM. Downloads the image and the model to the machine")
    _login_flags(b)
    b.add_argument("--profile", default="qwen3-8b", metavar="NAME|FILE[,...]", help="A built-in profile or a YAML file, or several for one report: smoke,burn,llm (default qwen3-8b, see: labagent host profiles)")
    b.add_argument("--model", metavar="ID", help="Another Hugging Face model in the same profile")
    b.add_argument("--param", action="append", default=[], metavar="STEP.SETTING=VALUE", help="Change one setting, repeatable, e.g. vllm.concurrency=1,8 or vllm.args.dtype=half")
    b.add_argument("--provider", metavar="NAME", help="Who runs the machine, for the report")
    b.add_argument("--price", type=float, metavar="USD", help="Dollars per hour, for the cost per million tokens (default: what the instance costs)")
    b.add_argument("--force", action="store_true", help="Go on when the machine check or a step fails")
    b.add_argument("--metrics", action=argparse.BooleanOptionalAction, help="Also record the GPUs, the machine and vLLM with Prometheus, live in Grafana: labagent opens the ssh tunnel and prints the address. Saves metrics.csv and metrics.svg. Without the flag the profile decides: burn does")
    b.add_argument("--dry-run", action="store_true", help="Print every command and stop. Logs in nowhere")
    b.add_argument("--output", metavar="DIR", help="Folder for result.json, report.md and raw/ (default ~/.labagent/bench-results/PROFILE-TIME)")
    b.add_argument("--json", action="store_true", help="Print the result as JSON instead of the table")
    b.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="Colour: auto = only on a terminal, never with NO_COLOR set")
    p = hv.add_parser("profiles", help="The built-in benchmark profiles. With a NAME: its YAML, to copy and change")
    p.add_argument("name", nargs="?", help="Print this profile's YAML")


def _login_flags(c) -> None:
    c.add_argument("target", help="user@address, or the name of an instance labagent created")
    c.add_argument("--port", type=int, metavar="N", help="ssh port (default 22, or the instance's own)")
    c.add_argument("--key", metavar="FILE", help="Private key file. Default: LABAGENT_SSH_KEY_FILE, then labagent's own key, then your usual ssh keys")


def _instance(name: str) -> Tuple[str, str, int, Optional[str]]:
    """(user, address, port, known_hosts file) of an instance created from this machine."""
    from .. import instances, kinds
    from ..engine import load_state, state_dir
    entry = instances.get(name)
    kind_id = instances.kind_of(entry) if entry else None
    if not kind_id:
        raise HostError(f"{name!r} is not an instance created from this machine. Give user@address, or see: labagent list")
    kind = kinds.get(kind_id)
    st = load_state(kind.store, name)
    if not st.get("ip"):
        raise HostError(f"instance {name} has no ssh address (a container with only a web address, or a create that did not finish)")
    kh = state_dir() / kind.store / f"{name}-{st.get('host_id')}.known_hosts"
    return st.get("ssh_user") or "root", st["ip"], int(st.get("ssh_port") or 22), str(kh) if kh.parent.is_dir() else None


def _keys(given: Optional[str]) -> List[Optional[str]]:
    """The keys to try, in order. None means: let ssh use what it normally would (its agent, ~/.ssh)."""
    from ..compute.keys import default_key_file
    chosen = given or os.environ.get("LABAGENT_SSH_KEY_FILE")
    if chosen:
        path = os.path.expanduser(chosen)
        if not os.path.isfile(path):
            raise HostError(f"no key file at {path}")
        return [path]
    own = default_key_file()
    return [own, None] if os.path.isfile(own) else [None]


def login(target: str, port: Optional[int], key: Optional[str], command: str, stdin: str, timeout: int, ssh=None) -> Tuple[Any, str]:
    """(the runner whose key worked, what `command` printed). `ssh` is the runner class, replaced in tests."""
    from ..kinds.remote import SshRunner, parse_target
    known = None
    if "@" in target:
        user, host = parse_target(target)
    else:
        user, host, own_port, known = _instance(target)
        port = port or own_port
    err = ""
    for k in _keys(key):
        runner = (ssh or SshRunner)(host, user, port or 22, k, known)
        rc, out, err = runner.run(command, stdin=stdin, timeout=timeout)
        if rc != 255:                                           # 255 is ssh's own failure: anything else came from the machine
            return runner, out
        if "Permission denied" not in err:
            break
    hint = f". Put labagent's key there: labagent ssh-key add --to {user}@{host}" + (f" --port {port}" if port and port != 22 else "")
    raise HostError(f"cannot log in to {user}@{host}: {([l.strip() for l in err.splitlines() if l.strip()] or ['ssh gave no reason'])[-1][:300]}"
                    + (hint if "Permission denied" in err else ""))


def collect(target: str, port: Optional[int] = None, key: Optional[str] = None, speed: bool = False, ssh=None) -> str:
    """The collector's output from the machine."""
    return login(target, port, key, ("SPEED=1 " if speed else "") + "bash -s", check.script(), TIMEOUT_S, ssh)[1]


def text(doc: Dict[str, Any], con: Console) -> str:
    s, wide = con.s, max(len(c["id"]) for c in doc["checks"])
    lines = [s(f"{'Audit' if doc['command'] == 'audit' else 'Host check'} {con.sym['dot']} {doc['target']}", "bold"), ""]
    for c in doc["checks"]:
        sym, tone = _MARK[c["status"]]
        lines.append(f"  {s(con.sym[sym].ljust(2), tone)} {s(c['status'].ljust(7), tone)} {c['id']:{wide}}  {c['summary']}")
        if c.get("fix"):
            lines.append(" " * (wide + 15) + s("fix: " + c["fix"], "cyan"))
    n = {k: sum(c["status"] == k for c in doc["checks"]) for k in ("fail", "warn", "unknown")}
    extra = [f"{n['warn']} warning{'s' if n['warn'] != 1 else ''}"] * bool(n["warn"]) + [f"{n['unknown']} not checked"] * bool(n["unknown"])
    if doc["ready"]:
        verdict = s("Ready", "green", "bold")
    else:
        verdict = s("Not ready", "red", "bold")
        extra.insert(0, f"{n['fail']} to fix")
    return "\n".join(lines + ["", verdict + (f": {', '.join(extra)}" if extra else "")])


AUDIT = """\
labagent audit [TARGET] [--profile NAME|FILE]

Check a GPU machine: driver, GPU errors, Docker, disk, open ports, known critical holes. Read only, it changes nothing.
TARGET is user@address or the name of a machine you rented. With one rented machine you can leave it out.

A profile runs a test. It downloads containers and puts load on the machine, so labagent asks first:

{profiles}

  labagent audit                                   the machine you rented
  labagent audit ubuntu@203.0.113.7                any machine you can ssh to
  labagent audit demo --profile smoke
  labagent audit demo --profile my-test.yaml       your own test: let Claude write the file

  --profile NAME|FILE   the test to run, or several: smoke,burn
  --metrics             record heat, power and clock, live in Grafana. Always on for burn, --no-metrics turns it off
  --dry-run             print every command of the test and stop
  --yes                 do not ask before a load test
  --port N, --key FILE  the ssh port and private key, when the usual ones do not work

Every setting: labagent host bench --help
"""
SHOWN = ("smoke", "burn", "llm", "core", "inference", "b200-node")


def audit_help() -> str:
    return AUDIT.format(profiles="\n".join(f"  {n:11}{profile.load(n)['description']}" for n in SHOWN))


def _audit_args(argv: List[str]):
    """TARGET and the settings of `host bench` and `host check`. The help text names the few that matter."""
    from ..cli import _Parser
    p = _Parser(prog="labagent audit", add_help=False)
    p.add_argument("target", nargs="?")
    p.add_argument("--port", type=int)
    p.add_argument("--key")
    p.add_argument("--profile")
    p.add_argument("--yes", action="store_true")
    for flag in ("--dry-run", "--json", "--force", "--speed"):
        p.add_argument(flag, action="store_true")
    p.add_argument("--metrics", action=argparse.BooleanOptionalAction)
    for flag in ("--model", "--provider", "--output"):
        p.add_argument(flag)
    p.add_argument("--param", action="append", default=[])
    p.add_argument("--price", type=float)
    p.add_argument("--min-disk", type=int, default=check.MIN_DISK_GB)
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    return p.parse_args(argv)


def run_audit(argv: List[str], ssh=None, **clock) -> int:
    """0 nothing wrong, 1 something to fix, 2 could not run."""
    if any(a in ("-h", "--help") for a in argv):
        print(audit_help(), end="")
        return 0
    args = _audit_args(argv)
    say = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    try:
        prof = profile.load(args.profile, args.model, args.param) if args.profile else None
        if not prof:
            unused = [f"--{k}" for k in ("model", "param", "price", "provider", "metrics", "force", "dry_run") if getattr(args, k)]
            if unused:
                raise HostError(f"{', '.join(unused).replace('_', '-')} needs a test: add --profile smoke, for example")
        if prof and args.dry_run:
            print(_plan(args, prof))
            return 0
        if prof:
            _real(args)
        if not args.target:
            from .. import short
            args.target = short.only_machine()
            if not args.target:
                return short._which("Audit which one? labagent audit NAME, or labagent audit user@address")
            say(f"Your one rented machine: {args.target}")
        if prof and any(s["use"] != "security" for s in prof["steps"]) and not args.yes:
            say(f"{prof['name']}: {prof['description']}.\nThis downloads containers and puts load on {args.target}. Work running there will slow down or fail.")
            if not sys.stdin.isatty():
                raise HostError("no terminal to ask on: add --yes to run it")
            if input("Run it? [y/N] ").strip().lower() not in ("y", "yes"):
                say("Nothing was run.")
                return 2
    except (EOFError, ValueError, OSError) as e:
        say(f"error: {e or 'no answer'}")
        return 2
    return run_bench(args, ssh, **clock) if prof else _read_only(args, ssh)


def _read_only(args, ssh=None) -> int:
    """The host check and the security check in one answer."""
    say = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    try:
        if args.port is not None and not 0 < args.port < 65536:
            raise HostError("--port must be between 1 and 65535")
        say(f"Reading {args.target}, about a minute. Nothing on it is changed")
        runner, out = login(args.target, args.port, args.key, ("SPEED=1 " if args.speed else "") + "bash -s", check.script(), TIMEOUT_S, ssh)
        host = check.evaluate(check.parse(out), args.min_disk)
    except (StepError, ValueError) as e:
        if args.json:
            print(json.dumps({"command": "audit", "target": args.target, "error": str(e)}, indent=2))
        else:
            say(f"error: {e}")
        return 2
    found, missing = None, None
    try:
        rc, out, err = runner.run("bash -s", stdin=security.script(), timeout=TIMEOUT_S)
        if rc != 0:
            raise HostError((err.strip().splitlines() or [f"exit code {rc}"])[-1][:300])
        found = security.evaluate(check.parse(out), security.fetch(state_dir().parent / "minimum-versions.json"), _my_keys(args.key))
    except (StepError, ValueError) as e:
        missing = str(e)
    doc = {"command": "audit", "target": args.target, "labagent": __version__,
           "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **host, "security": found, "security_error": missing}
    if args.output:
        _private(Path(args.output), json.dumps(doc, indent=2))
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        con = Console(sys.stdout, args.color)
        print(text(doc, con) + "\n")
        print(report.security_text(found, security.verdict(found), con, saved=False) if found is not None else f"Security  not checked: {missing}\n")
        print(f"Test it under load: labagent audit {args.target} --profile smoke")
    return 0 if doc["ready"] and not any(f["status"] == "fix" for f in found or []) else 1


def run(args, ssh=None) -> int:
    return {"check": run_check, "bench": run_bench, "profiles": run_profiles}[args.verb](args, ssh)


def run_profiles(args, ssh=None) -> int:
    try:
        if args.name:
            print(profile.source(args.name), end="")
        else:
            wide = max(map(len, profile.names()))
            for n in profile.names():
                print(f"{n:{wide}}  {profile.load(n)['description']}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def _price(target: str) -> Optional[float]:
    """What an instance created here costs per hour, when labagent knows it."""
    from .. import instances, kinds
    from ..engine import load_state
    entry = instances.get(target) if "@" not in target else None
    kind_id = instances.kind_of(entry) if entry else None
    cents = load_state(kinds.get(kind_id).store, target).get("hourly_cents") if kind_id else None
    return cents / 100 if isinstance(cents, (int, float)) and cents > 0 else None


def _rental(target: str) -> Optional[Dict[str, Any]]:
    """Where, for how much and how fast this machine was rented, when labagent rented it."""
    from .. import instances, kinds, rentals
    from ..engine import load_state
    entry = instances.get(target) if "@" not in target else None
    kind_id = instances.kind_of(entry) if entry else None
    return rentals.of_state(load_state(kinds.get(kind_id).store, target), entry.get("params") or {}) if entry and kind_id else None


def _again(args) -> Optional[str]:
    """The command that repeats this test elsewhere, for the report. None for a profile file: a reader does not have it."""
    if args.profile not in profile.names():
        return None
    words = ["labagent", "audit", "user@address", "--profile", args.profile] + (["--model", args.model] if args.model else [])
    for p in args.param:
        if not p.startswith("vllm.cache="):                     # a folder on this machine, and not part of the test
            words += ["--param", p]
    return " ".join(quote(w) for w in words)


def _private(path: Path, body: str) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(body)


def _my_keys(given: Optional[str]) -> Tuple[str, ...]:
    """Fingerprints of the public keys on this computer, to tell your own key on the machine from someone else's."""
    from ..compute.keys import default_key_file
    files = [Path(os.path.expanduser(k) + ".pub") for k in (given, os.environ.get("LABAGENT_SSH_KEY_FILE"), str(default_key_file())) if k]
    folder = Path.home() / ".ssh"
    return tuple(security.my_keys(files + (sorted(folder.glob("*.pub")) if folder.is_dir() else [])))


def _metrics(args, prof: Dict[str, Any]) -> bool:
    """--metrics or --no-metrics when given, else what the profile says."""
    return prof["metrics"] if args.metrics is None else args.metrics


def _assumed(args) -> Dict[str, Any]:
    """The machine a dry run is for, in numbers a profile can use."""
    found: List[Dict[str, Any]] = []
    profile.load(args.profile, args.model, args.param, seen=found.append)
    return found[0]


def _plan(args, prof: Dict[str, Any]) -> str:
    gpus = _assumed(args)["gpus"]
    return (f"# For {len(gpus)} x {gpus[0]['name']}. Another machine: --param card=NAME --param gpu_count=N. Cards: {', '.join(profile.card_names())}\n"
            + bench.plan(prof, _metrics(args, prof), len(gpus)))


def _real(args) -> None:
    given = [p for p in args.param if p.partition("=")[0] in profile.ASSUME]
    if given:
        raise HostError(f"--param {given[0]} is for --dry-run: a real run reads the card from the machine")


def _tunnel(runner) -> str:
    """The command that opens the way to Grafana by hand. It listens on the machine's own address only."""
    words = ["ssh", "-N", "-L", f"127.0.0.1:{metrics.LOCAL_PORT}:127.0.0.1:{metrics.PORTS['grafana']}"]
    if getattr(runner, "port", 22) != 22:
        words += ["-p", str(runner.port)]
    if getattr(runner, "known_hosts", None):
        words += ["-o", f"UserKnownHostsFile={runner.known_hosts}"]
    if getattr(runner, "key_file", None):
        words += ["-i", runner.key_file, "-o", "IdentitiesOnly=yes"]
    words.append(f"{getattr(runner, 'user', 'user')}@{getattr(runner, 'host', 'address')}")
    return " ".join(quote(w) for w in words)


def _show(runner, say) -> Optional[tunnel.Tunnel]:
    """Open the tunnel and say where Grafana is. Without a tunnel: how to open one."""
    way = tunnel.Tunnel(runner._argv("cat"), metrics.LOCAL_PORT, metrics.PORTS["grafana"]) if hasattr(runner, "_argv") else None
    if way and way.url:
        say(f"  Grafana: {way.url}  (GPUs, machine and vLLM, live until the test ends)")
        return way
    say(f"  Grafana: could not open the tunnel. Run this in another terminal, then open http://localhost:{metrics.LOCAL_PORT}\n    {_tunnel(runner)}")
    return None


def _stay_awake() -> None:
    """A Mac that goes to sleep drops the connection and loses the result. macOS's caffeinate ends by itself when this process does."""
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def run_bench(args, ssh=None, **clock) -> int:
    """0 everything ran and passed, 1 something failed (what was measured is still written), 2 could not start."""
    from .. import rentals
    say = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    try:
        if args.port is not None and not 0 < args.port < 65536:
            raise HostError("--port must be between 1 and 65535")
        if args.price is not None and not 0 < args.price < 1e5:
            raise HostError("--price must be more than 0")
        prof = profile.load(args.profile, args.model, args.param)
        prof["metrics"] = _metrics(args, prof)
        if args.dry_run:
            print(_plan(args, prof))
            return 0
        _real(args)
        now = datetime.now(timezone.utc)
        folder = Path(args.output) if args.output else state_dir().parent / "bench-results" / f"{prof['name']}-{now:%Y%m%d-%H%M%S}"
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise HostError(f"{folder} already exists and is not empty")
        price = args.price or _price(args.target)
        say(f"Log in to {args.target}")
        runner, _ = login(args.target, args.port, args.key, "true", "", 60, ssh)
        (folder / "raw").mkdir(parents=True, exist_ok=True)     # before the long part: an unwritable folder must not cost the result
    except (StepError, ValueError, OSError) as e:
        say(f"error: {e}")
        return 2

    if ssh is None:
        _stay_awake()

    def remote(script: str, timeout: int) -> Tuple[int, str, str]:
        try:
            rc, out, err = runner.run("bash -s", stdin=script, timeout=timeout)
        except StepError as e:
            raise bench.BenchError(str(e))
        if rc == 255:
            raise bench.BenchError("the ssh connection to the machine was lost")
        return rc, out, err

    def fit(facts: Dict[str, Any]) -> Dict[str, Any]:
        return {**profile.load(args.profile, args.model, args.param, facts), "metrics": prof["metrics"]}

    def keep(doc: Dict[str, Any]) -> None:
        """What is done so far, after every step. A full disk is no reason to stop the test."""
        try:
            (folder / "unfinished.json").write_text(json.dumps({"started_at": now.isoformat(timespec="seconds"), "provider": args.provider, **doc}, indent=2), encoding="utf-8")
            for name, body in b.raw.items():
                if not name.startswith("metrics."):
                    (folder / "raw" / name).write_text(body, encoding="utf-8")
        except OSError as e:
            say(f"  warning: could not save the result so far: {e}")

    ways: List[Optional[tunnel.Tunnel]] = []
    b = bench.Bench(prof, remote, say, price, args.force, os.environ.get("HF_TOKEN", ""), minimums=lambda: security.fetch(state_dir().parent / "minimum-versions.json"), my_keys=_my_keys(args.key),
                    watch=(lambda: ways.append(_show(runner, say))) if prof["metrics"] else None, fit=fit, save=keep, **clock)
    try:
        played = b.play()
    finally:
        for way in ways:
            if way:
                way.close()
    doc = {"schema": "labagent.host-bench/1", "labagent": __version__, "started_at": now.isoformat(timespec="seconds"), "provider": args.provider,
           "price_usd_hour": price, "rental": _rental(args.target), "test_id": profile.fingerprint(prof), "profile": prof, "reproduce": _again(args), **played}
    doc["compare_id"] = bench.compare_key((doc.get("host") or {}).get("facts") or {}, doc["test_id"])
    doc["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    doc["duration_seconds"] = rentals.between(doc["started_at"], doc["finished_at"])
    doc["test_usd"] = rentals.cost(doc["rental"] or {"usd_hour": price}, doc["duration_seconds"])
    md = report.markdown(doc)
    (folder / "result.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    (folder / "report.md").write_text(md, encoding="utf-8")
    (folder / "unfinished.json").unlink(missing_ok=True)
    for name, body in b.raw.items():
        (folder / name if name.startswith("metrics.") else folder / "raw" / name).write_text(body, encoding="utf-8")
    for name, body in b.private.items():
        _private(folder / name, body)
    print(json.dumps(doc, indent=2) if args.json else report.text(doc, Console(sys.stdout, args.color)))
    if b.findings is not None:
        gpus = ((doc.get("host") or {}).get("facts") or {}).get("gpus") or []
        about = {"provider": args.provider, "date": f"{now:%Y-%m-%d}", "machine": f"{len(gpus)} x {gpus[0]['name']}" if gpus else "GPU machine"}
        for name, body in (("security.md", security.markdown(b.findings, about, b.table)), ("security.json", json.dumps(b.findings, indent=2))):
            _private(folder / name, body)
        if not args.json:
            print(report.security_text(b.findings, security.verdict(b.findings), Console(sys.stdout, args.color)))
    if doc["error"]:
        say(f"error: {doc['error']}")
    why = report.not_publishable(doc)
    if why:
        say(f"report.md is marked as a draft: {', '.join(why)}")
    say(f"Saved: {folder.resolve()}\n  report.md    to publish\n  result.json  every number\n  raw/         what each tool printed"
        + ("\n  metrics.csv  every reading, metrics.svg as a chart" if "metrics.svg" in b.raw else "")
        + ("\n  clustermax.txt  PRIVATE, like security.md" if b.private else "")
        + ("\n  security.md  PRIVATE: for the provider, not for publishing" if b.findings is not None else ""))
    return 0 if doc["status"] == "ok" else 1


def run_check(args, ssh=None) -> int:
    """0 ready, 1 not ready, 2 could not check."""
    try:
        if args.port is not None and not 0 < args.port < 65536:
            raise HostError("--port must be between 1 and 65535")
        result = check.evaluate(check.parse(collect(args.target, args.port, args.key, args.speed, ssh)), args.min_disk)
    except (StepError, ValueError) as e:                        # ValueError: HostError, CollectError, or an unreadable instances.json
        if args.json:
            print(json.dumps({"command": "host check", "target": args.target, "error": str(e)}, indent=2))
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2
    doc = {"command": "host check", "target": args.target, "labagent": __version__,
           "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
    if args.output:
        out = Path(args.output)
        out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        out.chmod(0o600)
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        print(text(doc, Console(sys.stdout, args.color)))
    return 0 if doc["ready"] else 1
