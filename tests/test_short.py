"""The six commands people type, and what they turn into."""
import json

import pytest

from labagent import cli, short
from labagent.host import cli as host_cli
from tests.test_host_bench import m, shared_stub  # noqa: F401
from tests.test_host_security import TABLE


@pytest.mark.parametrize("typed, runs", [
    ("list", "instance list"), ("list instance", "instance list"), ("list instances", "instance list"), ("list --json", "instance list --json"),
    ("list --output f.json", "instance list --output f.json"),
    ("list demo", "instance show demo"), ("list instance demo", "instance show demo"), ("instance", "instance list"), ("offer", "offer list"), ("cloud", "cloud list"),
    ("offers", "offer list"), ("list offers", "offer list"), ("offers H100", "offer list --gpu H100"), ("offers H100x8", "offer list --gpu H100 --gpus 8"),
    ("offers RTX4090", "offer list --gpu RTX4090"), ("offers RTX5090x4", "offer list --gpu RTX5090 --gpus 4"), ("offers RTX4090 --cloud shadeform", "offer list --gpu RTX4090 --cloud shadeform"), ("offers --gpu L4 --json", "offer list --gpu L4 --json"),
    ("create gpu.yaml --dry-run", "instance create -f gpu.yaml --dry-run"), ("create demo --cloud shadeform", "instance create demo --cloud shadeform"),
    ("create --job j.json", "instance create --job j.json"), ("delete demo", "instance delete demo"), ("delete instance demo", "instance delete demo"),
    ("delete --expired", "instance delete --expired"),
    ("instance create x --ttl 2h", "instance create x --ttl 2h"), ("host bench u@h --profile burn", "host bench u@h --profile burn"), ("mcp --allow create", "mcp --allow create"),
    ("--version", "--version"),
])
def test_what_is_typed_becomes_the_older_command(typed, runs):
    assert short.expand(typed.split()) == runs.split()


def test_expired_machines_are_deleted_only_after_a_question(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    assert short.expand(["delete", "--expired"]) == ["instance", "delete", "--expired", "--apply"]          # --apply asks on a terminal
    assert "--apply" not in short.expand(["delete", "--expired", "--dry-run"])
    assert "--yes" not in short.expand(["delete", "--all"])


def test_nothing_that_costs_or_deletes_is_guessed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LABAGENT_HOME", str(tmp_path))
    for argv, words in ((["create"], "labagent create FILE"), (["delete"], "Delete which one?"), (["audit"], "Audit which one?"), (["frobnicate"], "no command")):
        assert cli.main(argv) == 2
        assert words in capsys.readouterr().err


@pytest.mark.parametrize("word", ["offers", "create", "list", "delete", "audit"])
def test_help_is_short(word, capsys):
    assert cli.main([word, "--help"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"labagent {word}") and len(out.splitlines()) <= 30


def test_a_wrong_flag_is_one_line_and_not_a_page_of_usage(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["list", "--nope"])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "--nope" in err and len(err.splitlines()) == 2


def audit(m, monkeypatch, *argv):  # noqa: F811
    monkeypatch.setattr(host_cli.security, "fetch", lambda cache: TABLE)
    m.build()
    return host_cli.run_audit(list(argv), ssh=m.ssh)


def test_a_plain_audit_gives_the_machine_and_its_security_in_one_answer(m, monkeypatch, capsys, tmp_path):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())
    audit(m, monkeypatch, "ubuntu@192.0.2.1")
    out = capsys.readouterr().out
    assert "Audit" in out and "driver" in out and "Security" in out and "security.md" not in out
    assert not (tmp_path / "labagent-bench").exists() and before <= set(tmp_path.iterdir())
    audit(m, monkeypatch, "ubuntu@192.0.2.1", "--json")
    doc = json.loads(capsys.readouterr().out)
    assert doc["command"] == "audit" and doc["checks"] and doc["security"]


def test_results_never_land_in_the_folder_you_are_in(m, monkeypatch, tmp_path):  # noqa: F811
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    audit(m, monkeypatch, "ubuntu@192.0.2.1", "--profile", "security")
    assert not list(here.iterdir()) and list((tmp_path / "home" / "bench-results").glob("security-*/result.json"))


def test_a_load_test_asks_first(m, monkeypatch, capsys):  # noqa: F811
    ran = []
    monkeypatch.setattr(host_cli, "run_bench", lambda args, ssh=None, **k: ran.append(args.profile) or 0)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert audit(m, monkeypatch, "u@192.0.2.1", "--profile", "burn") == 2 and not ran and "--yes" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda q: "")
    assert audit(m, monkeypatch, "u@192.0.2.1", "--profile", "burn") == 2 and not ran
    monkeypatch.setattr("builtins.input", lambda q: "y")
    assert audit(m, monkeypatch, "u@192.0.2.1", "--profile", "burn") == 0 and ran == ["burn"]
    monkeypatch.setattr("builtins.input", lambda q: pytest.fail("a read-only profile must not ask"))
    assert audit(m, monkeypatch, "u@192.0.2.1", "--profile", "security") == 0
    assert audit(m, monkeypatch, "u@192.0.2.1", "--profile", "burn", "--yes") == 0


def test_a_test_setting_without_a_test_is_refused(m, monkeypatch, capsys):  # noqa: F811
    assert audit(m, monkeypatch, "u@192.0.2.1", "--metrics") == 2 and "--profile" in capsys.readouterr().err


def test_the_only_rented_machine_needs_no_name(tmp_path, monkeypatch):
    from labagent import instances
    from labagent.engine import state_path
    monkeypatch.setenv("LABAGENT_HOME", str(tmp_path))
    assert short.only_machine() is None
    for n, name in enumerate(("one", "two")):
        from labagent import kinds
        store = kinds.get("vm").store
        instances.record(name, "vm", store, {"cloud": "shadeform"}, 60)
        state_path(store, name).parent.mkdir(parents=True, exist_ok=True)
        state_path(store, name).write_text(json.dumps({"ip": "192.0.2.1", "hourly_cents": 60, "ssh_user": "shadeform"}))
        assert short.only_machine() == ("one" if n == 0 else None)


def test_list_shows_how_to_log_in_and_the_price(tmp_path, monkeypatch, capsys):
    test_the_only_rented_machine_needs_no_name(tmp_path, monkeypatch)
    assert cli.main(["list", "instance"]) == 0
    out = capsys.readouterr().out
    assert "ssh shadeform@192.0.2.1" in out and "$0.60 per hour" in out
