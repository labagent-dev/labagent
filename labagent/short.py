"""The six commands people type: offers, create, list, audit, delete, mcp. Each one gives its whole answer with as little typing as possible.

They stand in front of the older `labagent NOUN VERB` commands, which keep working for the console and for scripts: `expand` turns
`labagent list` into `labagent instance list` and so on. A setting that is not in the short help is still accepted.
"""
from __future__ import annotations

import re
import sys
from typing import List, Optional, Union

OVERVIEW = """\
labagent: rent a GPU machine, test it, delete it.

  labagent offers [GPU]      GPUs you can rent now, with prices, cheapest first
  labagent create FILE       rent the machine described in a YAML file
  labagent list [NAME]       the machines you have rented: address, price, end time
  labagent audit [TARGET]    check a machine. Read only, unless you ask for a load test
  labagent delete NAME       delete a machine and stop the billing
  labagent mcp               let an AI client use labagent

Help for one command: labagent audit --help
Let Claude write the YAML file: https://github.com/labagent-dev/labagent/blob/main/docs/claude-prompt.md
"""

HELP = {
    "offers": """\
labagent offers [GPU] [--cloud CLOUD]

GPUs you can rent now, with prices, cheapest first, from every cloud whose API key is set.

  labagent offers                     everything
  labagent offers H100                one kind of GPU
  labagent offers H100x8              machines with 8 of them
  labagent offers --cloud aws         one cloud (aws, azure and gcp are only searched when named)

More filters and JSON: labagent offer list --help
""",
    "create": """\
labagent create FILE [--dry-run]

Rent the machine described in FILE. It is billed until you delete it. Run it again to resume.

  labagent create gpu.yaml --dry-run      show the steps, rent nothing
  labagent create gpu.yaml

Without a file: labagent create demo --cloud shadeform --gpu RTX4090 --ttl 2h
Example files: https://github.com/labagent-dev/labagent/tree/main/examples
Every setting: labagent instance create --help
""",
    "list": """\
labagent list [NAME]

The machines rented from this computer: ssh command, price and end time. With NAME, everything known about one.
As JSON: add --json
""",
    "delete": """\
labagent delete NAME
labagent delete --expired

Delete a machine and everything on it. Cannot be undone. --expired lists the machines past their end time, then asks.

Every setting: labagent instance delete --help
""",
}

NOUNS = ("instance", "offer", "cloud", "ssh-key", "host", "mcp")
_HELP = ("-h", "--help")
_MACHINES = ("instance", "instances")


def expand(argv: List[str]) -> Union[List[str], int]:
    """The older command to run, or an exit code when everything has been said already."""
    if not argv or argv[0] in _HELP + ("help",):
        print(OVERVIEW, end="")
        return 0
    word, rest = argv[0], argv[1:]
    if word in ("instance", "offer", "cloud") and not rest:
        return [word, "list"]
    if word in NOUNS or word.startswith("-"):
        return argv
    if word == "list" and rest and rest[0] in ("offer", "offers"):
        word, rest = "offers", rest[1:]
    if word in HELP and any(a in _HELP for a in rest):
        print(HELP[word], end="")
        return 0
    if word == "offers":
        return ["offer", "list"] + _gpu(rest)
    if word == "list":
        rest = rest[1:] if rest and rest[0] in _MACHINES else rest
        return ["instance", "show" if any(not a.startswith("-") for a in rest) and "--output" not in rest else "list"] + rest
    if word == "create":
        return _create(rest)
    if word == "delete":
        rest = rest[1:] if len(rest) > 1 and rest[0] in _MACHINES else rest
        if not rest:
            return _which("Delete which one? labagent delete NAME")
        if {"--expired", "--all"} & set(rest) and not {"--apply", "--dry-run"} & set(rest) and sys.stdin.isatty() and sys.stdout.isatty():
            rest = rest + ["--apply"]                       # it lists them and asks before it deletes. Without a terminal it stays a dry run
        return ["instance", "delete"] + rest
    print(f"error: there is no command {word!r}\n\n{OVERVIEW}", end="", file=sys.stderr)
    return 2


def _gpu(rest: List[str]) -> List[str]:
    """`H100` and `H100x8` instead of --gpu H100 --gpus 8."""
    if not rest or rest[0].startswith("-"):
        return rest
    m = re.fullmatch(r"(.*\d.*)[xX](\d{1,2})", rest[0])           # the GPU name has a number of its own: RTX4090 is no "RT" x 4090
    return (["--gpu", m.group(1), "--gpus", m.group(2)] if m else ["--gpu", rest[0]]) + rest[1:]


def _create(rest: List[str]) -> Union[List[str], int]:
    if not rest:
        print("error: which machine? Creating one costs money, so labagent does not guess.\n\n" + HELP["create"], end="", file=sys.stderr)
        return 2
    if re.search(r"\.(ya?ml|json)$", rest[0], re.I):
        rest = ["-f"] + rest
    return ["instance", "create"] + rest


def _which(question: str) -> int:
    """No name given for something that must not be guessed: show what there is."""
    from . import cli
    code = cli.main(["instance", "list"])
    print(f"\n{question}", file=sys.stderr)
    return code or 2


def only_machine() -> Optional[str]:
    """The one rented machine with an ssh address, when there is exactly one."""
    from . import instances, kinds
    from .engine import load_state
    found = []
    for name, entry in instances.load().items():
        kind = instances.kind_of(entry)
        if kind and load_state(kinds.get(kind).store, name).get("ip"):
            found.append(name)
    return found[0] if len(found) == 1 else None
