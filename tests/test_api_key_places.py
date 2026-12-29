"""Every cloud with an API key reads it from the same three places, in the same order."""
import runpy
from pathlib import Path

import pytest

from labagent.compute import providers
from labagent.compute.providers import ComputeError, catalog

KEYED = sorted(cid for cid, what in providers.PROVIDERS.items() if getattr(what, "env_var", ""))
API_KEYS = [cid for cid in KEYED if not cid.startswith("nebius")]          # Nebius takes a token, and has more ways to log in


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LABAGENT_HOME", str(tmp_path))
    for cid in KEYED:
        monkeypatch.delenv(providers.PROVIDERS[cid].env_var, raising=False)
    (tmp_path / "keys").mkdir()
    return tmp_path


def _write(path, text):
    path.write_text(text)
    path.chmod(0o600)


def _creds(cid):
    return next(c for c in catalog() if c["id"] == cid)["credentials"]


def test_the_clouds_with_a_key_are_the_ones_expected():
    assert KEYED == ["jarvislabs", "lambda", "nebius", "nebius-devlab", "runpod", "shadeform"]


@pytest.mark.parametrize("cid", KEYED)
def test_key_file_then_credentials_file_then_environment(home, monkeypatch, cid):
    what = providers.PROVIDERS[cid]
    section = what.key_section or cid
    assert what.key_file == ("nebius_iam_token" if cid.startswith("nebius") else f"{cid}_api_key")
    _write(home / "keys" / what.key_file, "from-key-file\n")
    assert _creds(cid)["source"] == "key file" and _creds(cid)["section"] == section
    _write(home / "credentials", f"[{section}]\nfrom-credentials\n")
    assert _creds(cid)["source"] == "credentials file"
    monkeypatch.setenv(what.env_var, "from-env")
    assert _creds(cid)["source"] == "environment"


@pytest.mark.parametrize("cid", API_KEYS)
def test_the_cloud_itself_uses_the_key_file_and_names_every_place_when_there_is_none(home, monkeypatch, cid):
    what = providers.PROVIDERS[cid]
    with pytest.raises(ComputeError) as e:
        what()
    for place in (what.env_var, f"[{cid}]", "credentials", what.key_file):
        assert place in str(e.value)
    seen = []
    monkeypatch.setattr(__import__(what.__module__, fromlist=["x"]), "make_http", lambda key: seen.append(key))
    _write(home / "keys" / what.key_file, "from-key-file\n")
    what()
    assert seen == ["from-key-file"]


def test_the_console_copies_every_key_file():
    files = runpy.run_path(str(Path(__file__).parent.parent / "console" / "docker" / "import-cli.py"))["FILES"]
    assert {f".labagent/keys/{providers.PROVIDERS[cid].key_file}" for cid in KEYED} <= set(files)
