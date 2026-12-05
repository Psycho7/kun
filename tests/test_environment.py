"""Environment: the user config dir, catalog override, credentials and user setups."""

from pathlib import Path

import pytest

from kun.core import InputError
from kun.environment import Environment


def test_resolves_xdg_config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    env = Environment.load()

    assert env.config_dir == tmp_path / "xdg" / "kun"
    assert env.setups_dir == tmp_path / "xdg" / "kun" / "setups"


@pytest.mark.parametrize("xdg", [None, ""])
def test_falls_back_to_dot_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xdg: str | None):
    if xdg is None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", xdg)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    env = Environment.load()

    assert env.config_dir == tmp_path / "home" / ".config" / "kun"


def test_absent_config_dir_loads_defaults(tmp_path: Path):
    env = Environment.load(tmp_path / "nothing")

    assert env.credentials.entries == {}
    assert env.catalog.lookup("claude-opus-5-5")[0] == "anthropic"


def test_loads_catalog_override_and_credentials(tmp_path: Path):
    config = tmp_path / "kun"
    config.mkdir()
    (config / "catalog.toml").write_text('[models."my-model"]\nfamily = "mine"\n')
    credentials = config / "credentials.toml"
    credentials.write_text('[mine]\nenv = { TOKEN = "secret" }\n')
    credentials.chmod(0o600)

    env = Environment.load(config)

    assert env.catalog.lookup("my-model") == ("mine", None)
    assert env.credentials.resolve(None, "mine") is not None


def test_dns_defaults_without_kun_dns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KUN_DNS", raising=False)

    assert Environment.load(tmp_path / "kun").dns == ("1.1.1.1", "8.8.8.8")


def test_dns_from_kun_dns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KUN_DNS", "9.9.9.9, 149.112.112.112")

    assert Environment.load(tmp_path / "kun").dns == ("9.9.9.9", "149.112.112.112")


def test_invalid_kun_dns_is_an_input_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KUN_DNS", "dns.example")

    with pytest.raises(InputError, match="KUN_DNS"):
        Environment.load(tmp_path / "kun")
