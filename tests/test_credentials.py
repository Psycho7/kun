"""credentials.toml: loading, file permission checks, resolution and recorded metadata."""

import json
import os
import sys
from pathlib import Path

import pytest

from kun import credentials
from kun.core import InputError
from kun.credentials import Credentials, Entry, load_credentials, metadata

EXAMPLE = """\
[anthropic]
env = { CLAUDE_CODE_OAUTH_TOKEN = "oauth-secret" }

[zai]
env = { ANTHROPIC_AUTH_TOKEN = "zai-secret", ANTHROPIC_BASE_URL = "https://api.z.ai/api/anthropic" }
public = ["ANTHROPIC_BASE_URL"]

[openai]
files = { ".codex/auth.json" = "~/.config/kun/codex/auth.json" }

[setups.my-setup]
env = { GITHUB_TOKEN = "gh-secret" }
"""


def write(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    path = tmp_path / "credentials.toml"
    path.write_text(text)
    path.chmod(mode)
    return path


def test_absent_file_yields_no_entries(tmp_path):
    loaded = load_credentials(tmp_path / "credentials.toml")

    assert loaded.entries == {}
    assert loaded.setups == {}


def test_loads_entries_and_setups(tmp_path):
    loaded = load_credentials(write(tmp_path, EXAMPLE))

    assert set(loaded.entries) == {"anthropic", "zai", "openai"}
    assert loaded.entries["anthropic"].env == {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-secret"}
    assert loaded.entries["zai"].public == ("ANTHROPIC_BASE_URL",)
    assert set(loaded.setups) == {"my-setup"}
    assert loaded.setups["my-setup"].env == {"GITHUB_TOKEN": "gh-secret"}


def test_file_host_path_expands_home(tmp_path):
    loaded = load_credentials(write(tmp_path, EXAMPLE))

    files = loaded.entries["openai"].files
    assert files == {".codex/auth.json": Path.home() / ".config/kun/codex/auth.json"}


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o400, 0o700])
def test_wrong_mode_is_refused(tmp_path, mode):
    path = write(tmp_path, EXAMPLE, mode)

    with pytest.raises(InputError, match="0600"):
        load_credentials(path)


def test_wrong_owner_is_refused(tmp_path, monkeypatch):
    path = write(tmp_path, EXAMPLE)
    monkeypatch.setattr(credentials, "_current_uid", lambda: os.getuid() + 1)

    with pytest.raises(InputError, match="owned"):
        load_credentials(path)


@pytest.mark.parametrize(
    "text",
    [
        '[a]\nenv = { K = "v" }\npublic = ["OTHER"]\n',
        '[a]\npublic = ["K"]\n',
    ],
    ids=["name not in env", "no env"],
)
def test_public_not_subset_of_env_is_refused(tmp_path, text):
    with pytest.raises(InputError, match="public"):
        load_credentials(write(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        '[a]\nenv = { K = "v" }\ntoken = "x"\n',
        '[setups.s]\nenv = { K = "v" }\npublic = ["K"]\n',
        '[setups.s]\nconcurrency = 2\n',
    ],
    ids=["entry", "setup public", "setup concurrency"],
)
def test_unknown_keys_are_refused(tmp_path, text):
    with pytest.raises(InputError):
        load_credentials(write(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        '[setups]\nenv = { K = "v" }\n',
        '[setups]\nconcurrency = 2\n',
        'setups = "x"\n',
    ],
    ids=["env", "concurrency", "scalar"],
)
def test_entry_named_setups_is_refused(tmp_path, text):
    with pytest.raises(InputError, match="setups"):
        load_credentials(write(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        '[a]\nenv = { "1K" = "v" }\n',
        '[a]\nenv = { K = 1 }\n',
        '["../a"]\nenv = { K = "v" }\n',
        '[a]\nfiles = { "/etc/x" = "/tmp/x" }\n',
        '[a]\nfiles = { "../x" = "/tmp/x" }\n',
        '[a]\nfiles = { "" = "/tmp/x" }\n',
        'a = 1\n',
    ],
    ids=[
        "bad env name",
        "non-string env value",
        "bad entry name",
        "absolute destination",
        "escaping destination",
        "empty destination",
        "scalar entry",
    ],
)
def test_malformed_entries_are_refused(tmp_path, text):
    with pytest.raises(InputError):
        load_credentials(write(tmp_path, text))


@pytest.mark.parametrize("dest", ["./.codex/auth.json", ".codex//auth.json", ".codex/auth.json/", ".codex/./auth.json"])
def test_non_canonical_destination_is_refused(tmp_path, dest):
    text = f'[a]\nfiles = {{ "{dest}" = "/tmp/x" }}\n'

    with pytest.raises(InputError, match="canonical"):
        load_credentials(write(tmp_path, text))


def test_invalid_toml_names_only_its_location(tmp_path):
    with pytest.raises(InputError) as caught:
        load_credentials(write(tmp_path, '[a]\nk-example = 1\nk-example = 2\n'))

    message = str(caught.value)
    assert "k-example" not in message
    assert "invalid TOML" in message
    if sys.version_info >= (3, 14):
        assert "line 3, column 1" in message


@pytest.mark.parametrize(
    ("text", "location"),
    [
        ('[a]\nk-example = 1\n', "entries.a.<hidden key>: "),
        ('[a]\nenv = { k-example = "v" }\n', "entries.a.env.<hidden key>"),
        ('[a]\npublic = "K"\n', "entries.a.public: "),
        ('[setups.s]\nk-example = 1\n', "setups.s.<hidden key>: "),
        ('k-example = 1\n', "entries.<hidden key>: "),
    ],
    ids=["unknown key", "env name", "field", "setup key", "scalar entry"],
)
def test_error_names_the_table_and_field_but_no_other_key(tmp_path, text, location):
    with pytest.raises(InputError) as caught:
        load_credentials(write(tmp_path, text))

    assert location in str(caught.value)
    assert "k-example" not in str(caught.value)


@pytest.mark.parametrize("value", ["4", "0", '"x"'])
def test_legacy_concurrency_key_names_lane_jobs(tmp_path, value):
    text = f'[a]\nenv = {{ K = "v" }}\nconcurrency = {value}\n'

    with pytest.raises(InputError, match="--lane-jobs"):
        load_credentials(write(tmp_path, text))


def test_override_wins_over_family_default():
    loaded = Credentials.model_validate(
        {"anthropic": {"env": {"K": "default"}}, "glm": {"env": {"K": "override"}}}
    )

    assert loaded.resolve("glm", "anthropic").env == {"K": "override"}
    assert loaded.resolve(None, "anthropic").env == {"K": "default"}


def test_missing_entries_resolve_to_none():
    loaded = Credentials.model_validate({"anthropic": {"env": {"K": "default"}}})

    assert loaded.resolve("absent", "anthropic") is None
    assert loaded.resolve(None, "openai") is None


def test_metadata_holds_names_destinations_and_public_values():
    entry = Entry.model_validate(
        {
            "env": {"TOKEN": "t", "BASE_URL": "https://example.test"},
            "public": ["BASE_URL"],
            "files": {".codex/auth.json": "/host/auth.json"},
        }
    )

    assert metadata("zai", entry) == {
        "entry": "zai",
        "env": ["BASE_URL", "TOKEN"],
        "files": [".codex/auth.json"],
        "public": {"BASE_URL": "https://example.test"},
    }


def test_metadata_never_contains_secret_values(tmp_path):
    sentinel = "SENTINEL-7f3a9c"
    text = f"""\
[zai]
env = {{ ANTHROPIC_AUTH_TOKEN = "{sentinel}-token", ANTHROPIC_BASE_URL = "https://api.z.ai" }}
public = ["ANTHROPIC_BASE_URL"]
files = {{ ".codex/auth.json" = "/srv/{sentinel}-host/auth.json" }}

[setups.my-setup]
env = {{ GITHUB_TOKEN = "{sentinel}-gh" }}
files = {{ ".config/gh/hosts.yml" = "/srv/{sentinel}-gh/hosts.yml" }}
"""
    loaded = load_credentials(write(tmp_path, text))

    recorded = [
        metadata("zai", loaded.resolve(None, "zai")),
        metadata("my-setup", loaded.setups["my-setup"]),
    ]
    serialized = json.dumps(recorded)

    assert sentinel not in serialized
    assert "ANTHROPIC_AUTH_TOKEN" in serialized
    assert "https://api.z.ai" in serialized
    assert ".codex/auth.json" in serialized
    assert "GITHUB_TOKEN" in serialized


@pytest.mark.parametrize("name", ["env", "files", "public", "concurrency"])
def test_setup_named_like_an_entry_field_loads(tmp_path, name):
    loaded = load_credentials(write(tmp_path, f'[setups.{name}]\nenv = {{ K = "v" }}\n'))

    assert loaded.setups[name].env == {"K": "v"}
    assert loaded.entries == {}


@pytest.mark.parametrize("name", ["MySetup", "a..b", "a-", "-a"])
def test_setup_secrets_name_must_be_a_docker_component(tmp_path, name):
    with pytest.raises(InputError, match="setups"):
        load_credentials(write(tmp_path, f'[setups."{name}"]\nenv = {{ K = "v" }}\n'))


@pytest.mark.parametrize("name", ["stock", "my-setup", "a.b_c"])
def test_setup_secrets_valid_names_load(tmp_path, name):
    assert set(load_credentials(write(tmp_path, f'[setups."{name}"]\n')).setups) == {name}


def test_mode_owner_and_content_come_from_one_descriptor(tmp_path, monkeypatch):
    path = write(tmp_path, EXAMPLE)
    stat_fds: list[int] = []
    read_fds: list[int] = []
    real_fstat, real_load = os.fstat, credentials.tomllib.load

    def fstat(fd):
        stat_fds.append(fd)
        return real_fstat(fd)

    def load(handle):
        read_fds.append(handle.fileno())
        return real_load(handle)

    def no_path_stat(*args, **kwargs):
        raise AssertionError("credentials must be checked through the open descriptor")

    monkeypatch.setattr(credentials.os, "fstat", fstat)
    monkeypatch.setattr(credentials.tomllib, "load", load)
    monkeypatch.setattr(Path, "stat", no_path_stat)
    monkeypatch.setattr(Path, "lstat", no_path_stat)

    loaded = load_credentials(path)

    assert set(loaded.entries) == {"anthropic", "zai", "openai"}
    assert read_fds and stat_fds == read_fds


RESERVED_VALUE = "reserved-value-9f2c"


@pytest.mark.parametrize("variable", ["PATH", "HOME", "XDG_RUNTIME_DIR", "DOCKER_HOST", "DOCKER_CONFIG"])
def test_reserved_docker_cli_name_in_an_entry_is_an_input_error(tmp_path, variable):
    path = write(tmp_path, f'[anthropic]\nenv = {{ {variable} = "{RESERVED_VALUE}" }}\n')

    with pytest.raises(InputError) as exc:
        load_credentials(path)

    message = str(exc.value)
    assert "anthropic" in message and variable in message
    assert RESERVED_VALUE not in message


@pytest.mark.parametrize("variable", ["PATH", "DOCKER_HOST"])
def test_reserved_docker_cli_name_in_setup_secrets_is_an_input_error(tmp_path, variable):
    path = write(tmp_path, f'[setups.my-setup]\nenv = {{ {variable} = "{RESERVED_VALUE}" }}\n')

    with pytest.raises(InputError) as exc:
        load_credentials(path)

    message = str(exc.value)
    assert "setups.my-setup" in message and variable in message
    assert RESERVED_VALUE not in message


def test_names_that_only_resemble_reserved_ones_load(tmp_path):
    text = '[anthropic]\nenv = { MY_PATH = "a", DOCKERFILE = "b", HOMEDIR = "c" }\n'

    assert set(load_credentials(write(tmp_path, text)).entries["anthropic"].env) == {
        "MY_PATH", "DOCKERFILE", "HOMEDIR",
    }


def test_docker_cli_names_live_in_core():
    from kun import core, runtime

    assert credentials.CLI_ENV_NAMES is core.CLI_ENV_NAMES is runtime.CLI_ENV_NAMES
    assert credentials.CLI_ENV_PREFIX is core.CLI_ENV_PREFIX is runtime.CLI_ENV_PREFIX
