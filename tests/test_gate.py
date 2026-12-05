"""Stored-login gate over probed FakeRuntime images, and the run-time apiKeySource check."""

import inspect
import json
from pathlib import Path

import pytest

from kun import gate as gate_module
from kun.adapters import ParseResult
from kun.adapters.claude_code import ClaudeCode
from kun.adapters.codex import Codex
from fake_runtime import FakeRuntime, HarnessCall
from kun.gate import STORED_LOGIN, check_auth_source, check_image
from kun.probe import Prober

HOME = "/home/agent"
IMAGE = "kun-setup/test:0123456789abcdef"
HOST_UID = HOST_GID = 4242
STOCK_SETTINGS = json.dumps({
    "permissions": {"deny": ["WebFetch", "WebSearch"]},
    "env": {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
}).encode()
STOCK_FILES = {f"{HOME}/.claude/settings.json": STOCK_SETTINGS}
STOCK_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
CLAUDE_ENTRY = frozenset({"CLAUDE_CODE_OAUTH_TOKEN"})


def harness(call: HarnessCall) -> int:
    call.stdout.write(f"{HOST_UID}\n{HOST_GID}\n{HOME}\n1.0.0\n".encode())
    return 0


def probe(adapter, files=None, env=None, runtime=None):
    runtime = runtime or FakeRuntime()
    runtime.register_image(
        IMAGE, env=env if env is not None else STOCK_ENV, user="agent",
        files=files if files is not None else STOCK_FILES, harness=harness,
    )
    return Prober(runtime, host_uid=HOST_UID, host_gid=HOST_GID).probe(IMAGE, adapter)


def gate(result, entry=CLAUDE_ENTRY):
    return check_image(result.facts, result.image_env, entry)


def assert_stored_login(failure, text):
    assert failure is not None
    assert failure.failure_class == STORED_LOGIN
    assert text in failure.reason


def test_clean_stock_like_image_passes():
    claude, codex = ClaudeCode(), Codex()

    assert gate(probe(claude)) is None
    assert gate(probe(codex), entry=frozenset({"OPENAI_API_KEY"})) is None


def test_planted_login_file():
    result = probe(ClaudeCode(), files={**STOCK_FILES, f"{HOME}/.claude/.credentials.json": b"{}"})

    assert_stored_login(gate(result), f"{HOME}/.claude/.credentials.json")


def test_planted_login_file_follows_claude_config_dir():
    result = probe(ClaudeCode(), files={"/cfg/.credentials.json": b"{}"},
                   env={**STOCK_ENV, "CLAUDE_CONFIG_DIR": "/cfg"})

    assert_stored_login(gate(result), "/cfg/.credentials.json")


def test_planted_codex_auth_file():
    result = probe(Codex(), files={f"{HOME}/.codex/auth.json": b"{}"})

    assert_stored_login(gate(result, entry=frozenset()), f"{HOME}/.codex/auth.json")


def test_planted_codex_auth_file_follows_codex_home():
    result = probe(Codex(), files={"/ch/auth.json": b"{}"}, env={**STOCK_ENV, "CODEX_HOME": "/ch"})

    assert_stored_login(gate(result, entry=frozenset()), "/ch/auth.json")


class SymlinkRuntime(FakeRuntime):
    """Plants a symlink in every created container, which FakeImage files cannot express."""

    def __init__(self, path: str, target: str) -> None:
        super().__init__()
        self._link = (path, target)

    def create(self, spec):
        cid = super().create(spec)
        self.fs(cid).symlink(*self._link)
        return cid


@pytest.mark.parametrize(("adapter", "path"), [
    (ClaudeCode(), f"{HOME}/.claude/.credentials.json"),
    (Codex(), f"{HOME}/.codex/auth.json"),
])
def test_symlinked_login_file_is_caught(adapter, path):
    result = probe(adapter, runtime=SymlinkRuntime(path, "/run/secrets/creds"))

    assert_stored_login(gate(result, entry=frozenset()), path)


def test_symlinked_settings_fail_closed():
    path = f"{HOME}/.claude/settings.json"
    result = probe(ClaudeCode(), files={}, runtime=SymlinkRuntime(path, "/opt/settings.json"))

    assert_stored_login(gate(result), path)


def test_unparseable_settings_fail_closed():
    path = f"{HOME}/.claude/settings.json"
    result = probe(ClaudeCode(), files={path: b"{nope"})

    assert_stored_login(gate(result), path)


def test_entry_variable_set_by_image_env():
    result = probe(ClaudeCode(), env={**STOCK_ENV, "CLAUDE_CODE_OAUTH_TOKEN": "sk-planted"})
    failure = gate(result)

    assert_stored_login(failure, "CLAUDE_CODE_OAUTH_TOKEN")
    assert "sk-planted" not in failure.reason


def test_entry_variable_set_by_settings_env():
    settings = json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://proxy.example"}}).encode()
    result = probe(ClaudeCode(), files={f"{HOME}/.claude/settings.json": settings})

    assert gate(result) is None
    assert_stored_login(gate(result, entry=frozenset({"ANTHROPIC_BASE_URL"})), "ANTHROPIC_BASE_URL")


def test_codex_entry_variable_set_by_image_env():
    result = probe(Codex(), env={**STOCK_ENV, "OPENAI_API_KEY": "x"})

    assert gate(result, entry=frozenset()) is None
    assert_stored_login(gate(result, entry=frozenset({"OPENAI_API_KEY"})), "OPENAI_API_KEY")


def test_variables_the_entry_does_not_provide_pass():
    """Only the entry's own variables are gated, not a harness-wide guarded set."""
    result = probe(ClaudeCode(), env={**STOCK_ENV, "ANTHROPIC_API_KEY": "x", "ANTHROPIC_BASE_URL": "y"})

    assert gate(result) is None


def test_setup_secrets_are_not_gated():
    settings = json.dumps({"env": {"MY_MCP_TOKEN": "x"}}).encode()
    result = probe(ClaudeCode(), files={f"{HOME}/.claude/settings.json": settings})

    assert gate(result) is None
    assert "secret_vars" not in inspect.signature(check_image).parameters


def test_settings_relocating_config_dir_is_not_gated():
    settings = json.dumps({"env": {"CLAUDE_CONFIG_DIR": "/elsewhere"}}).encode()
    result = probe(ClaudeCode(), files={f"{HOME}/.claude/settings.json": settings})

    assert gate(result) is None


def test_unexpected_api_key_source():
    failure = check_auth_source(ClaudeCode(), ParseResult(auth_source="apiKeyHelper", auth_event=True))

    assert_stored_login(failure, "apiKeyHelper")


def test_api_key_source_is_none_without_an_api_key_entry():
    adapter = ClaudeCode()
    parsed = ParseResult(auth_source="none", auth_event=True)

    assert check_auth_source(adapter, parsed) is None
    assert check_auth_source(adapter, parsed, CLAUDE_ENTRY) is None
    assert_stored_login(check_auth_source(adapter, parsed, frozenset({"ANTHROPIC_API_KEY"})), "'none'")


def test_api_key_source_is_the_key_when_the_entry_provides_it():
    adapter = ClaudeCode()
    parsed = ParseResult(auth_source="ANTHROPIC_API_KEY", auth_event=True)

    assert check_auth_source(adapter, parsed, frozenset({"ANTHROPIC_API_KEY"})) is None
    assert_stored_login(check_auth_source(adapter, parsed, CLAUDE_ENTRY), "ANTHROPIC_API_KEY")


def test_init_event_without_api_key_source_is_unexpected():
    failure = check_auth_source(ClaudeCode(), ParseResult(auth_event=True))

    assert_stored_login(failure, "init event reported no apiKeySource")


def test_gate_reads_the_api_key_source_from_the_adapter():
    class KeyedCodex(Codex):
        api_key_source = "OPENAI_API_KEY"

    parsed = ParseResult(auth_source="OPENAI_API_KEY", auth_event=True)

    assert check_auth_source(KeyedCodex(), parsed, frozenset({"OPENAI_API_KEY"})) is None
    assert_stored_login(check_auth_source(KeyedCodex(), parsed), "OPENAI_API_KEY")
    assert "claude-code" not in Path(gate_module.__file__).read_text(encoding="utf-8")


def test_no_init_event_or_no_auth_source_adapter_passes():
    assert check_auth_source(ClaudeCode(), ParseResult()) is None
    assert check_auth_source(Codex(), ParseResult(auth_source="anything", auth_event=True)) is None
