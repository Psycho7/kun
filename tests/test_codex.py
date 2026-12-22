"""codex adapter: argv, probe facts, placement and the parser fixtures."""

import json
from pathlib import Path

import pytest

from kun.adapters import ParseResult, PlacedFile, ProbeFacts, RunFiles
from kun.adapters.codex import Codex
from kun.classify import RunFacts, classify
from kun.credentials import Entry

HOME = "/home/agent"

TURN_COMPLETED = (
    '{"type":"turn.completed","usage":{"input_tokens":72319,"cached_input_tokens":53248,'
    '"cache_write_input_tokens":0,"output_tokens":1475,"reasoning_output_tokens":602}}\n'
)
SESSION_META = '{"timestamp":"t0","type":"session_meta","payload":{"id":"session-secret"}}'
TURN_CONTEXT = (
    '{"timestamp":"t1","type":"turn_context","payload":{"model":"context-model","effort":"low"}}'
)
RESPONSE_ITEM = '{"timestamp":"t2","type":"response_item","payload":{"text":"conversation-secret"}}'
ROLLOUT = "\n".join([SESSION_META, "not json", TURN_CONTEXT, RESPONSE_ITEM]) + "\n"
ROLLOUT_PATH = "2026/01/01/rollout-x.jsonl"


def token_count(usage: dict) -> str:
    """A rollout token_count record; total_token_usage is cumulative over the session."""
    info = {"total_token_usage": usage, "last_token_usage": usage}
    return json.dumps({"timestamp": "t3", "type": "event_msg",
                       "payload": {"type": "token_count", "info": info}}) + "\n"


# The first token_count of a session carries no info yet.
TOKEN_COUNT_NULL = '{"timestamp":"t3","type":"event_msg","payload":{"type":"token_count","info":null}}\n'
ROLLOUT_USAGE = {"input_tokens": 72319, "cached_input_tokens": 53248, "cache_write_input_tokens": 0,
                 "output_tokens": 1475, "reasoning_output_tokens": 602}
REROUTE = ('{"type":"item.completed","item":{"id":"item_0","type":"error",'
           '"message":"model rerouted: context-model -> rerouted-model (high demand)"}}\n')
CODEX_TOKENS = {"input": 19071, "cached_input": 53248, "cache_write": 0, "output": 1475}
CODEX_USAGE_LIMIT = (
    '{"type":"error","message":"You\'ve hit your usage limit. Try again in 2 hours."}'
)
CODEX_TURN_FAILED_429 = "\n".join([
    '{"type":"turn.started"}',
    '{"type":"turn.failed","error":{"message":"exceeded retry limit, last status:'
    ' 429 Too Many Requests"}}',
])
CODEX_ERROR = "\n".join([
    '{"type":"error","message":"stream disconnected before completion"}',
    '{"type":"turn.failed","error":{"message":"stream disconnected before completion"}}',
])
# A reroute notice is an item, not a failure.
CODEX_REROUTE_EVENT = ('{"type":"item.completed","item":{"id":"item_0","type":"error",'
                       '"message":"model rerouted: a -> b (rate limit)"}}')

# Kun additions.
CODEX_INSUFFICIENT_QUOTA_429 = (
    '{"type":"error","message":"unexpected status 429 Too Many Requests:'
    ' {\\"error\\":{\\"type\\":\\"insufficient_quota\\"}}"}'
)
SESSION_META_VERSION = (
    '{"timestamp":"t0","type":"session_meta","payload":{"id":"s","cli_version":"0.160.1"}}'
)


def parse(transcript: str, stderr: str = "", session: dict[str, str] | None = None) -> ParseResult:
    return Codex().parse(RunFiles(
        transcript=transcript.encode(), stderr=stderr.encode(),
        session={path: text.encode() for path, text in (session or {}).items()},
    ))


# command

def test_command_argv_without_setup_args() -> None:
    assert Codex().command("model-x", "high") == [
        "codex", "exec", "--json", "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox", "--model", "model-x",
        "-c", 'model_reasoning_effort="high"', "-",
    ]


# parse: fixtures

def test_turn_completed_without_session_gives_no_model() -> None:
    result = parse(TURN_COMPLETED)

    assert not hasattr(result, "usage")
    assert result.reported_model is None
    assert result.auth_source is None


def test_turn_context_gives_model_and_effort() -> None:
    result = parse(TURN_COMPLETED, session={ROLLOUT_PATH: ROLLOUT})

    assert result.reported_model == "context-model"
    assert result.effort == {"effort": "low"}


def test_turn_context_with_ordinal() -> None:
    ordinal = '{"timestamp":"t1","ordinal":7,"type":"turn_context","payload":{"model":"paged-model"}}'

    result = parse(TURN_COMPLETED, session={ROLLOUT_PATH: ROLLOUT.replace(TURN_CONTEXT, ordinal)})

    assert result.reported_model == "paged-model"


def test_reroute_overrides_turn_context() -> None:
    result = parse(REROUTE + TURN_COMPLETED, session={ROLLOUT_PATH: ROLLOUT})

    assert result.reported_model == "rerouted-model"
    assert result.error is None


def test_transcript_error_is_recorded() -> None:
    result = parse(CODEX_ERROR, "stderr-noise\n")

    assert result.error == "stream disconnected before completion"
    assert result.rate_signal is None


def test_error_falls_back_to_stderr_without_a_transcript_error() -> None:
    result = parse(CODEX_REROUTE_EVENT, "boom\n")

    assert result.error == "boom"
    assert result.rate_signal is None


# tokens: the last rollout token_count, structural zero vs unknown

def with_usage(usage: dict) -> dict[str, str]:
    return {ROLLOUT_PATH: ROLLOUT + token_count(usage)}


def test_tokens_come_from_the_last_rollout_token_count() -> None:
    early = token_count({"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1})
    session = {ROLLOUT_PATH: ROLLOUT + TOKEN_COUNT_NULL + early + token_count(ROLLOUT_USAGE)}

    assert parse("", session=session).tokens == {"context-model": CODEX_TOKENS}


def test_turn_completed_is_not_a_token_source() -> None:
    assert parse(TURN_COMPLETED, session=with_usage(ROLLOUT_USAGE)).tokens == {"context-model": CODEX_TOKENS}


def test_turn_completed_without_token_count_is_unknown_tokens() -> None:
    assert parse(TURN_COMPLETED, session={ROLLOUT_PATH: ROLLOUT}).tokens is None


def test_rollout_without_token_count_is_zero_tokens() -> None:
    assert parse("", session={ROLLOUT_PATH: ROLLOUT + TOKEN_COUNT_NULL}).tokens == {}


def test_no_rollout_is_unknown_tokens() -> None:
    assert parse(TURN_COMPLETED).tokens is None


def test_count_the_route_lacks_is_zero() -> None:
    usage = {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 3}

    tokens = parse("", session=with_usage(usage)).tokens["context-model"]

    assert tokens == {"input": 6, "cached_input": 4, "cache_write": 0, "output": 3}


def test_cache_write_is_always_zero() -> None:
    usage = {"input_tokens": 10, "cached_input_tokens": 4, "cache_write_input_tokens": 7, "output_tokens": 3}

    assert parse("", session=with_usage(usage)).tokens["context-model"]["cache_write"] == 0


def test_count_missing_from_reported_usage_is_unknown() -> None:
    usage = {"cached_input_tokens": 4, "output_tokens": 3}

    tokens = parse("", session=with_usage(usage)).tokens["context-model"]

    assert tokens["input"] is None
    assert tokens["output"] == 3


# parse: rate signals (one rule per test)

def test_usage_limit_is_quota() -> None:
    result = parse(CODEX_USAGE_LIMIT)

    assert result.rate_signal == "quota"
    assert "usage limit" in result.error


def test_insufficient_quota_beats_http_429() -> None:
    assert parse(CODEX_INSUFFICIENT_QUOTA_429).rate_signal == "quota"


def test_turn_failed_429_is_throttled() -> None:
    result = parse(CODEX_TURN_FAILED_429)

    assert result.rate_signal == "throttled"
    assert "429 Too Many" in result.error


def test_stderr_is_never_a_signal() -> None:
    result = parse("", "ERROR: unexpected status 429 Too Many Requests\n")

    assert result.rate_signal is None
    assert "unexpected status 429" in result.error


def test_mcp_401_in_stderr_is_not_auth() -> None:
    stderr = "ERROR rmcp: MCP server jira: 401 Unauthorized\n"

    assert parse(CODEX_ERROR, stderr).auth_error is False
    assert parse("", stderr).auth_error is False


def test_only_the_terminal_error_event_is_read() -> None:
    retry = '{"type":"error","message":"Reconnecting... 1/5 (unexpected status 429 Too Many Requests)"}'

    assert parse(retry + "\n" + CODEX_ERROR).rate_signal is None
    # A retry still pending when the run ends is the terminal error.
    assert parse(CODEX_ERROR + "\n" + retry).rate_signal == "throttled"


@pytest.mark.parametrize("later", [
    '{"type":"turn.started"}',
    '{"type":"item.started","item":{"id":"item_1","type":"command_execution"}}',
    '{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"x"}}',
    TURN_COMPLETED.strip(),
])
def test_a_later_turn_or_item_event_clears_a_recovered_error(later: str) -> None:
    retry = '{"type":"error","message":"Reconnecting... 1/5 (unexpected status 429 Too Many Requests)"}'

    result = parse(retry + "\n" + later + "\n")

    assert result.rate_signal is None
    assert result.auth_error is False


def test_a_recovered_429_followed_by_a_timeout_is_timeout() -> None:
    retry = '{"type":"error","message":"Reconnecting... 1/5 (unexpected status 429 Too Many Requests)"}'
    transcript = "\n".join([
        '{"type":"turn.started"}', retry,
        '{"type":"item.started","item":{"id":"item_1","type":"command_execution"}}',
    ]) + "\n"

    failure = classify(RunFacts(parse=parse(transcript), exit_code=137, timed_out=True, timeout_s=60))

    assert failure.failure_class == "timeout"


@pytest.mark.parametrize("message", ["error at line 429", "exit 401", "request 529 failed"])
def test_bare_status_numbers_in_text_are_not_signals(message: str) -> None:
    result = parse(f'{{"type":"turn.failed","error":{{"message":"{message}"}}}}')

    assert result.rate_signal is None
    assert result.auth_error is False


@pytest.mark.parametrize("message", ["stream error: rate limit exceeded", "upstream overloaded",
                                     "unexpected status 529",
                                     "Selected model is at capacity. Please try a different model."])
def test_rate_text_with_context_is_throttled(message: str) -> None:
    assert parse(f'{{"type":"error","message":"{message}"}}').rate_signal == "throttled"


def test_reroute_notice_mentioning_rate_limit_is_not_a_signal() -> None:
    assert parse(CODEX_REROUTE_EVENT).rate_signal is None


# components and version

def test_components_stay_unknown() -> None:
    assert parse(TURN_COMPLETED).components == {
        "tool": None, "mcp_server": None, "plugin": None, "skill": None,
    }


def test_harness_version_from_session_meta() -> None:
    session = {ROLLOUT_PATH: SESSION_META_VERSION + "\n" + TURN_CONTEXT + "\n"}

    assert parse(TURN_COMPLETED, session=session).harness_version == "0.160.1"
    assert parse(TURN_COMPLETED).harness_version is None


# probe

def test_probe_paths_default_and_remapped() -> None:
    assert Codex().probe_paths(HOME, {}) == ("/home/agent/.codex/auth.json",)
    assert Codex().probe_paths(HOME, {"CODEX_HOME": "/ch"}) == ("/ch/auth.json",)


def test_parse_probe_clean_image() -> None:
    facts = Codex().parse_probe({}, HOME, {"PATH": "/b"})

    assert facts == ProbeFacts(home=HOME, config_dir="/home/agent/.codex",
                               env_names=frozenset({"PATH"}))


def test_parse_probe_finds_auth_json() -> None:
    facts = Codex().parse_probe({"/home/agent/.codex/auth.json": b"{}"}, HOME, {})

    assert facts.login_files == ("/home/agent/.codex/auth.json",)


# placement

def test_place_remaps_auth_json_and_writes_it_back(tmp_path: Path) -> None:
    source = tmp_path / "auth.json"
    entry = Entry(files={".codex/auth.json": source})

    placement = Codex().place(entry, ProbeFacts(home=HOME, config_dir="/ch"))

    placed = PlacedFile(source=source, dest="/ch/auth.json", mode=0o600)
    assert placement.env_names == ()
    assert placement.files == (placed,)
    assert placement.write_back == (placed,)


def test_place_api_key_by_name() -> None:
    placement = Codex().place(Entry(env={"CODEX_API_KEY": "secret"}),
                              ProbeFacts(home=HOME, config_dir="/home/agent/.codex"))

    assert placement.env_names == ("CODEX_API_KEY",)
    assert placement.files == ()
    assert "secret" not in repr(placement)


def test_session_paths() -> None:
    assert Codex.session_paths == (".codex/sessions",)
    assert Codex().container_path(".codex/sessions",
                                  ProbeFacts(home=HOME, config_dir="/ch")) == "/ch/sessions"


# parse: auth failures

@pytest.mark.parametrize("transcript", [
    '{"type":"error","message":"unexpected status 401 Unauthorized: Missing bearer"}',
    # Codex 0.162.1 with an invalid ChatGPT login.
    '{"type":"turn.failed","error":{"message":"workspace routing discovery unauthorized (401)"}}',
    '{"type":"turn.failed","error":{"message":"Your access token could not be refreshed because'
    ' your refresh token was already used. Please log out and sign in again."}}',
])
def test_401_or_reused_refresh_token_is_an_auth_error(transcript: str) -> None:
    assert parse(transcript).auth_error is True


def test_other_errors_are_not_auth_errors() -> None:
    assert parse(CODEX_ERROR).auth_error is False
    assert parse(CODEX_USAGE_LIMIT).auth_error is False
