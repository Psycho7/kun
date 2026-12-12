"""claude-code adapter: argv, probe facts, placement and the parser fixtures."""

import json
from pathlib import Path
from typing import get_args

import pytest

from kun.adapters import ComponentStatus, ParseResult, PlacedFile, ProbeFacts, RunFiles
from kun.adapters.claude_code import ClaudeCode
from kun.credentials import Entry

HOME = "/home/agent"

TRANSCRIPT = (
    '{"type":"assistant","message":{"model":"first-model"}}\n'
    '{"type":"system","subtype":"init","model":"init-model","tools":["Bash","Read"],'
    '"mcp_servers":[{"name":"claude.ai Docs","status":"pending","scope":"dropped"}],'
    '"apiKeySource":"none","per_turn_effort_active":true,"session_id":"dropped"}\n'
    '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed"}}\n'
    '{"type":"assistant","message":{"model":"last-model"}}\n'
    '{"type":"result","usage":{"input_tokens":7,"cache_creation_input_tokens":100,'
    '"cache_read_input_tokens":2000,"output_tokens":300,'
    '"output_tokens_details":{"thinking_tokens":40}},"total_cost_usd":0.25,"num_turns":3,'
    '"duration_ms":1200,"modelUsage":{'
    '"init-model":{"inputTokens":6,"outputTokens":250,"cacheReadInputTokens":1500,'
    '"cacheCreationInputTokens":80,"thinkingTokens":30,"costUSD":0.2},'
    '"helper-model":{"inputTokens":1,"outputTokens":50,"cacheReadInputTokens":500,'
    '"cacheCreationInputTokens":20,"thinkingTokens":10,"costUSD":0.05}},"result":"dropped",'
    '"is_error":false,"api_error_status":null}\n'
)
CLAUDE_ALLOWED = ('{"type":"rate_limit_event","rate_limit_info":{"status":"allowed",'
                  '"rateLimitType":"five_hour","overageStatus":"rejected"}}')
CLAUDE_REJECTED = "\n".join([
    '{"type":"system","subtype":"init","model":"claude-x"}',
    CLAUDE_ALLOWED,
    '{"type":"rate_limit_event","rate_limit_info":{"status":"rejected",'
    '"rateLimitType":"five_hour","resetsAt":946684800,"overageStatus":"rejected"}}',
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":null,'
    '"result":"You are out of extra usage - resets 3pm"}',
])
CLAUDE_API_429 = (
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":429,'
    '"result":"API Error: Request rejected"}'
)
CLAUDE_RATE_LIMIT_TEXT = (
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":null,'
    '"result":"Rate limit reached for requests"}'
)
CLAUDE_API_500 = "\n".join([
    CLAUDE_ALLOWED,
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":500,'
    '"result":"API Error: 500 Internal server error"}',
])

# Kun additions for the section 4 rate rules.
CLAUDE_REJECTED_429 = CLAUDE_REJECTED.replace(
    '"api_error_status":null', '"api_error_status":429'
)
CLAUDE_API_529 = (
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":529,'
    '"result":"API Error: Overloaded"}'
)
# Z.ai's 5-hour cap through Claude Code, from a live transcript.
ZAI_429 = json.dumps({
    "type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
    "result": "API Error: Request rejected (429) · [1308][Usage limit reached for 5 hour."
              " Your limit will reset at 2000-01-01 00:00:00][202601010000000000000000000000]",
})
# Z.ai's out-of-balance rejection, from a live transcript.
ZAI_BALANCE_429 = json.dumps({
    "type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
    "result": "API Error: Request rejected (429) · [1113][Insufficient balance or no resource"
              " package. Please recharge.][202601010000000000000000000000]",
})
CLAUDE_BILLING = (
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":400,'
    '"result":"Credit balance is too low"}'
)
INIT_COMPONENTS = json.dumps({
    "type": "system", "subtype": "init", "model": "m", "apiKeySource": "ANTHROPIC_API_KEY",
    "claude_code_version": "2.3.4", "tools": ["Bash", "Read"],
    "mcp_servers": [{"name": "docs", "status": "connected"},
                    {"name": "jira", "status": "failed"},
                    {"name": "slow", "status": "pending"}],
    "plugins": [{"name": "fmt", "path": "/p/fmt"}, {"name": "lint", "path": "/p/lint"}],
    "plugin_errors": [{"plugin": "lint", "error": "bad manifest"}],
    "skills": ["review"],
})


def parse(transcript: str, stderr: str = "") -> ParseResult:
    return ClaudeCode().parse(RunFiles(transcript=transcript.encode(), stderr=stderr.encode()))


def result_line(model_usage: dict) -> str:
    return json.dumps({"type": "result", "usage": {"input_tokens": 1}, "total_cost_usd": 0.5,
                       "modelUsage": model_usage}) + "\n"


# command

def test_command_argv_without_setup_args() -> None:
    assert ClaudeCode().command("model-x", "high") == [
        "claude", "-p", "--output-format", "stream-json", "--verbose",
        "--dangerously-skip-permissions", "--model", "model-x", "--effort", "high",
    ]


# parse: fixtures

def test_ok_transcript_metadata() -> None:
    result = parse(TRANSCRIPT)

    assert result.reported_model == "init-model"
    assert not hasattr(result, "usage")
    assert result.auth_source == "none"
    assert result.effort == {"per_turn_effort_active": True}
    assert result.error is None
    assert result.rate_signal is None


def test_tokens_are_per_model() -> None:
    assert parse(TRANSCRIPT).tokens == {
        "init-model": {"input": 6, "cached_input": 1500, "cache_write": 80, "output": 250},
        "helper-model": {"input": 1, "cached_input": 500, "cache_write": 20, "output": 50},
    }


def test_result_with_empty_model_usage_is_zero_tokens() -> None:
    assert parse('{"type":"result","is_error":true,"modelUsage":{}}\n').tokens == {}


@pytest.mark.parametrize("transcript", [
    '{"type":"system","subtype":"init","model":"m"}\n',
    '{"type":"result","is_error":true,"usage":{"input_tokens":5}}\n',
], ids=["no result event", "no modelUsage key"])
def test_unreported_model_usage_is_unknown_tokens(transcript: str) -> None:
    assert parse(transcript).tokens is None


def test_unreported_count_is_unknown_not_zero() -> None:
    model_usage = {"glm-5.3": {"inputTokens": 5, "outputTokens": 9}}

    tokens = parse(result_line(model_usage)).tokens["glm-5.3"]

    assert tokens["cache_write"] is None
    assert tokens["cached_input"] is None
    assert tokens["input"] == 5


def test_reported_model_falls_back_to_first_assistant() -> None:
    transcript = "".join(line + "\n" for line in TRANSCRIPT.splitlines() if '"system"' not in line)

    assert parse(transcript).reported_model == "first-model"


def test_transcript_error_is_recorded_with_status() -> None:
    result = parse(CLAUDE_API_500, "stderr-noise\n")

    assert result.error == "API Error: 500 Internal server error (api_error_status 500)"
    assert result.rate_signal is None


def test_error_falls_back_to_stderr_tail() -> None:
    stderr = "x" * 3000 + "\nboom\n"

    error = parse('{"type":"assistant","message":{}}\n', stderr).error

    assert error.endswith("boom")
    assert len(error) <= 2000


# parse: rate signals (one rule per test)

def test_quota_from_rejected_rate_limit_event_with_reset_time() -> None:
    result = parse(CLAUDE_REJECTED)

    assert result.rate_signal == "quota"
    assert result.reset_at == 946684800
    assert "resets 3pm" in result.error


def test_quota_signal_beats_http_429() -> None:
    assert parse(CLAUDE_REJECTED_429).rate_signal == "quota"


def test_billing_error_on_api_key_route_is_quota() -> None:
    assert parse(CLAUDE_BILLING).rate_signal == "quota"


@pytest.mark.parametrize("transcript", [CLAUDE_API_429, CLAUDE_API_529, CLAUDE_RATE_LIMIT_TEXT])
def test_http_429_529_or_rate_limit_text_without_exhaustion_is_throttled(transcript: str) -> None:
    result = parse(transcript)

    assert result.rate_signal == "throttled"
    assert result.reset_at is None


def test_a_window_reset_time_is_never_a_throttle_wait() -> None:
    """No ported fixture has a structured Retry-After for a throttled run. A non-rejected
    rate_limit_event's resetsAt is the usage window's reset, not a retry time, so it never
    feeds the throttle pause."""
    window = ('{"type":"rate_limit_event","rate_limit_info":{"status":"allowed_warning",'
              '"rateLimitType":"five_hour","resetsAt":946684800}}')

    result = parse(window + "\n" + CLAUDE_API_529)

    assert result.rate_signal == "throttled"
    assert result.reset_at is None


def test_rate_limit_text_in_stderr_is_throttled() -> None:
    assert parse("", "ERROR: unexpected status 429 Too Many Requests\n").rate_signal == "throttled"


def test_zai_usage_cap_1308_is_quota_on_a_base_url_route() -> None:
    """The reset time carries no timezone, so it stays unparsed."""
    entry_vars = frozenset({"ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"})
    files = RunFiles(transcript=ZAI_429.encode(), entry_vars=entry_vars)

    result = ClaudeCode().parse(files)

    assert result.rate_signal == "quota"
    assert result.reset_at is None


def test_usage_limit_without_a_provider_code_is_throttled_on_a_base_url_route() -> None:
    transcript = json.dumps({
        "type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
        "result": "API Error: Usage limit reached",
    })
    files = RunFiles(transcript=transcript.encode(), entry_vars=frozenset({"ANTHROPIC_BASE_URL"}))

    assert ClaudeCode().parse(files).rate_signal == "throttled"


def test_usage_limit_on_the_anthropic_route_is_quota() -> None:
    transcript = json.dumps({
        "type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
        "result": "Claude AI usage limit reached",
    }).encode()
    oauth = RunFiles(transcript=transcript, entry_vars=frozenset({"CLAUDE_CODE_OAUTH_TOKEN"}))

    assert ClaudeCode().parse(oauth).rate_signal == "quota"
    assert ClaudeCode().parse(RunFiles(transcript=transcript)).rate_signal == "quota"


def test_a_process_id_1308_in_stderr_is_not_quota() -> None:
    result = parse('{"type":"assistant","message":{}}\n', "node[1308]: something unrelated\n")

    assert result.rate_signal != "quota"


def test_zai_insufficient_balance_is_quota_on_a_base_url_route() -> None:
    entry_vars = frozenset({"ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"})
    files = RunFiles(transcript=ZAI_BALANCE_429.encode(), entry_vars=entry_vars)

    assert ClaudeCode().parse(files).rate_signal == "quota"


def test_rejected_rate_limit_event_stays_quota_on_a_base_url_route() -> None:
    files = RunFiles(transcript=CLAUDE_REJECTED.encode(), entry_vars=frozenset({"ANTHROPIC_BASE_URL"}))

    assert ClaudeCode().parse(files).rate_signal == "quota"


def test_usage_limit_reached_text_is_quota() -> None:
    assert parse("", "Claude AI usage limit reached|946684800\n").rate_signal == "quota"


CLI_CRASH = ("file:///usr/lib/node_modules/@anthropic-ai/claude-code/cli.js:2:429\n"
             "TypeError: Cannot read properties of undefined\n"
             "    at file:///usr/lib/node_modules/@anthropic-ai/claude-code/cli.js:2:401\n")


def test_bare_status_numbers_in_a_crash_are_not_signals() -> None:
    result = parse('{"type":"assistant","message":{}}\n', CLI_CRASH)

    assert result.rate_signal is None
    assert result.auth_error is False


def test_bare_status_numbers_in_result_text_are_not_signals() -> None:
    crash = json.dumps({"type": "result", "is_error": True, "api_error_status": None,
                        "result": "Error at cli.js:2:429 and cli.js:3:529, code 401"})

    result = parse(crash)

    assert result.rate_signal is None
    assert result.auth_error is False


@pytest.mark.parametrize("text", [
    "API Error: 429 rate_limit_error", "API Error: 529 overloaded_error", "status 429",
    "Too Many Requests", "Overloaded",
])
def test_rate_text_with_context_is_throttled(text: str) -> None:
    transcript = json.dumps({"type": "result", "is_error": True, "result": text})

    assert parse(transcript).rate_signal == "throttled"


def test_401_text_counts_only_in_an_api_error_line() -> None:
    assert parse("", "API Error: 401 Unauthorized\n").auth_error is True
    assert parse("", "MCP server jira: 401 Unauthorized\n").auth_error is False


def test_allowed_rate_limit_events_are_telemetry_only() -> None:
    assert parse(CLAUDE_ALLOWED + "\n" + TRANSCRIPT).rate_signal is None
    assert parse(CLAUDE_API_500).rate_signal is None


# parse: components and version

def test_components_from_init_event() -> None:
    result = parse(INIT_COMPONENTS + "\n")

    assert result.components == {
        "tool": {"Bash": "loaded", "Read": "loaded"},
        "mcp_server": {"docs": "loaded", "jira": "failed", "slow": "unknown"},
        "plugin": {"fmt": "loaded", "lint": "failed"},
        "skill": {"review": "loaded"},
    }
    assert result.auth_source == "ANTHROPIC_API_KEY"
    assert result.harness_version == "2.3.4"


def test_auth_event_marks_an_init_event_even_without_api_key_source() -> None:
    no_source = parse('{"type":"system","subtype":"init","model":"m"}\n')

    assert no_source.auth_event is True
    assert no_source.auth_source is None
    assert parse(INIT_COMPONENTS + "\n").auth_event is True
    assert parse('{"type":"assistant","message":{}}\n').auth_event is False


def test_components_unknown_when_not_reported() -> None:
    assert parse(TRANSCRIPT).components == {
        "tool": {"Bash": "loaded", "Read": "loaded"},
        "mcp_server": {"claude.ai Docs": "unknown"},
        "plugin": None,
        "skill": None,
    }
    assert parse("").components == {"tool": None, "mcp_server": None, "plugin": None,
                                     "skill": None}


def test_component_statuses_are_loaded_failed_or_unknown() -> None:
    assert set(get_args(ComponentStatus)) == {"loaded", "failed", "unknown"}


# probe

def test_probe_paths_default_and_remapped() -> None:
    adapter = ClaudeCode()

    assert adapter.probe_paths(HOME, {}) == (
        "/home/agent/.claude/.credentials.json",
        "/home/agent/.claude/settings.json",
    )
    assert adapter.probe_paths(HOME, {"CLAUDE_CONFIG_DIR": "/cfg"}) == (
        "/cfg/.credentials.json", "/cfg/settings.json",
    )
    assert adapter.login_paths == (".claude/.credentials.json",)


def test_parse_probe_clean_image() -> None:
    settings = json.dumps({"env": {"DISABLE_UPDATES": "1"}, "permissions": {"deny": ["WebFetch"]}})

    facts = ClaudeCode().parse_probe(
        {"/home/agent/.claude/settings.json": settings.encode()}, HOME, {"PATH": "/usr/bin"}
    )

    assert facts == ProbeFacts(
        home=HOME, config_dir="/home/agent/.claude",
        env_names=frozenset({"PATH", "DISABLE_UPDATES"}),
    )


def test_parse_probe_finds_the_login_file_and_settings_env_in_the_config_dir() -> None:
    files = {
        "/cfg/.credentials.json": b"{}",
        "/cfg/settings.json": json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://x"},
                                          "apiKeyHelper": "/bin/key"}).encode(),
    }

    facts = ClaudeCode().parse_probe(files, HOME, {"CLAUDE_CONFIG_DIR": "/cfg"})

    assert facts == ProbeFacts(
        home=HOME, config_dir="/cfg", login_files=("/cfg/.credentials.json",),
        env_names=frozenset({"CLAUDE_CONFIG_DIR", "ANTHROPIC_BASE_URL"}),
    )


@pytest.mark.parametrize("settings", [b"{nope", b"[]", json.dumps({"env": ["X"]}).encode()])
def test_unreadable_settings_are_recorded(settings: bytes) -> None:
    facts = ClaudeCode().parse_probe({"/home/agent/.claude/settings.json": settings}, HOME, {})

    assert facts.unreadable == ("/home/agent/.claude/settings.json",)


# placement

def test_place_env_names_and_files(tmp_path: Path) -> None:
    source = tmp_path / "creds.json"
    entry = Entry(env={"CLAUDE_CODE_OAUTH_TOKEN": "secret", "API_TIMEOUT_MS": "1"},
                  files={".claude/.credentials.json": source, ".config/x.json": source})

    placement = ClaudeCode().place(entry, ProbeFacts(home=HOME, config_dir="/cfg"))

    assert placement.env_names == ("API_TIMEOUT_MS", "CLAUDE_CODE_OAUTH_TOKEN")
    assert placement.files == (
        PlacedFile(source=source, dest="/cfg/.credentials.json", mode=0o600),
        PlacedFile(source=source, dest="/home/agent/.config/x.json", mode=0o600),
    )
    assert placement.write_back == ()
    assert "secret" not in repr(placement)


def test_session_paths_follow_config_dir() -> None:
    adapter = ClaudeCode()

    assert adapter.session_paths == (".claude/projects",)
    assert adapter.container_path(".claude/projects",
                                  ProbeFacts(home=HOME, config_dir="/cfg")) == "/cfg/projects"
    assert adapter.container_path(".claude/projects", ProbeFacts(
        home=HOME, config_dir="/home/agent/.claude")) == "/home/agent/.claude/projects"


# parse: auth failures (wording unverified against live transcripts)

CLAUDE_AUTH_401 = json.dumps({
    "type": "result", "is_error": True, "api_error_status": 401,
    "result": "Failed to authenticate. API Error: 401 authentication_error",
}) + "\n"


def test_http_401_is_an_auth_error() -> None:
    assert parse(CLAUDE_AUTH_401).auth_error is True


@pytest.mark.parametrize("stderr", [
    "Invalid API key · Please run /login\n",
    "OAuth token has expired. Please obtain a new token or refresh your existing token.\n",
])
def test_invalid_credentials_text_is_an_auth_error(stderr: str) -> None:
    assert parse('{"type":"assistant","message":{}}\n', stderr).auth_error is True


def test_other_errors_are_not_auth_errors() -> None:
    assert parse(CLAUDE_API_500).auth_error is False
    assert parse(CLAUDE_REJECTED).auth_error is False


def test_plugin_error_names_drop_the_marketplace() -> None:
    init = json.dumps({
        "type": "system", "subtype": "init", "plugins": [{"name": "fmt"}, {"name": "lint@market"}],
        "plugin_errors": [{"plugin": "lint@market", "error": "bad"}, "broken@corp"],
    })

    assert parse(init + "\n").components["plugin"] == {"fmt": "loaded", "lint": "failed", "broken": "failed"}


# deeply nested JSON from the container

DEEP = "[" * 100_000 + "]" * 100_000


def test_a_deeply_nested_transcript_line_is_skipped() -> None:
    result = parse(DEEP + "\n" + TRANSCRIPT)

    assert result.reported_model == "init-model"
    assert result.tokens == parse(TRANSCRIPT).tokens


def test_deeply_nested_settings_are_unreadable() -> None:
    facts = ClaudeCode().parse_probe({"/home/agent/.claude/settings.json": DEEP.encode()}, HOME, {})

    assert facts.unreadable == ("/home/agent/.claude/settings.json",)
