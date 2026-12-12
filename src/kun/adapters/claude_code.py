"""The claude-code adapter: argv and stream-json parser."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import PurePosixPath
import re
from typing import Any

from kun.adapters import (
    Adapter,
    Components,
    ComponentStatus,
    ParseResult,
    ProbeFacts,
    RateSignal,
    RunFiles,
    Tokens,
    events,
)
from kun.core import tail

_CREDENTIALS = ".credentials.json"
_SETTINGS = "settings.json"
# Effort signals copied from the init event under their raw names.
_INIT_FIELDS = ("per_turn_effort_active",)

# Normalized counts from modelUsage (from 10 dev runs): inputTokens excludes cache
# reads and writes, and thinking is billed as output.
_TOKENS = {
    "input": "inputTokens",
    "cached_input": "cacheReadInputTokens",
    "cache_write": "cacheCreationInputTokens",
    "output": "outputTokens",
}

_HTTP_UNAUTHORIZED = 401
_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_OVERLOADED = 529
_THROTTLE_STATUSES = frozenset({_HTTP_TOO_MANY_REQUESTS, _HTTP_OVERLOADED})
_RATE_REJECTED = "rejected"
# Explicit exhaustion: an API-key account out of credit (unverified wording), Z.ai's error 1113
# "Insufficient balance" and its error 1308 (the 5-hour usage cap), and "usage limit
# reached" (Claude subscriptions).
_QUOTA_TEXT = re.compile(
    r"credit balance is too low|billing_error|\[1113\]|\[1308\]\[usage limit|insufficient balance",
    re.IGNORECASE,
)
# Quota on Anthropic's own route; on a third-party route (the entry provides _BASE_URL_ENV) the
# same text is throttled, unless the provider's own code says quota (Z.ai's [1308]).
_USAGE_LIMIT_TEXT = re.compile(r"usage limit reached", re.IGNORECASE)
_BASE_URL_ENV = "ANTHROPIC_BASE_URL"
# Text needs context around a status number: a bare 429 may be a stack position (cli.js:2:429).
_THROTTLE_TEXT = re.compile(
    r"(?:API Error|status):?\s*(?:429|529)\b|too many requests|rate[ _]limit|overloaded",
    re.IGNORECASE,
)

# Rejected credentials (wording unverified against live transcripts). A 401 counts in an API-error
# line only, so an MCP server's 401 is not the model's.
_AUTH_TEXT = re.compile(
    r"API Error:?\s*401\b|API Error[^\n]*\b401 Unauthorized|authentication_error|invalid api key"
    r"|invalid bearer token|oauth token has expired",
    re.IGNORECASE,
)

# MCP server status from the init event; anything else is unknown.
_MCP_STATUS: dict[str, ComponentStatus] = {
    "connected": "loaded",
    "failed": "failed",
    "needs-auth": "failed",
}


def _model_tokens(usage: Any) -> Tokens:
    if not isinstance(usage, dict):
        usage = {}
    return {
        name: usage[key] if isinstance(usage.get(key), int) else None
        for name, key in _TOKENS.items()
    }


def _name(item: Any, *keys: str) -> str | None:
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return None
    for key in keys:
        if isinstance(item.get(key), str):
            return item[key]
    return None


def _plugin(name: str) -> str:
    """The bare plugin name: enabledPlugins keys are `name@marketplace`, init reports `name`."""
    return name.partition("@")[0]


def _components(init: dict | None) -> Components:
    components: Components = {"tool": None, "mcp_server": None, "plugin": None, "skill": None}
    if init is None:
        return components

    if isinstance(init.get("tools"), list):
        components["tool"] = {name: "loaded" for name in init["tools"] if isinstance(name, str)}
    if isinstance(init.get("mcp_servers"), list):
        components["mcp_server"] = {
            name: _MCP_STATUS.get(server.get("status"), "unknown")
            for server in init["mcp_servers"]
            if (name := _name(server, "name")) is not None
        }
    if isinstance(init.get("plugins"), list):
        plugins: dict[str, ComponentStatus] = {
            _plugin(name): "loaded"
            for item in init["plugins"] if (name := _name(item, "name")) is not None
        }
        # plugin_errors entry shape is unverified: a name string or an object naming the plugin.
        errors = init.get("plugin_errors")
        for item in errors if isinstance(errors, list) else ():
            name = _name(item, "plugin", "name")
            if name is not None:
                plugins[_plugin(name)] = "failed"
        components["plugin"] = plugins
    if isinstance(init.get("skills"), list):
        components["skill"] = {name: "loaded" for name in init["skills"] if isinstance(name, str)}

    return components


def _with_status(text: str, status: Any) -> str:
    return text if status is None else f"{text} (api_error_status {status})"


class ClaudeCode(Adapter):
    name = "claude-code"
    binary = "claude"
    login_paths = (f".claude/{_CREDENTIALS}",)
    session_paths = (".claude/projects",)
    parses_session = False
    config_prefix = ".claude"
    config_env = "CLAUDE_CONFIG_DIR"
    # Dev runs reported "none" on the subscription and GLM routes; this value for
    # the API-key route is unverified.
    api_key_source = "ANTHROPIC_API_KEY"

    def command(self, model: str, effort: str) -> list[str]:
        return [
            "claude", "-p", "--output-format", "stream-json", "--verbose",
            "--dangerously-skip-permissions", "--model", model, "--effort", effort,
        ]

    def probe_paths(self, home: str, image_env: Mapping[str, str]) -> tuple[str, ...]:
        config_dir = PurePosixPath(self.config_dir(home, image_env))
        return (str(config_dir / _CREDENTIALS), str(config_dir / _SETTINGS))

    def parse_probe(
        self, files: Mapping[str, bytes], home: str, image_env: Mapping[str, str]
    ) -> ProbeFacts:
        """The login file, if present, and the names a settings ``env`` block sets; settings
        that do not parse to an object with an object ``env`` are unreadable."""
        credentials, settings_path = self.probe_paths(home, image_env)
        env_names = set(image_env)
        unreadable: tuple[str, ...] = ()
        if settings_path in files:
            try:
                settings = json.loads(files[settings_path])
            except (ValueError, RecursionError):
                settings = None
            env = settings.get("env", {}) if isinstance(settings, dict) else None
            if isinstance(env, dict):
                env_names.update(env)
            else:
                unreadable = (settings_path,)

        return ProbeFacts(
            home=home, config_dir=self.config_dir(home, image_env),
            login_files=(credentials,) if credentials in files else (),
            env_names=frozenset(env_names), unreadable=unreadable,
        )

    def parse(self, files: RunFiles) -> ParseResult:
        stderr = files.stderr.decode(errors="replace")
        init_model = first_model = None
        init_event: dict | None = None
        # None until a result event: without one the harness reported no usage.
        model_usage: Any = None
        rejected = False
        reset_at = None
        error_text = None
        error_status = None

        for event in events(files.transcript):
            kind = event.get("type")
            if kind == "system" and init_model is None and isinstance(event.get("model"), str):
                init_model = event["model"]
            if kind == "system" and event.get("subtype") == "init" and init_event is None:
                init_event = event
            elif kind == "assistant":
                message = event.get("message")
                if (first_model is None and isinstance(message, dict)
                        and isinstance(message.get("model"), str)):
                    first_model = message["model"]
            elif kind == "rate_limit_event":
                info = event.get("rate_limit_info")
                # "allowed" events are telemetry that claude.ai logins emit in healthy runs.
                if isinstance(info, dict) and info.get("status") == _RATE_REJECTED:
                    rejected = True
                    if isinstance(info.get("resetsAt"), int):
                        reset_at = info["resetsAt"]
            elif kind == "result":
                model_usage = event.get("modelUsage")
            if kind == "result" and event.get("is_error") is True:
                error_status = event.get("api_error_status")
                error_text = _with_status(str(event.get("result") or "error result"), error_status)

        tokens = None if not isinstance(model_usage, dict) else {
            model: _model_tokens(usage) for model, usage in model_usage.items() if isinstance(usage, dict)
        }

        error = tail(error_text or "") or tail(stderr) or None
        signal = _rate_signal(rejected, error_status, error or "", _BASE_URL_ENV in files.entry_vars)
        components = _components(init_event)
        auth_event = init_event is not None
        init_event = init_event or {}
        version = init_event.get("claude_code_version")
        auth_source = init_event.get("apiKeySource")

        return ParseResult(
            reported_model=init_model or first_model,
            auth_source=auth_source if isinstance(auth_source, str) else None,
            auth_event=auth_event,
            tokens=tokens,
            error=error,
            rate_signal=signal,
            auth_error=error_status == _HTTP_UNAUTHORIZED or bool(_AUTH_TEXT.search(error or "")),
            reset_at=reset_at if signal == "quota" else None,
            effort={key: init_event[key] for key in _INIT_FIELDS if key in init_event},
            components=components,
            harness_version=version if isinstance(version, str) else None,
        )


def _rate_signal(rejected: bool, status: Any, text: str, third_party: bool) -> RateSignal | None:
    """An explicit exhaustion signal is quota and beats any HTTP status. "usage limit reached"
    is one on Anthropic's route only; on a third-party route it is throttled. A provider's own
    exhaustion code (Z.ai's [1113] or [1308]) is quota on any route."""
    usage_limit = bool(_USAGE_LIMIT_TEXT.search(text))
    if rejected or _QUOTA_TEXT.search(text) or (usage_limit and not third_party):
        return "quota"
    if usage_limit or status in _THROTTLE_STATUSES or _THROTTLE_TEXT.search(text):
        return "throttled"
    return None
