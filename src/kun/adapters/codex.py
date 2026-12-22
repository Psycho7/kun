"""The codex adapter: argv and exec --json parser."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import PurePosixPath
import re
from typing import Any

from kun.adapters import (
    Adapter,
    ParseResult,
    ProbeFacts,
    RateSignal,
    RunFiles,
    Tokens,
    events,
)
from kun.core import tail

_AUTH = "auth.json"
_ROLLOUT_SUFFIX = ".jsonl"
# Events that show the run continued past an earlier error event.
_TURN_COMPLETED = "turn.completed"
_PROGRESS = frozenset({"turn.started", _TURN_COMPLETED})
_ITEM_PREFIX = "item."

# Codex's notice when the server serves a different model than requested.
_REROUTE = re.compile(r"model rerouted: \S+ -> (?P<to>\S+)")
# Codex's events carry no status field, so a status number counts only next to its context,
# e.g. "unexpected status 429 Too Many Requests"; a bare 429 may be a line number.
_QUOTA_TEXT = re.compile(r"usage limit|insufficient_quota", re.IGNORECASE)
_THROTTLE_TEXT = re.compile(
    r"status:?\s*(?:429|529)\b|too many requests|rate[ _]limit|overloaded|model is at capacity",
    re.IGNORECASE,
)
# A 401, or a ChatGPT login whose refresh token another copy already used.
_AUTH_TEXT = re.compile(
    r"status:?\s*401\b|\b401 unauthorized|unauthorized \(401\)|refresh token was already used"
    r"|refresh_token_reused",
    re.IGNORECASE,
)


# Tokens come from the rollout's last token_count record, whose total_token_usage is cumulative
# over the session, so a failed or timed-out run that never emits turn.completed keeps its count:
#   {"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{...}}}}
# cached_input_tokens <= input_tokens (from 10 dev runs), so input is a total that
# includes it.
_TOKEN_COUNT = "token_count"


def _tokens(usage: dict) -> Tokens:
    def count(key: str) -> int | None:
        value = usage.get(key)
        return value if isinstance(value, int) else None

    total, cached = count("input_tokens"), count("cached_input_tokens")
    return {
        "input": total - cached if total is not None and cached is not None else total,
        "cached_input": cached,
        # OpenAI has no cache-write charge, so the count is always 0, whatever usage reports.
        "cache_write": 0,
        "output": count("output_tokens"),
    }


def _rollout_records(session: Mapping[str, bytes]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(session):
        if path.endswith(_ROLLOUT_SUFFIX):
            records.extend(events(session[path]))
    return records


def _first_payload(records: list[dict[str, Any]], kind: str, key: str) -> dict[str, Any]:
    """The payload of the first ``kind`` record whose payload has a string ``key``."""
    for record in records:
        payload = record.get("payload")
        if (record.get("type") == kind and isinstance(payload, dict)
                and isinstance(payload.get(key), str)):
            return payload
    return {}


def _total_usage(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The last token_count's total_token_usage; None when no record carries one."""
    usage = None
    for record in records:
        payload = record.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != _TOKEN_COUNT:
            continue

        info = payload.get("info")
        if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
            usage = info["total_token_usage"]
    return usage


def _rate_signal(text: str) -> RateSignal | None:
    """An explicit exhaustion text is quota and beats any HTTP status."""
    if _QUOTA_TEXT.search(text):
        return "quota"
    if _THROTTLE_TEXT.search(text):
        return "throttled"
    return None


class Codex(Adapter):
    name = "codex"
    binary = "codex"
    login_paths = (f".codex/{_AUTH}",)
    session_paths = (".codex/sessions",)
    # A ChatGPT login refreshes its tokens in place; the source must follow.
    write_back_paths = (f".codex/{_AUTH}",)
    config_prefix = ".codex"
    config_env = "CODEX_HOME"

    def command(self, model: str, effort: str) -> list[str]:
        return [
            "codex", "exec", "--json", "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox", "--model", model,
            "-c", f"model_reasoning_effort={json.dumps(effort)}",
            "-",  # Read the prompt from stdin.
        ]

    def probe_paths(self, home: str, image_env: Mapping[str, str]) -> tuple[str, ...]:
        return (str(PurePosixPath(self.config_dir(home, image_env), _AUTH)),)

    def parse_probe(
        self, files: Mapping[str, bytes], home: str, image_env: Mapping[str, str]
    ) -> ProbeFacts:
        (auth,) = self.probe_paths(home, image_env)
        return ProbeFacts(
            home=home, config_dir=self.config_dir(home, image_env),
            login_files=(auth,) if auth in files else (), env_names=frozenset(image_env),
        )

    def parse(self, files: RunFiles) -> ParseResult:
        # No stdout event names the model; only a server-side reroute notice does.
        rerouted = error_text = None
        # Signals come from the terminal error event only: earlier ones may be retries that
        # recovered, and stderr carries MCP and other non-model errors.
        terminal_text = None
        completed = False
        for event in events(files.transcript):
            kind = event.get("type")
            completed = completed or kind == _TURN_COMPLETED
            if kind in _PROGRESS or (isinstance(kind, str) and kind.startswith(_ITEM_PREFIX)):
                # The run went on after the error, so a retry recovered from it.
                terminal_text = None
            item = event.get("item")
            if kind == "item.completed" and isinstance(item, dict) and item.get("type") == "error":
                match = _REROUTE.match(str(item.get("message", "")))
                if match:
                    rerouted = match["to"]
            if kind == "error":
                message = event.get("message")
                terminal_text = str(message) if message else None
                error_text = terminal_text or error_text
            elif kind == "turn.failed":
                failure = event.get("error")
                message = failure.get("message") if isinstance(failure, dict) else None
                terminal_text = str(message) if message else None
                error_text = terminal_text or error_text

        records = _rollout_records(files.session)
        context = _first_payload(records, "turn_context", "model")
        model = rerouted or context.get("model")
        usage = _total_usage(records)
        if not records:
            tokens = None  # No rollout: the harness reported no usage.
        elif usage is None:
            # A rollout without a count: zero tokens, unless a completed turn shows the model ran.
            tokens = None if completed else {}
        else:
            # Counts with no model to key them by stay unknown.
            tokens = {model: _tokens(usage)} if model else None
        effort = {"effort": context["effort"]} if isinstance(context.get("effort"), str) else {}

        stderr = files.stderr.decode(errors="replace")
        error = tail(error_text or "") or tail(stderr) or None
        version = _first_payload(records, "session_meta", "cli_version").get("cli_version")

        return ParseResult(
            reported_model=model,
            tokens=tokens,
            error=error,
            rate_signal=_rate_signal(terminal_text or ""),
            auth_error=bool(_AUTH_TEXT.search(terminal_text or "")),
            effort=effort,
            harness_version=version,
        )
