"""Failure classification for one run.

The order of checks is the precedence:

    aborted -> interrupted -> transport -> preflight -> stream cap -> apiKeySource -> auth -> quota
              -> throttled -> timeout -> harness_exit (OOM -> environment) -> collection -> validators

A stream cap (transcript or stderr past its cap) is collection, ahead of the kill it caused.

A clean exit with valid declared output is never reclassified as auth, quota or throttled;
only the apiKeySource check fails such a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kun.adapters import ParseResult

TRANSPORT = "transport"
STORED_LOGIN = "stored_login"
AUTH = "auth"
TIMEOUT = "timeout"
HARNESS_EXIT = "harness_exit"
ENVIRONMENT = "environment"
COLLECTION = "collection"
# A stop (signal) reached the run: before its agent started, or while it ran.
ABORTED = "aborted"
INTERRUPTED = "interrupted"
# A check that could not run (Docker, image build or guard error); a check that ran has a verdict.
CHECK_ERROR = "check_error"
# Kun's own fault, e.g. a container spec the runtime rejects.
ORCHESTRATION = "orchestration"
# The adapter's rate signals (adapters.RateSignal).
QUOTA = "quota"
THROTTLED = "throttled"
# Preflight: the setup image would not build, the task snapshot could not be made.
IMAGE_BUILD = "image_build"
SNAPSHOT = "snapshot"
# Probe: the harness binary is absent from the image, or its version command failed.
HARNESS_MISSING = "harness_missing"
HARNESS_VERSION = "harness_version"

# 128 + SIGKILL: a kill from outside the harness, e.g. the OOM killer.
KILLED_EXIT = 137
OUT_OF_MEMORY = "out of memory (limits.memory)"


@dataclass(frozen=True)
class Failure:
    failure_class: str
    error: str


@dataclass(frozen=True)
class RunFacts:
    """What one run produced. ``preflight`` is a failure before the agent started (image build,
    probe, stored-login gate, snapshot, guard); ``validation`` is the role validator's failure."""

    transport: str | None = None
    preflight: Failure | None = None
    # The agent's stdout or stderr passed its cap and the agent was stopped for it.
    overflow: str | None = None
    # gate.check_auth_source's reason.
    auth_source: str | None = None
    parse: ParseResult = field(default_factory=ParseResult)
    exit_code: int | None = None
    timed_out: bool = False
    oom_killed: bool = False
    timeout_s: float = 0
    collection: str | None = None
    validation: Failure | None = None
    aborted: bool = False
    interrupted: bool = False


def _status(facts: RunFacts) -> str:
    return f"agent exited with status {facts.exit_code}"


def classify(facts: RunFacts) -> Failure | None:
    """The run's failure, or None when it is ok."""
    if facts.aborted:
        return Failure(ABORTED, "stopped before the run started")
    if facts.interrupted:
        return Failure(INTERRUPTED, "stopped while running")
    if facts.transport is not None:
        return Failure(TRANSPORT, facts.transport)
    if facts.preflight is not None:
        return facts.preflight
    if facts.overflow is not None:
        return Failure(COLLECTION, facts.overflow)
    if facts.auth_source is not None:
        return Failure(STORED_LOGIN, facts.auth_source)

    reported = facts.parse.error or ""
    output_valid = facts.collection is None and facts.validation is None
    kept = facts.exit_code == 0 and not facts.timed_out and output_valid
    if not kept and facts.parse.auth_error:
        return Failure(AUTH, reported or _status(facts))
    if not kept and facts.parse.rate_signal is not None:
        return Failure(facts.parse.rate_signal, reported or _status(facts))

    if facts.timed_out:
        message = f"agent timed out after {facts.timeout_s:g} s"
        return Failure(TIMEOUT, f"{message}\n{reported}".strip())
    if facts.exit_code not in (0, None):
        if facts.oom_killed:
            return Failure(ENVIRONMENT, OUT_OF_MEMORY)
        if facts.exit_code == KILLED_EXIT:
            killed = f"agent was killed (status {KILLED_EXIT}) before its {facts.timeout_s:g} s timeout"
            return Failure(HARNESS_EXIT, f"{killed}\n{reported}".strip())
        return Failure(HARNESS_EXIT, reported or _status(facts))

    if facts.collection is not None:
        return Failure(COLLECTION, facts.collection)
    return facts.validation
