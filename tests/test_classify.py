"""Failure classification and the precedence of its checks."""

import pytest

from kun.adapters import ParseResult
from kun.classify import Failure, RunFacts, classify

TIMEOUT_S = 60
KILLED = 137
REPORTED = "API Error: something went wrong"


def ran(exit_code: int | None = 0, *, parse: ParseResult | None = None, **facts) -> RunFacts:
    """Facts for a run that started; a clean exit with valid output unless told otherwise."""
    return RunFacts(exit_code=exit_code, timeout_s=TIMEOUT_S, parse=parse or ParseResult(), **facts)


def missing() -> Failure:
    return Failure("missing_output", "declared output missing or empty: DESIGN.md")


def test_clean_exit_with_valid_output_is_ok():
    assert classify(ran()) is None


def test_transport_beats_everything():
    facts = ran(
        1, transport="docker cp failed", preflight=Failure("environment", "guard"),
        collection="bad tar", validation=missing(),
    )
    assert classify(facts) == Failure("transport", "docker cp failed")


@pytest.mark.parametrize(
    "failure_class",
    ["image_build", "harness_missing", "harness_version", "snapshot", "environment", "stored_login"],
)
def test_preflight_class_is_kept(failure_class: str):
    facts = RunFacts(preflight=Failure(failure_class, "why"))
    assert classify(facts) == Failure(failure_class, "why")


def test_unexpected_auth_source_fails_even_a_clean_run():
    facts = ran(auth_source="unexpected apiKeySource 'apiKeyHelper'")
    assert classify(facts) == Failure("stored_login", "unexpected apiKeySource 'apiKeyHelper'")


def test_auth_source_beats_auth_and_quota():
    parse = ParseResult(auth_error=True, rate_signal="quota", error=REPORTED)
    facts = ran(1, parse=parse, auth_source="unexpected apiKeySource 'x'")
    assert classify(facts).failure_class == "stored_login"


def test_auth_on_failed_run():
    parse = ParseResult(auth_error=True, error="API Error: 401 invalid credentials")
    assert classify(ran(1, parse=parse)) == Failure("auth", "API Error: 401 invalid credentials")


def test_auth_beats_quota():
    parse = ParseResult(auth_error=True, rate_signal="quota", error=REPORTED)
    assert classify(ran(1, parse=parse)).failure_class == "auth"


def test_quota_on_failed_run():
    parse = ParseResult(rate_signal="quota", error="You've hit your usage limit")
    assert classify(ran(1, parse=parse)) == Failure("quota", "You've hit your usage limit")


def test_throttled_on_failed_run():
    parse = ParseResult(rate_signal="throttled", error="API Error: 429")
    assert classify(ran(1, parse=parse)) == Failure("throttled", "API Error: 429")


def test_rate_error_without_text_names_the_exit():
    parse = ParseResult(rate_signal="throttled")
    assert classify(ran(3, parse=parse)) == Failure("throttled", "agent exited with status 3")


@pytest.mark.parametrize(
    "parse",
    [
        ParseResult(auth_error=True, error="401"),
        ParseResult(rate_signal="quota", error="usage limit"),
        ParseResult(rate_signal="throttled", error="429"),
    ],
)
def test_kept_rule_clean_exit_with_valid_output_is_never_reclassified(parse: ParseResult):
    assert classify(ran(0, parse=parse)) is None


def test_kept_rule_needs_valid_output():
    parse = ParseResult(rate_signal="quota", error="usage limit")
    assert classify(ran(0, parse=parse, validation=missing())).failure_class == "quota"


def test_kept_rule_needs_collection_to_succeed():
    parse = ParseResult(auth_error=True, error="401")
    assert classify(ran(0, parse=parse, collection="over cap")).failure_class == "auth"


def test_quota_beats_timeout():
    parse = ParseResult(rate_signal="quota", error="usage limit")
    assert classify(ran(None, parse=parse, timed_out=True)).failure_class == "quota"


def test_timeout():
    failure = classify(ran(None, timed_out=True))
    assert failure.failure_class == "timeout"
    assert f"{TIMEOUT_S}" in failure.error


def test_timeout_beats_collection_and_validation():
    facts = ran(None, timed_out=True, collection="bad", validation=missing())
    assert classify(facts).failure_class == "timeout"


def test_killed_before_the_deadline_is_harness_exit():
    failure = classify(ran(KILLED, parse=ParseResult(error=REPORTED)))
    assert failure.failure_class == "harness_exit"
    assert "137" in failure.error and REPORTED in failure.error


def test_oom_kill_is_environment():
    failure = classify(ran(KILLED, oom_killed=True))
    assert failure == Failure("environment", "out of memory (limits.memory)")


def test_oom_flag_on_clean_exit_is_not_a_failure():
    assert classify(ran(0, oom_killed=True)) is None


def test_nonzero_exit_is_harness_exit_with_the_reported_error():
    assert classify(ran(2, parse=ParseResult(error=REPORTED))) == Failure("harness_exit", REPORTED)


def test_nonzero_exit_without_error_names_the_status():
    assert classify(ran(2)) == Failure("harness_exit", "agent exited with status 2")


def test_harness_exit_beats_collection():
    assert classify(ran(2, collection="bad")).failure_class == "harness_exit"


def test_collection():
    assert classify(ran(0, collection="output is over the cap")) == Failure(
        "collection", "output is over the cap"
    )


def test_collection_beats_validation():
    assert classify(ran(0, collection="bad", validation=missing())).failure_class == "collection"


def test_missing_output():
    assert classify(ran(0, validation=missing())) == missing()


def test_invalid_scores():
    failure = Failure("invalid_scores", "checklist ids mismatch")
    assert classify(ran(0, validation=failure)) == failure


def test_interrupted_beats_everything():
    facts = ran(KILLED, interrupted=True, transport="docker rm failed", collection="bad tar")
    assert classify(facts).failure_class == "interrupted"


def test_aborted_run_never_started():
    assert classify(RunFacts(aborted=True)).failure_class == "aborted"


def test_stage_3_and_4_classes_are_named():
    from kun import classify as module

    assert (module.INTERRUPTED, module.ABORTED, module.CHECK_ERROR, module.ORCHESTRATION) == (
        "interrupted", "aborted", "check_error", "orchestration",
    )


def test_stream_cap_is_collection_and_beats_the_kill_it_caused():
    facts = ran(KILLED, overflow="transcript.jsonl passed its cap of 10 bytes")

    assert classify(facts) == Failure("collection", "transcript.jsonl passed its cap of 10 bytes")


def test_preflight_beats_stream_cap():
    facts = ran(KILLED, preflight=Failure("environment", "guard died"), overflow="cap")

    assert classify(facts) == Failure("environment", "guard died")
