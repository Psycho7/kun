"""Runner: plan, scheduler, executor and writer wired together on FakeRuntime."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
from pathlib import Path
import signal
import threading

import pytest
from world_fixtures import CREDENTIALS, KILLED, SENTINEL, World, _write, claude_transcript, make_world

from kun import runner, store
from kun.core import InputError
from kun.executor import RESULTS_LABEL
from fake_runtime import HarnessCall
from kun.planning import plan
from kun.runner import run
from kun.runtime import ContainerSpec, RuntimeFailure
from kun.scheduler import Dispatched, EntryStopped, Finished, ImageChanged, Summary
from kun.setups import resolve_guard, resolve_setup

CHECK_RUN = "#!/bin/sh\nmake test\n"
QUOTA_TOKEN = "quota-token"

TWO_CANDIDATES = """\
samples = 2

[output]
files = ["DESIGN.md"]

[[rubric]]
id = "fit"
text = "Fits the task."

[candidates.opus]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[candidates.sonnet]
harness = "claude-code"
model = "claude-sonnet-5-5"
effort = "high"
credentials = "anthropic-b"

[jurors.sol]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
"""

SECOND_ANTHROPIC = f"""
[anthropic-b]
env = {{ CLAUDE_CODE_OAUTH_TOKEN = "{QUOTA_TOKEN}" }}
"""

QUOTA_TRANSCRIPT = "\n".join([
    '{"type":"system","subtype":"init","model":"claude-sonnet-5-5","apiKeySource":"none"}',
    '{"type":"rate_limit_event","rate_limit_info":{"status":"rejected",'
    '"rateLimitType":"five_hour","resetsAt":946684800,"overageStatus":"rejected"}}',
    '{"type":"result","subtype":"success","is_error":true,"api_error_status":null,'
    '"result":"You are out of extra usage - resets 3pm"}',
]) + "\n"


def run_all(world: World, **options) -> list:
    options.setdefault("jobs", 2)
    return list(
        run(world.bench(), world.env(), runtime=world.runtime, **options)
    )


def summary(events: list) -> Summary:
    assert isinstance(events[-1], Summary)
    return events[-1]


def nothing_missing(world: World) -> bool:
    entries = plan(world.bench(), world.env()).entries
    return all(not entry.missing and entry.pending == 0 for entry in entries)


def index_of(events: list, kind: type, cell_kind: str) -> list[int]:
    return [
        index for index, event in enumerate(events)
        if isinstance(event, kind) and event.cell.kind == cell_kind
    ]


# --- full run ---------------------------------------------------------------------------------


def test_full_fake_run_exits_0_and_leaves_nothing_missing(tmp_path: Path):
    world = make_world(tmp_path, checks=CHECK_RUN)
    assert not nothing_missing(world)

    events = run_all(world)

    result = summary(events)
    assert result.exit_code == 0
    assert result.ok == 3 and result.failed == () and result.not_started == ()
    assert nothing_missing(world)
    assert sorted(kind for kind, _, _ in world.rows()) == ["candidate", "check", "juror"]


def test_checks_and_jurors_run_after_their_candidate(tmp_path: Path):
    world = make_world(tmp_path, checks=CHECK_RUN)

    events = run_all(world)

    (candidate_done,) = index_of(events, Finished, "candidate")
    candidate = events[candidate_done]
    for kind in ("check", "juror"):
        (dispatched,) = index_of(events, Dispatched, kind)
        assert dispatched > candidate_done
        assert events[dispatched].cell.output_id == candidate.outcome.output_id
        assert events[dispatched].cell.candidate == "opus"
    (juror,) = index_of(events, Dispatched, "juror")
    assert events[juror].entry == "sol"


def test_pending_downstream_cells_from_an_earlier_run_are_picked_up(tmp_path: Path):
    world = make_world(tmp_path, checks=CHECK_RUN)
    world.execute("candidate")

    events = run_all(world)

    assert summary(events).exit_code == 0
    assert index_of(events, Dispatched, "candidate") == []
    assert len(index_of(events, Dispatched, "check")) == 1
    assert len(index_of(events, Dispatched, "juror")) == 1
    assert nothing_missing(world)


def test_task_filter_runs_only_that_task(tmp_path: Path):
    world = make_world(tmp_path)
    _write(world.root / "tasks" / "other" / "prompt.md", "Design a queue.")

    events = run_all(world, task="other")

    dispatched = [event.cell.task_id for event in events if isinstance(event, Dispatched)]
    assert dispatched and set(dispatched) == {"other"}
    assert summary(events).exit_code == 0


def test_run_plans_only_the_filtered_task(tmp_path: Path, monkeypatch):
    world = make_world(tmp_path)
    _write(world.root / "tasks" / "other" / "prompt.md", "Design a queue.")
    tasks = []
    real = runner.plan

    def planning(*args, **kwargs):
        tasks.append(kwargs.get("task"))
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "plan", planning)

    events = run_all(world, task="other")

    # Once per phase.
    assert tasks == ["other", "other"]


def checks_edited_after_planning(world: World, monkeypatch) -> None:
    """Each plan is taken, then the task's checks change before the check is dispatched."""
    real = runner.plan
    checks = world.root / "tasks" / "cache" / "checks" / "run"
    edits = [0]

    def planning(*args, **kwargs):
        result = real(*args, **kwargs)
        edits[0] += 1
        checks.write_text(CHECK_RUN + f"make lint{edits[0]}\n")
        return result

    monkeypatch.setattr(runner, "plan", planning)


def test_a_stale_key_skip_is_listed_with_its_own_reason(tmp_path: Path, monkeypatch):
    world = make_world(tmp_path, checks=CHECK_RUN)
    world.execute("candidate")
    checks_edited_after_planning(world, monkeypatch)

    events = run_all(world)

    result = summary(events)
    assert [(item.cell.kind, item.reason) for item in result.not_started] == [
        ("check", "inputs changed since planning (setup, checks, juror template or rubric)")
    ]
    assert result.exit_code == 1


def test_unknown_task_is_an_input_error(tmp_path: Path):
    world = make_world(tmp_path)

    with pytest.raises(InputError, match="nope"):
        run_all(world, task="nope")


# --- quota ------------------------------------------------------------------------------------


def quota_world(tmp_path: Path) -> World:
    world = make_world(tmp_path)
    _write(world.root / "benchmark.toml", TWO_CANDIDATES)
    credentials = world.config / "credentials.toml"
    _write(credentials, credentials.read_text() + SECOND_ANTHROPIC, 0o600)
    ok = world.agents["claude"]

    def claude(call: HarnessCall) -> int:
        if call.env.get("CLAUDE_CODE_OAUTH_TOKEN") == QUOTA_TOKEN:
            call.stdout.write(QUOTA_TRANSCRIPT.encode())
            return 1
        return ok(call)

    world.agents["claude"] = claude
    return world


def test_quota_stops_only_its_entry_and_lists_unstarted_cells(tmp_path: Path):
    world = quota_world(tmp_path)

    events = run_all(world, jobs=1)

    (stopped,) = [event for event in events if isinstance(event, EntryStopped)]
    assert (stopped.credentials, stopped.reason, stopped.reset_at) == ("anthropic-b", "quota", 946684800)
    result = summary(events)
    assert result.exit_code == 1
    assert [(job.cell.kind, job.entry) for job in result.failed] == [("candidate", "sonnet")]
    assert [(item.cell.kind, item.entry, item.reason) for item in result.not_started] == [
        ("candidate", "sonnet", "quota")
    ]
    # The other entry and the jurors of its candidates all ran.
    finished = [event for event in events if isinstance(event, Finished) and event.entry != "sonnet"]
    assert sorted((event.cell.kind, event.outcome.status) for event in finished) == [
        ("candidate", "ok"), ("candidate", "ok"), ("juror", "ok"), ("juror", "ok"),
    ]


def test_missing_credentials_entry_is_listed_not_started(tmp_path: Path):
    world = make_world(tmp_path)
    _write(world.config / "credentials.toml", CREDENTIALS.format(
        sentinel=SENTINEL, claude_file=tmp_path / "secrets" / "extra.json",
        codex_auth=tmp_path / "secrets" / "auth.json",
    ).split("[openai]")[0], 0o600)

    events = run_all(world)

    result = summary(events)
    assert result.exit_code == 1
    assert [(item.cell.kind, item.entry, item.reason) for item in result.not_started] == [
        ("juror", "sol", "no_credentials")
    ]


# --- check_error -----------------------------------------------------------------------------


def fail_check_copy_in(world: World, failures: int) -> list[int]:
    create = world.runtime.create
    attempts = [0]

    def failing(spec):
        if spec.labels.get("kun.role") == "check":
            attempts[0] += 1
            if attempts[0] <= failures:
                raise RuntimeFailure("docker create failed with exit 1: daemon gone")
        return create(spec)

    world.runtime.create = failing
    return attempts


def test_a_check_error_is_not_retried_in_the_same_invocation(tmp_path: Path):
    world = make_world(tmp_path, checks=CHECK_RUN)
    attempts = fail_check_copy_in(world, failures=1)

    events = run_all(world)

    assert attempts == [1]
    result = summary(events)
    assert result.exit_code == 1
    assert [job.cell.kind for job in result.failed] == ["check"]
    assert [row for row in world.rows() if row[0] == "check"] == [("check", "failed", "check_error")]

    # The next invocation retries it.
    events = run_all(world)

    assert attempts == [2]
    assert summary(events).exit_code == 0


# --- startup ----------------------------------------------------------------------------------


def test_startup_removes_orphans_and_marks_stale_running_rows(tmp_path: Path):
    world = make_world(tmp_path)
    guard = resolve_guard().tag
    mine = world.runtime.create(
        ContainerSpec(image=guard, labels={RESULTS_LABEL: str(world.results.resolve())})
    )
    other = world.runtime.create(ContainerSpec(image=guard, labels={RESULTS_LABEL: "/elsewhere"}))
    with store.open_writer(world.results) as conn, store.transaction(conn):
        conn.execute(
            """INSERT INTO runs (key, kind, task_id, task_key, sample, entry_name, status, artifact_dir)
               VALUES ('stale', 'candidate', 'cache', 'tk', 0, 'opus', 'running', 'runs/stale')"""
        )

    events = run_all(world)

    assert summary(events).exit_code == 0
    remaining = world.runtime.list({})
    assert mine not in remaining and other in remaining
    with store.open_reader(world.results) as conn:
        stale = conn.execute("SELECT status, failure_class FROM runs WHERE key = 'stale'").fetchone()
        running = conn.execute("SELECT COUNT(*) FROM runs WHERE status = 'running'").fetchone()[0]
    assert stale == ("failed", "interrupted")
    assert running == 0


def test_second_run_on_the_same_results_is_an_input_error(tmp_path: Path):
    world = make_world(tmp_path)

    with store.open_writer(world.results):
        with pytest.raises(InputError, match="another kun process"):
            run_all(world)


def test_jobs_below_one_is_an_input_error(tmp_path: Path):
    world = make_world(tmp_path)

    with pytest.raises(InputError, match="--jobs"):
        run_all(world, jobs=0)


def test_lane_jobs_set_that_lanes_concurrency(tmp_path: Path, monkeypatch):
    world = make_world(tmp_path)
    seen = {}
    real = runner.run_cells

    def capture(phases, credentials, *args, **kwargs):
        seen.update(credentials)
        return real(phases, credentials, *args, **kwargs)

    monkeypatch.setattr(runner, "run_cells", capture)
    run_all(world, lane_jobs={"anthropic": 3})

    assert seen["opus"].concurrency == 3
    assert seen["sol"].concurrency == 1


@pytest.mark.parametrize(
    ("lane_jobs", "message"),
    [({"nope": 2}, "nope"), ({"anthropic": 0}, "at least 1")],
    ids=["unknown lane", "below one"],
)
def test_bad_lane_jobs_are_an_input_error(tmp_path: Path, lane_jobs, message):
    world = make_world(tmp_path)

    with pytest.raises(InputError, match=message):
        run_all(world, lane_jobs=lane_jobs)
    assert not world.results.exists()


def test_lane_jobs_accept_a_credentials_entry_no_entry_uses(tmp_path: Path):
    # One set of --lane-jobs can serve every benchmark, and --skip, without an error.
    world = make_world(tmp_path)
    with (world.config / "credentials.toml").open("a") as handle:
        handle.write(SECOND_ANTHROPIC)

    assert summary(run_all(world, lane_jobs={"anthropic-b": 2})).exit_code == 0


# --- stop -------------------------------------------------------------------------------------


def test_stop_interrupts_the_started_run(tmp_path: Path):
    world = make_world(tmp_path)
    stop = threading.Event()
    started = threading.Event()

    def slow(call: HarnessCall) -> int:
        started.set()
        call.stdout.write(claude_transcript())
        call.stopped.wait()
        return KILLED

    world.agents["claude"] = slow
    threading.Thread(target=lambda: (started.wait(5), stop.set()), daemon=True).start()

    events = run_all(world, stop=stop)

    result = summary(events)
    assert [(job.cell.kind, job.entry) for job in result.failed] == [("candidate", "opus")]
    assert world.rows() == [("candidate", "failed", "interrupted")]
    (run_json,) = (world.results / "runs").glob("*/run.json")
    assert json.loads(run_json.read_text())["failure_class"] == "interrupted"


def test_stop_before_the_container_exists_lists_the_cell_as_not_started(tmp_path: Path, monkeypatch):
    """The executor's own not-started outcome reaches the scheduler unchanged: no conversion."""
    world = make_world(tmp_path)
    stop = threading.Event()

    def guard(call: HarnessCall) -> int:
        stop.set()
        call.stopped.wait()
        return KILLED

    world.guard = guard
    events = run_all(world, stop=stop)

    result = summary(events)
    assert [(item.cell.kind, item.entry, item.reason) for item in result.not_started] == [
        ("candidate", "opus", "interrupted")
    ]
    assert result.failed == ()
    (finished,) = [event for event in events if isinstance(event, Finished)]
    assert finished.outcome.row_id is None
    assert (finished.outcome.status, finished.outcome.started) == ("interrupted", False)
    assert world.rows() == []


def test_the_summary_exit_code_includes_the_signal(tmp_path: Path):
    world = make_world(tmp_path)
    stop = threading.Event()

    def slow(call: HarnessCall) -> int:
        call.stdout.write(claude_transcript())
        stop.set()
        call.stopped.wait()
        return KILLED

    world.agents["claude"] = slow

    events = run_all(world, stop=stop, signal_number=lambda: signal.SIGTERM)

    assert summary(events).exit_code == 128 + signal.SIGTERM


# --- startup errors ---------------------------------------------------------------------------


def test_docker_unreachable_at_startup_is_a_one_line_input_error(tmp_path: Path):
    world = make_world(tmp_path)

    def unreachable(labels):
        raise RuntimeFailure("cannot run docker: No such file or directory\nsecond line")

    world.runtime.list = unreachable

    with pytest.raises(InputError) as exc:
        run_all(world)

    assert "No such file or directory" in str(exc.value)
    assert "\n" not in str(exc.value)


# --- early exit -------------------------------------------------------------------------------

WAIT_S = 10.0


def in_thread(target) -> list[BaseException]:
    """Runs ``target`` on a daemon thread; fails instead of hanging."""
    errors: list[BaseException] = []

    def wrapped() -> None:
        try:
            target()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=wrapped, daemon=True)
    thread.start()
    thread.join(WAIT_S)
    assert not thread.is_alive(), "the run never ended"
    return errors


def test_a_broken_pipe_consumer_stops_the_run_and_records_it(tmp_path: Path):
    world = make_world(tmp_path)
    started = threading.Event()

    def slow(call: HarnessCall) -> int:
        call.stdout.write(claude_transcript())
        started.set()
        call.stopped.wait(WAIT_S * 3)
        return KILLED

    world.agents["claude"] = slow

    def consume() -> None:
        with contextlib.closing(
            run(world.bench(), world.env(), runtime=world.runtime, jobs=2)
        ) as events:
            for event in events:
                if isinstance(event, Dispatched):
                    assert started.wait(WAIT_S)
                    raise BrokenPipeError(32, "Broken pipe")

    errors = in_thread(consume)

    assert [type(error) for error in errors] == [BrokenPipeError]
    assert world.rows() == [("candidate", "failed", "interrupted")]


def test_phase_2_plans_afresh_after_every_candidate_finished(tmp_path: Path, monkeypatch):
    world = quota_world(tmp_path)
    _write(world.root / "tasks" / "cache" / "checks" / "run", CHECK_RUN, 0o755)
    finished_candidates: list[int] = []
    real = runner.plan

    def planning(*args, **kwargs):
        with store.open_reader(world.results) as conn:
            count = 0 if conn is None else conn.execute(
                "SELECT COUNT(*) FROM runs WHERE kind = 'candidate' AND status != 'running'"
            ).fetchone()[0]
        finished_candidates.append(count)
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "plan", planning)

    events = run_all(world, jobs=4)

    # Two samples each of opus and sonnet; sonnet's first hits quota, its second never starts.
    assert finished_candidates == [0, 3]
    last_candidate = max(index_of(events, Finished, "candidate"))
    downstream = index_of(events, Dispatched, "check") + index_of(events, Dispatched, "juror")
    assert len(downstream) == 4
    assert min(downstream) > last_candidate


def test_sigterm_exits_143_and_leaves_no_containers(tmp_path: Path):
    world = make_world(tmp_path, checks=CHECK_RUN)
    bench = world.root / "benchmark.toml"
    bench.write_text("samples = 2\n" + bench.read_text())
    stop = threading.Event()

    def slow(call: HarnessCall) -> int:
        call.stdout.write(claude_transcript())
        stop.set()
        call.stopped.wait()
        return KILLED

    world.agents["claude"] = slow

    events = run_all(world, jobs=1, stop=stop, signal_number=lambda: signal.SIGTERM)

    result = summary(events)
    assert result.exit_code == 128 + signal.SIGTERM
    assert world.rows() == [("candidate", "failed", "interrupted")]
    assert [(item.cell.kind, item.reason) for item in result.not_started] == [("candidate", "interrupted")]
    assert world.runtime.list({RESULTS_LABEL: str(world.results.resolve())}) == []


def test_stale_running_rows_are_marked_started(tmp_path: Path):
    """A row left running had its container started, so it may have cost something."""
    world = make_world(tmp_path)
    with store.open_writer(world.results) as conn, store.transaction(conn):
        conn.execute(
            """INSERT INTO runs (key, kind, task_id, task_key, sample, entry_name, status, artifact_dir)
               VALUES ('stale', 'candidate', 'cache', 'tk', 0, 'opus', 'running', 'runs/stale')"""
        )

    run_all(world)

    with store.open_reader(world.results) as conn:
        stale = conn.execute("SELECT status, started FROM runs WHERE key = 'stale'").fetchone()
    assert stale == ("failed", 1)


def test_run_takes_no_results_dir_and_writes_under_the_benchmark(tmp_path: Path):
    """Results always live in <bench>/results."""
    assert "results" not in inspect.signature(run).parameters
    world = make_world(tmp_path)

    events = list(run(world.bench(), world.env(), runtime=world.runtime))

    assert summary(events).exit_code == 0
    with store.open_reader(world.root / "results") as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE status = 'ok'").fetchone()[0] == 2


def test_a_moved_setup_image_is_warned_before_any_cell_runs(tmp_path: Path):
    world = make_world(tmp_path)
    run_all(world)
    toml = world.root / "benchmark.toml"
    toml.write_text("samples = 2\n" + toml.read_text())
    tag = resolve_setup("stock", world.config / "setups").tag
    world.runtime._images[tag] = dataclasses.replace(world.runtime._images[tag], id="sha256:newimage")

    events = run_all(world)

    changed = [event for event in events if isinstance(event, ImageChanged)]
    assert [(event.entry, event.setup, event.image, event.recorded) for event in changed] == [
        ("opus", "stock", "sha256:newimage", ("sha256:stockimage",)),
        ("sol", "stock", "sha256:newimage", ("sha256:stockimage",)),
    ]
    first_dispatch = next(i for i, event in enumerate(events) if isinstance(event, Dispatched))
    assert events.index(changed[-1]) < first_dispatch


def test_a_moved_setup_image_is_warned_when_only_another_task_ran_on_the_old_one(tmp_path: Path):
    world = make_world(tmp_path)
    run_all(world)
    _write(world.root / "tasks" / "extra" / "prompt.md", "Design a queue.")
    tag = resolve_setup("stock", world.config / "setups").tag
    world.runtime._images[tag] = dataclasses.replace(world.runtime._images[tag], id="sha256:newimage")

    events = run_all(world, task="extra")

    changed = [event for event in events if isinstance(event, ImageChanged)]
    assert [(event.entry, event.recorded) for event in changed] == [
        ("opus", ("sha256:stockimage",)),
        ("sol", ("sha256:stockimage",)),
    ]
    assert {event.cell.task_id for event in events if isinstance(event, Dispatched)} == {"extra"}


def test_an_unchanged_image_is_not_warned(tmp_path: Path):
    world = make_world(tmp_path)
    run_all(world)
    toml = world.root / "benchmark.toml"
    toml.write_text("samples = 2\n" + toml.read_text())

    events = run_all(world)

    assert not [event for event in events if isinstance(event, ImageChanged)]
