"""Scheduler: two phases, lanes and the global limit, throttle, lane stops, stop event, write-back lock."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import threading
import time

import pytest

from kun.benchmark import Limits
from kun.classify import Failure
from kun.core import InputError
from kun.cells import Cell
from kun.scheduler import (
    Credential,
    Dispatched,
    EntryStopped,
    Finished,
    Job,
    Summary,
    Throttled,
    WriteBack,
    global_limit,
    resolve_jobs,
    run_cells,
)

GIB = 1024**3
SIGTERM = 15
# Generous bound on a wait that should end almost at once.
WAIT_S = 5.0


@dataclass(frozen=True)
class Outcome:
    run_id: str = "run"
    row_id: int | None = 1
    status: str = "ok"
    failure: Failure | None = None
    reset_at: int | None = None
    throttle_wait_s: float | None = None
    started: bool = True
    skip_reason: str | None = None


OK = Outcome()


def failed(failure_class: str, **fields) -> Outcome:
    return Outcome(status="failed", failure=Failure(failure_class, "boom"), **fields)


def cand(entry: str, n: int, task: str = "t") -> Job:
    return Job(Cell("candidate", task, n, f"cand-{entry}-{task}-{n}"), entry)


def check_of(job: Job) -> Job:
    cell = job.cell
    return Job(Cell("check", cell.task_id, cell.sample, f"check-{cell.key}", "out", job.entry), None)


def juror_of(job: Job, juror: str) -> Job:
    cell = job.cell
    key = f"juror-{juror}-{cell.key}"
    return Job(Cell("juror", cell.task_id, cell.sample, key, "out", job.entry), juror)


class FakeClock:
    """A clock whose pause jumps straight to the deadline; concurrent pauses to one deadline
    move it once."""

    def __init__(self) -> None:
        self.now = 0.0
        self.pauses: list[float] = []

    def __call__(self) -> float:
        return self.now

    def pause(self, deadline: float) -> None:
        self.pauses.append(deadline)
        self.now = max(self.now, deadline)


class Recorder:
    """An execute that records overlaps per credentials entry and globally."""

    def __init__(
        self,
        creds: dict[str, Credential],
        duration_s: float = 0.0,
        outcomes: dict[str, Sequence[Outcome]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._creds = creds
        self._duration_s = duration_s
        self._outcomes = {key: list(seq) for key, seq in (outcomes or {}).items()}
        self._clock = clock
        self._lock = threading.Lock()
        self._running: Counter[str] = Counter()
        self._global = 0
        self._checks = 0
        self.max_per: Counter[str] = Counter()
        self.max_global = 0
        self.max_checks = 0
        self.calls: list[str] = []
        self.call_times: dict[str, list[float]] = defaultdict(list)
        self.stops: list[threading.Event] = []

    def __call__(self, cell: Cell, entry: str | None, stop: threading.Event) -> Outcome:
        lane = self._creds[entry].name if entry is not None else None
        with self._lock:
            self.calls.append(cell.key)
            self.stops.append(stop)
            if self._clock is not None:
                self.call_times[cell.key].append(self._clock())
            self._global += 1
            self.max_global = max(self.max_global, self._global)
            if lane is not None:
                self._running[lane] += 1
                self.max_per[lane] = max(self.max_per[lane], self._running[lane])
            else:
                self._checks += 1
                self.max_checks = max(self.max_checks, self._checks)

        time.sleep(self._duration_s)

        with self._lock:
            self._global -= 1
            if lane is not None:
                self._running[lane] -= 1
            else:
                self._checks -= 1
            queued = self._outcomes.get(cell.key)
            return queued.pop(0) if queued else OK


def phases(*job_lists: Iterable[Job]) -> list[Callable[[], Iterable[Job]]]:
    return [lambda jobs=jobs: jobs for jobs in job_lists]


def run(jobs: Iterable[Job], creds: dict[str, Credential], execute, then: Iterable[Job] = (), **kwargs) -> list:
    """One phase of ``jobs``, then one of ``then``."""
    kwargs.setdefault("global_limit", 8)
    return list(run_cells(phases(jobs, then), creds, execute, **kwargs))


def run_guarded(jobs: Iterable[Job], creds: dict[str, Credential], execute, **kwargs) -> list:
    """``run`` on its own thread, failing instead of hanging when the scheduler never ends."""
    result: list = []
    errors: list[BaseException] = []

    def target() -> None:
        try:
            result.extend(run(jobs, creds, execute, **kwargs))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(WAIT_S)
    assert not thread.is_alive(), "scheduler hung"
    if errors:
        raise errors[0]
    return result


def summary_of(events: list) -> Summary:
    assert isinstance(events[-1], Summary)
    return events[-1]


def of_type[T](events: list, kind: type[T]) -> list[T]:
    return [event for event in events if isinstance(event, kind)]


# Global limit and --jobs


def test_global_limit_is_the_min_of_cpus_and_memory_capped_at_8() -> None:
    limits = Limits(cpus=2, memory="4g")

    assert global_limit(limits, cpus=64, memory=256 * GIB) == 8
    assert global_limit(limits, cpus=8, memory=256 * GIB) == 4
    assert global_limit(limits, cpus=64, memory=13 * GIB) == 3
    assert global_limit(limits, cpus=1, memory=256 * GIB) == 1
    assert global_limit(limits, cpus=64, memory=1 * GIB) == 1


def test_global_limit_reads_the_host_by_default() -> None:
    assert 1 <= global_limit(Limits()) <= 8


def test_jobs_overrides_the_global_limit_and_rejects_below_one() -> None:
    limits = Limits(cpus=2, memory="4g")

    assert resolve_jobs(None, limits) == global_limit(limits)
    assert resolve_jobs(20, limits) == 20
    with pytest.raises(InputError, match="--jobs"):
        resolve_jobs(0, limits)


# Two phases


def test_no_check_or_juror_starts_before_every_candidate_has_finished() -> None:
    creds = {"a": Credential("ca", concurrency=2), "b": Credential("cb"), "j": Credential("cj", concurrency=2)}
    log: list[tuple[str, str]] = []
    lock = threading.Lock()
    candidates = [cand("a", n) for n in range(3)] + [cand("b", n) for n in range(2)]
    ok: list[Job] = []

    def execute(cell: Cell, entry, stop) -> Outcome:
        with lock:
            log.append(("start", cell.kind))
        # The last b candidate is the slowest, so an eager scheduler would start downstream cells.
        time.sleep(0.05 if cell.key == "cand-b-t-1" else 0.002)
        with lock:
            log.append(("end", cell.kind))
            if cell.kind == "candidate":
                ok.append(Job(cell, entry))
        return OK

    def second_phase() -> list[Job]:
        # Planned afresh once phase 1 is over: it sees every candidate's result.
        log.append(("plan", ""))
        assert len(ok) == len(candidates)
        return [job for done in ok for job in (check_of(done), juror_of(done, "j"))]

    events = list(run_cells([lambda: candidates, second_phase], creds, execute, global_limit=4))

    planned = log.index(("plan", ""))
    assert log.count(("plan", "")) == 1
    assert all(kind == "candidate" for _, kind in log[:planned])
    assert all(kind in ("check", "juror") for _, kind in log[planned + 1:])
    assert len(log) == 1 + 2 * (5 + 10)
    assert summary_of(events).ok == 15


def test_phase_2_is_not_planned_after_a_stop() -> None:
    creds = {"a": Credential("ca")}
    stop = threading.Event()
    planned: list[str] = []

    def execute(cell: Cell, entry, stop_arg) -> Outcome:
        stop.set()
        return Outcome(status="interrupted", failure=Failure("interrupted", "stopped"))

    def second_phase() -> list[Job]:
        planned.append("plan")
        return []

    events = list(
        run_cells([lambda: [cand("a", 0)], second_phase], creds, execute, global_limit=2, stop=stop)
    )

    assert planned == []
    assert summary_of(events).exit_code == 1


# Lanes and limits


def test_lane_and_global_limits_hold_under_load() -> None:
    creds = {
        "a": Credential("ca", concurrency=2),
        "b": Credential("cb"),
        "c": Credential("cc", concurrency=3),
        "c2": Credential("cc", concurrency=3),
    }
    jobs = [cand(entry, n) for n in range(6) for entry in ("a", "b", "c", "c2")]
    checks = [check_of(job) for job in jobs]
    recorder = Recorder(creds, duration_s=0.005)

    events = run(jobs, creds, recorder, checks, global_limit=4)

    assert recorder.max_per["ca"] <= 2
    assert recorder.max_per["cb"] == 1
    assert recorder.max_per["cc"] <= 3
    assert recorder.max_global == 4
    assert len(recorder.calls) == 48
    assert summary_of(events).exit_code == 0

    # With global room to spare, every lane runs exactly at its own limit.
    recorder = Recorder(creds, duration_s=0.005)
    run(jobs, creds, recorder, checks, global_limit=8)

    assert recorder.max_per == {"ca": 2, "cb": 1, "cc": 3}
    assert recorder.max_global == 8


def test_the_checks_lane_is_sized_to_the_global_limit() -> None:
    creds = {"a": Credential("ca")}
    checks = [check_of(cand("a", n)) for n in range(6)]
    four_running = threading.Barrier(4, timeout=WAIT_S)
    recorder = Recorder(creds, duration_s=0.02)

    def execute(cell: Cell, entry, stop) -> Outcome:
        if cell.sample < 4:
            four_running.wait()
        return recorder(cell, entry, stop)

    events = run([], creds, execute, checks, global_limit=4)

    assert recorder.max_checks == 4
    assert summary_of(events).ok == 6


def test_jobs_overrides_only_the_global_limit() -> None:
    creds = {"a": Credential("ca"), "b": Credential("cb", concurrency=2)}
    jobs = [cand(entry, n) for n in range(5) for entry in ("a", "b")]
    recorder = Recorder(creds, duration_s=0.005)

    run(jobs, creds, recorder, global_limit=resolve_jobs(16, Limits()))

    assert recorder.max_per == {"ca": 1, "cb": 2}


def test_a_lane_runs_its_cells_in_fifo_order() -> None:
    creds = {"a": Credential("ca"), "b": Credential("cb")}
    jobs = [cand(entry, n) for n in range(4) for entry in ("a", "b")]

    events = run(jobs, creds, Recorder(creds), global_limit=1)

    order = [event.cell.key for event in of_type(events, Dispatched) if event.entry == "a"]
    assert order == [f"cand-a-t-{n}" for n in range(4)]


def test_a_busy_lane_never_starves_another_lane_of_global_slots() -> None:
    creds = {"a": Credential("ca", concurrency=4), "b": Credential("cb")}
    jobs = [cand("a", n) for n in range(12)] + [cand("b", 0)]

    events = run_guarded(jobs, creds, Recorder(creds, duration_s=0.01), global_limit=1)

    order = [event.entry for event in of_type(events, Dispatched)]
    # Every worker queues for the one slot during the first run, so b is served in the first round.
    assert order.index("b") <= 4
    assert summary_of(events).exit_code == 0


def test_a_stop_while_waiting_for_a_global_slot_returns() -> None:
    creds = {"a": Credential("ca", concurrency=2)}
    stop = threading.Event()
    recorder = Recorder(creds)

    def execute(cell: Cell, entry, stop_arg) -> Outcome:
        recorder(cell, entry, stop_arg)
        # The other worker is waiting for the only slot by now.
        time.sleep(0.05)
        stop.set()
        return Outcome(status="interrupted", failure=Failure("interrupted", "stopped"))

    events = run_guarded([cand("a", 0), cand("a", 1)], creds, execute, global_limit=1, stop=stop)

    assert recorder.calls == ["cand-a-t-0"]
    assert [n.cell.key for n in summary_of(events).not_started] == ["cand-a-t-1"]


def test_write_back_entry_is_clamped_to_one_with_a_warning() -> None:
    creds = {"w": Credential("cw", concurrency=3, acquire=lambda stop: True, release=lambda: None)}
    recorder = Recorder(creds, duration_s=0.005)

    events = run([cand("w", n) for n in range(4)], creds, recorder)

    warnings = of_type(events, WriteBack)
    assert len(warnings) == 1
    assert warnings[0].credentials == "cw"
    assert "1" in warnings[0].message
    assert recorder.max_per["cw"] == 1


# Throttle


def test_a_throttled_cell_is_requeued_and_its_lane_pauses_60_then_240() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca")}
    throttled = failed("throttled")
    first = cand("a", 0)
    recorder = Recorder(creds, outcomes={first.cell.key: [throttled, throttled, OK]}, clock=clock)

    events = run([first], creds, recorder, clock=clock, pause=clock.pause)

    assert [(e.cell.key, e.wait_s, e.attempts) for e in of_type(events, Throttled)] == [
        (first.cell.key, 60, 1), (first.cell.key, 240, 2),
    ]
    assert recorder.call_times[first.cell.key] == [0, 60, 300]
    assert of_type(events, EntryStopped) == []
    summary = summary_of(events)
    assert (summary.ok, summary.failed, summary.exit_code) == (1, (), 0)


def test_the_throttle_step_is_per_cell() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca")}
    throttled = failed("throttled")
    outcomes = {"cand-a-t-0": [throttled], "cand-a-t-1": [throttled]}
    recorder = Recorder(creds, outcomes=outcomes, clock=clock)

    events = run([cand("a", 0), cand("a", 1)], creds, recorder, clock=clock, pause=clock.pause)

    # Each cell's first throttle waits 60 s, however many other cells the lane saw throttled.
    assert [(e.cell.key, e.wait_s) for e in of_type(events, Throttled)] == [
        ("cand-a-t-0", 60), ("cand-a-t-1", 60),
    ]
    assert summary_of(events).ok == 2


def test_throttle_uses_retry_after_when_given() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca")}
    recorder = Recorder(
        creds, outcomes={"cand-a-t-0": [failed("throttled", throttle_wait_s=30.0)]}, clock=clock
    )

    events = run([cand("a", 0)], creds, recorder, clock=clock, pause=clock.pause)

    assert [event.wait_s for event in of_type(events, Throttled)] == [30]
    assert recorder.call_times["cand-a-t-0"] == [0, 30]


def test_a_long_retry_after_pauses_and_never_stops_the_lane() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca"), "b": Credential("cb")}
    long_wait = failed("throttled", throttle_wait_s=16 * 60.0, reset_at=1_700_000_960)
    recorder = Recorder(creds, outcomes={"cand-a-t-0": [long_wait]}, clock=clock)
    jobs = [cand("a", n) for n in range(3)] + [cand("b", n) for n in range(2)]

    events = run(jobs, creds, recorder, clock=clock, pause=clock.pause)

    assert of_type(events, EntryStopped) == []
    assert [event.wait_s for event in of_type(events, Throttled)] == [960]
    assert Counter(recorder.calls)["cand-a-t-0"] == 2
    summary = summary_of(events)
    assert (summary.ok, summary.not_started, summary.exit_code) == (5, (), 0)


def test_throttle_pauses_only_its_own_lane() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca"), "b": Credential("cb")}
    paused, b_done = threading.Event(), threading.Event()
    b_runs: list[str] = []
    recorder = Recorder(creds, outcomes={"cand-a-t-0": [failed("throttled")]}, clock=clock)

    def pause(deadline: float) -> None:
        # Lane a stays paused until lane b has run all its cells.
        paused.set()
        assert b_done.wait(WAIT_S)
        clock.pause(deadline)

    def execute(cell: Cell, entry, stop) -> Outcome:
        if entry == "b":
            assert paused.wait(WAIT_S)
            b_runs.append(cell.key)
            if len(b_runs) == 3:
                b_done.set()
        return recorder(cell, entry, stop)

    events = run([cand("a", 0)] + [cand("b", n) for n in range(3)], creds, execute, clock=clock, pause=pause)

    assert len(b_runs) == 3
    assert recorder.call_times["cand-a-t-0"] == [0, 60]
    assert summary_of(events).ok == 4


def test_a_cell_stops_after_3_throttled_runs_and_its_lane_keeps_running() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca")}
    throttled = failed("throttled")
    recorder = Recorder(creds, outcomes={"cand-a-t-0": [throttled] * 5}, clock=clock)

    events = run([cand("a", 0), cand("a", 1)], creds, recorder, clock=clock, pause=clock.pause)

    assert Counter(recorder.calls) == {"cand-a-t-0": 3, "cand-a-t-1": 1}
    assert [e.attempts for e in of_type(events, Throttled)] == [1, 2]
    summary = summary_of(events)
    assert [job.cell.key for job in summary.failed] == ["cand-a-t-0"]
    assert summary.not_started == ()
    assert summary.exit_code == 1


def test_throttling_never_becomes_quota() -> None:
    clock = FakeClock()
    creds = {"a": Credential("ca")}
    throttled = failed("throttled")
    outcomes = {f"cand-a-t-{n}": [throttled] * 3 for n in range(5)}
    recorder = Recorder(creds, outcomes=outcomes, clock=clock)

    events = run([cand("a", n) for n in range(5)], creds, recorder, clock=clock, pause=clock.pause)

    assert of_type(events, EntryStopped) == []
    assert len(recorder.calls) == 15
    assert all(event.outcome.failure.failure_class == "throttled" for event in of_type(events, Finished))
    assert summary_of(events).not_started == ()


def test_a_requeued_throttled_cell_is_listed_only_as_not_started() -> None:
    creds = {"a": Credential("ca")}
    stop = threading.Event()

    def pause(deadline: float) -> None:
        stop.set()

    recorder = Recorder(creds, outcomes={"cand-a-t-0": [failed("throttled")]})
    events = run([cand("a", 0)], creds, recorder, stop=stop, pause=pause, clock=lambda: 0.0)

    assert recorder.calls == ["cand-a-t-0"]
    summary = summary_of(events)
    assert summary.failed == ()
    assert [n.cell.key for n in summary.not_started] == ["cand-a-t-0"]


# Quota, auth, no credentials


@pytest.mark.parametrize("failure_class", ["quota", "auth"])
def test_quota_and_auth_stop_only_their_lane(failure_class: str) -> None:
    creds = {"a": Credential("ca", concurrency=2), "b": Credential("cb"), "j": Credential("ca", concurrency=2)}
    seen, second_started = threading.Event(), threading.Event()
    calls: list[str] = []
    ok: list[Job] = []
    lock = threading.Lock()

    def execute(cell: Cell, entry, stop) -> Outcome:
        with lock:
            calls.append(cell.key)
        if cell.key == "cand-a-t-0":
            assert second_started.wait(WAIT_S)
            seen.set()
            return failed(failure_class, reset_at=1234)
        if cell.key == "cand-a-t-1":
            # In flight when the lane stops; it still finishes.
            second_started.set()
            assert seen.wait(WAIT_S)
            time.sleep(0.02)
        if cell.kind == "candidate":
            with lock:
                ok.append(Job(cell, entry))
        return OK

    def second_phase() -> list[Job]:
        return [job for done in ok for job in (check_of(done), juror_of(done, "j"))]

    jobs = [cand("a", n) for n in range(4)] + [cand("b", n) for n in range(2)]
    events = list(run_cells([lambda: jobs, second_phase], creds, execute, global_limit=8))

    finished = {event.cell.key: event.outcome for event in of_type(events, Finished)}
    assert finished["cand-a-t-1"] == OK
    assert "cand-a-t-2" not in calls and "cand-a-t-3" not in calls
    # Checks have their own lane, which nothing stops.
    assert {"check-cand-a-t-1", "check-cand-b-t-0", "check-cand-b-t-1"} <= set(calls)
    # Juror entry j shares credentials "ca", so the stop covers it too; entry b runs on.
    assert {"cand-b-t-0", "cand-b-t-1"} <= set(calls)
    assert not [key for key in calls if key.startswith("juror")]
    stops = of_type(events, EntryStopped)
    assert [(s.credentials, s.reason, s.reset_at) for s in stops] == [("ca", failure_class, 1234)]
    summary = summary_of(events)
    listed = {(n.cell.key, n.reason, n.reset_at) for n in summary.not_started}
    assert listed == {
        ("cand-a-t-2", failure_class, 1234),
        ("cand-a-t-3", failure_class, 1234),
        ("juror-j-cand-a-t-1", failure_class, 1234),
        ("juror-j-cand-b-t-0", failure_class, 1234),
        ("juror-j-cand-b-t-1", failure_class, 1234),
    }
    assert summary.exit_code == 1


@pytest.mark.parametrize("failure_class", ["quota", "auth"])
def test_a_lane_stop_lands_before_its_global_slot_is_given_back(failure_class: str, monkeypatch) -> None:
    from kun import scheduler

    real = scheduler._Scheduler._give_slot

    def slow_give(self) -> None:
        real(self)
        # Widens the gap in which a waiting worker of the same lane takes the slot.
        time.sleep(0.2)

    monkeypatch.setattr(scheduler._Scheduler, "_give_slot", slow_give)
    creds = {"a": Credential("ca", concurrency=2)}
    calls: list[str] = []

    def execute(cell: Cell, entry, stop) -> Outcome:
        calls.append(cell.key)
        # Long enough for the lane's second worker to queue for the one global slot.
        time.sleep(0.1)
        return failed(failure_class)

    events = run_guarded([cand("a", 0), cand("a", 1)], creds, execute, global_limit=1)

    assert calls == ["cand-a-t-0"]
    assert [n.cell.key for n in summary_of(events).not_started] == ["cand-a-t-1"]


@pytest.mark.parametrize("failure_class", ["quota", "auth"])
def test_the_checks_lane_is_never_stopped(failure_class: str) -> None:
    creds = {"a": Credential("ca")}
    checks = [check_of(cand("a", n)) for n in range(3)]
    recorder = Recorder(creds, outcomes={checks[0].cell.key: [failed(failure_class)]})

    events = run([], creds, recorder, checks, global_limit=1)

    assert sorted(recorder.calls) == sorted(job.cell.key for job in checks)
    assert of_type(events, EntryStopped) == []
    assert summary_of(events).not_started == ()


def test_missing_credentials_never_stop_the_checks_lane() -> None:
    creds = {"a": Credential("ca", missing=True)}
    checks = [check_of(cand("a", n)) for n in range(3)]
    recorder = Recorder(creds)

    events = run([cand("a", 0)], creds, recorder, checks, global_limit=2)

    assert sorted(recorder.calls) == sorted(job.cell.key for job in checks)
    summary = summary_of(events)
    assert summary.ok == 3
    assert [n.cell.key for n in summary.not_started] == ["cand-a-t-0"]
    assert not [n for n in summary.not_started if n.cell.kind == "check"]


def test_an_entry_without_credentials_never_runs() -> None:
    creds = {"a": Credential("ca", missing=True), "b": Credential("cb")}
    recorder = Recorder(creds)

    events = run([cand("a", 0), cand("b", 0)], creds, recorder, [juror_of(cand("b", 0), "a")])

    assert recorder.calls == ["cand-b-t-0"]
    assert [(s.credentials, s.reason) for s in of_type(events, EntryStopped)] == [("ca", "no_credentials")]
    summary = summary_of(events)
    assert [(n.cell.key, n.reason) for n in summary.not_started] == [
        ("cand-a-t-0", "no_credentials"), ("juror-a-cand-b-t-0", "no_credentials"),
    ]
    assert summary.exit_code == 1


def test_all_ok_exits_0() -> None:
    creds = {"a": Credential("ca")}

    summary = summary_of(run([cand("a", 0)], creds, Recorder(creds)))

    assert summary.exit_code == 0
    assert summary.ok == 1
    assert summary.failed == ()


# Stop event


def test_stop_ends_dispatch_passes_the_event_and_waits_for_in_flight() -> None:
    creds = {"a": Credential("ca", concurrency=2)}
    stop = threading.Event()
    received: list[threading.Event] = []
    both_running = threading.Barrier(2, timeout=WAIT_S)
    finished_runs: list[str] = []

    def execute(cell: Cell, entry, stop_arg) -> Outcome:
        received.append(stop_arg)
        both_running.wait()
        stop.set()
        time.sleep(0.02)
        finished_runs.append(cell.key)
        return Outcome(status="interrupted", failure=Failure("interrupted", "stopped"))

    events = run([cand("a", n) for n in range(4)], creds, execute, stop=stop, signal_number=lambda: SIGTERM)

    assert all(s is stop for s in received)
    assert sorted(finished_runs) == ["cand-a-t-0", "cand-a-t-1"]
    assert len(of_type(events, Finished)) == 2
    summary = summary_of(events)
    assert sorted((n.cell.key, n.reason) for n in summary.not_started) == [
        ("cand-a-t-2", "interrupted"),
        ("cand-a-t-3", "interrupted"),
    ]
    assert summary.exit_code == 128 + SIGTERM


def test_a_run_interrupted_before_start_is_listed_as_not_started() -> None:
    creds = {"a": Credential("ca")}
    stop = threading.Event()

    def execute(cell: Cell, entry, stop_arg) -> Outcome:
        stop.set()
        return Outcome(status="interrupted", failure=Failure("interrupted", "x"), started=False)

    summary = summary_of(run([cand("a", 0)], creds, execute, stop=stop, signal_number=lambda: 2))

    assert [(n.cell.key, n.reason) for n in summary.not_started] == [("cand-a-t-0", "interrupted")]
    assert summary.failed == ()
    assert summary.exit_code == 130


def test_closing_the_stream_early_stops_and_waits_for_in_flight_runs() -> None:
    creds = {"a": Credential("ca", concurrency=2)}
    stop = threading.Event()
    finished_runs: list[str] = []

    def execute(cell: Cell, entry, stop_arg) -> Outcome:
        stop_arg.wait(WAIT_S)
        time.sleep(0.02)
        finished_runs.append(cell.key)
        return Outcome(status="interrupted", failure=Failure("interrupted", "stopped"))

    stream = run_cells(phases([cand("a", 0), cand("a", 1)]), creds, execute, global_limit=2, stop=stop)
    dispatched = 0
    for event in stream:
        dispatched += isinstance(event, Dispatched)
        if dispatched == 2:
            break
    started = time.monotonic()
    stream.close()

    assert stop.is_set()
    assert sorted(finished_runs) == ["cand-a-t-0", "cand-a-t-1"]
    assert time.monotonic() - started < WAIT_S


def test_a_raising_phase_propagates() -> None:
    creds = {"a": Credential("ca")}

    def second_phase() -> list[Job]:
        raise InputError("bad juror template")

    with pytest.raises(InputError):
        list(run_cells([lambda: [cand("a", 0)], second_phase], creds, Recorder(creds), global_limit=2))


def test_a_worker_crash_stops_the_runs_in_flight() -> None:
    creds = {"a": Credential("ca", concurrency=2)}
    saw_stop: list[bool] = []
    in_flight = threading.Event()

    def execute(cell: Cell, entry, stop) -> Outcome:
        if cell.key == "cand-a-t-0":
            in_flight.wait(WAIT_S)
            raise RuntimeError("worker crashed")
        in_flight.set()
        saw_stop.append(stop.wait(WAIT_S))
        return OK

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="worker crashed"):
        run([cand("a", 0), cand("a", 1)], creds, execute)

    assert saw_stop == [True]
    assert time.monotonic() - started < WAIT_S


# Write-back lock


def test_the_write_back_lock_is_held_across_each_run() -> None:
    log: list[str] = []

    def acquire(stop: threading.Event) -> bool:
        log.append("lock")
        return True

    creds = {"w": Credential("cw", acquire=acquire, release=lambda: log.append("unlock"))}

    def execute(cell: Cell, entry, stop) -> Outcome:
        log.append(cell.key)
        return OK

    events = run([cand("w", 0), cand("w", 1)], creds, execute)

    assert log == ["lock", "cand-w-t-0", "unlock", "lock", "cand-w-t-1", "unlock"]
    assert summary_of(events).exit_code == 0


def test_a_blocked_write_back_lock_never_stops_another_lane() -> None:
    held = threading.Event()
    unblock = threading.Event()
    lock_threads: list[threading.Thread] = []

    def acquire(stop: threading.Event) -> bool:
        lock_threads.append(threading.current_thread())
        held.set()
        assert unblock.wait(WAIT_S)
        return True

    creds = {
        "w": Credential("cw", acquire=acquire, release=lambda: None),
        "x": Credential("cx"),
    }
    jobs = [cand("w", 0), cand("w", 1)] + [cand("x", n) for n in range(3)]
    stream = run_cells(phases(jobs), creds, Recorder(creds), global_limit=1)

    finished_x: set[str] = set()
    for event in stream:
        if isinstance(event, Finished) and event.cell.key.startswith("cand-x"):
            finished_x.add(event.cell.key)
        if len(finished_x) == 3:
            break

    assert held.is_set() and not unblock.is_set()
    assert all(thread is not threading.current_thread() for thread in lock_threads)
    unblock.set()
    events = list(stream)

    assert {e.cell.key for e in of_type(events, Finished)} == {"cand-w-t-0", "cand-w-t-1"}
    assert summary_of(events).exit_code == 0


def test_a_stop_interrupts_a_blocked_lock_wait() -> None:
    waiting = threading.Event()

    def acquire(stop: threading.Event) -> bool:
        waiting.set()
        stop.wait()
        return False

    creds = {"w": Credential("cw", acquire=acquire, release=lambda: None)}
    stop = threading.Event()
    threading.Thread(target=lambda: (waiting.wait(WAIT_S), stop.set()), daemon=True).start()

    recorder = Recorder(creds)
    events = run_guarded([cand("w", 0)], creds, recorder, stop=stop, signal_number=lambda: SIGTERM)

    assert recorder.calls == []
    summary = summary_of(events)
    assert [(n.cell.key, n.reason) for n in summary.not_started] == [("cand-w-t-0", "interrupted")]
    assert summary.exit_code == 128 + SIGTERM


SOURCE = "/home/user/.config/kun/codex/auth.json.lock"


@pytest.mark.parametrize(
    ("error", "expected", "secret"),
    [
        (PermissionError(13, "Permission denied", SOURCE), ["PermissionError", SOURCE], None),
        (RuntimeError("token sk-secret-value"), ["RuntimeError"], "sk-secret-value"),
    ],
)
def test_a_failing_write_back_lock_stops_its_lane(error: Exception, expected: list[str], secret: str | None) -> None:
    def acquire(stop: threading.Event) -> bool:
        raise error

    creds = {
        "w": Credential("cw", acquire=acquire, release=lambda: None),
        "x": Credential("cx"),
    }
    recorder = Recorder(creds)

    events = run_guarded([cand("w", 0), cand("w", 1)] + [cand("x", n) for n in range(3)], creds, recorder)

    assert sorted(recorder.calls) == ["cand-x-t-0", "cand-x-t-1", "cand-x-t-2"]
    assert [(s.credentials, s.reason) for s in of_type(events, EntryStopped)] == [("cw", "orchestration")]
    warnings = [w for w in of_type(events, WriteBack) if w.credentials == "cw"]
    assert len(warnings) == 1
    assert all(part in warnings[0].message for part in expected)
    if secret is not None:
        assert secret not in warnings[0].message
    summary = summary_of(events)
    assert summary.ok == 3
    assert sorted((n.cell.key, n.reason) for n in summary.not_started) == [
        ("cand-w-t-0", "orchestration"),
        ("cand-w-t-1", "orchestration"),
    ]
    assert summary.exit_code == 1


def test_a_failing_write_back_unlock_is_a_warning() -> None:
    def release() -> None:
        raise PermissionError(13, "Permission denied", SOURCE)

    creds = {"w": Credential("cw", acquire=lambda stop: True, release=release)}
    recorder = Recorder(creds)

    events = run_guarded([cand("w", 0), cand("w", 1)], creds, recorder)

    assert sorted(recorder.calls) == ["cand-w-t-0", "cand-w-t-1"]
    warnings = of_type(events, WriteBack)
    assert len(warnings) == 2
    assert all(w.credentials == "cw" and "PermissionError" in w.message and SOURCE in w.message for w in warnings)
    assert summary_of(events).exit_code == 0
