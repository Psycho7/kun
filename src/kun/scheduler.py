"""Run cells in phases on lane worker threads under per-lane and global limits, yielding typed events.

Each phase gets one lane per credentials entry and one checks lane; a lane is a FIFO queue
served by its own workers, and every run holds one of the FIFO global slots:

    phase 1 (candidates) -> all done -> phase 2 = next phase() (checks, jurors) -> Summary

    lane "ca":  queue -> [worker x concurrency] -+
    lane "cb":  queue -> [worker x concurrency] -+-> FIFO global slots -> execute
    checks:     queue -> [worker x global limit] -+

Lane state (stopped, paused) and per-cell throttle counts last for the whole invocation.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import os
import threading
import time
from typing import NamedTuple, Protocol

from kun.benchmark import Limits, size_bytes
from kun.classify import AUTH, INTERRUPTED, ORCHESTRATION, QUOTA, THROTTLED, Failure
from kun.core import InputError
from kun.cells import Cell
from kun.store import OK

MAX_GLOBAL = 8
# Throttle pauses by the cell's throttle count, unless Retry-After or a reset time is known.
THROTTLE_STEPS_S = (60.0, 240.0)
# The run that makes this count stops the cell for this invocation.
MAX_THROTTLED_RUNS = 3
SIGNAL_EXIT_BASE = 128
# How often an idle worker or the event stream rechecks for a stop.
POLL_S = 0.05

NO_CREDENTIALS = "no_credentials"
# Failure classes that stop their lane for this invocation.
STOPPING = frozenset({QUOTA, AUTH})


class Outcome(Protocol):
    """The parts of a RunOutcome the scheduler and its event consumers read."""

    run_id: str
    row_id: int | None
    status: str
    failure: Failure | None
    reset_at: int | None
    throttle_wait_s: float | None
    started: bool
    skip_reason: str | None


class Job(NamedTuple):
    """A cell and its benchmark entry; ``entry`` is None for checks."""

    cell: Cell
    entry: str | None


Execute = Callable[[Cell, str | None, threading.Event], Outcome]
# Called when the phase before it has finished, so it can plan afresh.
Phase = Callable[[], Iterable[Job]]


@dataclass(frozen=True)
class Credential:
    """A credentials entry as the scheduler sees it. Entries sharing ``name`` share its lane.
    ``missing`` means the entry has no credentials. ``acquire`` takes a write-back lock before
    each run, so its lane has one worker, returning False when ``stop`` interrupted the wait; ``release`` gives it back
    after the run."""

    name: str
    concurrency: int = 1
    missing: bool = False
    acquire: Callable[[threading.Event], bool] | None = None
    release: Callable[[], None] | None = None


@dataclass(frozen=True)
class Dispatched:
    cell: Cell
    entry: str | None
    credentials: str | None


@dataclass(frozen=True)
class Finished:
    cell: Cell
    entry: str | None
    outcome: Outcome


@dataclass(frozen=True)
class Throttled:
    credentials: str
    cell: Cell
    wait_s: float
    attempts: int


@dataclass(frozen=True)
class EntryStopped:
    credentials: str
    reason: str
    reset_at: int | None


@dataclass(frozen=True)
class WriteBack:
    credentials: str
    message: str


@dataclass(frozen=True)
class ImageChanged:
    """Before any cell runs: ``entry`` will run on ``image`` of ``setup``, while its stored rows
    recorded ``recorded``, so its results would mix images."""

    entry: str
    setup: str
    image: str
    recorded: tuple[str, ...]


@dataclass(frozen=True)
class NotStarted:
    cell: Cell
    entry: str | None
    reason: str
    reset_at: int | None = None


@dataclass(frozen=True)
class Summary:
    ok: int
    failed: tuple[Job, ...]
    not_started: tuple[NotStarted, ...]
    exit_code: int


SchedulerEvent = Dispatched | Finished | Throttled | EntryStopped | WriteBack | ImageChanged | Summary


def _host_memory() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def global_limit(limits: Limits, *, cpus: int | None = None, memory: int | None = None) -> int:
    """max(1, min(8, CPUs / limits.cpus, RAM / limits.memory)), each ratio floored."""
    cpus = cpus if cpus is not None else os.cpu_count() or 1
    memory = memory if memory is not None else _host_memory()
    by_cpu = int(cpus // limits.cpus)
    by_memory = memory // size_bytes(limits.memory)
    return max(1, min(MAX_GLOBAL, by_cpu, by_memory))


def resolve_jobs(jobs: int | None, limits: Limits) -> int:
    """``--jobs`` when given, else the host's global limit."""
    if jobs is None:
        return global_limit(limits)
    if jobs < 1:
        raise InputError(f"--jobs must be at least 1, got {jobs}")
    return jobs


def describe_error(exc: Exception) -> str:
    """The exception's type, and for an OSError its reason and path; never its message, which
    may quote a secret."""
    if isinstance(exc, OSError) and exc.strerror:
        where = f": {exc.filename}" if exc.filename is not None else ""
        return f"{type(exc).__name__}: {exc.strerror}{where}"
    return type(exc).__name__


def run_cells(
    phases: Iterable[Phase],
    credentials: Mapping[str, Credential],
    execute: Execute,
    *,
    global_limit: int,
    stop: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] | None = None,
    signal_number: Callable[[], int | None] = lambda: None,
) -> Iterator[SchedulerEvent]:
    """Run each phase's jobs to the end before calling the next phase, yielding events and then
    a Summary. No phase is called after a stop.

    ``credentials`` maps each benchmark entry to its credentials entry. ``pause(deadline)``
    (default: wait on ``stop``) blocks a throttled lane's worker until ``clock()`` reaches
    ``deadline``. ``signal_number`` gives the signal behind ``stop``, for the 128+n exit code.
    """
    stop = stop or threading.Event()
    if pause is None:
        def pause(deadline: float) -> None:
            stop.wait(max(0.0, deadline - clock()))

    return _Scheduler(
        credentials, execute, global_limit=global_limit, stop=stop, clock=clock, pause=pause,
        signal_number=signal_number,
    ).run(phases)


@dataclass(eq=False)
class _Lane:
    """One credentials entry's queue (``credential`` None: the checks lane)."""

    credential: Credential | None
    workers: int
    queue: deque[Job] = field(default_factory=deque)
    running: int = 0
    paused_until: float = 0.0
    stopped: tuple[str, int | None] | None = None

    @property
    def name(self) -> str | None:
        return self.credential.name if self.credential is not None else None


class _Scheduler:
    def __init__(
        self,
        credentials: Mapping[str, Credential],
        execute: Execute,
        *,
        global_limit: int,
        stop: threading.Event,
        clock: Callable[[], float],
        pause: Callable[[float], None],
        signal_number: Callable[[], int | None],
    ) -> None:
        self._execute = execute
        self._stop = stop
        self._clock = clock
        self._pause = pause
        self._signal_number = signal_number

        self._lanes: dict[str, _Lane] = {}
        self._lane_of: dict[str, _Lane] = {}
        for entry, credential in credentials.items():
            lane = self._lanes.get(credential.name)
            if lane is None:
                workers = 1 if credential.acquire is not None else credential.concurrency
                lane = self._lanes[credential.name] = _Lane(credential, workers)
            self._lane_of[entry] = lane
        self._checks = _Lane(None, global_limit)

        # Guards every field below and the lanes; workers wait on it for work.
        self._cond = threading.Condition()
        self._events: list[SchedulerEvent] = []
        self._results: dict[str, tuple[Job, bool]] = {}
        self._throttles: Counter[str] = Counter()
        self._not_started: list[NotStarted] = []
        self._error: BaseException | None = None
        self._workers: list[threading.Thread] = []
        # Global slots go to waiting workers in arrival order, so one lane's workers cannot
        # take every slot back the moment they give it up.
        self._free_slots = global_limit
        self._slot_queue: deque[object] = deque()

    def run(self, phases: Iterable[Phase]) -> Iterator[SchedulerEvent]:
        with self._cond:
            self._start()
        try:
            for index, phase in enumerate(phases):
                # After a stop the first phase's cells are still listed as not started; a later
                # phase is never planned.
                if index and self._halted():
                    break
                self._begin(phase())
                yield from self._drain()
        finally:
            # An early exit (the consumer closed the stream, a phase raised) still lets every
            # in-flight run take its stop and collect path while the caller's writer is open.
            if self._workers:
                self._stop.set()
                self._join()
            self._close()

        if self._error is not None:
            raise self._error
        yield from self._flush()
        yield self._summary()

    def _start(self) -> None:
        for lane in self._lanes.values():
            credential = lane.credential
            if credential.acquire is not None and credential.concurrency > 1:
                self._events.append(WriteBack(
                    credential.name,
                    f"concurrency {credential.concurrency} clamped to 1 for a written-back login",
                ))
            if credential.missing:
                self._stop_lane(lane, NO_CREDENTIALS, None)

    def _halted(self) -> bool:
        return self._stop.is_set() or self._error is not None

    def _lane(self, job: Job) -> _Lane:
        return self._checks if job.entry is None else self._lane_of[job.entry]

    def _begin(self, jobs: Iterable[Job]) -> None:
        """Queues ``jobs`` on their lanes and starts each lane's workers."""
        with self._cond:
            for job in jobs:
                lane = self._lane(job)
                if lane.stopped is not None:
                    reason, reset_at = lane.stopped
                    self._not_started.append(NotStarted(job.cell, job.entry, reason, reset_at))
                    continue
                lane.queue.append(job)

        for lane in (*self._lanes.values(), self._checks):
            for index in range(min(lane.workers, len(lane.queue))):
                worker = threading.Thread(
                    target=self._work, args=(lane,), name=f"kun-lane-{lane.name or 'checks'}-{index}"
                )
                self._workers.append(worker)
                worker.start()

    def _drain(self) -> Iterator[SchedulerEvent]:
        """Yields events until every worker of the phase has ended."""
        while True:
            with self._cond:
                if not self._events and any(worker.is_alive() for worker in self._workers):
                    self._cond.wait(POLL_S)
            yield from self._flush()
            if not any(worker.is_alive() for worker in self._workers):
                self._join()
                yield from self._flush()
                return

    def _join(self) -> None:
        for worker in self._workers:
            worker.join()
        self._workers = []

    def _flush(self) -> Iterator[SchedulerEvent]:
        with self._cond:
            events, self._events = self._events, []
        yield from events

    def _emit(self, event: SchedulerEvent) -> None:
        """Queues ``event`` for the stream; the caller holds the condition."""
        self._events.append(event)
        self._cond.notify_all()

    # --- workers -----------------------------------------------------------------------------

    def _work(self, lane: _Lane) -> None:
        while True:
            deadline = None
            with self._cond:
                if self._halted() or lane.stopped is not None:
                    return
                if not lane.queue:
                    # Only this lane's runs in flight can requeue a cell here.
                    if lane.running == 0:
                        return
                    self._cond.wait(POLL_S)
                    continue
                if lane.paused_until > self._clock():
                    deadline = lane.paused_until
            if deadline is not None:
                self._pause(deadline)
                continue

            if not self._lock(lane):
                continue
            if not self._take_slot():
                self._unlock(lane)
                continue

            with self._cond:
                ready = (
                    not self._halted() and lane.stopped is None and lane.queue
                    and lane.paused_until <= self._clock()
                )
                if ready:
                    job = lane.queue.popleft()
                    lane.running += 1
                    self._emit(Dispatched(job.cell, job.entry, lane.name))
            if not ready:
                self._give_slot()
                self._unlock(lane)
                continue

            outcome, error = None, None
            try:
                outcome = self._execute(job.cell, job.entry, self._stop)
            except BaseException as exc:
                error = exc
            finally:
                # After execute, which applies any write-back.
                self._unlock(lane)
            # The outcome lands before the slot goes back, so a worker of this lane waiting for
            # the slot sees a quota or auth stop instead of dispatching one more cell.
            try:
                with self._cond:
                    lane.running -= 1
                    self._finished(job, lane, outcome, error)
                    self._cond.notify_all()
            finally:
                self._give_slot()

    def _take_slot(self) -> bool:
        """A global slot in FIFO order, or False after a stop."""
        ticket = object()
        with self._cond:
            self._slot_queue.append(ticket)
            try:
                while self._free_slots == 0 or self._slot_queue[0] is not ticket:
                    if self._halted():
                        return False
                    self._cond.wait(POLL_S)
                self._free_slots -= 1
                return True
            finally:
                # Taken, halted or raised: the ticket leaves the queue and the next one may go.
                self._slot_queue.remove(ticket)
                self._cond.notify_all()

    def _give_slot(self) -> None:
        with self._cond:
            self._free_slots += 1
            self._cond.notify_all()

    def _lock(self, lane: _Lane) -> bool:
        """Takes the lane's write-back lock, if it has one. False after a stop, or when the lock
        failed and the lane was stopped."""
        credential = lane.credential
        if credential is None or credential.acquire is None:
            return True
        try:
            return credential.acquire(self._stop)
        except Exception as exc:
            with self._cond:
                self._emit(WriteBack(credential.name, f"write-back lock failed: {describe_error(exc)}"))
                self._stop_lane(lane, ORCHESTRATION, None)
            return False

    def _unlock(self, lane: _Lane) -> None:
        credential = lane.credential
        if credential is None or credential.release is None:
            return
        try:
            credential.release()
        except Exception as exc:
            with self._cond:
                self._emit(WriteBack(credential.name, f"write-back lock release failed: {describe_error(exc)}"))

    # --- results; the caller holds the condition ---------------------------------------------

    def _finished(self, job: Job, lane: _Lane, outcome: Outcome | None, error: BaseException | None) -> None:
        if error is not None:
            if self._error is None:
                # A crashed worker ends the invocation: the runs in flight are stopped too.
                self._error = error
                self._stop.set()
            return

        self._emit(Finished(job.cell, job.entry, outcome))
        if outcome.status == INTERRUPTED and not outcome.started:
            reason = outcome.skip_reason or INTERRUPTED
            self._not_started.append(NotStarted(job.cell, job.entry, reason))
            return

        self._results[job.cell.key] = (job, outcome.status == OK)
        failure_class = outcome.failure.failure_class if outcome.failure is not None else None
        if outcome.status == OK or lane.credential is None:
            return
        if failure_class == THROTTLED:
            self._throttled(job, lane, outcome)
        elif failure_class in STOPPING:
            self._stop_lane(lane, failure_class, outcome.reset_at)

    def _throttled(self, job: Job, lane: _Lane, outcome: Outcome) -> None:
        self._throttles[job.cell.key] += 1
        attempts = self._throttles[job.cell.key]
        if attempts >= MAX_THROTTLED_RUNS:
            return

        retry_after = outcome.throttle_wait_s
        step = THROTTLE_STEPS_S[min(attempts, len(THROTTLE_STEPS_S)) - 1]
        wait_s = retry_after if retry_after is not None and retry_after > 0 else step
        lane.paused_until = max(lane.paused_until, self._clock() + wait_s)
        self._emit(Throttled(lane.name, job.cell, wait_s, attempts))
        # Its next run gives the result; until then it is pending, not failed.
        del self._results[job.cell.key]
        if lane.stopped is not None:
            reason, reset_at = lane.stopped
            self._not_started.append(NotStarted(job.cell, job.entry, reason, reset_at))
            return
        lane.queue.append(job)

    def _stop_lane(self, lane: _Lane, reason: str, reset_at: int | None) -> None:
        if lane.stopped is not None:
            return

        lane.stopped = (reason, reset_at)
        self._emit(EntryStopped(lane.name, reason, reset_at))
        for job in lane.queue:
            self._not_started.append(NotStarted(job.cell, job.entry, reason, reset_at))
        lane.queue.clear()

    def _close(self) -> None:
        with self._cond:
            for lane in (*self._lanes.values(), self._checks):
                for job in lane.queue:
                    self._not_started.append(NotStarted(job.cell, job.entry, INTERRUPTED))
                lane.queue.clear()

    def _summary(self) -> Summary:
        ok = sum(1 for _, passed in self._results.values() if passed)
        failed = tuple(job for job, passed in self._results.values() if not passed)
        signum = self._signal_number() if self._stop.is_set() else None
        if signum is not None:
            exit_code = SIGNAL_EXIT_BASE + signum
        elif failed or self._not_started:
            exit_code = 1
        else:
            exit_code = 0
        return Summary(ok, failed, tuple(self._not_started), exit_code)
