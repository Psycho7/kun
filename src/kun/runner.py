"""kun run as a library: one invocation over a benchmark's missing cells.

    lock (ThreadWriter) -> remove orphan containers, mark stale running rows interrupted
      -> plan -> build and probe every referenced setup, serially
      -> scheduler phase 1: the planned candidates
      -> plan again -> scheduler phase 2: the checks and jurors it lists -> events
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import dataclasses
import functools
from pathlib import Path, PurePosixPath
import queue
import sqlite3
import tempfile
import threading

from kun import store
from kun.adapters import ADAPTERS, Adapter
from kun.benchmark import Benchmark, Entry
from kun.cells import Cell
from kun.classify import ENVIRONMENT, IMAGE_BUILD, INTERRUPTED, Failure
from kun.collect import CollectionError, diff_patch
from kun.core import InputError, tail
from kun.credentials import Entry as CredentialsEntry
from kun.environment import Environment
from kun.executor import (
    RESULTS_LABEL,
    RUN_JSON,
    Executor,
    RunOutcome,
)
from kun.planning import Plan, plan
from kun.probe import ProbeError, Prober
from kun.runtime import BuildError, Cancelled, DockerRuntime, Runtime, RuntimeFailure, TimedOut
from kun.scheduler import (
    Credential,
    ImageChanged,
    Job,
    Phase,
    SchedulerEvent,
    Summary,
    WriteBack,
    describe_error,
    resolve_jobs,
    run_cells,
)
from kun.setups import DIGEST16, Setup, build_image, resolve_guard, resolve_setup
from kun.writeback import REPLACED, SourceLock, apply, record
from kun.writer import ThreadWriter, Writer

# What a row left `running` by an earlier process records.
STALE_ERROR = "kun stopped before this run finished"
# Failed image builds' logs, under the results dir; one per tag, shared by its cells.
BUILDS = "builds"


def run(
    bench: Benchmark,
    env: Environment,
    *,
    jobs: int | None = None,
    lane_jobs: Mapping[str, int] | None = None,
    task: str | None = None,
    stop: threading.Event | None = None,
    signal_number: Callable[[], int | None] = lambda: None,
    runtime: Runtime | None = None,
) -> Iterator[SchedulerEvent]:
    """Run ``bench``'s missing cells (only ``task``'s when given), yielding scheduler events and
    then a Summary. ``lane_jobs`` sets a lane's concurrency by credentials entry name; a lane
    not named runs one cell at a time. Candidates run first; then a fresh plan gives the checks
    and jurors. Holds the lock of the benchmark's results dir throughout; a second process gets
    an InputError. ``signal_number`` gives the signal behind ``stop``, for the Summary's 128+n
    exit code. ``runtime`` defaults to the docker CLI."""
    results = store.results_dir(bench.root)
    runtime = DockerRuntime() if runtime is None else runtime
    global_limit = resolve_jobs(jobs, bench.limits)
    if task is not None and task not in {item.id for item in bench.tasks}:
        raise InputError(f"no task {task!r} in {bench.root}")
    lane_jobs = {} if lane_jobs is None else lane_jobs
    _check_lane_jobs(env, lane_jobs)

    writer = ThreadWriter(results)
    events = None
    try:
        _clean_up(runtime, writer, results)
        _check_git()
        planned = plan(bench, env, task=task)
        prober = Prober(runtime, labels={RESULTS_LABEL: str(results.resolve())})
        executor = Executor(runtime, env, bench, writer, prober=prober)
        credentials, sources = _credentials(bench, env, ADAPTERS, lane_jobs)
        write_backs = _WriteBacks(results, credentials, sources)
        images = _Images(runtime, results, bench, env, ADAPTERS, prober)
        stop = threading.Event() if stop is None else stop

        def downstream() -> list[Job]:
            return _jobs(plan(bench, env, task=task), candidates=False)

        phases: list[Phase] = []
        if any(entry.missing for entry in planned.entries):
            try:
                images.prepare(stop)
            except Cancelled:
                pass  # the stop is set: the scheduler lists every candidate as not started
            yield from _image_changes(runtime, bench, env, planned)
            phases = [lambda: _jobs(planned, candidates=True), downstream]

        events = run_cells(
            phases, credentials, functools.partial(_execute, executor, images, write_backs),
            global_limit=global_limit, stop=stop, signal_number=signal_number,
        )
        for event in events:
            # A run's write-back result follows its Finished event and precedes the Summary.
            if isinstance(event, Summary):
                yield from write_backs.drain()
                yield event
                continue
            yield event
            yield from write_backs.drain()
    finally:
        # Closing the scheduler first stops and waits for in-flight runs, which still write.
        if events is not None:
            events.close()
        writer.close()


def _image_changes(
    runtime: Runtime, bench: Benchmark, env: Environment, planned: Plan
) -> Iterator[ImageChanged]:
    """Each entry with cells to run whose setup tag now names an image its stored rows did not
    record. A setup that did not resolve or build is left to the executor."""
    entries = {**bench.candidates, **bench.jurors}
    current: dict[str, str | None] = {}
    for item in planned.entries:
        if not item.images or not (item.missing or item.pending):
            continue
        setup = entries[item.name].setup
        if setup not in current:
            try:
                current[setup] = runtime.inspect_image(resolve_setup(setup, env.setups_dir).tag).id
            except (InputError, RuntimeFailure):
                current[setup] = None
        image = current[setup]
        if image is not None and set(item.images) != {image}:
            yield ImageChanged(item.name, setup, image, item.images)


def _check_git() -> None:
    """Collection diffs with exclude pathspecs, which an old git rejects: found here, before any
    agent run is paid for, instead of at every candidate's collection."""
    with tempfile.TemporaryDirectory(prefix="kun-git-") as tmp:
        empty = Path(tmp)
        try:
            diff_patch(empty, empty, [".git"])
        except CollectionError as exc:
            raise InputError(f"git cannot run Kun's diff (see README Requirements): {exc}") from exc


def _clean_up(runtime: Runtime, writer: Writer, results: Path) -> None:
    """What an earlier process left behind: its containers and its ``running`` rows. Docker
    failing here is an input error: nothing has run yet."""
    try:
        for cid in runtime.list({RESULTS_LABEL: str(results.resolve())}):
            runtime.rm(cid)
    except RuntimeFailure as exc:
        first_line = next(iter(str(exc).splitlines()), type(exc).__name__)
        raise InputError(f"cannot clean up earlier containers: {first_line}") from exc

    # A row is running only once its container exists, so it is counted as started.
    def mark(conn: sqlite3.Connection) -> None:
        with store.transaction(conn):
            store.fail_running(conn, INTERRUPTED, STALE_ERROR)

    writer.call(mark)


def _jobs(planned: Plan, *, candidates: bool) -> list[Job]:
    """The plan's missing candidate cells, or its missing check and juror cells. Checks have no
    entry."""
    return [
        Job(cell, None if cell.kind == "check" else entry.name)
        for entry in planned.entries
        for cell in entry.missing
        if (cell.kind == "candidate") == candidates
    ]


@dataclasses.dataclass(frozen=True)
class _Source:
    """A written-back file: the adapter's home-relative path and its host source."""

    adapter: Adapter
    relative: str
    path: Path

    def matches(self, dest: str) -> bool:
        """Whether ``dest``, a container path, is this file. The container path follows the
        image's home and config remap, which only the run's probe knows, so it is matched by
        its tail: ".codex/auth.json" -> any ".../auth.json" under the config dir."""
        relative = PurePosixPath(self.relative)
        prefix = PurePosixPath(self.adapter.config_prefix)
        tail = relative.relative_to(prefix) if relative.is_relative_to(prefix) else relative
        return PurePosixPath(dest).parts[-len(tail.parts):] == tail.parts


def _check_lane_jobs(env: Environment, lane_jobs: Mapping[str, int]) -> None:
    """Every named lane is a credentials.toml entry, with at least one worker. A lane this
    benchmark does not use is fine: one set of flags serves every benchmark."""
    lanes = env.credentials.entries.keys()
    for name, count in lane_jobs.items():
        if name not in lanes:
            known = ", ".join(sorted(lanes))
            raise InputError(f"--lane-jobs: no credentials entry {name!r} (entries: {known})")
        if count < 1:
            raise InputError(f"--lane-jobs {name} must be at least 1, got {count}")


def _credentials(
    bench: Benchmark, env: Environment, adapters: Mapping[str, Adapter], lane_jobs: Mapping[str, int]
) -> tuple[dict[str, Credential], dict[str, tuple[_Source, ...]]]:
    """A Credential per benchmark entry, and the written-back files of each entry. Entries
    sharing a credentials entry share its pool, so its write-back flag and source-file lock
    cover every harness that uses it."""
    entries: dict[str, tuple[str, CredentialsEntry | None]] = {}
    sources: dict[str, tuple[_Source, ...]] = {}
    locked: dict[str, set[Path]] = {}
    for name, entry in {**bench.candidates, **bench.jurors}.items():
        credentials_name, resolved = env.credentials_for(entry)
        entries[name] = (credentials_name, resolved)
        adapter = adapters.get(entry.harness)
        mine: tuple[_Source, ...] = ()
        if resolved is not None and adapter is not None:
            mine = tuple(
                _Source(adapter, path, resolved.files[path])
                for path in adapter.write_back_paths
                if path in resolved.files
            )
        sources[name] = mine
        locked.setdefault(credentials_name, set()).update(source.path for source in mine)

    locks = {name: SourceLock(paths) for name, paths in locked.items() if paths}
    credentials = {}
    for name, (credentials_name, resolved) in entries.items():
        lock = locks.get(credentials_name)
        credentials[name] = Credential(
            name=credentials_name,
            concurrency=lane_jobs.get(credentials_name, 1),
            missing=resolved is None,
            acquire=lock.acquire if lock is not None else None,
            release=lock.release if lock is not None else None,
        )
    return credentials, sources


class _WriteBacks:
    """Applies a run's copied-out write-back files to their sources, records the result in
    its run.json and queues a WriteBack event for a rejection. Runs on worker threads, under
    the credentials entry's source-file lock."""

    def __init__(
        self, results: Path, credentials: Mapping[str, Credential],
        sources: Mapping[str, tuple[_Source, ...]],
    ) -> None:
        self._results = results
        self._credentials = credentials
        self._sources = sources
        self._events: queue.SimpleQueue[WriteBack] = queue.SimpleQueue()

    def apply(self, entry: str | None, outcome: RunOutcome) -> None:
        if entry is None or not outcome.started or not outcome.write_back:
            return

        results = []
        for dest, data in sorted(outcome.write_back.items()):
            source = next((item for item in self._sources[entry] if item.matches(dest)), None)
            if source is None:
                continue
            try:
                result = apply(source.path, data)
            except (OSError, ValueError, RecursionError) as exc:
                self._warn(entry, f"{source.relative} write-back failed: {describe_error(exc)}")
                continue
            if result is None:
                continue
            results.append(result)
            if result != REPLACED:
                self._warn(entry, f"{source.relative} write-back {result}")

        run_json = self._results / store.RUNS / outcome.run_id / RUN_JSON
        if not results or not run_json.is_file():
            return
        try:
            record(run_json, "; ".join(results))
        except (OSError, ValueError, RecursionError) as exc:
            self._warn(entry, f"{RUN_JSON} write-back record failed: {describe_error(exc)}")

    def _warn(self, entry: str, message: str) -> None:
        self._events.put(WriteBack(self._credentials[entry].name, message))

    def drain(self) -> Iterator[WriteBack]:
        while True:
            try:
                yield self._events.get_nowait()
            except queue.Empty:
                return


def _execute(
    executor: Executor, images: _Images, write_backs: _WriteBacks, cell: Cell, entry: str | None,
    stop: threading.Event,
) -> RunOutcome:
    """One cell, or the record of its failed image build. A run stopped before its container
    existed comes back interrupted and not started, which the scheduler lists as not started. A
    started run's write-back files are applied before the scheduler releases the lock, and
    dropped from the outcome it returns."""
    outcome = executor.execute(cell, entry, stop=stop, failure=images.failure(cell, entry))
    write_backs.apply(entry, outcome)
    # The scheduler yields the outcome; the write-back bytes stay here.
    return dataclasses.replace(outcome, write_back={})


class _Images:
    """Builds every setup the lineup references whose tag is missing, and the guard, then
    probes each setup image once per adapter; serially, before any cell runs. A failed build is
    kept with its log under ``results/builds/``, so every cell of that setup records the same
    failure and log. A setup that does not resolve is left to the executor."""

    def __init__(
        self, runtime: Runtime, results: Path, bench: Benchmark, env: Environment,
        adapters: Mapping[str, Adapter], prober: Prober,
    ) -> None:
        self._runtime = runtime
        self._results = results
        self._bench = bench
        self._env = env
        self._adapters = adapters
        self._prober = prober
        self._failed: dict[str, str] = {}
        self._guard_error: str | None = None

    def prepare(self, stop: threading.Event) -> None:
        """Builds and probes; raises Cancelled on a stop."""
        entries = [*self._bench.candidates.values(), *self._bench.jurors.values()]
        setups: dict[str, Setup | None] = {}
        for entry in entries:
            if entry.setup not in setups:
                setups[entry.setup] = self._resolve(entry.setup)

        for name, setup in setups.items():
            error = self._build(setup, stop) if setup is not None else None
            if error is not None:
                self._failed[name] = error
        self._guard_error = self._build(resolve_guard(), stop)

        probed: set[tuple[str, str]] = set()
        for entry in entries:
            setup, adapter = setups[entry.setup], self._adapters.get(entry.harness)
            if setup is None or adapter is None or entry.setup in self._failed:
                continue
            if (setup.tag, entry.harness) not in probed:
                probed.add((setup.tag, entry.harness))
                self._probe(setup, adapter, stop)

    def failure(self, cell: Cell, entry_name: str | None) -> Failure | None:
        """The failure to record for ``cell`` when an image it needs failed to build."""
        entry = self._entry(cell, entry_name)
        if entry is not None and entry.setup in self._failed:
            return Failure(IMAGE_BUILD, self._failed[entry.setup])
        if self._guard_error is not None:
            return Failure(ENVIRONMENT, self._guard_error)
        return None

    def _entry(self, cell: Cell, entry_name: str | None) -> Entry | None:
        """The entry whose setup and harness the cell runs: a check runs its candidate's."""
        if cell.kind == "check":
            return self._bench.candidates.get(cell.candidate or "")
        entries = self._bench.candidates if cell.kind == "candidate" else self._bench.jurors
        return entries.get(entry_name or "")

    def _resolve(self, name: str) -> Setup | None:
        try:
            return resolve_setup(name, self._env.setups_dir)
        except InputError:
            return None

    def _build(self, setup: Setup, stop: threading.Event) -> str | None:
        """None once ``setup``'s tag exists, else the build's error naming its log. Another
        Docker failure is not kept: the executor then finds the tag missing and records it."""
        if stop.is_set():
            raise Cancelled(f"stopped before building {setup.tag}")
        try:
            with self._runtime.cancel_on(stop):
                build_image(self._runtime, setup)
        except BuildError as exc:
            return self._fail(setup, str(exc), exc.log)
        except TimedOut as exc:
            return self._fail(setup, str(exc), f"{exc}\n")
        except Cancelled:
            raise
        except RuntimeFailure:
            return None
        return None

    def _fail(self, setup: Setup, message: str, text: str) -> str:
        """Writes the build's log (builds take no secrets) and returns the error naming it."""
        log = self._results / BUILDS / f"{setup.name}-{setup.digest[:DIGEST16]}.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(text, encoding="utf-8")
        return f"{message}; build log: {store.relative(self._results, log)}\n{tail(text)}"

    def _probe(self, setup: Setup, adapter: Adapter, stop: threading.Event) -> None:
        """Probes once, through the Prober's cache; a failure is cached there and recorded by
        the executor for each cell, with its class."""
        try:
            with self._runtime.cancel_on(stop):
                self._prober.probe(setup.tag, adapter)
        except Cancelled:
            raise
        except (ProbeError, CollectionError, RuntimeFailure):
            pass
