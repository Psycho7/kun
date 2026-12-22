"""One candidate, juror or check run, end to end.

    resolve setup -> check the pre-built image -> probe -> stored-login gate -> snapshot
      -> run dirs (workspace copy, output, juror input, session dirs)
      -> guard (rules script, ready marker) -> create agent in the guard's netns, run dirs mounted
      -> docker cp the placed files -> ``running`` row -> run with the prompt on stdin
      -> copy out write-back files -> rm agent and guard -> lstat walk of the run dirs
      -> parse -> validate -> classify -> final row

A check runs ``checks/run`` the same way, from the candidate's setup image, with a copy of the
candidate's workspace and the task's checks/ mounted and no credentials; exit 0 is verdict pass,
anything else verdict fail.

The ``running`` row is written only once preflight passed and the container exists; a run that
fails before that gets its failed row directly. A stop before the container exists leaves no row
at all. Any other exception still ends in a failed ``orchestration`` row, and a KeyboardInterrupt
or other BaseException in an ``interrupted`` one before it propagates, so no row is left
``running``. Each run keeps one record: it is written as run.json and the row's columns are
derived from it (``_row``). Every index access goes through a Writer. Secret values go only into the agent's
ContainerSpec env and the placed files, staged outside results/; run.json and the index get
names, destinations and public values. Logs, scores and findings are stored as written, so a
secret the agent echoes back is stored with them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
from typing import Any
import uuid

from kun import store, tars
from kun.adapters import (
    ADAPTERS,
    Adapter,
    ParseResult,
    Placement,
    RunFiles,
)
from kun.benchmark import Benchmark, Entry, Task, size_bytes
from kun.cells import Cell
from kun.classify import (
    CHECK_ERROR,
    COLLECTION,
    ENVIRONMENT,
    IMAGE_BUILD,
    INTERRUPTED,
    ORCHESTRATION,
    SNAPSHOT,
    Failure,
    RunFacts,
    classify,
)
from kun.collect import (
    OUTPUT_CAP,
    CollectionError,
    Skipped,
    diff_patch,
    read_tar_files,
    remove_tree,
    stream_limit,
    walk_output,
    walk_workspace,
)
from kun.core import MIB, InputError, tail
from kun.credentials import Entry as CredentialsEntry
from kun.credentials import SetupSecrets, metadata
from kun.environment import Environment
from kun.gate import check_auth_source, check_image
from kun.guard import READY_PATH, RULES_PATH, rules_script
from kun.keys import candidate_key, check_key, checks_digest, entry_identity, juror_key, task_key
from kun.probe import ROLE_LABEL, ProbeError, Prober, ProbeResult
from kun.roles import (
    DIFF_FILE,
    INPUT_DIR,
    OUTPUT_ARTIFACT,
    OUTPUT_DIR,
    Scores,
    candidate_document,
    check_juror_input,
    model_mismatch,
    render_candidate,
    render_juror,
    validate_candidate,
    validate_juror,
)
from kun.runtime import (
    Cancelled,
    ContainerSpec,
    CopyOutTooLarge,
    Limits,
    Mount,
    NoSuchImage,
    NoSuchPath,
    Runtime,
    RuntimeFailure,
    STOP_GRACE_S,
)
from kun.setups import Setup, resolve_guard, resolve_setup
from kun.snapshot import GIT_DIR, SnapshotError, copy_tree, dropped, load_snapshot
from kun.store import FAILED, OK, RUNNING
from kun.writer import Writer

RESULTS_LABEL = "kun.results"
RUN_LABEL = "kun.run"
ROLE_AGENT = "agent"
ROLE_GUARD = "guard"
ROLE_CHECK = "check"
GUARD_CAPS = ("NET_ADMIN",)
GUARD_READY_S = 30.0
GUARD_POLL_S = 0.05
# Lines of the guard's output appended to its environment errors.
GUARD_LOG_TAIL = 20

# How often a running container's watcher looks at the stop event.
STOP_POLL_S = 0.05

# Docker's state of a container that was never started.
CREATED = "created"
PASS = "pass"
FAIL = "fail"

WORKSPACE = "/workspace"
# Placed files are staged in a private temp dir with this prefix, outside results/, then copied in.
PLACE_PREFIX = "kun-place-"
# Parents created for placed files inside the user's home.
PRIVATE_DIR_MODE = 0o700
PLACED_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
PLACED_FILE_MODE = 0o600
# Session transcripts outgrow the output cap on long runs; they are still capped.
SESSION_CAP = 256 * MIB
# The agent's stdout (transcript.jsonl) and stderr (stderr.log), capped while they stream: past
# a cap the agent is killed and the run is collection.
TRANSCRIPT_CAP = SESSION_CAP
STDERR_CAP = 16 * MIB
# A stop for a stream past its cap kills at once; there is nothing to wait for.
KILL_GRACE_S = 0

RUN_JSON = "run.json"
PROMPT = "prompt.md"
TRANSCRIPT = "transcript.jsonl"
STDERR = "stderr.log"
SESSION = "session"
WORKSPACE_DIR = "workspace"
# The juror's /kun/input, removed once the run is over.
INPUT_ARTIFACT = "input"
DIFF = "diff.patch"
CHECK_LOG = "check.log"
CHECK_STDOUT = "check.stdout"
CHECK_STDERR = "check.stderr"
# Why a cell whose key no longer matches its inputs on disk was not started.
STALE_KEY = "inputs changed since planning (setup, checks, juror template or rubric)"

CHECKS_DIR = "/kun/checks"
# stderr joins stdout so check.log keeps their order.
CHECK_ARGV = ("/bin/sh", "-c", f"cd {WORKSPACE} && exec {CHECKS_DIR}/run 2>&1")
CHECK_LOG_CAP = MIB
TRUNCATED = "\n[kun: {} bytes truncated]\n"
# The check's stdout and stderr, capped while they stream: past it the check is stopped and its
# verdict is fail.
CHECK_STREAM_CAP = 64 * MIB
CHECK_OVERFLOW = "\n[kun: check output passed its cap of {} bytes; the check was stopped]\n"
# The error of a row whose run Kun itself was interrupted in (e.g. KeyboardInterrupt).
KUN_INTERRUPTED = "Kun was interrupted while the run was in progress"


class _Preflight(Exception):
    """The run cannot start; ``failure_class`` is what it records."""

    def __init__(self, failure_class: str, message: str) -> None:
        super().__init__(message)
        self.failure_class = failure_class


class _NotStarted(Exception):
    """A stop arrived before the run's container existed: no row is written."""


@dataclass(frozen=True)
class RunOutcome:
    """What the scheduler needs. ``write_back`` holds the copied-out write-back files (e.g.
    Codex's auth.json) by container path, for stage 3 to validate; it is never stored.

    ``row_id`` is None, with failure class ``aborted``, when a stop came before the run's
    container existed. ``started`` is whether the container was started. ``throttle_wait_s``
    is how far in the future the harness's reset time lies, if it gave one. ``skip_reason``
    replaces ``interrupted`` as the not-started reason, e.g. for a cell keyed on stale inputs.
    """

    row_id: int | None
    run_id: str
    status: str
    failure: Failure | None
    output_id: str | None
    reset_at: int | None
    write_back: Mapping[str, bytes] = field(default_factory=dict, repr=False)
    started: bool = False
    throttle_wait_s: float | None = None
    skip_reason: str | None = None

    @classmethod
    def not_started(cls, run_id: str, skip_reason: str | None = None) -> RunOutcome:
        """A stop before the run's container existed: no row. Status ``interrupted`` with
        ``started`` False is what the scheduler lists as not started."""
        return cls(
            row_id=None, run_id=run_id, status=INTERRUPTED, failure=classify(RunFacts(aborted=True)),
            output_id=None, reset_at=None, skip_reason=skip_reason,
        )


@dataclass
class _Candidate:
    row_id: int
    artifact_dir: str


@dataclass(kw_only=True)
class _Progress:
    """How far a run got: what its cell and entry give, its record, its row, whether its
    container started, and what a stop did to it. ``setup`` and ``adapter`` are set by
    preparation; a check's entry is its candidate's."""

    run_id: str
    run_dir: Path
    # run.json, and the source of the row's columns.
    record: dict[str, Any]
    cell: Cell
    task: Task
    entry_name: str | None
    entry: Entry
    candidate: _Candidate | None
    setup: Setup | None = None
    adapter: Adapter | None = None
    # The candidate's stored workspace: what a check copies, and a workspace benchmark's juror.
    candidate_workspace: Path | None = None
    image_digest: str | None = None
    probe: ProbeResult | None = None
    mounts: tuple[Mount, ...] = ()
    # A failure before the run's container ran, or Kun's own (orchestration).
    preflight: Failure | None = None
    exit_code: int | None = None
    timed_out: bool = False
    write_back: dict[str, bytes] = field(default_factory=dict, repr=False)
    row_id: int | None = None
    # The row holds its final status.
    finished: bool = False
    started: bool = False
    aborted: bool = False
    interrupted: bool = False
    # A Docker failure; for a check, what makes it check_error.
    transport: str | None = None
    # The guard was found dead after the run's container exited.
    guard_error: str | None = None
    # Errors removing the run's containers. A run records the first as transport; a check that
    # reached its verdict keeps them as warnings.
    cleanup: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class _Check(_Progress):
    checks_digest: str
    verdict: str | None = None


@dataclass(kw_only=True)
class _Run(_Progress):
    credentials_name: str
    credentials: CredentialsEntry = field(repr=False)
    secrets: SetupSecrets = field(repr=False)
    prompt: str = ""
    # The diff.patch of the juror's /kun/input.
    juror_diff: bytes = b""
    snapshot: Path | None = None
    # The output, workspace and session walks completed, so the run's files may be read.
    walked: bool = False
    oom_killed: bool = False
    agent_seconds: float | None = None
    # transcript.jsonl or stderr.log passed its cap while streaming.
    overflow: str | None = None
    collection: str | None = None
    skipped: list[Skipped] = field(default_factory=list)
    # Collected session files by name, read for parsing.
    session: dict[str, Path] = field(default_factory=dict)

    @property
    def is_candidate(self) -> bool:
        return self.cell.kind == "candidate"

    def collection_failed(self, what: str, exc: Exception) -> None:
        if self.collection is None:
            self.collection = f"{what}: {exc}"


def _single_file_tar(name: str, data: bytes) -> bytes:
    """``name`` (relative to /) and its parent directories, for a copy into the guard."""
    parents = list(reversed(PurePosixPath(name).parents))[1:]
    members = [(tars.member(str(parent), tarfile.DIRTYPE, tars.DIR_MODE), None) for parent in parents]
    return tars.pack([*members, (tars.member(name), data)])


def _read(path: Path) -> bytes:
    return path.read_bytes() if path.is_file() else b""


def _read_candidate(row_id: int, path: Path) -> bytes:
    """The stored candidate run's file ``path``."""
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputError(f"run {row_id}: cannot read {path.name}: {exc.strerror}") from exc


def _candidate_workspace(row_id: int, path: Path) -> Path:
    """The stored candidate run's workspace directory ``path``."""
    if not path.is_dir():
        raise InputError(f"run {row_id}: no {path.name} directory")
    return path


def _anchor(dest: str, home: str, config_dir: str) -> tuple[str, PurePosixPath, int]:
    """Where a placed file goes in with ``docker cp``: the container directory it is copied into,
    its path below that directory, and the mode of the directories on that path. The image's own
    directories above the anchor are never touched:

        /home/agent/.claude/x/f    -> into /home/agent: .claude/x/f, dirs 0700   (below $HOME)
        /opt/claude/x/f            -> into /opt: claude/x/f, dirs 0755   (config dir outside $HOME)
    """
    path, home_dir, config = PurePosixPath(dest), PurePosixPath(home), PurePosixPath(config_dir)
    if not config.is_relative_to(home_dir) and path.is_relative_to(config):
        return str(config.parent), path.relative_to(config.parent), tars.DIR_MODE
    if path.is_relative_to(home_dir) and path != home_dir:
        return str(home_dir), path.relative_to(home_dir), PRIVATE_DIR_MODE
    return str(path.parent), PurePosixPath(path.name), tars.DIR_MODE


def _stage(root: Path, relative: PurePosixPath, data: bytes, mode: int, dir_mode: int) -> None:
    """``data`` at ``root/relative`` with ``mode``; the directories between get ``dir_mode``."""
    root.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    directory = root
    for part in relative.parts[:-1]:
        directory = directory / part
        directory.mkdir(exist_ok=True)
        directory.chmod(dir_mode)
    fd = os.open(directory / relative.name, PLACED_FLAGS, PLACED_FILE_MODE)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        os.fchmod(handle.fileno(), mode)


def _relative_if_exists(results: Path, path: Path) -> str | None:
    return store.relative(results, path) if path.exists() else None


def _copy_range(sources: list[tuple[Path, int]], start: int, length: int, out: io.BufferedWriter) -> None:
    """Bytes ``start`` to ``start + length`` of the concatenated ``(path, size)`` sources."""
    offset = 0
    for path, size in sources:
        low, high = max(start, offset), min(start + length, offset + size)
        if low < high:
            with path.open("rb") as handle:
                handle.seek(low - offset)
                out.write(handle.read(high - low))
        offset += size


def cap_log(sources: list[Path], dest: Path, cap: int) -> None:
    """``sources`` concatenated into ``dest``; past ``cap`` bytes, only the first and the last
    ``cap / 2`` bytes around a truncation marker."""
    sized = [(path, path.stat().st_size) for path in sources if path.is_file()]
    total = sum(size for _, size in sized)
    half = cap // 2
    with dest.open("wb") as out:
        if total <= cap:
            _copy_range(sized, 0, total, out)
            return
        _copy_range(sized, 0, half, out)
        out.write(TRUNCATED.format(total - 2 * half).encode())
        _copy_range(sized, total - half, half, out)


def _over_cap(caps: Mapping[Path, int]) -> list[str]:
    """What passed its cap, as collection errors."""
    over = []
    for path, cap in caps.items():
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            continue
        if size > cap:
            over.append(f"{path.name} passed its cap of {cap} bytes; the agent was stopped")
    return over


def _unexpected(exc: Exception) -> str:
    """An unexpected exception as an error line: its type and message, never a traceback."""
    return tail(f"{type(exc).__name__}: {exc}")


def _discard(*paths: Path) -> None:
    """Remove run directories nobody reads again. Best effort: a leftover is clutter, not a
    reason to fail the run."""
    for path in paths:
        try:
            remove_tree(path)
        except OSError:
            pass


def _juror_dropped(name: str) -> bool:
    """A juror's /workspace drops instruction paths and .git at any depth, so planted
    hooks or fsmonitor config never run with the juror's credentials."""
    return dropped(name) or GIT_DIR in name.split("/")


def _wait_until(reset_at: int | None) -> float | None:
    """Seconds until ``reset_at`` (epoch seconds), or None when it is absent or past."""
    if reset_at is None:
        return None
    wait = reset_at - time.time()
    return wait if wait > 0 else None


def _failure_fields(failure: Failure | None) -> dict[str, str | None]:
    """The failure_class and error a row and run.json record; both None for an ok run."""
    return {
        "failure_class": failure.failure_class if failure else None,
        "error": failure.error if failure else None,
    }


def _row(record: Mapping[str, Any]) -> dict[str, Any]:
    """The runs row's columns, derived from the run's record: the one place where run.json's
    names and shapes (``entry``, nested ``flags`` and ``artifacts``, ``tokens``) map to columns.
    Fields a record lacks are NULL."""
    flags = record.get("flags") or {}
    artifacts = record.get("artifacts") or {}
    credentials = record.get("credentials") or {}
    tokens, components = record.get("tokens"), record.get("components")
    return {
        # Every column starts as the same-named record field; the mapped columns below override it.
        **{name: record.get(name) for name in store.RUN_COLUMNS},
        "entry_name": record.get("entry"),
        "setup_name": record.get("setup"),
        "credentials_name": credentials.get("entry"),
        "started": int(bool(record.get("started"))),
        "model_mismatch": flags.get("model_mismatch"),
        "components_json": json.dumps(components) if components is not None else None,
        "tokens_json": None if tokens is None else json.dumps(tokens),
        "output_path": artifacts.get(OUTPUT_ARTIFACT),
        "transcript_path": artifacts.get(TRANSCRIPT),
        "stderr_path": artifacts.get(STDERR),
    }


def _mark_failed(record: dict[str, Any], failure: Failure) -> None:
    """``record`` failed with ``failure``, after whatever it held so far; the values only an ok
    run keeps (a candidate's new output id, a verdict, a summary) go."""
    record.update(status=FAILED, **_failure_fields(failure))
    if record["kind"] == "candidate":
        record["output_id"] = None
    for name in ("verdict", "summary"):
        if name in record:
            record[name] = None


def _write_record(run_dir: Path, record: Mapping[str, Any]) -> None:
    """``record`` as the run's run.json."""
    (run_dir / RUN_JSON).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


class Executor:
    """Runs cells, writing the benchmark's results index only through ``writer``."""

    def __init__(
        self,
        runtime: Runtime,
        env: Environment,
        bench: Benchmark,
        writer: Writer,
        *,
        prober: Prober | None = None,
        guard_ready_s: float = GUARD_READY_S,
    ) -> None:
        self._runtime = runtime
        self._env = env
        self._bench = bench
        self._writer = writer
        self._results = store.results_dir(bench.root)
        self._labels = {RESULTS_LABEL: str(self._results.resolve())}
        self._prober = prober or Prober(runtime, labels=self._labels)
        self._guard_ready_s = guard_ready_s

    # --- dispatch ---------------------------------------------------------------------------

    def execute(
        self,
        cell: Cell,
        entry_name: str | None,
        *,
        stop: threading.Event | None = None,
        failure: Failure | None = None,
    ) -> RunOutcome:
        """Run one cell and record it. ``entry_name`` names the candidate or juror entry; a
        check takes its candidate entry from the cell.

        ``stop`` stops the run: no row before its container exists, ``aborted`` before it
        started, ``interrupted`` once it has; an interrupted run is still collected.

        ``failure`` (e.g. its image failed to build) records the cell as failed without running
        it: no container, not started. A check records it as ``check_error`` with its error.
        """
        stop = stop or threading.Event()
        is_check = cell.kind == "check"
        if is_check:
            entry_name = cell.candidate
        elif entry_name is None:
            raise InputError(f"{cell.kind} cell {cell.key} needs an entry name")

        progress = self._start(cell, entry_name)
        try:
            run = self._prepare_check(progress) if is_check else self._prepare(progress)
        except Exception as exc:  # contained: recorded from what the cell and entry give
            return self._orchestration(progress, exc)

        with self._interruptible(run):
            if failure is not None:
                run.preflight = Failure(CHECK_ERROR, failure.error) if is_check else failure
            elif self._run_key(run) != cell.key:
                # A setup context or checks/ edited since planning: the next plan keys the cell anew.
                return self._not_started(run, STALE_KEY)
            else:
                try:
                    self._lifecycle(run, stop)
                except (_NotStarted, Cancelled):
                    return self._not_started(run)
                except _Preflight as exc:
                    # Whatever kept a check from running is check_error.
                    run.preflight = Failure(CHECK_ERROR if is_check else exc.failure_class, str(exc))
                except RuntimeFailure as exc:
                    run.transport = run.transport or str(exc)
                except Exception as exc:  # contained: Kun's own fault, recorded on the row
                    run.preflight = Failure(ORCHESTRATION, _unexpected(exc))
            try:
                return self._finish_check(run) if is_check else self._finish(run)
            except Exception as exc:  # contained: no row may stay running
                _discard(run.run_dir / WORKSPACE_DIR, run.run_dir / INPUT_ARTIFACT)
                return self._orchestration(run, exc)

    def _start(self, cell: Cell, entry_name: str | None) -> _Progress:
        """The run's directory and its record's first fields: what the cell and its entry give.
        When they cannot be built (no such task or entry, no ok candidate for a juror or check),
        a row would break the index's constraints, so the error is raised."""
        task = self._task(cell)
        is_check = cell.kind == "check"
        entry = (self._bench.candidates if cell.kind != "juror" else self._bench.jurors)[entry_name or ""]
        candidate = None if cell.kind == "candidate" else self._ok_candidate(cell.output_id)
        run_id = uuid.uuid4().hex
        run_dir = self._results / store.RUNS / run_id
        run_dir.mkdir(parents=True)
        record: dict[str, Any] = {
            "run_id": run_id,
            "kind": cell.kind,
            "key": cell.key,
            "task_id": cell.task_id,
            "task_key": task_key(task),
            "sha": task.sha,
            "sample": cell.sample,
            "entry": None if is_check else entry_name,
            "candidate": entry_name if is_check else None,
            "candidate_run_id": candidate.row_id if candidate is not None else None,
            "output_id": cell.output_id,
            "setup": entry.setup,
            "status": RUNNING,
            "failure_class": None,
            "error": None,
            "started": False,
            "tokens": None,
            "artifact_dir": store.relative(self._results, run_dir),
        }
        if not is_check:
            record.update(harness=entry.harness, model=entry.model, effort=entry.effort)
        return _Progress(
            run_id=run_id, run_dir=run_dir, record=record, cell=cell, task=task,
            entry_name=entry_name, entry=entry, candidate=candidate,
        )

    def _prepare(self, progress: _Progress) -> _Run:
        env, entry_name, entry = self._env, progress.entry_name or "", progress.entry
        role = "candidates" if progress.cell.kind == "candidate" else "jurors"
        progress.adapter = self._adapter(role, entry_name, entry)
        progress.setup = resolve_setup(entry.setup, env.setups_dir)
        credentials_name, credentials = env.credentials_for(entry)
        if credentials is None:
            raise InputError(f"{role}.{entry_name}: no credentials entry {credentials_name!r}")
        secrets = env.credentials.setups.get(entry.setup, SetupSecrets())
        progress.record.update({
            "context_digest": progress.setup.digest,
            "credentials": metadata(credentials_name, credentials),
            "setup_secrets": {"env": sorted(secrets.env), "files": sorted(secrets.files)},
        })

        run = _Run(**vars(progress), credentials_name=credentials_name, credentials=credentials, secrets=secrets)
        if run.is_candidate:
            run.prompt = render_candidate(self._bench, run.task)
        else:
            self._prepare_juror(run)
        (run.run_dir / PROMPT).write_text(run.prompt, encoding="utf-8")
        return run

    @contextmanager
    def _interruptible(self, progress: _Progress) -> Iterator[None]:
        """A BaseException that is not an Exception (KeyboardInterrupt, SystemExit) marks a
        ``running`` row ``interrupted``, best effort, before it propagates. An Exception got
        here only from the index writer itself; the startup sweep covers its row."""
        try:
            yield
        except Exception:
            raise
        except BaseException:
            self._interrupt(progress)
            raise

    def _task(self, cell: Cell) -> Task:
        return next(task for task in self._bench.tasks if task.id == cell.task_id)

    def _adapter(self, role: str, entry_name: str, entry: Entry) -> Adapter:
        adapter = ADAPTERS.get(entry.harness)
        if adapter is None:
            raise InputError(f"{role}.{entry_name}: no adapter named {entry.harness!r}")
        return adapter

    def _ok_candidate(self, output_id: str | None) -> _Candidate:
        """The ok candidate run behind ``output_id``."""
        row = self._writer.call(lambda conn: store.ok_candidate(conn, output_id))
        if row is None:
            raise InputError(f"no ok candidate run with output id {output_id}")
        return _Candidate(row_id=row[0], artifact_dir=row[1])

    def _run_key(self, run: _Run | _Check) -> str:
        """``run``'s cell key from the setup context, checks/, juror template and rubric as they
        are now."""
        bench, cell = self._bench, run.cell
        if isinstance(run, _Check):
            return check_key(cell.output_id or "", run.checks_digest, run.task.check_timeout)
        identity = entry_identity(run.entry, run.setup.digest)
        if run.is_candidate:
            return candidate_key(
                task_key(run.task), identity, bench.candidate_template, bench.output, cell.sample
            )
        return juror_key(cell.output_id or "", identity, bench.juror_template, bench.rubric)

    def _prepare_juror(self, run: _Run) -> None:
        """The juror's prompt, /kun/input and, for a workspace benchmark, the candidate's
        workspace, all from the stored candidate run."""
        assert run.candidate is not None
        row_id, artifact_dir = run.candidate.row_id, run.candidate.artifact_dir
        document = candidate_document(self._results, self._bench, row_id, artifact_dir)
        run.prompt = render_juror(self._bench, run.task, run.cell.output_id or "", document)
        candidate_dir = self._results / artifact_dir
        run.juror_diff = _read_candidate(row_id, candidate_dir / DIFF)
        if self._bench.output.workspace:
            run.candidate_workspace = _candidate_workspace(row_id, candidate_dir / WORKSPACE_DIR)

    # --- lifecycle --------------------------------------------------------------------------

    def _lifecycle(self, run: _Run | _Check, stop: threading.Event) -> None:
        """Preflight and the run dirs, then the guard, then the run's container in its netns
        with the placed files copied in, then the ``running`` row, then the body. Both
        containers are removed whatever happens, and a check's workspace copy with them.

        A check runs from the candidate's setup image as its probed user, with no credentials,
        no setup secrets and no stored-login gate.
        """
        self._checkpoint(stop)
        # Preflight docker calls (inspect, probe) die with a stop instead of running to their end.
        with self._runtime.cancel_on(stop):
            run.image_digest = self._image(run.setup, IMAGE_BUILD)
            # By the recorded ID, not the tag: a retag in between would run another image.
            probe = run.probe = self._probe_image(run.image_digest, run.adapter)
        placements: tuple[Placement, ...] = ()
        if isinstance(run, _Run):
            gate = check_image(probe.facts, probe.image_env, set(run.credentials.env))
            if gate is not None:
                raise _Preflight(gate.failure_class, gate.reason)
            if run.candidate_workspace is None:
                try:
                    run.snapshot = load_snapshot(self._results, run.task.repo, run.task.sha)
                except SnapshotError as exc:
                    raise _Preflight(SNAPSHOT, str(exc)) from exc
            placements = (run.adapter.place(run.credentials, probe.facts), run.adapter.place(run.secrets, probe.facts))

        labels = {**self._labels, RUN_LABEL: run.run_id}
        guard = cid = None
        try:
            self._prepare_dirs(run, probe)
            # Until the running row, a stop kills the docker call in progress (Cancelled).
            with self._runtime.cancel_on(stop):
                self._checkpoint(stop)
                guard = self._create_guard(labels)
                self._ready_guard(guard, stop)
                self._checkpoint(stop)
                try:
                    cid = self._runtime.create(self._spec(run, probe, placements, labels, guard))
                except ValueError as exc:
                    raise _Preflight(ORCHESTRATION, str(exc)) from exc
                if placements:
                    self._place_files(cid, probe, placements)

            self._insert_running(run)
            if stop.is_set():
                run.aborted = True
                return
            if isinstance(run, _Check):
                self._check_body(run, cid, stop)
            else:
                self._agent_body(run, cid, stop, placements[0])
            self._check_guard(run, guard)
        finally:
            for container in (cid, guard):
                if container is not None:
                    self._remove(run, container)
            if isinstance(run, _Check):
                _discard(run.run_dir / WORKSPACE_DIR)

    @staticmethod
    def _checkpoint(stop: threading.Event) -> None:
        if stop.is_set():
            raise _NotStarted

    def _image(self, setup: Setup, failure_class: str) -> str:
        """The image ID for ``setup``'s tag. The runner builds every tag before its cells run,
        so a missing tag is ``failure_class``; the executor never builds."""
        try:
            return self._runtime.inspect_image(setup.tag).id
        except NoSuchImage as exc:
            raise _Preflight(failure_class, f"image {setup.tag} is missing; it was not built") from exc

    def _probe_image(self, image_id: str, adapter: Adapter) -> ProbeResult:
        try:
            return self._prober.probe(image_id, adapter)
        except ProbeError as exc:
            raise _Preflight(exc.failure_class, str(exc)) from exc
        except CollectionError as exc:
            raise _Preflight(ENVIRONMENT, f"image probe: {exc}") from exc

    def _prepare_dirs(self, run: _Run | _Check, probe: ProbeResult) -> None:
        """Every mount source, created before ``create`` (Docker would create a missing one as
        root): /workspace, an empty /kun/output, the juror's /kun/input and the session dirs.

        A candidate's /workspace is a copy of the snapshot. A juror's is a copy of the candidate's
        workspace, or the snapshot for a design benchmark, less instruction paths and .git: what
        the candidate planted can't steer the juror or run with its credentials. A check gets a
        fresh copy of the candidate's whole workspace and the task's checks/ read-only.
        """
        run_dir = run.run_dir.absolute()
        workspace, output = run_dir / WORKSPACE_DIR, run_dir / OUTPUT_ARTIFACT
        if isinstance(run, _Check):
            assert run.task.checks is not None
            copy_tree(run.candidate_workspace, workspace)
            run.mounts = (Mount(workspace, WORKSPACE), Mount(run.task.checks.absolute(), CHECKS_DIR, read_only=True))
            return
        if run.is_candidate:
            copy_tree(run.snapshot, workspace)
        else:
            copy_tree(run.candidate_workspace or run.snapshot, workspace, drop=_juror_dropped)
        output.mkdir()
        mounts = [Mount(workspace, WORKSPACE), Mount(output, OUTPUT_DIR)]
        if run.candidate is not None:
            inputs = run_dir / INPUT_ARTIFACT
            copy_tree(self._results / run.candidate.artifact_dir / OUTPUT_ARTIFACT, inputs)
            (inputs / DIFF_FILE).write_bytes(run.juror_diff)
            mounts.append(Mount(inputs, INPUT_DIR, read_only=True))
        for relative in run.adapter.session_paths:
            target = run.adapter.container_path(relative, probe.facts)
            source = run_dir / SESSION / posixpath.basename(target)
            source.mkdir(parents=True)
            mounts.append(Mount(source, target))
        run.mounts = tuple(mounts)

    def _place_files(self, cid: str, probe: ProbeResult, placements: Iterable[Placement]) -> None:
        """Each placement's files, 0600 or their own mode, with their parents below the anchor
        (see _anchor), copied into the created container with ``docker cp -a``: the host and
        image uids match, so they belong to the container user. They are staged in a private
        temp dir outside results/ that is removed after the copy."""
        staging = Path(tempfile.mkdtemp(prefix=PLACE_PREFIX))
        try:
            parents: dict[str, Path] = {}
            for placement in placements:
                for placed in placement.files:
                    try:
                        data = placed.source.read_bytes()
                    except OSError as exc:
                        # The host path is left out: it is credentials-file content.
                        raise _Preflight(
                            ENVIRONMENT, f"cannot read the file placed at {placed.dest}: {exc.strerror}"
                        ) from exc
                    parent, relative, dir_mode = _anchor(placed.dest, probe.home, probe.facts.config_dir)
                    root = parents.setdefault(parent, staging / str(len(parents)))
                    _stage(root, relative, data, placed.mode, dir_mode)
            for parent, root in parents.items():
                for top in sorted(root.iterdir()):
                    self._runtime.copy_path_in(cid, top, parent)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _create_guard(self, labels: Mapping[str, str]) -> str:
        guard = resolve_guard()
        self._image(guard, ENVIRONMENT)
        spec = ContainerSpec(
            image=guard.tag, labels={**labels, ROLE_LABEL: ROLE_GUARD}, cap_add=GUARD_CAPS,
            dns=self._env.dns, interactive=False,
        )
        return self._runtime.create(spec)

    def _guard_log(self, cid: str) -> str:
        """The tail of the guard's output, as a suffix for its environment errors."""
        try:
            log = self._runtime.logs(cid, GUARD_LOG_TAIL).strip()
        except RuntimeFailure:
            return ""
        return f"\nguard log:\n{log}" if log else ""

    def _check_guard(self, progress: _Progress, guard: str) -> None:
        """A guard that is not running once the run's container exited means the run's
        egress rules may have been gone; the run is environment (a check, check_error)."""
        state = self._runtime.state(guard)
        if state.status == "running":
            return
        progress.guard_error = (
            f"guard exited (status {state.exit_code}) while the run was in progress{self._guard_log(guard)}"
        )

    def _ready_guard(self, cid: str, stop: threading.Event) -> None:
        """Copy in the rules script, start the guard and wait for its ready marker or a stop."""
        script = rules_script(self._env.dns).encode()
        self._runtime.copy_in(cid, _single_file_tar(RULES_PATH.lstrip("/"), script), "/")
        self._runtime.start(cid)

        deadline = time.monotonic() + self._guard_ready_s
        while True:
            try:
                self._runtime.copy_out(cid, READY_PATH)
                return
            except NoSuchPath:
                pass

            state = self._runtime.state(cid)
            if state.status != "running":
                raise _Preflight(
                    ENVIRONMENT,
                    f"guard exited (status {state.exit_code}) before its egress rules were ready"
                    f"{self._guard_log(cid)}",
                )
            if time.monotonic() >= deadline:
                raise _Preflight(
                    ENVIRONMENT,
                    f"guard egress rules not ready after {self._guard_ready_s:g} s{self._guard_log(cid)}",
                )
            if stop.wait(GUARD_POLL_S):
                raise _NotStarted

    def _spec(
        self,
        run: _Run | _Check,
        probe: ProbeResult,
        placements: tuple[Placement, ...],
        labels: Mapping[str, str],
        guard: str,
    ) -> ContainerSpec:
        """The run's container: the agent with its credentials' and setup secrets' env, or the
        check's ``checks/run`` with none."""
        if isinstance(run, _Check):
            env: dict[str, str] = {}
            command, role = CHECK_ARGV, ROLE_CHECK
        else:
            placement, secret_placement = placements
            env = {name: run.secrets.env[name] for name in secret_placement.env_names}
            env.update({name: run.credentials.env[name] for name in placement.env_names})
            command, role = tuple(run.adapter.command(run.entry.model, run.entry.effort)), ROLE_AGENT
        limits = self._bench.limits
        return ContainerSpec(
            image=probe.image_id,
            # The harness is the entrypoint, so an image ENTRYPOINT never wraps it.
            entrypoint=command[0],
            argv=command[1:],
            user=f"{probe.uid}:{probe.gid}",
            env=env,
            limits=Limits(memory=limits.memory, cpus=limits.cpus, pids=limits.pids),
            labels={**labels, ROLE_LABEL: role},
            network=f"container:{guard}",
            mounts=run.mounts,
        )

    def _run_container(
        self,
        progress: _Progress,
        cid: str,
        stdin: bytes,
        stdout: Path,
        stderr: Path,
        timeout_s: float,
        stop: threading.Event,
        caps: Mapping[Path, int],
    ) -> str | None:
        """``runtime.run`` with a watcher that stops the container once ``stop`` is set, or
        kills it once a file in ``caps`` passes its byte cap; returns which cap was passed. The
        watcher keeps stopping until the run returns, since a stop that lands before the
        container is running does nothing. Files past their cap are truncated to it.

        ``progress`` records whether the container started (a failed ``docker start`` may
        leave it ``created``), whether a stop ended it, and its exit code and timeout."""
        progress.started = True
        done = threading.Event()
        stopped = threading.Event()
        overflow: list[str] = []

        def watch() -> None:
            while not done.wait(STOP_POLL_S):
                if not overflow:
                    overflow.extend(_over_cap(caps)[:1])
                if not stop.is_set() and not overflow:
                    continue
                if stop.is_set():
                    stopped.set()
                try:
                    self._runtime.stop(cid, KILL_GRACE_S if overflow else STOP_GRACE_S)
                except RuntimeFailure:
                    pass  # the run reports what happened to the container

        watcher = threading.Thread(target=watch, name=f"kun-stop-{cid[:12]}", daemon=True)
        watcher.start()
        try:
            try:
                result = self._runtime.run(cid, stdin, stdout, stderr, timeout_s)
            finally:
                done.set()
                watcher.join()
        except RuntimeFailure:
            progress.started = not self._still_created(cid)
            raise
        overflow.extend(_over_cap(caps))
        for path, cap in caps.items():
            if path.is_file() and path.stat().st_size > cap:
                os.truncate(path, cap)
        progress.interrupted = stopped.is_set()
        progress.exit_code, progress.timed_out = result.exit_code, result.timed_out
        return overflow[0] if overflow else None

    def _still_created(self, cid: str) -> bool:
        """After a failed ``docker start``, whether the container never left ``created``."""
        try:
            return self._runtime.state(cid).status == CREATED
        except RuntimeFailure:
            return False

    def _agent_body(self, run: _Run, cid: str, stop: threading.Event, placement: Placement) -> None:
        """The agent with the prompt on stdin, then its collection. After any failure the
        write-back files are still copied out, since the harness may have rotated its token;
        best effort, as the run's own failure is what the row records."""
        started = time.monotonic()
        transcript, stderr = run.run_dir / TRANSCRIPT, run.run_dir / STDERR
        try:
            run.overflow = self._run_container(
                run, cid, run.prompt.encode("utf-8"), transcript, stderr, self._bench.timeout, stop,
                {transcript: TRANSCRIPT_CAP, stderr: STDERR_CAP},
            )
            run.agent_seconds = time.monotonic() - started
            run.oom_killed = self._runtime.state(cid).oom_killed
        except Exception:
            try:
                self._collect_write_back(run, cid, placement)
            except RuntimeFailure:
                pass
            raise
        self._collect(run, cid, placement)

    def _check_body(self, check: _Check, cid: str, stop: threading.Event) -> None:
        """``checks/run``; its output becomes check.log whatever happens, then its verdict."""
        stdout, stderr = check.run_dir / CHECK_STDOUT, check.run_dir / CHECK_STDERR
        log = check.run_dir / CHECK_LOG
        overflow = None
        try:
            overflow = self._run_container(
                check, cid, b"", stdout, stderr, check.task.check_timeout, stop,
                {stdout: CHECK_STREAM_CAP, stderr: CHECK_STREAM_CAP},
            )
        finally:
            cap_log([stdout, stderr], log, CHECK_LOG_CAP)
            if overflow is not None:
                with log.open("ab") as out:
                    out.write(CHECK_OVERFLOW.format(CHECK_STREAM_CAP).encode())
            stdout.unlink(missing_ok=True)
            stderr.unlink(missing_ok=True)
        passed = check.exit_code == 0 and not check.timed_out and overflow is None
        check.verdict = PASS if passed else FAIL

    def _prepare_check(self, progress: _Progress) -> _Check:
        cell, task, candidate = progress.cell, progress.task, progress.candidate
        assert candidate is not None
        if task.checks is None or cell.candidate is None:
            raise InputError(f"check cell {cell.key}: task {task.id} has no checks or no candidate")
        progress.setup = resolve_setup(progress.entry.setup, self._env.setups_dir)
        progress.adapter = self._adapter("candidates", cell.candidate, progress.entry)
        progress.candidate_workspace = _candidate_workspace(
            candidate.row_id, self._results / candidate.artifact_dir / WORKSPACE_DIR
        )
        digest = checks_digest(task.checks)
        progress.record["context_digest"] = progress.setup.digest
        return _Check(**vars(progress), checks_digest=digest)

    def _finish_check(self, check: _Check) -> RunOutcome:
        """A check that ran has a verdict and status ok; one that couldn't run is check_error.

        A guard found dead is check_error whatever the verdict, since the check had no
        working network. Only cleanup errors after a verdict (a container that wouldn't go away)
        become warnings in run.json, so such a check is not retried.
        """
        finished = check.verdict is not None
        cleanup = [] if finished else check.cleanup
        problem = next((item for item in (check.transport, *cleanup, check.guard_error) if item is not None), None)
        preflight = check.preflight
        if preflight is None and problem is not None:
            preflight = Failure(CHECK_ERROR, problem)
        failure = classify(RunFacts(preflight=preflight, aborted=check.aborted, interrupted=check.interrupted))
        if failure is None and not finished:
            failure = Failure(CHECK_ERROR, "check ended without a verdict")
        log = _relative_if_exists(self._results, check.run_dir / CHECK_LOG)
        return self._conclude(check, failure, {
            "image_digest": check.image_digest,
            "check_timeout": check.task.check_timeout,
            "verdict": check.verdict if failure is None else None,
            "exit_code": check.exit_code,
            "timed_out": check.timed_out,
            "warnings": list(check.cleanup) if finished else [],
            "artifacts": {CHECK_LOG: log} if log is not None else {},
        }, check.cell.output_id)

    def _collect(self, run: _Run, cid: str, placement: Placement) -> None:
        """Write-back files, then the walks of output, workspace (candidates) and session dirs;
        the first failure is kept. The small write-back files come first, so no later
        failure can lose a rotated token."""
        self._collect_write_back(run, cid, placement)
        self._walk(run, OUTPUT_ARTIFACT, lambda path: walk_output(path, OUTPUT_CAP))
        if run.is_candidate:
            limit = size_bytes(self._bench.limits.workspace)
            self._walk(run, WORKSPACE_DIR, lambda path: walk_workspace(path, limit))
        self._collect_session(run)
        run.walked = True

    def _collect_write_back(self, run: _Run, cid: str, placement: Placement) -> None:
        """Each write-back file, copied out into memory: it is a credential, so it never touches
        results/."""
        for placed in placement.write_back:
            try:
                data = self._runtime.copy_out(cid, placed.dest, stream_limit(OUTPUT_CAP))
                files = read_tar_files(data, OUTPUT_CAP).files
            except NoSuchPath:
                continue
            except CopyOutTooLarge as exc:
                run.collection_failed("write-back", CollectionError(f"{placed.dest} is over its cap: {exc}"))
                continue
            except CollectionError as exc:
                run.collection_failed("write-back", exc)
                continue
            content = files.get(posixpath.basename(placed.dest))
            if content is not None:
                run.write_back[placed.dest] = content

    @staticmethod
    def _walk(run: _Run, area: str, walk: Callable[[Path], list[Skipped]]) -> bool:
        """``walk`` over the run directory's ``area``: what it removed is recorded under the area,
        and a failure becomes the run's collection error. True when the walk passed."""
        try:
            removed = walk(run.run_dir / area)
        except CollectionError as exc:
            run.collection_failed(area, exc)
            return False
        run.skipped.extend(Skipped(f"{area}/{item.name}", item.reason) for item in removed)
        return True

    def _collect_session(self, run: _Run) -> None:
        sessions = run.run_dir / SESSION
        if not sessions.is_dir():
            return
        for session in sorted(sessions.iterdir()):
            walked = self._walk(run, f"{SESSION}/{session.name}", lambda path: walk_output(path, SESSION_CAP))
            # Stored either way; read for an adapter whose parse uses them.
            if walked and run.adapter.parses_session:
                files = sorted(path for path in session.rglob("*") if path.is_file())
                run.session.update({path.relative_to(session).as_posix(): path for path in files})

    def _remove(self, progress: _Progress, cid: str) -> None:
        try:
            self._runtime.rm(cid)
        except RuntimeFailure as exc:
            progress.cleanup.append(str(exc))

    # --- result -----------------------------------------------------------------------------

    def _finish(self, run: _Run) -> RunOutcome:
        parse = ParseResult()
        auth_source = None
        validation = None
        scores: Scores | None = None
        diff = ""
        entry_vars = frozenset(run.credentials.env)
        # A run whose walks never happened (a transport failure after the agent exited) is
        # neither parsed nor validated: its output may still hold a planted symlink.
        if run.walked:
            session = {name: path.read_bytes() for name, path in run.session.items()}
            parse = run.adapter.parse(RunFiles(
                _read(run.run_dir / TRANSCRIPT), _read(run.run_dir / STDERR), session, entry_vars
            ))
            gate = check_auth_source(run.adapter, parse, entry_vars)
            auth_source = gate.reason if gate is not None else None

        if run.walked and run.collection is None and run.is_candidate and run.snapshot is not None:
            try:
                diff = diff_patch(run.snapshot, run.run_dir / WORKSPACE_DIR, self._bench.output.ignore)
                check_juror_input(run.run_dir / OUTPUT_ARTIFACT)
            except (CollectionError, ValueError) as exc:
                run.collection_failed(COLLECTION, exc)

        if run.walked and run.collection is None:
            if run.is_candidate:
                result = validate_candidate(self._bench.output, run.run_dir / OUTPUT_ARTIFACT, diff)
            else:
                result = validate_juror(run.run_dir / OUTPUT_ARTIFACT, [item.id for item in self._bench.rubric])
                scores = result.scores
            if result.failure is not None:
                validation = Failure(result.failure, result.error or result.failure)

        preflight = run.preflight
        if preflight is None and run.guard_error is not None:
            preflight = Failure(ENVIRONMENT, run.guard_error)
        transport = run.transport or next(iter(run.cleanup), None)
        failure = classify(RunFacts(
            transport=transport, preflight=preflight, overflow=run.overflow,
            auth_source=auth_source, parse=parse,
            exit_code=run.exit_code, timed_out=run.timed_out, oom_killed=run.oom_killed,
            timeout_s=self._bench.timeout, collection=run.collection, validation=validation,
            aborted=run.aborted, interrupted=run.interrupted,
        ))

        output_id = run.cell.output_id
        if failure is None and run.is_candidate:
            output_id = uuid.uuid4().hex
            # Bytes, so jurors get the diff's CRLF as it is.
            (run.run_dir / DIFF).write_bytes(diff.encode("utf-8"))
        else:
            # Only an ok candidate keeps its workspace; jurors and checks start from it.
            _discard(run.run_dir / WORKSPACE_DIR)
        _discard(run.run_dir / INPUT_ARTIFACT)

        mismatch = model_mismatch(parse.reported_model, run.entry.model)
        flags: dict[str, Any] = {"model_mismatch": mismatch}

        artifacts = {
            name: path
            for name in (PROMPT, TRANSCRIPT, STDERR, SESSION, OUTPUT_ARTIFACT, WORKSPACE_DIR, DIFF)
            if (path := _relative_if_exists(self._results, run.run_dir / name)) is not None
        }
        ok_scores = scores if failure is None else None
        # Names, digests, public values and results; never a secret value.
        return self._conclude(run, failure, {
            "image_digest": run.image_digest,
            "harness_version": run.probe.harness_version if run.probe else None,
            "output_id": output_id,
            "exit_code": run.exit_code,
            "timed_out": run.timed_out,
            "oom_killed": run.oom_killed,
            "agent_seconds": run.agent_seconds,
            "reported_model": parse.reported_model,
            "reported_harness_version": parse.harness_version,
            "reported_effort": parse.effort,
            "auth_source": parse.auth_source,
            "tokens": parse.tokens,
            "components": parse.components,
            "rate_signal": parse.rate_signal,
            "reset_at": parse.reset_at,
            "flags": flags,
            "summary": ok_scores.summary if ok_scores is not None else None,
            "skipped": [{"name": item.name, "reason": item.reason} for item in run.skipped],
            "artifacts": artifacts,
        }, output_id, parse.reset_at, ok_scores)

    def _conclude(
        self, progress: _Progress, failure: Failure | None, fields: Mapping[str, Any],
        output_id: str | None, reset_at: int | None = None, scores: Scores | None = None,
    ) -> RunOutcome:
        """The finished run: ``fields`` and its status into its record, run.json, the final row,
        and what the scheduler gets."""
        status = OK if failure is None else FAILED
        progress.record.update(fields, status=status, started=progress.started, **_failure_fields(failure))
        _write_record(progress.run_dir, progress.record)
        self._store(progress, scores)
        return RunOutcome(
            row_id=progress.row_id, run_id=progress.run_id, status=status, failure=failure,
            output_id=output_id if failure is None else None,
            reset_at=reset_at, write_back=dict(progress.write_back), started=progress.started,
            throttle_wait_s=_wait_until(reset_at),
        )

    def _not_started(self, progress: _Progress, skip_reason: str | None = None) -> RunOutcome:
        """A stop, or stale inputs, before the container existed: no row and no artifacts."""
        shutil.rmtree(progress.run_dir, ignore_errors=True)
        return RunOutcome.not_started(progress.run_id, skip_reason)

    def _orchestration(self, progress: _Progress, exc: Exception) -> RunOutcome:
        """An exception Kun did not expect: the run's record, as far as it got, failed
        ``orchestration`` with the exception's type and message, whatever state its row was in.

        The row comes first; run.json is best effort, so a full disk never leaves a row
        ``running``. The collected write-back files still go back, or a rotated token is
        lost.
        """
        failure = Failure(ORCHESTRATION, _unexpected(exc))
        _mark_failed(progress.record, failure)
        self._store(progress)
        self._write_record_quietly(progress)
        return RunOutcome(
            row_id=progress.row_id, run_id=progress.run_id, status=FAILED, failure=failure,
            output_id=None, reset_at=None, write_back=dict(progress.write_back),
            started=progress.started,
        )

    def _interrupt(self, progress: _Progress) -> None:
        """Best effort: a ``running`` row and its record marked ``interrupted``."""
        if progress.row_id is None or progress.finished:
            return
        _mark_failed(progress.record, Failure(INTERRUPTED, KUN_INTERRUPTED))
        try:
            self._store(progress)
        except Exception:
            return  # the startup sweep finishes a row the writer could not
        self._write_record_quietly(progress)

    @staticmethod
    def _write_record_quietly(progress: _Progress) -> None:
        try:
            if progress.run_dir.is_dir():
                _write_record(progress.run_dir, progress.record)
        except OSError:
            pass  # the row already holds the failure

    def _insert_running(self, progress: _Progress) -> None:
        """The ``running`` row, from the record as it stands before the run starts."""
        columns = {**_row(progress.record), "status": RUNNING, "started": 0}

        def write(conn: sqlite3.Connection) -> int:
            with store.transaction(conn):
                return store.insert_run(conn, columns)

        progress.row_id = self._writer.call(write)

    def _store(self, progress: _Progress, scores: Scores | None = None) -> None:
        """The final row from the record: the running row updated, or, for a run that failed
        before it had one, a row inserted; with ``scores``, its scores and findings in the same
        transaction. The row id is kept only once the transaction committed."""
        progress.record["started"] = progress.started
        columns = _row(progress.record)
        items, findings = (scores.items, scores.findings) if scores else ([], [])
        # The juror's free text as it wrote it.
        score_rows = [(item.id, item.score, item.why) for item in items]
        finding_rows = [
            (finding.severity, finding.item, finding.quote, finding.evidence, finding.issue) for finding in findings
        ]

        def write(conn: sqlite3.Connection) -> int:
            with store.transaction(conn):
                if progress.row_id is None:
                    row_id = store.insert_run(conn, columns)
                else:
                    row_id = progress.row_id
                    store.update_run(conn, row_id, columns)
                store.insert_scores(conn, row_id, score_rows)
                store.insert_findings(conn, row_id, finding_rows)
                return row_id

        progress.row_id = self._writer.call(write)
        progress.finished = True
