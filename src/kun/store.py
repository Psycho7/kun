"""The results directory: the run index (index.sqlite3), its lock and the per-run artifact paths.

    results/
      lock              flock held by the one writer
      index.sqlite3     runs, scores, findings (WAL)
      snapshots/        task snapshots by SHA
      runs/<run-id>/    one run's artifacts

Paths stored in the index are relative to ``results/``, so the directory can be moved.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
import fcntl
from pathlib import Path
import sqlite3
from typing import Any

from kun.core import InputError

RESULTS = "results"
RESULTS_MODE = 0o700
INDEX = "index.sqlite3"
LOCK = "lock"
SNAPSHOTS = "snapshots"
RUNS = "runs"
SCHEMA_VERSION = 1

# Row statuses.
RUNNING = "running"
OK = "ok"
FAILED = "failed"

# A cell is done when it has an ok row; one_ok_cell makes that atomic.
# Rows are inserted as 'running' at dispatch, so a crash leaves a trace.
_SCHEMA = f"""
CREATE TABLE runs (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('candidate', 'check', 'juror')),
    task_id TEXT NOT NULL,
    task_key TEXT NOT NULL,
    sha TEXT,
    sample INTEGER NOT NULL CHECK (sample >= 0),
    candidate_run_id INTEGER REFERENCES runs(id),
    output_id TEXT,
    entry_name TEXT,
    harness TEXT,
    model TEXT,
    effort TEXT,
    setup_name TEXT,
    context_digest TEXT,
    image_digest TEXT,
    credentials_name TEXT,
    status TEXT NOT NULL CHECK (status IN ('{RUNNING}', '{OK}', '{FAILED}')),
    failure_class TEXT,
    error TEXT,
    verdict TEXT CHECK (verdict IN ('pass', 'fail')),
    agent_seconds REAL,
    -- 1 once the agent or check container was started; a failed run with 0 cost nothing.
    started INTEGER NOT NULL DEFAULT 0 CHECK (started IN (0, 1)),
    harness_version TEXT,
    reported_model TEXT,
    model_mismatch INTEGER,
    components_json TEXT,
    -- Per reported model: normalized token counts, for pricing each model at its own rates.
    tokens_json TEXT,
    summary TEXT,
    artifact_dir TEXT NOT NULL,
    output_path TEXT,
    transcript_path TEXT,
    stderr_path TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((kind = 'candidate') = (candidate_run_id IS NULL)),
    CHECK ((kind = 'check') = (entry_name IS NULL)),
    CHECK ((status = 'failed') = (failure_class IS NOT NULL)),
    CHECK ((kind = 'check' AND status = 'ok') = (verdict IS NOT NULL)),
    CHECK (NOT (kind = 'candidate' AND status = 'ok') OR output_id IS NOT NULL)
);
CREATE UNIQUE INDEX one_ok_cell ON runs(key) WHERE status = 'ok';
CREATE TABLE scores (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    item_id TEXT NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 10),
    why TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE findings (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    severity TEXT NOT NULL CHECK (severity IN ('critical', 'major', 'should-fix', 'nit')),
    item_id TEXT NOT NULL,
    quote TEXT,
    evidence TEXT NOT NULL,
    issue TEXT NOT NULL
);
PRAGMA user_version = {SCHEMA_VERSION};
"""


def results_dir(bench_root: Path) -> Path:
    return bench_root / RESULTS


def relative(results: Path, path: Path) -> str:
    """``path`` as stored in the index: relative to ``results``."""
    return path.resolve().relative_to(results.resolve()).as_posix()


def _schema_error(index: Path, version: int) -> InputError:
    return InputError(
        f"{index} has schema version {version}, expected {SCHEMA_VERSION}; "
        f"move {index.parent} aside to start fresh"
    )


@contextmanager
def _lock(results: Path) -> Iterator[None]:
    with (results / LOCK).open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise InputError(f"another kun process is using {results}") from None
        yield


def _create_schema(conn: sqlite3.Connection) -> None:
    """The whole schema or nothing: a failure partway leaves an empty index to start over."""
    try:
        conn.executescript(f"BEGIN IMMEDIATE;\n{_SCHEMA}\nCOMMIT;")
    except sqlite3.Error:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _connect_writer(index: Path) -> sqlite3.Connection:
    # Autocommit: transactions are explicit, through transaction().
    # Stage 3 moves this call into the one writer thread, since a connection stays in its thread.
    conn = sqlite3.connect(index, isolation_level=None)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        empty = conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
        if version == 0 and empty:
            conn.execute("PRAGMA journal_mode = WAL")
            _create_schema(conn)
        elif version != SCHEMA_VERSION:
            raise _schema_error(index, version)
        conn.execute("PRAGMA foreign_keys = ON")
    except InputError:
        conn.close()
        raise
    except sqlite3.Error as exc:
        conn.close()
        raise InputError(f"{index}: {exc}") from exc
    return conn


def _create_private(results: Path) -> None:
    """``results`` made 0700, since logs hold whatever the agent echoed, secrets included; an
    existing directory is narrowed to it too."""
    results.parent.mkdir(parents=True, exist_ok=True)
    results.mkdir(mode=RESULTS_MODE, exist_ok=True)
    # mkdir's mode is masked by the umask, and an existing directory keeps its own.
    results.chmod(RESULTS_MODE)


@contextmanager
def open_writer(results: Path) -> Iterator[sqlite3.Connection]:
    """Create ``results`` as needed and hold its lock; a second writer gets an InputError.

    Writes go through ``transaction``.
    """
    _create_private(results)
    with _lock(results):
        (results / SNAPSHOTS).mkdir(exist_ok=True)
        (results / RUNS).mkdir(exist_ok=True)
        with closing(_connect_writer(results / INDEX)) as conn:
            yield conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """One write transaction on a writer connection: committed on success, rolled back on any error."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


# Every runs column Kun writes: all but id and created_at.
RUN_COLUMNS = (
    "key", "kind", "task_id", "task_key", "sha", "sample", "candidate_run_id", "output_id",
    "entry_name", "harness", "model", "effort", "setup_name", "context_digest", "image_digest",
    "credentials_name", "status", "failure_class", "error", "verdict", "agent_seconds", "started",
    "harness_version", "reported_model", "model_mismatch", "components_json", "tokens_json",
    "summary", "artifact_dir", "output_path", "transcript_path", "stderr_path",
)
_INSERT_RUN = f"INSERT INTO runs ({', '.join(RUN_COLUMNS)}) VALUES ({', '.join('?' for _ in RUN_COLUMNS)})"
_UPDATE_RUN = f"UPDATE runs SET {', '.join(f'{name} = ?' for name in RUN_COLUMNS)} WHERE id = ?"

# The columns report_rows yields, in order.
REPORT_COLUMNS = (
    "id, key, status, failure_class, verdict, harness_version, image_digest, started, "
    "model_mismatch, components_json, tokens_json, output_id, artifact_dir"
)


def insert_run(conn: sqlite3.Connection, row: Mapping[str, Any]) -> int:
    """One runs row from ``row``, which holds a value for each of RUN_COLUMNS; its id."""
    cursor = conn.execute(_INSERT_RUN, tuple(row[name] for name in RUN_COLUMNS))
    return cursor.lastrowid or 0


def update_run(conn: sqlite3.Connection, row_id: int, row: Mapping[str, Any]) -> None:
    conn.execute(_UPDATE_RUN, (*(row[name] for name in RUN_COLUMNS), row_id))


def ok_candidate(conn: sqlite3.Connection, output_id: str | None) -> tuple[int, str] | None:
    """The id and artifact_dir of the ok candidate run behind ``output_id``."""
    return conn.execute(
        """SELECT id, artifact_dir FROM runs
           WHERE kind = 'candidate' AND status = 'ok' AND output_id = ?""",
        (output_id,),
    ).fetchone()


def fail_running(conn: sqlite3.Connection, failure_class: str, error: str) -> None:
    """Every ``running`` row failed, and counted as started: its container existed."""
    conn.execute(
        """UPDATE runs SET status = 'failed', failure_class = ?, error = ?, started = 1
           WHERE status = 'running'""",
        (failure_class, error),
    )


def insert_scores(conn: sqlite3.Connection, run_id: int, scores: Iterable[tuple[str, int, str]]) -> None:
    """``scores`` as (item_id, score, why)."""
    conn.executemany(
        "INSERT INTO scores (run_id, item_id, score, why) VALUES (?, ?, ?, ?)",
        ((run_id, *score) for score in scores),
    )


def insert_findings(
    conn: sqlite3.Connection, run_id: int, findings: Iterable[tuple[str, str, str | None, str, str]]
) -> None:
    """``findings`` as (severity, item_id, quote, evidence, issue)."""
    conn.executemany(
        """INSERT INTO findings (run_id, severity, item_id, quote, evidence, issue)
           VALUES (?, ?, ?, ?, ?, ?)""",
        ((run_id, *finding) for finding in findings),
    )


def ok_outputs(conn: sqlite3.Connection) -> dict[str, str | None]:
    """The output id per key with an ok row; the one_ok_cell index allows one such row per key."""
    return dict(conn.execute("SELECT key, output_id FROM runs WHERE status = 'ok'"))


def report_rows(conn: sqlite3.Connection) -> Iterator[tuple]:
    """Every runs row as REPORT_COLUMNS, in id order."""
    return conn.execute(f"SELECT {REPORT_COLUMNS} FROM runs ORDER BY id")


def finding_counts(conn: sqlite3.Connection, run_id: int) -> Iterator[tuple[str, int]]:
    """(severity, count) of ``run_id``'s findings."""
    return conn.execute("SELECT severity, COUNT(*) FROM findings WHERE run_id = ? GROUP BY severity", (run_id,))


def scores(conn: sqlite3.Connection, run_id: int) -> Iterator[tuple[str, int]]:
    """(item_id, score) of ``run_id``'s scores."""
    return conn.execute("SELECT item_id, score FROM scores WHERE run_id = ?", (run_id,))


@contextmanager
def open_reader(results: Path) -> Iterator[sqlite3.Connection | None]:
    """The index read-only, or None when there is none yet. Takes no lock and writes no file."""
    index = results / INDEX
    if not index.is_file():
        yield None
        return

    # mode=ro still creates -wal and -shm beside a WAL index. Without a -wal file no writer
    # holds the index open, so immutable=1 reads it without them.
    wal = index.with_name(f"{INDEX}-wal")
    query = "mode=ro" if wal.exists() else "mode=ro&immutable=1"
    try:
        conn = sqlite3.connect(f"{index.resolve().as_uri()}?{query}", uri=True)
    except sqlite3.Error as exc:
        raise InputError(f"{index}: {exc}") from exc

    with closing(conn):
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        except sqlite3.Error as exc:
            raise InputError(f"{index}: {exc}") from exc
        if version != SCHEMA_VERSION:
            raise _schema_error(index, version)
        yield conn
