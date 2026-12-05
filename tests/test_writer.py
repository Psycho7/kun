"""kun.writer: the one writer connection, direct or in its own thread."""

import fcntl
from pathlib import Path
import sqlite3
import threading

import pytest

from kun import store
from kun.core import InputError
from kun.writer import DirectWriter, ThreadWriter, Writer

INSERT = """INSERT INTO runs (key, kind, task_id, task_key, sample, output_id, entry_name,
               status, artifact_dir)
           VALUES (?, 'candidate', 'cache', 'tk', 0, 'out', 'opus', 'ok', 'runs/x')"""


def _insert(key: str):
    def write(conn: sqlite3.Connection) -> int:
        with store.transaction(conn):
            return conn.execute(INSERT, (key,)).lastrowid

    return write


def test_direct_writer_runs_on_the_given_connection(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        writer: Writer = DirectWriter(conn)
        assert writer.call(lambda given: given) is conn
        assert writer.call(_insert("k1")) == 1


def test_thread_writer_opens_its_connection_in_its_own_thread(tmp_path: Path):
    writer = ThreadWriter(tmp_path / "results")
    try:
        assert writer.call(lambda conn: threading.get_ident()) != threading.get_ident()
        conn = writer.call(lambda given: given)
        # sqlite3 connections refuse use outside the thread that opened them.
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
        assert writer.call(_insert("k1")) == 1
    finally:
        writer.close()

    with store.open_reader(tmp_path / "results") as reader:
        assert reader.execute("SELECT key FROM runs").fetchall() == [("k1",)]


def test_thread_writer_serves_many_threads(tmp_path: Path):
    writer = ThreadWriter(tmp_path / "results")
    try:
        threads = [threading.Thread(target=writer.call, args=(_insert(f"k{n}"),)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert writer.call(lambda conn: conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]) == 8
    finally:
        writer.close()


def test_thread_writer_raises_the_callers_error(tmp_path: Path):
    writer = ThreadWriter(tmp_path / "results")
    try:
        writer.call(_insert("k1"))
        with pytest.raises(sqlite3.IntegrityError):
            writer.call(_insert("k1"))
        assert writer.call(lambda conn: conn.in_transaction) is False
    finally:
        writer.close()


def test_thread_writer_holds_the_results_lock(tmp_path: Path):
    results = tmp_path / "results"
    writer = ThreadWriter(results)
    try:
        with pytest.raises(InputError, match="another kun process"):
            ThreadWriter(results)
    finally:
        writer.close()

    # Released on close.
    ThreadWriter(results).close()


def test_thread_writer_call_after_close_raises_instead_of_blocking(tmp_path: Path):
    writer = ThreadWriter(tmp_path / "results")
    writer.close()
    result: list[BaseException] = []

    def call() -> None:
        try:
            writer.call(lambda conn: None)
        except BaseException as exc:
            result.append(exc)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(5)

    assert not thread.is_alive(), "call() blocked on a closed writer"
    assert len(result) == 1 and isinstance(result[0], RuntimeError)


def test_thread_writer_reports_lock_contention(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    with (results / "lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(InputError):
            ThreadWriter(results)
