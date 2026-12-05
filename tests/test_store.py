"""The results store: index schema, WAL, one_ok_cell, version check and the results lock."""

import fcntl
import os
from pathlib import Path
import sqlite3
import stat

import pytest

from kun import store
from kun.core import InputError


def _insert_ok(conn: sqlite3.Connection, key: str) -> None:
    conn.execute(
        """INSERT INTO runs (key, kind, task_id, task_key, sample, output_id, entry_name,
               status, artifact_dir)
           VALUES (?, 'candidate', 'cache', 'tk', 0, 'out', 'opus', 'ok', 'runs/x')""",
        (key,),
    )


def test_writer_creates_schema_v1_in_wal(tmp_path: Path):
    results = tmp_path / "results"

    with store.open_writer(results) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        names = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")
        }

    assert version == 1
    assert mode == "wal"
    assert {"runs", "scores", "findings", "one_ok_cell"} <= names
    assert (results / "index.sqlite3").is_file()
    assert (results / "lock").is_file()


def test_new_results_dir_is_private_under_a_permissive_umask(tmp_path: Path):
    results = tmp_path / "results"
    previous = os.umask(0o022)
    try:
        with store.open_writer(results):
            pass
    finally:
        os.umask(previous)

    assert stat.S_IMODE(results.stat().st_mode) == 0o700


def test_existing_results_dir_is_made_private(tmp_path: Path):
    """Logs are stored unredacted, so an existing results/ is narrowed to 0700 on open."""
    results = tmp_path / "results"
    results.mkdir(mode=0o755)
    results.chmod(0o755)

    with store.open_writer(results):
        pass

    assert stat.S_IMODE(results.stat().st_mode) == 0o700


def test_one_ok_cell_rejects_second_ok_row(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        _insert_ok(conn, "k1")
        _insert_ok(conn, "k2")

        with pytest.raises(sqlite3.IntegrityError):
            _insert_ok(conn, "k1")


def test_one_ok_cell_allows_failed_and_running_rows(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        _insert_ok(conn, "k1")
        conn.execute(
            """INSERT INTO runs (key, kind, task_id, task_key, sample, entry_name, status,
                   failure_class, artifact_dir)
               VALUES ('k1', 'candidate', 'cache', 'tk', 0, 'opus', 'failed', 'timeout', 'runs/y')"""
        )
        conn.execute(
            """INSERT INTO runs (key, kind, task_id, task_key, sample, entry_name, status, artifact_dir)
               VALUES ('k1', 'candidate', 'cache', 'tk', 0, 'opus', 'running', 'runs/z')"""
        )


def test_writer_reopens_existing_index(tmp_path: Path):
    results = tmp_path / "results"
    with store.open_writer(results) as conn:
        _insert_ok(conn, "k1")
        conn.commit()

    with store.open_writer(results) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


@pytest.mark.parametrize("version", [0, 2])
def test_other_user_version_is_input_error(tmp_path: Path, version: int):
    results = tmp_path / "results"
    results.mkdir()
    with sqlite3.connect(results / "index.sqlite3") as conn:
        conn.execute("CREATE TABLE other (x)")
        conn.execute(f"PRAGMA user_version = {version}")
    conn.close()

    with pytest.raises(InputError, match="schema version"):
        with store.open_writer(results):
            pass
    with pytest.raises(InputError, match="schema version"):
        with store.open_reader(results):
            pass


def test_reader_without_index_yields_none_and_creates_nothing(tmp_path: Path):
    results = tmp_path / "results"

    with store.open_reader(results) as conn:
        assert conn is None

    assert not results.exists()


def test_reader_creates_no_files(tmp_path: Path):
    results = tmp_path / "results"
    with store.open_writer(results) as conn:
        _insert_ok(conn, "k1")
        conn.commit()
    before = sorted(results.rglob("*"))

    with store.open_reader(results) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1

    assert sorted(results.rglob("*")) == before


def test_writer_lock_contention_is_input_error(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    with (results / "lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with pytest.raises(InputError, match="results"):
            with store.open_writer(results):
                pass


def test_paths_are_stored_relative_to_results(tmp_path: Path):
    results = tmp_path / "results"

    assert store.relative(results, results / "runs" / "abc" / "run.json") == "runs/abc/run.json"


def _count(results: Path) -> int:
    with store.open_reader(results) as conn:
        return conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]


def test_transaction_commits_on_success(tmp_path: Path):
    results = tmp_path / "results"

    with store.open_writer(results) as conn:
        with store.transaction(conn):
            _insert_ok(conn, "k1")
            _insert_ok(conn, "k2")
        assert _count(results) == 2


def test_transaction_rolls_back_on_error(tmp_path: Path):
    results = tmp_path / "results"

    with store.open_writer(results) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            with store.transaction(conn):
                _insert_ok(conn, "k1")
                _insert_ok(conn, "k1")
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
        assert not conn.in_transaction

        with store.transaction(conn):
            _insert_ok(conn, "k2")

    assert _count(results) == 1


def test_transaction_rolls_back_on_any_exception(tmp_path: Path):
    results = tmp_path / "results"

    with store.open_writer(results) as conn:
        with pytest.raises(RuntimeError):
            with store.transaction(conn):
                _insert_ok(conn, "k1")
                raise RuntimeError("stop")

    assert _count(results) == 0


def test_runs_record_one_image_digest_and_no_candidate_image_digest(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(runs)")]
        version = conn.execute("PRAGMA user_version").fetchone()[0]

    assert version == store.SCHEMA_VERSION == 1
    assert "image_digest" in columns
    assert "candidate_image_digest" not in columns


def test_schema_is_created_in_one_transaction(tmp_path: Path, monkeypatch):
    """A schema script that fails midway leaves nothing behind, so the next open starts fresh."""
    results = tmp_path / "results"
    schema = store._SCHEMA
    monkeypatch.setattr(store, "_SCHEMA", "CREATE TABLE partial (x INTEGER);\nCREATE TABLE broken (;\n")

    with pytest.raises(InputError):
        with store.open_writer(results):
            pass

    monkeypatch.setattr(store, "_SCHEMA", schema)
    with store.open_writer(results) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        version = conn.execute("PRAGMA user_version").fetchone()[0]

    assert "partial" not in names and "runs" in names
    assert version == store.SCHEMA_VERSION


def test_runs_carry_a_tokens_json_column(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}

    assert "tokens_json" in columns
    assert "usage_json" not in columns


def _run(key: str, **values) -> dict:
    """A full runs row for store.insert_run: every column Kun writes, NULL unless given."""
    row = dict.fromkeys(store.RUN_COLUMNS)
    row.update(
        key=key, kind="candidate", task_id="cache", task_key="tk", sample=0, entry_name="opus",
        status=store.RUNNING, started=0, artifact_dir=f"runs/{key}",
    )
    row.update(values)
    return row


def test_run_columns_are_every_runs_column_but_id_and_created_at(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}

    assert set(store.RUN_COLUMNS) == columns - {"id", "created_at"}
    assert len(store.RUN_COLUMNS) == len(set(store.RUN_COLUMNS))


def test_insert_and_update_run_round_trip(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        with store.transaction(conn):
            row_id = store.insert_run(conn, _run("k1"))
        with store.transaction(conn):
            store.update_run(conn, row_id, _run("k1", status=store.OK, output_id="out1", started=1))

        assert row_id > 0
        assert store.ok_candidate(conn, "out1") == (row_id, "runs/k1")
        assert store.ok_candidate(conn, "out2") is None
        assert store.ok_outputs(conn) == {"k1": "out1"}


def test_fail_running_marks_only_running_rows_failed_and_started(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        with store.transaction(conn):
            store.insert_run(conn, _run("k1"))
            store.insert_run(conn, _run("k2", status=store.OK, output_id="out2", started=1))
            store.fail_running(conn, "interrupted", "stale")

        rows = conn.execute("SELECT key, status, failure_class, error, started FROM runs ORDER BY id").fetchall()

    assert rows == [("k1", "failed", "interrupted", "stale", 1), ("k2", "ok", None, None, 1)]


def test_scores_and_findings_round_trip(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        with store.transaction(conn):
            candidate = store.insert_run(conn, _run("k0"))
            row_id = store.insert_run(conn, _run("k1", kind="juror", candidate_run_id=candidate))
            store.insert_scores(conn, row_id, [("design", 7, "clear"), ("tests", 3, "thin")])
            store.insert_findings(conn, row_id, [
                ("major", "tests", None, "no tests", "add tests"),
                ("major", "design", "q", "e", "i"),
                ("nit", "design", None, "e", "i"),
            ])

        assert sorted(store.scores(conn, row_id)) == [("design", 7), ("tests", 3)]
        assert dict(store.finding_counts(conn, row_id)) == {"major": 2, "nit": 1}


def test_report_rows_come_in_id_order(tmp_path: Path):
    with store.open_writer(tmp_path / "results") as conn:
        with store.transaction(conn):
            store.insert_run(conn, _run("k2"))
            store.insert_run(conn, _run("k1", status=store.FAILED, failure_class="transport"))

        rows = list(store.report_rows(conn))

    assert [(row[1], row[2], row[3]) for row in rows] == [("k2", "running", None), ("k1", "failed", "transport")]
