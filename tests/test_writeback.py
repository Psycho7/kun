"""Codex write-back: the source-file lock and validated, atomic replacement."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading

import pytest
from world_fixtures import HOME, SENTINEL, UID, World, _write, juror_ok, make_world

from kun import runner
from kun.runner import run
from kun.scheduler import Dispatched, Finished, Summary, WriteBack
from kun.writeback import SourceLock

TESTS = Path(__file__).parent
ACCOUNT = "acct-1"
OLD = "2026-10-01T00:00:00Z"
NEW = "2026-10-09T12:30:00.123456789Z"
CONTAINER_AUTH = f"{HOME}/.codex/auth.json"
WAIT_S = 10.0


def auth(account: str | None = ACCOUNT, last_refresh: str | None = OLD, token: str = "a") -> bytes:
    tokens = {
        "id_token": f"{SENTINEL}-id-{token}", "access_token": f"{SENTINEL}-access-{token}",
        "refresh_token": f"{SENTINEL}-refresh-{token}",
    }
    if account is not None:
        tokens["account_id"] = account
    record: dict = {"OPENAI_API_KEY": None, "tokens": tokens}
    if last_refresh is not None:
        record["last_refresh"] = last_refresh
    return json.dumps(record).encode()


def source(world: World) -> Path:
    return world.root.parent / "secrets" / "auth.json"


def refreshing(world: World, data: bytes, exit_code: int = 0) -> None:
    """The juror's Codex rewrites auth.json in place, as a refresh does."""

    def juror(call):
        juror_ok(call)
        call.fs.write(CONTAINER_AUTH, data, mode=0o600, uid=UID, gid=UID)
        return exit_code

    world.agents["codex"] = juror


def write_back_world(tmp_path: Path) -> World:
    world = make_world(tmp_path)
    path = source(world)
    path.write_bytes(auth())
    path.chmod(0o600)
    return world


def run_all(world: World, **options) -> list:
    options.setdefault("jobs", 2)
    return list(run(world.bench(), world.env(), runtime=world.runtime, **options))


def juror_finished(events: list) -> Finished:
    (finished,) = [e for e in events if isinstance(e, Finished) and e.cell.kind == "juror"]
    return finished


def run_json(world: World, finished: Finished) -> dict:
    return json.loads((world.results / "runs" / finished.outcome.run_id / "run.json").read_text())


# --- validated replacement --------------------------------------------------------------------


def test_a_changed_valid_auth_json_replaces_the_source_atomically_with_mode_0600(tmp_path: Path):
    world = write_back_world(tmp_path)
    path = source(world)
    path.chmod(0o644)
    before = path.stat().st_ino
    refreshed = auth(last_refresh=NEW, token="b")
    refreshing(world, refreshed)

    events = run_all(world)

    assert events[-1].exit_code == 0
    assert path.read_bytes() == refreshed
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # Replaced by rename, not rewritten in place, and no temp file left behind.
    assert path.stat().st_ino != before
    assert sorted(p.name for p in path.parent.iterdir()) == ["auth.json", "auth.json.lock", "extra.json"]
    finished = juror_finished(events)
    assert finished.outcome.status == "ok"
    assert run_json(world, finished)["write_back"] == "replaced"
    assert not [e for e in events if isinstance(e, WriteBack)]


def test_yielded_events_never_carry_write_back_bytes(tmp_path: Path):
    world = write_back_world(tmp_path)
    refreshed = auth(last_refresh=NEW, token="b")
    refreshing(world, refreshed)

    events = run_all(world)

    assert source(world).read_bytes() == refreshed
    finished = [event for event in events if isinstance(event, Finished)]
    assert {event.cell.kind for event in finished} == {"candidate", "juror"}
    assert all(event.outcome.write_back == {} for event in finished)


def test_a_failed_run_still_writes_back(tmp_path: Path):
    world = write_back_world(tmp_path)
    refreshed = auth(last_refresh=NEW, token="b")
    refreshing(world, refreshed, exit_code=1)

    events = run_all(world)

    finished = juror_finished(events)
    assert finished.outcome.status == "failed"
    assert source(world).read_bytes() == refreshed
    assert run_json(world, finished)["write_back"] == "replaced"


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        (b"{not json", "unparsable"),
        (b"[]", "unparsable"),
        # Whether this parses depends on the interpreter and its stack limit. It is refused either way.
        (b'{"tokens":' + b"[" * 100_000 + b"]" * 100_000 + b"}", ""),
        (auth(account="acct-2", last_refresh=NEW), "account_id"),
        (auth(account=None, last_refresh=NEW), "account_id"),
        (auth(last_refresh=OLD, token="b"), "last_refresh"),
        (auth(last_refresh="2026-09-01T00:00:00Z", token="b"), "last_refresh"),
        (auth(last_refresh=None, token="b"), "last_refresh"),
        (auth(last_refresh="yesterday", token="b"), "last_refresh"),
    ],
    ids=["garbage", "not-an-object", "deeply-nested", "other-account", "no-account", "same-refresh", "older",
         "no-refresh", "bad-refresh"],
)
def test_an_invalid_auth_json_is_rejected_and_the_source_is_untouched(
    tmp_path: Path, changed: bytes, reason: str
):
    world = write_back_world(tmp_path)
    path = source(world)
    original, inode = path.read_bytes(), path.stat().st_ino
    refreshing(world, changed)

    events = run_all(world)

    assert path.read_bytes() == original and path.stat().st_ino == inode
    finished = juror_finished(events)
    # The rejection does not change the run's status.
    assert finished.outcome.status == "ok"
    assert sorted(world.rows()) == [("candidate", "ok", None), ("juror", "ok", None)]
    recorded = run_json(world, finished)["write_back"]
    assert recorded.startswith("rejected (") and reason in recorded
    (warning,) = [e for e in events if isinstance(e, WriteBack)]
    assert warning.credentials == "openai" and reason in warning.message
    assert events[-1].exit_code == 0
    # Reasons name fields, never values.
    for text in (recorded, warning.message):
        assert SENTINEL not in text and "acct-2" not in text


def test_an_unchanged_auth_json_records_nothing(tmp_path: Path):
    world = write_back_world(tmp_path)
    path = source(world)
    original, inode = path.read_bytes(), path.stat().st_ino
    refreshing(world, original)

    events = run_all(world)

    assert path.read_bytes() == original and path.stat().st_ino == inode
    assert "write_back" not in run_json(world, juror_finished(events))
    assert not [e for e in events if isinstance(e, WriteBack)]


# --- the source-file lock ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "error", "expected"),
    [
        ("apply", PermissionError(13, "Permission denied", "/src/auth.json"), "PermissionError"),
        ("record", json.JSONDecodeError(f"{SENTINEL} bad", "{", 0), "JSONDecodeError"),
        ("record", OSError(28, "No space left on device"), "No space left on device"),
        ("apply", RecursionError(f"{SENTINEL} deep"), "RecursionError"),
        ("record", RecursionError(f"{SENTINEL} deep"), "RecursionError"),
    ],
    ids=["apply-oserror", "record-valueerror", "record-oserror", "apply-recursion", "record-recursion"],
)
def test_a_write_back_error_is_a_warning_and_never_aborts_the_run(
    tmp_path: Path, monkeypatch, target: str, error: Exception, expected: str
):
    world = write_back_world(tmp_path)
    refreshing(world, auth(last_refresh=NEW, token="b"))

    def failing(*args):
        raise error

    monkeypatch.setattr(runner, target, failing)

    events = run_all(world)

    assert isinstance(events[-1], Summary) and events[-1].exit_code == 0
    assert juror_finished(events).outcome.status == "ok"
    (warning,) = [e for e in events if isinstance(e, WriteBack)]
    assert warning.credentials == "openai"
    assert "write-back" in warning.message and "failed" in warning.message
    assert expected in warning.message
    assert SENTINEL not in warning.message


def _lock_in_thread(lock: SourceLock, stop: threading.Event | None = None) -> tuple[threading.Event, list]:
    done, result = threading.Event(), []
    stop = stop or threading.Event()
    threading.Thread(target=lambda: (result.append(lock.acquire(stop)), done.set()), daemon=True).start()
    return done, result


def test_source_locks_on_one_file_exclude_each_other_through_its_lock_file(tmp_path: Path):
    path = tmp_path / "auth.json"
    path.write_bytes(auth())
    first, second = SourceLock([path]), SourceLock([path])

    assert first.acquire(threading.Event())
    lock_file = tmp_path / "auth.json.lock"
    assert stat.S_IMODE(lock_file.stat().st_mode) == 0o600
    second_in, result = _lock_in_thread(second)
    assert not second_in.wait(0.2)

    # A write-back renames a new file over the source; the lock file stays put.
    replacement = tmp_path / "auth.json.tmp"
    replacement.write_bytes(auth(last_refresh=NEW))
    os.replace(replacement, path)
    assert not second_in.wait(0.2)

    first.release()
    assert second_in.wait(WAIT_S) and result == [True]
    second.release()


def test_a_missing_source_file_is_locked_too(tmp_path: Path):
    path = tmp_path / "absent.json"
    first, second = SourceLock([path]), SourceLock([path])

    assert first.acquire(threading.Event())
    assert (tmp_path / "absent.json.lock").is_file()
    assert not path.exists()
    second_in, _ = _lock_in_thread(second)
    assert not second_in.wait(0.2)
    first.release()
    assert second_in.wait(WAIT_S)
    second.release()


def test_a_stop_interrupts_a_blocked_lock_wait_promptly(tmp_path: Path):
    path = tmp_path / "auth.json"
    holder, waiter = SourceLock([path]), SourceLock([path])
    assert holder.acquire(threading.Event())
    stop = threading.Event()
    done, result = _lock_in_thread(waiter, stop)
    assert not done.wait(0.2)

    stop.set()

    assert done.wait(1.0)
    assert result == [False]
    holder.release()
    # The interrupted waiter holds nothing.
    assert SourceLock([path]).acquire(threading.Event())


# Each process runs its own benchmark and results dir against one shared auth.json source.
# The fake Codex marks itself busy with O_EXCL, so any overlap between the processes shows.
PROCESS = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from world_fixtures import make_world, juror_ok
from kun.runner import run

base, shared, marks = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
world = make_world(base)
bench = world.root / "benchmark.toml"
bench.write_text("samples = 3\\n" + bench.read_text())
creds = world.config / "credentials.toml"
creds.write_text(creds.read_text().replace(str(base / "secrets" / "auth.json"), shared))

def juror(call):
    try:
        fd = os.open(marks / "busy", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        (marks / f"overlap-{os.getpid()}-{time.monotonic_ns()}").touch()
        return juror_ok(call)
    os.close(fd)
    time.sleep(0.2)
    os.remove(marks / "busy")
    (marks / f"run-{os.getpid()}-{time.monotonic_ns()}").touch()
    return juror_ok(call)

world.agents["codex"] = juror
events = list(run(world.bench(), world.env(), runtime=world.runtime, jobs=4))
print(events[-1].exit_code)
"""


def test_a_written_back_entry_never_runs_twice_at_once_across_two_processes(tmp_path: Path):
    shared = tmp_path / "shared" / "auth.json"
    _write(shared, auth().decode(), 0o600)
    marks = tmp_path / "marks"
    marks.mkdir()

    processes = [
        subprocess.Popen(
            [sys.executable, "-c", PROCESS, str(TESTS), str(tmp_path / name), str(shared), str(marks)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for name in ("a", "b")
    ]
    outputs = [process.communicate(timeout=60) for process in processes]

    for process, (stdout, stderr) in zip(processes, outputs, strict=True):
        assert process.returncode == 0, stderr
        assert stdout.strip() == "0", stderr
    assert shared.with_name("auth.json.lock").is_file()
    names = sorted(p.name for p in marks.iterdir())
    assert [name for name in names if name.startswith("overlap")] == []
    assert len([name for name in names if name.startswith("run")]) == 6


HOLDER = """
import fcntl, sys
with open(sys.argv[1] + ".lock", "ab") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.read()
"""


def test_a_lane_waiting_on_another_processs_lock_blocks_only_itself_until_a_stop(tmp_path: Path):
    world = write_back_world(tmp_path)
    bench = world.root / "benchmark.toml"
    bench.write_text("samples = 2\n" + bench.read_text())
    # Sample 0's candidate is done, so phase 2 has a juror (the write-back entry) for each sample.
    world.execute("candidate")

    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(source(world))],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        stop = threading.Event()
        watchdog = threading.Timer(WAIT_S, stop.set)
        watchdog.start()
        events = []
        for event in run(world.bench(), world.env(), runtime=world.runtime, jobs=2, stop=stop):
            events.append(event)
            if isinstance(event, Finished) and event.cell.kind == "candidate":
                # Phase 2 starts; its juror lane waits on the lock until this stop.
                threading.Timer(0.5, stop.set).start()
        watchdog.cancel()
    finally:
        holder.stdin.close()
        holder.wait(timeout=WAIT_S)

    (candidate,) = [e for e in events if isinstance(e, Finished)]
    assert candidate.entry == "opus" and candidate.outcome.status == "ok"
    assert [e.entry for e in events if isinstance(e, Dispatched)] == ["opus"]
    assert isinstance(events[-1], Summary)
    assert sorted((item.cell.kind, item.entry, item.reason) for item in events[-1].not_started) == [
        ("juror", "sol", "interrupted"), ("juror", "sol", "interrupted"),
    ]


# --- refresh-token reuse (live) ---------------------------------------------------------------

AUTH_ENV = "KUN_WRITEBACK_AUTH"
MODEL_ENV = "KUN_WRITEBACK_MODEL"
MODEL = "gpt-5.1-codex-mini"
# Codex refreshes a login whose last_refresh is over 8 days old.
STALE_DAYS = 9


def _back_date(data: bytes) -> bytes:
    record = json.loads(data)
    record["last_refresh"] = (datetime.now(UTC) - timedelta(days=STALE_DAYS)).isoformat()
    return json.dumps(record).encode()


@pytest.mark.live
def test_a_second_copy_of_a_refreshed_login_fails_auth(tmp_path: Path):
    """Two copies of one ChatGPT login, both back-dated so Codex refreshes; copy A
    runs, then copy B must fail ``auth`` with "already used". Needs ``codex`` on PATH and a
    throwaway login in $KUN_WRITEBACK_AUTH. A's refreshed auth.json is written back so the login
    survives the test. Rerun after a Codex upgrade."""
    from kun.adapters import RunFiles
    from kun.adapters.codex import Codex
    from kun.writeback import apply

    login = os.environ.get(AUTH_ENV)
    if not login or shutil.which("codex") is None:
        pytest.skip(f"needs codex on PATH and a throwaway ChatGPT login in ${AUTH_ENV}")
    login_path = Path(login).expanduser()
    stale = _back_date(login_path.read_bytes())

    results = {}
    for copy in ("a", "b"):
        home = tmp_path / copy
        _write(home / "auth.json", stale.decode(), 0o600)
        argv = Codex().command(os.environ.get(MODEL_ENV, MODEL), "low")
        process = subprocess.run(
            argv, input=b"Reply with OK.", capture_output=True, timeout=300, check=False,
            env={**os.environ, "CODEX_HOME": str(home)},
        )
        results[copy] = Codex().parse(RunFiles(transcript=process.stdout, stderr=process.stderr))
        if copy == "a":
            assert process.returncode == 0, results[copy].error
            assert apply(login_path, (home / "auth.json").read_bytes()) == "replaced"

    assert results["b"].auth_error, results["b"].error


def test_a_rotated_login_is_written_back_when_run_json_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    world = write_back_world(tmp_path)
    refreshed = auth(last_refresh=NEW, token="b")
    refreshing(world, refreshed)
    real = Path.write_text
    written: list[Path] = []

    def disk_full(self: Path, *args, **kwargs):
        # The candidate's run.json is written; the juror's, after it, hits a full disk.
        if self.name == "run.json":
            written.append(self)
            if len(written) > 1:
                raise OSError(28, "No space left on device")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", disk_full)
    events = run_all(world)

    finished = juror_finished(events)
    assert finished.outcome.failure.failure_class == "orchestration"
    assert source(world).read_bytes() == refreshed
