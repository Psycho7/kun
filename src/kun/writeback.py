"""Write-back of a refreshed Codex ChatGPT login.

Codex rotates the refresh token on every refresh, so a run's copy of auth.json replaces its
host source, and only one run at a time may hold a copy:

    acquire (flock <source>.lock) -> copy-in -> run -> copy-out -> apply (validate, rename) -> release

Reasons name fields, never values: auth.json holds the tokens.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
import fcntl
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

from kun.core import json_object

REPLACED = "replaced"
SOURCE_MODE = 0o600
LOCK_SUFFIX = ".lock"
LOCK_MODE = 0o600
# How often a blocked lock wait retries; a stop ends the wait at once.
LOCK_POLL_S = 0.05
RECORD_KEY = "write_back"


def rejected(reason: str) -> str:
    return f"rejected ({reason})"


class SourceLock:
    """An exclusive flock on ``<source>.lock`` next to each source file, taken in path order.
    The lock file is created 0600 when missing and locked even when the source is missing, and a
    write-back's rename never replaces it. Locks exclude each other across processes and within
    one (each holds its own open file description)."""

    def __init__(self, paths: Iterable[Path]) -> None:
        self._paths = sorted({path.with_name(path.name + LOCK_SUFFIX) for path in paths})
        self._held: list[int] = []

    def acquire(self, stop: threading.Event) -> bool:
        """Takes every lock, polling so ``stop`` ends the wait at once. False after a stop, with
        nothing held; an OSError gives back what was taken and propagates."""
        try:
            for path in self._paths:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, LOCK_MODE)
                self._held.append(fd)
                if not _flock(fd, stop):
                    self.release()
                    return False
        except BaseException:
            self.release()
            raise
        return True

    def release(self) -> None:
        held, self._held = self._held, []
        for fd in reversed(held):
            os.close(fd)


def _flock(fd: int, stop: threading.Event) -> bool:
    """An exclusive flock on ``fd``, or False once ``stop`` is set."""
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if stop.wait(LOCK_POLL_S):
                return False


def check(source: bytes, changed: bytes) -> str | None:
    """Why ``changed`` may not replace ``source``, or None when it may: it must parse, keep
    ``tokens.account_id`` and carry a strictly newer ``last_refresh``."""
    new = json_object(changed)
    if new is None:
        return "unparsable auth.json"
    old = json_object(source) or {}

    account = _account(new)
    if account is None or account != _account(old):
        return "tokens.account_id missing or differs from the source"

    new_refresh, old_refresh = _refreshed(new), _refreshed(old)
    if new_refresh is None:
        return "last_refresh missing or unparsable"
    if old_refresh is not None and new_refresh <= old_refresh:
        return "last_refresh not newer than the source"
    return None


def _account(record: dict[str, Any]) -> str | None:
    tokens = record.get("tokens")
    account = tokens.get("account_id") if isinstance(tokens, dict) else None
    return account if isinstance(account, str) and account else None


def _refreshed(record: dict[str, Any]) -> datetime | None:
    value = record.get("last_refresh")
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def apply(source: Path, changed: bytes) -> str | None:
    """Replace ``source`` with ``changed`` when it differs and validates. Returns None when
    unchanged, else ``replaced`` or ``rejected (<reason>)``. The caller holds the lock."""
    try:
        current = source.read_bytes()
    except OSError as exc:
        return rejected(f"cannot read the source: {exc.strerror}")
    if changed == current:
        return None

    reason = check(current, changed)
    if reason is not None:
        return rejected(reason)

    try:
        _replace(source, changed, SOURCE_MODE)
    except OSError as exc:
        return rejected(f"cannot write the source: {exc.strerror}")
    return REPLACED


def _replace(path: Path, data: bytes, mode: int) -> None:
    """Temp file in the same directory, fsync, chmod, rename over ``path``."""
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise

    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def record(run_json: Path, result: str) -> None:
    """Add the write-back result to a run's run.json, which the host owns."""
    data = json.loads(run_json.read_text(encoding="utf-8"))
    data[RECORD_KEY] = result
    _replace(run_json, (json.dumps(data, indent=2) + "\n").encode(), run_json.stat().st_mode & 0o777)
