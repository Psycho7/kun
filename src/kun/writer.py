"""The one writer connection on a results index, shared by every run thread.

A sqlite3 connection stays in the thread that opened it, so ThreadWriter opens it in a thread of
its own and runs each caller's function there, one at a time:

    run thread A --call(fn)--\\
    run thread B --call(fn)---+--> queue --> writer thread (store.open_writer) --> index.sqlite3
    run thread C --call(fn)--/

Functions run inside no transaction; they open their own with ``store.transaction``.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
import queue
import sqlite3
import threading
from typing import Protocol, TypeVar

from kun import store

T = TypeVar("T")

_Job = tuple[Callable[[sqlite3.Connection], object], Future]


class Writer(Protocol):
    def call(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """``fn(conn)`` on the writer connection; its result or its exception."""
        ...


class DirectWriter:
    """Runs ``fn`` on ``conn`` in the calling thread: for tests and single-run use."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def call(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        return fn(self._conn)


class ThreadWriter:
    """Holds ``results``' lock and its writer connection in a thread of its own until ``close``.

    A lock or schema problem surfaces from the constructor as store.open_writer raises it.
    """

    def __init__(self, results: Path) -> None:
        self._jobs: queue.SimpleQueue[_Job | None] = queue.SimpleQueue()
        self._closed = False
        self._close_lock = threading.Lock()
        self._opened: Future[None] = Future()
        self._thread = threading.Thread(target=self._serve, args=(results,), name="kun-writer", daemon=True)
        self._thread.start()
        try:
            self._opened.result()
        except BaseException:
            self._thread.join()
            raise

    def _serve(self, results: Path) -> None:
        try:
            with store.open_writer(results) as conn:
                self._opened.set_result(None)
                self._loop(conn)
        except BaseException as exc:
            if not self._opened.done():
                self._opened.set_exception(exc)
                return
            raise

    def _loop(self, conn: sqlite3.Connection) -> None:
        while (job := self._jobs.get()) is not None:
            fn, future = job
            try:
                future.set_result(fn(conn))
            except BaseException as exc:
                future.set_exception(exc)

    def call(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Raises RuntimeError after ``close``, when no thread would ever serve the call."""
        future: Future[T] = Future()
        with self._close_lock:
            if self._closed:
                raise RuntimeError("the results writer is closed")
            self._jobs.put((fn, future))
        return future.result()

    def close(self) -> None:
        """Finish queued calls, close the connection and release the lock."""
        with self._close_lock:
            self._closed = True
            self._jobs.put(None)
        self._thread.join()
