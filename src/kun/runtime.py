"""Container runtime: the Runtime interface and DockerRuntime, which drives the docker CLI.

Secret values never reach argv: every container variable is passed as ``--env NAME`` and
its value travels only in the environment of the ``docker create`` process.

Each docker CLI child runs in its own session. On its timeout, or once the cancel event of
a ``cancel_on`` scope is set, its whole process group is killed, so a build's helpers die too.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
import json
import io
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import BinaryIO, Protocol, runtime_checkable

from kun.core import CLI_ENV_NAMES, CLI_ENV_PREFIX, MIB, tail

DOCKER = "docker"
STOP_GRACE_S = 10

# Every docker CLI call is bounded so a hung daemon fails the call instead of the run hanging.
DEFAULT_TIMEOUT_S = 60
COPY_TIMEOUT_S = 600
BUILD_TIMEOUT_S = 3600
# Bound for a copy-out held in memory (probe files, the guard's ready marker).
MEMORY_COPY_LIMIT = 32 * MIB
STREAM_CHUNK = 64 * 1024
# How often a child's watcher looks at its cancel event and deadline.
CANCEL_POLL_S = 0.05

# Daemon and CLI messages for missing objects, matched case-insensitively.
MISSING_PATH = ("no such container:path", "could not find the file")
MISSING_CONTAINER = ("no such container",)
MISSING_IMAGE = ("no such image", "unable to find image")
MISSING_OBJECT = "no such object"


class RuntimeFailure(Exception):
    """A runtime operation failed."""


class TimedOut(RuntimeFailure):
    """A docker CLI call ran past its timeout and was killed."""


class Cancelled(RuntimeFailure):
    """The call's cancel event was set; its docker CLI child and that child's group were killed."""


class NoSuchContainer(RuntimeFailure):
    """The container does not exist."""


class NoSuchImage(RuntimeFailure):
    """The image does not exist locally."""


class NoSuchPath(RuntimeFailure):
    """The container exists but the path inside it does not."""


class CopyOutTooLarge(RuntimeFailure):
    """A copy-out stream passed its byte limit; the docker CLI was killed."""


class BuildError(RuntimeFailure):
    """An image build failed; ``log`` holds the build output."""

    def __init__(self, message: str, log: str) -> None:
        super().__init__(message)
        self.log = log


@dataclass(frozen=True)
class Limits:
    memory: str
    cpus: int | float
    pids: int


@dataclass(frozen=True)
class Mount:
    """A bind mount of the host directory ``source`` (absolute, existing) at ``target``."""

    source: Path
    target: str
    read_only: bool = False


@dataclass(frozen=True)
class ContainerSpec:
    """What ``create`` needs. ``env`` values (secrets included) never enter argv or repr."""

    image: str
    argv: tuple[str, ...] = ()
    user: str | None = None
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    limits: Limits | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    # "container:<guard id>" for agents, "none" for probes, None for the default bridge.
    network: str | None = None
    cap_add: tuple[str, ...] = ()
    dns: tuple[str, ...] = ()
    interactive: bool = True
    # Replaces the image's ENTRYPOINT; the container then runs ``entrypoint`` with ``argv``.
    entrypoint: str | None = None
    mounts: tuple[Mount, ...] = ()


@dataclass(frozen=True)
class ImageInfo:
    id: str
    env: dict[str, str]


@dataclass(frozen=True)
class ContainerState:
    status: str
    exit_code: int | None
    oom_killed: bool


@dataclass(frozen=True)
class RunResult:
    exit_code: int | None
    timed_out: bool


@runtime_checkable
class Runtime(Protocol):
    def build(self, tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        """Build ``tag`` from a context tar with the host user's uid and gid as the UID and GID
        build args; returns the build log."""
        ...

    def inspect_image(self, ref: str) -> ImageInfo: ...

    def create(self, spec: ContainerSpec) -> str:
        """Create a container; returns its id."""
        ...

    def copy_in(self, cid: str, data: bytes, dest: str = "/") -> None:
        """Extract the tar ``data`` at ``dest``, keeping its members' owners."""
        ...

    def copy_path_in(self, cid: str, source: Path, dest: str) -> None:
        """Copy the host file or directory ``source`` into the existing directory ``dest``,
        keeping host owners and modes (``docker cp -a``)."""
        ...

    def copy_out(self, cid: str, path: str, limit: int = MEMORY_COPY_LIMIT) -> bytes:
        """A tar stream of ``path``, held in memory; past ``limit`` bytes raises CopyOutTooLarge.

        Members are named like docker cp: ``base/...`` for ``/dir/base``, ``./...`` for ``/dir/.``.
        """
        ...

    def start(self, cid: str) -> None:
        """Start detached."""
        ...

    def run(
        self, cid: str, stdin: bytes, stdout_path: Path, stderr_path: Path, timeout_s: float
    ) -> RunResult:
        """Start attached with ``stdin``; on timeout stop the container and report it."""
        ...

    def state(self, cid: str) -> ContainerState: ...

    def logs(self, cid: str, tail: int) -> str:
        """The last ``tail`` lines of the container's output, stdout then stderr."""
        ...

    def stop(self, cid: str, grace: int = STOP_GRACE_S) -> None: ...

    def rm(self, cid: str) -> None:
        """Force-remove with anonymous volumes; a missing container is not an error."""
        ...

    def list(self, labels: Mapping[str, str]) -> list[str]:
        """Ids of all containers, running or not, carrying every given label."""
        ...

    def cancel_on(self, cancel: threading.Event) -> contextlib.AbstractContextManager[None]:
        """A scope for the calling thread: a call made in it is cancelled (Cancelled) once
        ``cancel`` is set. ``stop`` and ``rm`` are never cancelled."""
        ...


@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: bytes
    stderr: bytes
    # stdout passed ``stdout_limit`` and the process was killed.
    overflow: bool = False


# Runs one process with subprocess_runner's signature. Writes stdout/stderr to the given paths
# instead of capturing them, and raises ``subprocess.TimeoutExpired`` after killing the process
# on timeout. With ``stdout_limit``, stdout is read into memory in chunks and the process killed
# once it passes the limit. Once ``cancel`` is set the process is killed and Cancelled raised.
Runner = Callable[..., Completed]


class _Reaper:
    """Watches a child in its own session: once ``cancel`` is set or ``timeout`` passes, its
    process group is killed. ``stop`` ends the watch."""

    def __init__(
        self, proc: subprocess.Popen[bytes], timeout: float | None, cancel: threading.Event | None
    ) -> None:
        self._proc = proc
        self._timeout = timeout
        self._cancel = cancel
        self._done = threading.Event()
        self.expired = False
        self.cancelled = False
        self._thread = threading.Thread(target=self._watch, name=f"kun-reaper-{proc.pid}", daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while not self._done.wait(CANCEL_POLL_S):
            if self._cancel is not None and self._cancel.is_set():
                self.cancelled = True
            elif deadline is not None and time.monotonic() >= deadline:
                self.expired = True
            else:
                continue
            self.kill()
            return

    def kill(self) -> None:
        """SIGKILL to the child's whole group; it leads its own session, so the group id is its pid."""
        if self._proc.returncode is not None:
            return
        try:
            os.killpg(self._proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # the group is gone already

    def stop(self) -> None:
        self._done.set()
        self._thread.join()

    def check(self, argv: Sequence[str]) -> None:
        """Raises Cancelled or TimeoutExpired when the watcher killed the child."""
        if self.cancelled:
            raise Cancelled(f"{' '.join(argv)} was cancelled by a stop")
        if self.expired:
            raise subprocess.TimeoutExpired(list(argv), self._timeout or 0)


def subprocess_runner(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    stdin: bytes | None = None,
    stdout: Path | None = None,
    stderr: Path | None = None,
    timeout: float | None = None,
    stdout_limit: int | None = None,
    cancel: threading.Event | None = None,
) -> Completed:
    if stdout_limit is not None:
        return _bounded_run(argv, env, stdin, timeout, stdout_limit, cancel)

    out = stdout.open("wb") if stdout is not None else None
    err = stderr.open("wb") if stderr is not None else None
    try:
        # Its own session, so a terminal Ctrl-C reaches Kun and never the docker CLI.
        proc = subprocess.Popen(
            list(argv),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=out if out is not None else subprocess.PIPE,
            stderr=err if err is not None else subprocess.PIPE,
            start_new_session=True,
        )
        reaper = _Reaper(proc, timeout, cancel)
        try:
            captured, errors = proc.communicate(stdin or b"")
        finally:
            reaper.kill()
            proc.wait()
            reaper.stop()
    finally:
        for handle in (out, err):
            if handle is not None:
                handle.close()

    reaper.check(argv)
    return Completed(proc.returncode, captured or b"", errors or b"")


def _bounded_run(
    argv: Sequence[str],
    env: Mapping[str, str],
    stdin: bytes | None,
    timeout: float | None,
    limit: int,
    cancel: threading.Event | None,
) -> Completed:
    """Read stdout in chunks into memory with a byte counter and kill the
    process once it passes ``limit``, so a stream of any size never lands whole on the host."""
    proc = subprocess.Popen(
        list(argv), env=dict(env), stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    assert proc.stdout is not None and proc.stderr is not None
    reaper = _Reaper(proc, timeout, cancel)

    err = io.BytesIO()
    helpers = [threading.Thread(target=_drain, args=(proc.stderr, err), daemon=True)]
    if stdin:
        helpers.append(threading.Thread(target=_feed, args=(proc, stdin), daemon=True))
    for thread in helpers:
        thread.start()

    out = io.BytesIO()
    overflow = False
    try:
        total = 0
        while chunk := proc.stdout.read(STREAM_CHUNK):
            total += len(chunk)
            if total > limit:
                overflow = True
                reaper.kill()
                break
            out.write(chunk)
        captured = out.getvalue()
        proc.stdout.close()
        returncode = proc.wait()
        for helper in helpers:
            helper.join()
    finally:
        reaper.kill()
        proc.wait()
        reaper.stop()

    if not overflow:
        reaper.check(argv)
    return Completed(returncode, captured, err.getvalue(), overflow=overflow)


def _drain(source: BinaryIO, sink: io.BytesIO) -> None:
    while chunk := source.read(STREAM_CHUNK):
        sink.write(chunk)


def _feed(proc: subprocess.Popen[bytes], data: bytes) -> None:
    assert proc.stdin is not None
    try:
        proc.stdin.write(data)
        proc.stdin.close()
    except OSError:
        pass  # the process exited or was killed before reading everything


def cli_env(host_env: Mapping[str, str]) -> dict[str, str]:
    return {
        name: value
        for name, value in host_env.items()
        if name in CLI_ENV_NAMES or name.startswith(CLI_ENV_PREFIX)
    }


def create_argv(spec: ContainerSpec) -> list[str]:
    argv = [DOCKER, "create"]
    if spec.interactive:
        argv.append("-i")
    argv.append("--init")
    if spec.user is not None:
        argv += ["--user", spec.user]
    argv += ["--cap-drop", "ALL"]
    for cap in spec.cap_add:
        argv += ["--cap-add", cap]
    argv += ["--security-opt", "no-new-privileges"]
    if spec.limits is not None:
        memory = spec.limits.memory
        argv += ["--memory", memory, "--memory-swap", memory]
        argv += ["--cpus", format(spec.limits.cpus, "g")]
        argv += ["--pids-limit", str(spec.limits.pids)]
    for key, value in spec.labels.items():
        argv += ["--label", f"{key}={value}"]
    if spec.network is not None:
        argv += ["--network", spec.network]
    for server in spec.dns:
        argv += ["--dns", server]
    for mount in spec.mounts:
        argv += ["--mount", _mount_option(mount)]
    for name in spec.env:
        argv += ["--env", name]
    if spec.entrypoint is not None:
        argv += ["--entrypoint", spec.entrypoint]
    argv.append(spec.image)
    argv += spec.argv
    return argv


def _mount_option(mount: Mount) -> str:
    """``--mount``'s value. Docker parses it as one CSV record, so a field holding a comma or a
    quote is quoted: ``type=bind,"source=/r/a,b",target=/workspace``."""
    fields = ["type=bind", f"source={mount.source}", f"target={mount.target}"]
    if mount.read_only:
        fields.append("readonly")
    line = io.StringIO()
    csv.writer(line, lineterminator="").writerow(fields)
    return line.getvalue()


def _stderr_text(result: Completed) -> str:
    return tail(result.stderr.decode(errors="replace"))


class DockerRuntime:
    """Runtime over the docker CLI. ``runner``, ``host_env`` and the host ``uid`` and ``gid``
    that builds pass as build args are injectable for tests."""

    def __init__(
        self,
        runner: Runner = subprocess_runner,
        host_env: Mapping[str, str] | None = None,
        *,
        uid: int | None = None,
        gid: int | None = None,
    ) -> None:
        self._runner = runner
        self._env = cli_env(os.environ if host_env is None else host_env)
        self._uid = os.getuid() if uid is None else uid
        self._gid = os.getgid() if gid is None else gid
        # The cancel event of the calling thread's cancel_on scope.
        self._scope = threading.local()

    @contextmanager
    def cancel_on(self, cancel: threading.Event) -> Iterator[None]:
        previous = getattr(self._scope, "cancel", None)
        self._scope.cancel = cancel
        try:
            yield
        finally:
            self._scope.cancel = previous

    def _cancel(self) -> threading.Event | None:
        return getattr(self._scope, "cancel", None)

    def _invoke(
        self,
        argv: list[str],
        *,
        timeout: float,
        env: Mapping[str, str] | None = None,
        stdin: bytes | None = None,
        stdout_limit: int | None = None,
        cancellable: bool = True,
    ) -> Completed:
        """One CLI call; a missing binary is a RuntimeFailure, a call past ``timeout`` TimedOut,
        and a cancelled one Cancelled. Cleanup calls pass ``cancellable`` False."""
        try:
            return self._runner(
                argv, env=self._env if env is None else env, stdin=stdin, timeout=timeout,
                stdout_limit=stdout_limit, cancel=self._cancel() if cancellable else None,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimedOut(f"{' '.join(argv)} timed out after {timeout:g} s") from exc
        except OSError as exc:
            raise RuntimeFailure(f"cannot run {argv[0]}: {exc.strerror or exc}") from exc

    def _call(
        self,
        argv: list[str],
        *,
        stdin: bytes | None = None,
        extra_env: Mapping[str, str] | None = None,
        missing: type[RuntimeFailure] = NoSuchContainer,
        timeout: float = DEFAULT_TIMEOUT_S,
        stdout_limit: int | None = None,
        cancellable: bool = True,
    ) -> Completed:
        env = {**self._env, **(extra_env or {})}
        result = self._invoke(
            argv, timeout=timeout, env=env, stdin=stdin, stdout_limit=stdout_limit,
            cancellable=cancellable,
        )
        if result.overflow:
            raise CopyOutTooLarge(f"{' '.join(argv)} passed its limit of {stdout_limit} bytes")
        if result.returncode != 0:
            raise _failure(argv, result, missing)
        return result

    def build(self, tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        argv = [DOCKER, "build"]
        if rebuild:
            argv += ["--no-cache", "--pull"]
        # Images get the host's uid and gid, so files the agent writes into bind mounts are the
        # host user's. Build args are not in the context tar, so they never change its digest.
        argv += ["--build-arg", f"UID={self._uid}", "--build-arg", f"GID={self._gid}"]
        argv += ["-t", tag, "-"]
        result = self._invoke(argv, timeout=BUILD_TIMEOUT_S, stdin=context_tar)
        log = (result.stdout + result.stderr).decode(errors="replace")
        if result.returncode != 0:
            raise BuildError(f"docker build {tag} failed with exit {result.returncode}", log)
        return log

    def inspect_image(self, ref: str) -> ImageInfo:
        argv = [DOCKER, "image", "inspect", ref]
        result = self._call(argv, missing=NoSuchImage)
        try:
            image = json.loads(result.stdout)[0]
            config = image.get("Config") or {}
            env = dict(item.split("=", 1) for item in config.get("Env") or [])
            return ImageInfo(id=image["Id"], env=env)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RuntimeFailure(f"{' '.join(argv)}: unexpected output: {exc!r}") from exc

    def create(self, spec: ContainerSpec) -> str:
        clashes = [name for name in spec.env if name in CLI_ENV_NAMES or name.startswith(CLI_ENV_PREFIX)]
        if clashes:
            raise ValueError(f"container env names reserved for the docker CLI: {', '.join(clashes)}")

        # Not cancellable: killed after the daemon made the container but before its ID is read,
        # the container would be left with nothing to remove it, credentials in its env included.
        result = self._call(create_argv(spec), extra_env=spec.env, missing=NoSuchImage, cancellable=False)
        return result.stdout.decode().strip()

    def copy_in(self, cid: str, data: bytes, dest: str = "/") -> None:
        self._call([DOCKER, "cp", "-a", "-", f"{cid}:{dest}"], stdin=data, timeout=COPY_TIMEOUT_S)

    def copy_path_in(self, cid: str, source: Path, dest: str) -> None:
        self._call([DOCKER, "cp", "-a", str(source), f"{cid}:{dest}"], timeout=COPY_TIMEOUT_S)

    def copy_out(self, cid: str, path: str, limit: int = MEMORY_COPY_LIMIT) -> bytes:
        argv = [DOCKER, "cp", f"{cid}:{path}", "-"]
        return self._call(argv, timeout=COPY_TIMEOUT_S, stdout_limit=limit).stdout

    def start(self, cid: str) -> None:
        self._call([DOCKER, "start", cid])

    def run(
        self, cid: str, stdin: bytes, stdout_path: Path, stderr_path: Path, timeout_s: float
    ) -> RunResult:
        argv = [DOCKER, "start", "-ai", cid]
        try:
            result = self._runner(
                argv, env=self._env, stdin=stdin, stdout=stdout_path, stderr=stderr_path, timeout=timeout_s,
                cancel=self._cancel(),
            )
        except subprocess.TimeoutExpired:
            try:
                self.stop(cid)
            except RuntimeFailure:
                pass  # still timed out; rm -f removes the container whatever its state
            return RunResult(exit_code=None, timed_out=True)
        except OSError as exc:
            raise RuntimeFailure(f"cannot run {DOCKER}: {exc.strerror or exc}") from exc

        if result.returncode == 0:
            return RunResult(exit_code=0, timed_out=False)

        # A non-zero exit is either the container's or the CLI's own; inspect tells them apart.
        state = self.state(cid)
        if state.exit_code is None:
            raise RuntimeFailure(f"docker start -ai {cid} failed; container is {state.status}")
        return RunResult(exit_code=state.exit_code, timed_out=False)

    def state(self, cid: str) -> ContainerState:
        argv = [DOCKER, "inspect", "--type", "container", "--format", "{{json .State}}", cid]
        result = self._call(argv)
        try:
            state = json.loads(result.stdout)
            status = state["Status"]
            exit_code = state["ExitCode"] if status in ("exited", "dead") else None
            return ContainerState(status=status, exit_code=exit_code, oom_killed=bool(state.get("OOMKilled")))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeFailure(f"{' '.join(argv)}: unexpected output: {exc!r}") from exc

    def logs(self, cid: str, tail: int) -> str:
        result = self._call([DOCKER, "logs", "--tail", str(tail), cid])
        return (result.stdout + result.stderr).decode(errors="replace")

    def stop(self, cid: str, grace: int = STOP_GRACE_S) -> None:
        self._call([DOCKER, "stop", "-t", str(grace), cid], timeout=grace + DEFAULT_TIMEOUT_S, cancellable=False)

    def rm(self, cid: str) -> None:
        try:
            self._call([DOCKER, "rm", "-f", "-v", cid], cancellable=False)
        except NoSuchContainer:
            return

    def list(self, labels: Mapping[str, str]) -> list[str]:
        argv = [DOCKER, "ps", "-a", "-q", "--no-trunc"]
        for key, value in labels.items():
            argv += ["--filter", f"label={key}={value}"]
        return self._call(argv).stdout.decode().split()


def _failure(argv: list[str], result: Completed, missing: type[RuntimeFailure]) -> RuntimeFailure:
    """Map a failed call to a typed error. argv never carries secret values, so it is safe to show."""
    stderr = _stderr_text(result)
    lowered = stderr.lower()
    message = f"{' '.join(argv)} failed with exit {result.returncode}: {stderr}"
    if any(marker in lowered for marker in MISSING_PATH):
        return NoSuchPath(message)
    if any(marker in lowered for marker in MISSING_CONTAINER):
        return NoSuchContainer(message)
    if any(marker in lowered for marker in MISSING_IMAGE):
        return NoSuchImage(message)
    if MISSING_OBJECT in lowered:
        return missing(message)
    return RuntimeFailure(message)
