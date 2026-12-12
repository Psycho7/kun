"""FakeRuntime: an in-process Runtime for tests.

Each container holds an in-memory file tree seeded from its image. A bind mount maps its target
to the real host directory, so what a harness writes there lands in the run directory, as with
Docker; Docker-created mount-target parents appear as root-owned directories. Tar streams in and
out are real tar bytes. ``run`` and ``start`` call the harness registered for the image: a
callable that gets a HarnessCall and returns an exit code. It runs on a daemon thread so ``run``
can honour its timeout; a harness meant to hang should wait on ``call.stopped`` so it ends when
the container is stopped.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import errno
import hashlib
import io
import os
import posixpath
import shutil
import stat
import tarfile
import threading
from pathlib import Path

from kun.runtime import (
    MEMORY_COPY_LIMIT,
    STOP_GRACE_S,
    ContainerSpec,
    ContainerState,
    CopyOutTooLarge,
    ImageInfo,
    Mount,
    NoSuchContainer,
    NoSuchImage,
    NoSuchPath,
    RunResult,
    RuntimeFailure,
)

FILE = "file"
DIR = "dir"
SYMLINK = "symlink"
FIFO = "fifo"
FILE_MODE = 0o644
DIR_MODE = 0o755
NETWORK_CONTAINER = "container:"
# 128 + SIGKILL, what Docker reports when stop's grace runs out.
KILLED_EXIT = 137
HARNESS_CRASH_EXIT = 1
# Real seconds a stop waits for the harness before killing it; Docker's grace is not slept.
FAKE_STOP_WAIT_S = 1.0


@dataclass
class Node:
    kind: str
    data: bytes = b""
    mode: int = FILE_MODE
    target: str = ""
    uid: int = 0
    gid: int = 0


def norm(path: str) -> str:
    """Absolute, normalized posix path."""
    return posixpath.normpath("/" + path.lstrip("/"))


class FakeFs:
    """A container's file tree keyed by absolute path. Symlinks are stored, never followed; a
    hard link is a second path holding the same Node. Paths under a mount target live on the host
    (``mounts``): a Node read from there is a fresh snapshot, and hard links share an inode."""

    def __init__(self, mounts: tuple[Mount, ...] = ()) -> None:
        self._nodes: dict[str, Node] = {"/": Node(DIR, mode=DIR_MODE)}
        self._mounts = {norm(mount.target): mount for mount in mounts}
        for target in self._mounts:
            self._parents(target, 0, 0)

    def copy(self) -> FakeFs:
        clone = FakeFs()
        # One clone per Node, so hard links stay linked in the copy.
        clones: dict[int, Node] = {}
        for path, node in self._nodes.items():
            clone._nodes[path] = clones.setdefault(id(node), replace(node))
        return clone

    # --- mounts -----------------------------------------------------------------------------

    def _host(self, path: str, write: bool = False) -> Path | None:
        """The host path behind container ``path``, or None when no mount covers it. Writing under
        a read-only mount raises, as Docker's EROFS does."""
        for target in sorted(self._mounts, key=len, reverse=True):
            if path == target or path.startswith(target.rstrip("/") + "/"):
                mount = self._mounts[target]
                if write and mount.read_only:
                    raise PermissionError(errno.EROFS, "Read-only file system", path)
                return Path(mount.source, path[len(target):].lstrip("/"))
        return None

    @staticmethod
    def _host_node(host: Path, info: os.stat_result) -> Node:
        mode = info.st_mode
        common = {"mode": stat.S_IMODE(mode), "uid": info.st_uid, "gid": info.st_gid}
        if stat.S_ISDIR(mode):
            return Node(DIR, **common)
        if stat.S_ISLNK(mode):
            return Node(SYMLINK, target=os.readlink(host), **common)
        if stat.S_ISREG(mode):
            return Node(FILE, data=host.read_bytes(), **common)
        return Node(FIFO, **common)

    @staticmethod
    def _host_remove(host: Path) -> None:
        if host.is_dir() and not host.is_symlink():
            shutil.rmtree(host)
        elif os.path.lexists(host):
            host.unlink()

    # --- operations -------------------------------------------------------------------------

    def _parents(self, path: str, uid: int, gid: int) -> None:
        parent = posixpath.dirname(path)
        if parent not in self._nodes and self._host(parent) is None:
            self.mkdir(parent, uid=uid, gid=gid)

    def mkdir(self, path: str, mode: int = DIR_MODE, uid: int = 0, gid: int = 0) -> None:
        path = norm(path)
        host = self._host(path, write=True)
        if host is not None:
            host.mkdir(parents=True, exist_ok=True)
            host.chmod(mode)
            return
        self._parents(path, uid, gid)
        node = self._nodes.get(path)
        if node is not None and node.kind == DIR:
            node.mode, node.uid, node.gid = mode, uid, gid
            return
        self._nodes[path] = Node(DIR, mode=mode, uid=uid, gid=gid)

    def write(self, path: str, data: bytes, mode: int = FILE_MODE, uid: int = 0, gid: int = 0) -> None:
        path = norm(path)
        host = self._host(path, write=True)
        if host is not None:
            host.parent.mkdir(parents=True, exist_ok=True)
            self._host_remove(host)
            host.write_bytes(data)
            host.chmod(mode)
            return
        self._parents(path, uid, gid)
        self.remove(path)
        self._nodes[path] = Node(FILE, data=data, mode=mode, uid=uid, gid=gid)

    def symlink(self, path: str, target: str, uid: int = 0, gid: int = 0) -> None:
        path = norm(path)
        host = self._host(path, write=True)
        if host is not None:
            host.parent.mkdir(parents=True, exist_ok=True)
            self._host_remove(host)
            host.symlink_to(target)
            return
        self._parents(path, uid, gid)
        self.remove(path)
        self._nodes[path] = Node(SYMLINK, mode=0o777, target=target, uid=uid, gid=gid)

    def link(self, path: str, target: str) -> None:
        """A hard link at ``path`` to the regular file ``target``."""
        path, target = norm(path), norm(target)
        host, host_target = self._host(path, write=True), self._host(target)
        if host is not None or host_target is not None:
            if host is None or host_target is None:
                raise OSError(errno.EXDEV, "Invalid cross-device link", path)
            host.parent.mkdir(parents=True, exist_ok=True)
            self._host_remove(host)
            os.link(host_target, host)
            return
        node = self._nodes.get(target)
        if node is None or node.kind != FILE:
            raise FileNotFoundError(target)
        self._parents(path, node.uid, node.gid)
        self.remove(path)
        self._nodes[path] = node

    def fifo(self, path: str) -> None:
        """A named pipe at ``path``; only under a mount, where the host can hold one."""
        host = self._host(norm(path), write=True)
        if host is None:
            raise NotImplementedError("fifos live only under a mount")
        host.parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(host)

    def read(self, path: str) -> bytes:
        node = self.node(path)
        if node is None or node.kind != FILE:
            raise FileNotFoundError(path)
        return node.data

    def node(self, path: str) -> Node | None:
        path = norm(path)
        host = self._host(path)
        if host is None:
            return self._nodes.get(path)
        try:
            return self._host_node(host, host.lstat())
        except FileNotFoundError:
            return None

    def same_file(self, first: str, second: str) -> bool:
        """Whether two paths are hard links of one file."""
        hosts = [self._host(norm(first)), self._host(norm(second))]
        if hosts[0] is not None and hosts[1] is not None:
            a, b = hosts[0].lstat(), hosts[1].lstat()
            return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)
        return self._nodes.get(norm(first)) is self._nodes.get(norm(second))

    def exists(self, path: str) -> bool:
        return self.node(path) is not None

    def is_dir(self, path: str) -> bool:
        node = self.node(path)
        return node is not None and node.kind == DIR

    def remove(self, path: str) -> None:
        """Remove ``path`` and everything under it; a missing path is ignored."""
        path = norm(path)
        host = self._host(path, write=True)
        if host is not None:
            if path in self._mounts:
                raise OSError(errno.EBUSY, "Device or resource busy", path)
            self._host_remove(host)
            return
        prefix = path.rstrip("/") + "/"
        for sub in [sub for sub in self._nodes if sub == path or sub.startswith(prefix)]:
            del self._nodes[sub]

    def walk(self, path: str = "/") -> Iterator[tuple[str, Node]]:
        """``path`` and its subtree in sorted order, parents before children. Under a mount, one
        Node per host inode, so hard links share it."""
        path = norm(path)
        prefix = path.rstrip("/") + "/"
        found: dict[str, Node] = {
            sub: node for sub, node in self._nodes.items() if sub == path or sub.startswith(prefix)
        }
        inodes: dict[tuple[int, int], Node] = {}
        for target in self._mounts:
            if target == path or target.startswith(prefix):
                found.update(self._host_walk(target, target, inodes))
            elif path.startswith(target.rstrip("/") + "/"):
                found.update(self._host_walk(target, path, inodes))
        for sub in sorted(found):
            yield sub, found[sub]

    def _host_walk(self, target: str, path: str, inodes: dict[tuple[int, int], Node]) -> dict[str, Node]:
        host = self._host(path)
        assert host is not None
        if not os.path.lexists(host):
            return {}
        nodes: dict[str, Node] = {}
        pending = [(path, host)]
        while pending:
            sub, entry = pending.pop()
            info = entry.lstat()
            key = (info.st_dev, info.st_ino)
            if stat.S_ISREG(info.st_mode) and key in inodes:
                nodes[sub] = inodes[key]
                continue
            nodes[sub] = inodes[key] = self._host_node(entry, info)
            if stat.S_ISDIR(info.st_mode):
                pending.extend((f"{sub.rstrip('/')}/{child.name}", child) for child in entry.iterdir())
        return nodes


@dataclass
class HarnessCall:
    """What a fake harness sees. Set ``oom_killed`` to report an OOM kill on exit."""

    fs: FakeFs
    stdin: bytes
    env: dict[str, str]
    argv: tuple[str, ...]
    stdout: io.BytesIO = field(default_factory=io.BytesIO)
    stderr: io.BytesIO = field(default_factory=io.BytesIO)
    stopped: threading.Event = field(default_factory=threading.Event)
    oom_killed: bool = False


Harness = Callable[[HarnessCall], int]


@dataclass(frozen=True)
class FakeImage:
    id: str
    env: Mapping[str, str]
    user: str
    files: Mapping[str, bytes]
    harness: Harness | None


@dataclass
class Container:
    id: str
    spec: ContainerSpec
    image: FakeImage
    fs: FakeFs
    status: str = "created"
    exit_code: int | None = None
    oom_killed: bool = False
    call: HarnessCall | None = None
    finished: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True)
class Call:
    method: str
    args: dict[str, object]


def _owner(user: str | None) -> tuple[int, int]:
    """Numeric ``uid[:gid]``; names resolve to 0 since the fake has no passwd."""
    uid, _, gid = (user or "").partition(":")
    return (int(uid) if uid.isdigit() else 0, int(gid) if gid.isdigit() else 0)


def _digest(*parts: bytes) -> str:
    return "sha256:" + hashlib.sha256(b"\0".join(parts)).hexdigest()


class FakeRuntime:
    def __init__(self, stop_wait_s: float = FAKE_STOP_WAIT_S) -> None:
        self.calls: list[Call] = []
        self._images: dict[str, FakeImage] = {}
        self._containers: dict[str, Container] = {}
        self._lock = threading.RLock()
        self._counter = 0
        self._stop_wait_s = stop_wait_s
        self._scope = threading.local()

    # --- test setup, not recorded ---------------------------------------------

    def register_image(
        self,
        tag: str,
        *,
        id: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str = "",
        files: Mapping[str, bytes] | None = None,
        harness: Harness | None = None,
    ) -> None:
        self._images[tag] = FakeImage(
            id=id or _digest(tag.encode()),
            env=dict(env or {}),
            user=user,
            files=dict(files or {}),
            harness=harness,
        )

    def fs(self, cid: str) -> FakeFs:
        return self._container(cid).fs

    def wait(self, cid: str, timeout: float | None = None) -> bool:
        """Wait for a detached start to finish; True when it has."""
        return self._container(cid).finished.wait(timeout)

    def cancel_event(self) -> threading.Event | None:
        """The cancel event of the calling thread's cancel_on scope; a test's stand-in for a
        long docker call waits on it. Fake calls themselves finish at once and never cancel."""
        return getattr(self._scope, "cancel", None)

    # --- Runtime --------------------------------------------------------------

    def _record(self, method: str, **args: object) -> None:
        self.calls.append(Call(method, args))

    def _image(self, ref: str) -> FakeImage:
        image = self._images.get(ref)
        if image is not None:
            return image
        for candidate in self._images.values():
            if candidate.id == ref:
                return candidate
        raise NoSuchImage(f"No such image: {ref}")

    def _container(self, cid: str) -> Container:
        container = self._containers.get(cid)
        if container is None:
            raise NoSuchContainer(f"No such container: {cid}")
        return container

    def build(self, tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        self._record("build", tag=tag, context_tar=context_tar, rebuild=rebuild)
        parts = [tag.encode(), context_tar]
        if rebuild:
            self._counter += 1
            parts.append(str(self._counter).encode())
        image_id = _digest(*parts)
        existing = self._images.get(tag)
        if existing is None:
            self.register_image(tag, id=image_id)
        else:
            self._images[tag] = replace(existing, id=image_id)
        return f"built {tag}\n"

    def inspect_image(self, ref: str) -> ImageInfo:
        self._record("inspect_image", ref=ref)
        image = self._image(ref)
        return ImageInfo(id=image.id, env=dict(image.env))

    def create(self, spec: ContainerSpec) -> str:
        self._record("create", spec=spec)
        image = self._image(spec.image)
        if spec.network is not None and spec.network.startswith(NETWORK_CONTAINER):
            self._container(spec.network.removeprefix(NETWORK_CONTAINER))
        for mount in spec.mounts:
            if not mount.source.is_absolute() or not mount.source.is_dir():
                raise RuntimeFailure(f"invalid mount config: bind source path does not exist: {mount.source}")

        fs = FakeFs(spec.mounts)
        for path, data in image.files.items():
            fs.write(path, data)
        with self._lock:
            self._counter += 1
            cid = hashlib.sha256(f"container-{self._counter}".encode()).hexdigest()
            self._containers[cid] = Container(id=cid, spec=spec, image=image, fs=fs)
        return cid

    def copy_in(self, cid: str, tar_bytes: bytes, dest: str = "/") -> None:
        self._record("copy_in", cid=cid, tar_bytes=tar_bytes, dest=dest)
        container = self._container(cid)
        fs = container.fs
        root = norm(dest)
        if not fs.is_dir(root):
            raise NoSuchPath(f"Could not find the file {dest} in container {cid}")

        uid, gid = _owner(container.spec.user or container.image.user)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as archive:
            for member in archive.getmembers():
                path = self._member_path(root, member.name)
                if path is None:
                    continue
                mode = member.mode & 0o7777
                if member.isdir():
                    fs.mkdir(path, mode=mode, uid=uid, gid=gid)
                elif member.isfile():
                    handle = archive.extractfile(member)
                    data = handle.read() if handle is not None else b""
                    fs.write(path, data, mode=mode, uid=uid, gid=gid)
                elif member.issym():
                    fs.symlink(path, member.linkname, uid=uid, gid=gid)
                elif member.islnk():
                    fs.link(path, self._member_path(root, member.linkname) or "")
                else:
                    raise RuntimeFailure(f"unsupported tar member type: {member.name}")

    def copy_path_in(self, cid: str, source: Path, dest: str) -> None:
        """Like ``docker cp -a``: ``source`` into the existing directory ``dest``, keeping host
        modes, uids and gids. The call records the copied tree as relative path -> (kind, mode,
        file bytes), since the source is gone by the time a test looks."""
        tree: dict[str, tuple[str, int, bytes | None]] = {}
        for path in [source, *sorted(source.rglob("*"))] if source.is_dir() else [source]:
            relative = path.relative_to(source.parent).as_posix()
            mode = stat.S_IMODE(path.lstat().st_mode)
            tree[relative] = (DIR, mode, None) if path.is_dir() else (FILE, mode, path.read_bytes())
        self._record("copy_path_in", cid=cid, source=source, dest=dest, tree=tree)
        fs = self._container(cid).fs
        if not fs.is_dir(dest):
            raise NoSuchPath(f"Could not find the file {dest} in container {cid}")

        for relative, (kind, mode, data) in tree.items():
            info = (source.parent / relative).lstat()
            path = norm(posixpath.join(dest, relative))
            if kind == DIR:
                fs.mkdir(path, mode=mode, uid=info.st_uid, gid=info.st_gid)
            else:
                fs.write(path, data or b"", mode=mode, uid=info.st_uid, gid=info.st_gid)

    @staticmethod
    def _member_path(root: str, name: str) -> str | None:
        relative = posixpath.normpath(name.lstrip("/"))
        if relative == ".":
            return None
        if relative == ".." or relative.startswith("../"):
            raise RuntimeFailure(f"tar member escapes the destination: {name}")
        return norm(posixpath.join(root, relative))

    def copy_out(self, cid: str, path: str, limit: int = MEMORY_COPY_LIMIT) -> bytes:
        self._record("copy_out", cid=cid, path=path, limit=limit)
        data = self._tar_of(cid, path)
        if len(data) > limit:
            raise CopyOutTooLarge(f"copy of {path} passed its limit of {limit} bytes")
        return data

    def _tar_of(self, cid: str, path: str) -> bytes:
        """``path`` as docker cp names it: ``base/...`` for ``/dir/base``, ``./...`` for ``/dir/.``."""
        fs = self._container(cid).fs
        source = norm(path)
        if not fs.exists(source):
            raise NoSuchPath(f"Could not find the file {path} in container {cid}")

        base = "." if path.rstrip("/").endswith("/.") else posixpath.basename(source)
        buffer = io.BytesIO()
        # Like docker cp: a file's second path is a hard link member naming the first.
        first: dict[int, str] = {}
        with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for sub, node in fs.walk(source):
                info = tarfile.TarInfo(base + sub[len(source):])
                info.mode, info.uid, info.gid, info.mtime = node.mode, node.uid, node.gid, 0
                if node.kind == DIR:
                    info.type = tarfile.DIRTYPE
                    archive.addfile(info)
                elif node.kind == SYMLINK:
                    info.type = tarfile.SYMTYPE
                    info.linkname = node.target
                    archive.addfile(info)
                elif node.kind == FIFO:
                    info.type = tarfile.FIFOTYPE
                    archive.addfile(info)
                elif id(node) in first:
                    info.type = tarfile.LNKTYPE
                    info.linkname = first[id(node)]
                    archive.addfile(info)
                else:
                    first[id(node)] = info.name
                    info.size = len(node.data)
                    archive.addfile(info, io.BytesIO(node.data))
        return buffer.getvalue()

    def _launch(self, container: Container, stdin: bytes) -> HarnessCall:
        spec = container.spec
        call = HarnessCall(
            fs=container.fs,
            stdin=stdin,
            env={**container.image.env, **spec.env},
            argv=spec.argv if spec.entrypoint is None else (spec.entrypoint, *spec.argv),
        )
        with self._lock:
            container.status, container.exit_code, container.oom_killed = "running", None, False
            container.call = call
            container.finished = threading.Event()
        thread = threading.Thread(target=self._body, args=(container, call), daemon=True)
        thread.start()
        return call

    def _body(self, container: Container, call: HarnessCall) -> None:
        harness = container.image.harness
        try:
            code = harness(call) if harness is not None else 0
        except Exception as exc:  # a crashing harness is a failing process, not a test error
            call.stderr.write(f"fake harness raised {exc!r}\n".encode())
            code = HARNESS_CRASH_EXIT
        self._exit(container, call, code, call.oom_killed)

    def _exit(self, container: Container, call: HarnessCall, code: int, oom_killed: bool) -> None:
        with self._lock:
            if container.call is not call or container.finished.is_set():
                return
            container.status, container.exit_code, container.oom_killed = "exited", code, oom_killed
            container.finished.set()

    def start(self, cid: str) -> None:
        self._record("start", cid=cid)
        container = self._container(cid)
        if container.status == "running":
            return
        self._launch(container, b"")

    def run(
        self, cid: str, stdin: bytes, stdout_path: Path, stderr_path: Path, timeout_s: float
    ) -> RunResult:
        self._record(
            "run", cid=cid, stdin=stdin, stdout_path=stdout_path, stderr_path=stderr_path, timeout_s=timeout_s
        )
        container = self._container(cid)
        if container.status == "running":
            raise RuntimeFailure(f"container {cid} is already running")

        call = self._launch(container, stdin)
        finished = container.finished
        timed_out = not finished.wait(timeout_s)
        if timed_out:
            self.stop(cid)
        stdout_path.write_bytes(call.stdout.getvalue())
        stderr_path.write_bytes(call.stderr.getvalue())
        if timed_out:
            return RunResult(exit_code=None, timed_out=True)
        return RunResult(exit_code=container.exit_code, timed_out=False)

    def state(self, cid: str) -> ContainerState:
        self._record("state", cid=cid)
        container = self._container(cid)
        with self._lock:
            exit_code = container.exit_code if container.status == "exited" else None
            return ContainerState(status=container.status, exit_code=exit_code, oom_killed=container.oom_killed)

    def logs(self, cid: str, tail: int) -> str:
        self._record("logs", cid=cid, tail=tail)
        call = self._container(cid).call
        if call is None:
            return ""
        text = (call.stdout.getvalue() + call.stderr.getvalue()).decode(errors="replace")
        return "".join(text.splitlines(keepends=True)[-tail:])

    def stop(self, cid: str, grace: int = STOP_GRACE_S) -> None:
        self._record("stop", cid=cid, grace=grace)
        container = self._container(cid)
        call = container.call
        if container.status != "running" or call is None:
            return

        call.stopped.set()
        container.finished.wait(self._stop_wait_s)
        self._exit(container, call, KILLED_EXIT, False)

    def rm(self, cid: str) -> None:
        self._record("rm", cid=cid)
        with self._lock:
            container = self._containers.pop(cid, None)
        if container is None or container.call is None:
            return
        container.call.stopped.set()
        self._exit(container, container.call, KILLED_EXIT, False)

    @contextmanager
    def cancel_on(self, cancel: threading.Event) -> Iterator[None]:
        previous = self.cancel_event()
        self._scope.cancel = cancel
        try:
            yield
        finally:
            self._scope.cancel = previous

    def list(self, labels: Mapping[str, str]) -> list[str]:
        self._record("list", labels=dict(labels))
        with self._lock:
            containers = list(self._containers.values())
        return [
            container.id
            for container in reversed(containers)
            if all(container.spec.labels.get(key) == value for key, value in labels.items())
        ]
