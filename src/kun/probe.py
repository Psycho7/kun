"""Image probe: the image user, home and harness version, plus the adapter's probe files.

Two containers per (image ID, adapter), both labelled ``kun.role=probe``, with no network and
no credentials, and always removed:

- a version container runs ``PROBE_SCRIPT`` under ``/bin/sh`` (assumed present in every image)
  and prints ``id -u``, ``id -g``, ``$HOME`` and the adapter's version output;
- a file container is created but never started; the adapter's probe paths are copied out
  and read host-side, so the image needs no python or other tooling.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import os
from pathlib import Path, PurePosixPath
import posixpath
import tempfile
import threading

from kun.adapters import Adapter, ProbeFacts
from kun.classify import ENVIRONMENT, HARNESS_MISSING, HARNESS_VERSION
from kun.collect import read_tar_files
from kun.core import MIB, tail
from kun.runtime import MEMORY_COPY_LIMIT, ContainerSpec, CopyOutTooLarge, NoSuchPath, Runtime

ROLE_LABEL = "kun.role"
ROLE_PROBE = "probe"
NETWORK_NONE = "none"
PROBE_TIMEOUT_S = 120
# Probe files are small config; anything bigger is not a settings file Kun should parse. Each
# copy is held in memory, so its stream is bounded by MEMORY_COPY_LIMIT.
PROBE_FILE_CAP = 16 * MIB
# POSIX sh: 127 when the command is not found.
EXIT_NOT_FOUND = 127
ROOT_UID = 0
# The first lines of the version container's stdout; the rest is the version output.
IDENTITY_LINES = 3
PROBE_SCRIPT = 'id -u && id -g && printf "%s\\n" "$HOME" && exec "$@"'
# Both probe containers name their entrypoint, so an image ENTRYPOINT never wraps the probe.
SHELL = "/bin/sh"



class ProbeError(Exception):
    """The image cannot run cells; ``failure_class`` is what each of its cells records."""

    def __init__(self, failure_class: str, message: str) -> None:
        super().__init__(message)
        self.failure_class = failure_class


@dataclass(frozen=True)
class ProbeResult:
    image_id: str
    uid: int
    gid: int
    home: str
    harness_version: str
    image_env: dict[str, str]
    facts: ProbeFacts


@dataclass(frozen=True)
class _Identity:
    uid: int
    gid: int
    home: str
    version: str


class Prober:
    """Probes each (image ID, adapter) once and caches the result or the failure in memory.
    Probes are serialized, so concurrent callers of one image share a single probe. The image user
    must be the host user (``host_uid``/``host_gid``, by default this process's), since run
    directories are bind-mounted."""

    def __init__(
        self,
        runtime: Runtime,
        labels: Mapping[str, str] | None = None,
        timeout_s: float = PROBE_TIMEOUT_S,
        host_uid: int | None = None,
        host_gid: int | None = None,
    ) -> None:
        self._runtime = runtime
        self._host_uid = os.getuid() if host_uid is None else host_uid
        self._host_gid = os.getgid() if host_gid is None else host_gid
        self._labels = {**(labels or {}), ROLE_LABEL: ROLE_PROBE}
        self._timeout_s = timeout_s
        self._cache: dict[tuple[str, str], ProbeResult | ProbeError] = {}
        self._lock = threading.Lock()

    def probe(self, image: str, adapter: Adapter) -> ProbeResult:
        info = self._runtime.inspect_image(image)
        key = (info.id, adapter.name)
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                try:
                    cached = self._probe(info.id, info.env, adapter)
                except ProbeError as exc:
                    cached = exc
                self._cache[key] = cached

        if isinstance(cached, ProbeError):
            raise cached
        return cached

    def _probe(self, image_id: str, image_env: dict[str, str], adapter: Adapter) -> ProbeResult:
        identity = self._identity(image_id, adapter)
        if identity.uid == ROOT_UID:
            raise ProbeError(
                ENVIRONMENT,
                f"image {image_id} runs as root (uid 0); the image user must be non-root",
            )

        if (identity.uid, identity.gid) != (self._host_uid, self._host_gid):
            raise ProbeError(
                ENVIRONMENT,
                f"image {image_id} runs as {identity.uid}:{identity.gid}; the image user must be "
                f"the host user {self._host_uid}:{self._host_gid}",
            )

        facts = self._facts(image_id, image_env, adapter, identity.home)
        return ProbeResult(
            image_id=image_id, uid=identity.uid, gid=identity.gid, home=identity.home,
            harness_version=identity.version, image_env=dict(image_env), facts=facts,
        )

    def _spec(self, image_id: str, argv: tuple[str, ...] = ()) -> ContainerSpec:
        return ContainerSpec(
            image=image_id, entrypoint=SHELL, argv=argv, labels=self._labels, network=NETWORK_NONE
        )

    def _identity(self, image_id: str, adapter: Adapter) -> _Identity:
        argv = ("-c", PROBE_SCRIPT, "sh", *adapter.version_command())
        cid = self._runtime.create(self._spec(image_id, argv))
        try:
            with tempfile.TemporaryDirectory(prefix="kun-probe-") as tmp:
                stdout_path, stderr_path = Path(tmp, "stdout"), Path(tmp, "stderr")
                result = self._runtime.run(cid, b"", stdout_path, stderr_path, self._timeout_s)
                stdout = stdout_path.read_bytes().decode(errors="replace")
                stderr = tail(stderr_path.read_bytes().decode(errors="replace"))
        finally:
            self._runtime.rm(cid)

        command = " ".join(adapter.version_command())
        if result.timed_out:
            raise ProbeError(HARNESS_VERSION, f"`{command}` timed out after {self._timeout_s} s")

        lines = stdout.splitlines()
        if len(lines) < IDENTITY_LINES or not (lines[0].isdigit() and lines[1].isdigit()):
            raise ProbeError(
                ENVIRONMENT, f"probe script failed in image {image_id} (exit {result.exit_code}): {stderr}"
            )
        if result.exit_code == EXIT_NOT_FOUND:
            raise ProbeError(HARNESS_MISSING, f"`{adapter.binary}` not found in image {image_id}: {stderr}")

        version = "\n".join(lines[IDENTITY_LINES:]).strip()
        if result.exit_code != 0 or not version:
            raise ProbeError(
                HARNESS_VERSION, f"`{command}` failed (exit {result.exit_code}): {stderr or 'no output'}"
            )

        return _Identity(uid=int(lines[0]), gid=int(lines[1]), home=lines[2], version=version)

    def _facts(
        self, image_id: str, image_env: Mapping[str, str], adapter: Adapter, home: str
    ) -> ProbeFacts:
        files: dict[str, bytes] = {}
        unreadable: set[str] = set()
        cid = self._runtime.create(self._spec(image_id))
        try:
            for path in adapter.probe_paths(home, image_env):
                try:
                    data = self._runtime.copy_out(cid, path, MEMORY_COPY_LIMIT)
                except NoSuchPath:
                    continue
                except CopyOutTooLarge as exc:
                    # Fail closed: config Kun cannot read might route auth.
                    raise ProbeError(
                        ENVIRONMENT,
                        f"probe path {path} in image {image_id} is over its copy limit of {MEMORY_COPY_LIMIT} bytes",
                    ) from exc

                # Members are named from the copied path's basename (docker cp semantics).
                parent = posixpath.dirname(path)
                tar_files = read_tar_files(data, PROBE_FILE_CAP)
                for name, content in tar_files.files.items():
                    files[posixpath.join(parent, name)] = content
                for skipped in tar_files.skipped:
                    unreadable.add(posixpath.normpath(posixpath.join(parent, skipped.name)))
        finally:
            self._runtime.rm(cid)

        facts = adapter.parse_probe(files, home, image_env)
        return _with_unreadable(adapter, facts, unreadable)


def _with_unreadable(adapter: Adapter, facts: ProbeFacts, unreadable: set[str]) -> ProbeFacts:
    """Count a link or other non-regular member as present: a login path as a login file, any
    other probe path as settings Kun cannot read (fail closed)."""
    if not unreadable:
        return facts

    login_roots = [PurePosixPath(adapter.container_path(path, facts)) for path in adapter.login_paths]
    login_files = set(facts.login_files)
    settings = set(facts.unreadable)
    for path in unreadable:
        if any(PurePosixPath(path).is_relative_to(root) for root in login_roots):
            login_files.add(path)
        else:
            settings.add(path)

    return replace(facts, login_files=tuple(sorted(login_files)), unreadable=tuple(sorted(settings)))
