"""Collection: the post-exit walk of a run's mounted directories, diff.patch, and the strict tar
reader for the few files still copied out of a container (probe files, write-back files).

The container has exited before any of this runs, so nothing races the walk. It uses lstat and
never follows a link. A tar from the container is untrusted: the reader follows no link, writes
nothing and reads file content in chunks.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import io
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import tempfile

from kun.core import MIB, tail
from kun.tars import BLOCK

OUTPUT_CAP = 64 * MIB
MAX_ENTRIES = 100_000
# PATH_MAX and NAME_MAX on Linux: a longer name could not be written on the host anyway.
MAX_NAME_BYTES = 4096
MAX_COMPONENT_BYTES = 255

# Tar framing on top of content: per member a 512-byte header and up to 511 bytes of padding.
COPY_SLACK = MAX_ENTRIES * 2 * BLOCK + MIB
_CHUNK = 64 * 1024
# diff.patch stops at DIFF_CAP bytes and then ends with the truncation marker.
DIFF_CAP = 32 * MIB
DIFF_TRUNCATED = "\n[kun: diff.patch truncated at {} bytes]\n"

_UNSAFE_NAME = "unsafe name"
_SETID = stat.S_ISUID | stat.S_ISGID
# git diff --no-index: exit 0 is no difference, 1 is a difference, anything else an error.
_GIT_CHANGED = 1
# The snapshot and workspace are compared through these links, so headers read a/<path>, b/<path>.
_OLD, _NEW = "a", "b"
_GLOB_SPECIALS = "\\*?["


class CollectionError(Exception):
    """A mounted directory or a tar from the container is unsafe, unreadable or over its cap; the
    run fails `collection`."""


@dataclass(frozen=True)
class Skipped:
    name: str
    reason: str


@dataclass(frozen=True)
class TarFiles:
    files: dict[str, bytes]
    skipped: tuple[Skipped, ...]


# --- the walk ---------------------------------------------------------------------------------


def _kind(mode: int) -> str:
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISFIFO(mode):
        return "fifo"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        return "device"
    return "unknown type"


def _fix_mode(path: Path, mode: int, wanted: int) -> None:
    """Add the owner bits ``wanted`` and clear setuid and setgid, only when that changes the mode.
    ``path`` was just lstat'ed as a file or directory, so chmod never follows a link."""
    fixed = (stat.S_IMODE(mode) | wanted) & ~_SETID
    if fixed != stat.S_IMODE(mode):
        os.chmod(path, fixed)


def _walk(root: Path) -> Iterator[tuple[str, Path, os.stat_result]]:
    """(name relative to ``root``, path, lstat) of everything under ``root``. Each directory is made
    owner-readable, -writable and -searchable before it is listed, so the walk, later copies and
    removal can all enter it."""
    info = os.lstat(root)
    if not stat.S_ISDIR(info.st_mode):
        raise CollectionError(f"{root.name} is a {_kind(info.st_mode)}, not a directory")

    pending: list[tuple[str, Path, os.stat_result]] = [("", root, info)]
    while pending:
        prefix, directory, info = pending.pop()
        _fix_mode(directory, info.st_mode, stat.S_IRWXU)
        with os.scandir(directory) as entries:
            found = sorted(entries, key=lambda entry: entry.name)
        for entry in found:
            name = f"{prefix}{entry.name}"
            entry_info = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(entry_info.st_mode):
                pending.append((f"{name}/", Path(entry.path), entry_info))
            yield name, Path(entry.path), entry_info


def _collect(root: Path, cap: int, what: str, bound: str, *, keep_links: bool) -> list[Skipped]:
    """Walk ``root``: keep directories, regular files and (with ``keep_links``) symlinks; remove
    and record anything else. Regular files become owner-readable and lose setuid and setgid.
    Their total size, each hard-linked inode counted once, over ``cap`` raises."""
    skipped: list[Skipped] = []
    seen: set[tuple[int, int]] = set()
    total = 0
    try:
        for name, path, info in _walk(root):
            mode = info.st_mode
            if stat.S_ISDIR(mode) or (keep_links and stat.S_ISLNK(mode)):
                continue
            if not stat.S_ISREG(mode):
                path.unlink()
                skipped.append(Skipped(name, _kind(mode)))
                continue
            _fix_mode(path, mode, stat.S_IRUSR)
            inode = (info.st_dev, info.st_ino)
            if inode not in seen:
                seen.add(inode)
                total += info.st_size
            if total > cap:
                raise CollectionError(f"{what} is over its {bound} of {cap} bytes")
    except OSError as exc:
        raise CollectionError(f"cannot walk the {what}: {exc}") from exc
    return skipped


def walk_output(root: Path, cap: int = OUTPUT_CAP) -> list[Skipped]:
    """The output or a session directory after the run: regular files and directories are kept;
    links, fifos, sockets and devices are removed and returned. Over ``cap`` bytes raises."""
    return _collect(root, cap, root.name, "cap", keep_links=False)


def walk_workspace(root: Path, limit: int) -> list[Skipped]:
    """The workspace after the run: symlinks stay as inert links; fifos, sockets and devices are
    removed and returned. Over ``limit`` bytes (limits.workspace) raises."""
    return _collect(root, limit, "workspace", "limit", keep_links=True)


def remove_tree(path: Path) -> None:
    """Remove a run's directory tree, entering directories the agent made unreadable or
    unwritable (mode 0000 included, the root too)."""
    if not os.path.lexists(path):
        return
    if stat.S_ISDIR(os.lstat(path).st_mode):
        _open_dirs(path)
    shutil.rmtree(path)


def _open_dirs(root: Path) -> None:
    """Every directory under ``root`` (and ``root``) made 0700, top down, so rmtree can scan and
    empty it. Links are never followed."""
    pending = [os.fspath(root)]
    while pending:
        directory = pending.pop()
        os.chmod(directory, stat.S_IRWXU)
        with os.scandir(directory) as entries:
            pending.extend(entry.path for entry in entries if entry.is_dir(follow_symlinks=False))


# --- diff.patch -------------------------------------------------------------------------------


def _exclude(name: str) -> list[str]:
    """Pathspecs that drop ``name`` and everything under it at any depth."""
    literal = "".join(f"\\{char}" if char in _GLOB_SPECIALS else char for char in name)
    return [f":(exclude,glob)**/{literal}", f":(exclude,glob)**/{literal}/**"]


def diff_patch(snapshot: Path, workspace: Path, ignore: Iterable[str]) -> str:
    """``git diff --no-index`` of the workspace against its snapshot, headers relative to the
    workspace root (``a/<path>``, ``b/<path>``), ``ignore`` paths left out at any depth.

    System and user git config, attribute files and the tree's own .gitattributes play no part:
    git runs outside any repository with an empty home and no global config. Past DIFF_CAP bytes
    the patch is cut and ends with DIFF_TRUNCATED. Bytes that aren't UTF-8 become U+FFFD.
    """
    with tempfile.TemporaryDirectory(prefix="kun-diff-") as tmp:
        os.symlink(snapshot.absolute(), os.path.join(tmp, _OLD))
        os.symlink(workspace.absolute(), os.path.join(tmp, _NEW))
        env = {
            "PATH": os.environ.get("PATH", os.defpath), "HOME": tmp, "XDG_CONFIG_HOME": tmp,
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CEILING_DIRECTORIES": os.path.dirname(tmp), "LC_ALL": "C",
        }
        # The trailing slashes make git follow the two links; inside them it never follows one.
        argv = [
            "git", "diff", "--no-index", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
            "--src-prefix=", "--dst-prefix=", f"{_OLD}/", f"{_NEW}/", "--",
            *(spec for name in ignore for spec in _exclude(name)),
        ]
        data, returncode, errors = _bounded_output(argv, env, tmp)

    if returncode is None:
        return data[:DIFF_CAP].decode("utf-8", "replace") + DIFF_TRUNCATED.format(DIFF_CAP)
    # git reports some errors (a side it cannot access) as exit 1 with nothing on stdout.
    if returncode not in (0, _GIT_CHANGED) or (returncode == _GIT_CHANGED and not data):
        raise CollectionError(f"git diff failed with exit {returncode}: {tail(errors)}")
    return data.decode("utf-8", "replace")


def _bounded_output(argv: list[str], env: dict[str, str], cwd: str) -> tuple[bytes, int | None, str]:
    """stdout up to one byte past DIFF_CAP, the exit status (None when the cap cut the process
    off) and stderr."""
    try:
        with tempfile.TemporaryFile() as errors:
            # Its own session, so a terminal Ctrl-C does not kill git mid-collection.
            proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                start_new_session=True,
            )
            assert proc.stdout is not None
            with proc.stdout:
                data = proc.stdout.read(DIFF_CAP + 1)
                if len(data) > DIFF_CAP:
                    proc.kill()
            returncode = proc.wait()
            errors.seek(0)
            message = errors.read().decode(errors="replace")
    except OSError as exc:
        raise CollectionError(f"cannot run git diff: {exc}") from exc
    return data, None if len(data) > DIFF_CAP else returncode, message


# --- tars copied out of a container -----------------------------------------------------------


def stream_limit(cap: int) -> int:
    """Bytes a copy-out stream may reach for ``cap`` bytes of content before it is killed."""
    return cap + COPY_SLACK


@contextmanager
def _open(data: bytes) -> Iterator[tarfile.TarFile]:
    with io.BytesIO(data) as raw:
        try:
            tar = tarfile.open(fileobj=raw, mode="r:")
        except (tarfile.TarError, ValueError) as exc:
            raise CollectionError(f"unreadable tar: {exc}") from exc
        with tar:
            yield tar


def _normalize(name: str) -> str | None:
    """The member's name relative to the tar root, or None for an absolute or `..` name.

    `./a//b/` -> `a/b`; the root itself (`.` or `./`) -> "".
    """
    if name.startswith("/"):
        return None
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        return None
    return "/".join(parts)


def _member_kind(member: tarfile.TarInfo) -> str:
    if member.isreg():
        return "file"
    if member.isdir():
        return "dir"
    if member.issym():
        return "symlink"
    if member.islnk():
        return "hardlink"
    if member.ischr() or member.isblk():
        return "device"
    if member.isfifo():
        return "fifo"
    return "unknown type"


def _check_name(name: str, what: str) -> None:
    raw = name.encode("utf-8", "surrogateescape")
    if len(raw) > MAX_NAME_BYTES:
        raise CollectionError(f"tar {what} is over the name cap of {MAX_NAME_BYTES} bytes: {name[:80]!r}...")


def _check_header(member: tarfile.TarInfo) -> None:
    """Refuse what tarfile would accept but Kun does not read: odd sizes, sparse files, long names."""
    if member.size < 0:
        raise CollectionError(f"tar member {member.name!r} has a negative size")
    if member.issparse() or any(key.startswith("GNU.sparse.") for key in member.pax_headers):
        raise CollectionError(f"tar member {member.name!r} is a sparse file")
    if "size" in member.pax_headers:
        raise CollectionError(f"tar member {member.name!r} has a PAX size override")

    _check_name(member.name, "member name")
    components = member.name.encode("utf-8", "surrogateescape").split(b"/")
    if any(len(component) > MAX_COMPONENT_BYTES for component in components):
        raise CollectionError(
            f"tar member {member.name[:80]!r} has a name component over {MAX_COMPONENT_BYTES} bytes"
        )
    if member.linkname:
        _check_name(member.linkname, "link target")


def _members(tar: tarfile.TarFile) -> Iterator[tuple[tarfile.TarInfo, str | None, str]]:
    """Yield (member, normalized name or None when unsafe, kind) for every member."""
    try:
        for count, member in enumerate(tar, 1):
            if count > MAX_ENTRIES:
                raise CollectionError(f"tar has more than {MAX_ENTRIES} entries")
            _check_header(member)
            yield member, _normalize(member.name), _member_kind(member)
    except (tarfile.TarError, ValueError) as exc:
        raise CollectionError(f"unreadable tar: {exc}") from exc


def _read(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    """A regular member's content, read in chunks. Links never reach tarfile's own resolution,
    which recurses on a cycle."""
    buffer = io.BytesIO()
    try:
        handle = tar.extractfile(member)
        if handle is None:
            raise CollectionError(f"cannot read tar member {member.name!r}")
        while chunk := handle.read(_CHUNK):
            buffer.write(chunk)
    except (tarfile.TarError, KeyError, ValueError) as exc:
        raise CollectionError(f"cannot read tar member {member.name!r}: {exc}") from exc
    return buffer.getvalue()


def read_tar_files(data: bytes, cap: int) -> TarFiles:
    """Regular files from a copy-out tar (probe paths, write-back files), keyed by normalized name.
    Links, devices, fifos, unsafe names and repeated names are skipped and returned. The size cap
    is checked over all kept files before any is read, so nothing is dropped to fit."""
    kept: dict[str, tarfile.TarInfo] = {}
    skipped: list[Skipped] = []
    with _open(data) as tar:
        for member, name, kind in _members(tar):
            if kind == "dir":
                continue
            if not name:
                skipped.append(Skipped(member.name, _UNSAFE_NAME))
            elif kind != "file":
                skipped.append(Skipped(name, kind))
            elif name in kept:
                skipped.append(Skipped(name, "duplicate"))
            else:
                kept[name] = member

        total = sum(member.size for member in kept.values())
        if total > cap:
            raise CollectionError(f"tar content is {total} bytes, over the cap of {cap} bytes")
        files = {name: _read(tar, member) for name, member in kept.items()}
    return TarFiles(files=files, skipped=tuple(skipped))
