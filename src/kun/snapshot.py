"""Task snapshots: the commit tree as a directory, cached as results/snapshots/<sha>/, and the
per-run copies made from snapshots and workspaces.

The tree is read straight from git objects (ls-tree + cat-file), never from ``git archive``,
which would apply the tree's export-ignore and export-subst attributes. It carries no .git at
any depth.
"""

from __future__ import annotations

from collections.abc import Callable
from fnmatch import fnmatchcase
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile

from kun.store import SNAPSHOTS

# Agent-instruction paths dropped at any depth; a dropped directory takes its subtree.
INSTRUCTION_PATTERNS = ("AGENTS*.md", "CLAUDE.md", ".claude", ".codex", ".agents", ".junie", ".mcp.json")

# git tree entry modes.
MODE_TREE = "040000"
MODE_EXECUTABLE = "100755"
MODE_SYMLINK = "120000"
MODE_GITLINK = "160000"

PARTIAL_SUFFIX = ".partial"
GIT_DIR = ".git"
# The greenfield workspace, next to the <sha> directories.
GREENFIELD = "empty"
DIR_MODE = 0o755
FILE_MODE = 0o644
EXEC_MODE = 0o755
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW


class SnapshotError(Exception):
    """A task's snapshot could not be built (missing commit or objects, or git failed)."""


def _git(repo: Path, args: list[str], stdin: bytes = b"") -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], input=stdin, capture_output=True, check=False
        )
    except OSError as exc:
        raise SnapshotError(f"could not run git: {exc}") from exc

    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        raise SnapshotError(f"git {args[0]} failed in {repo}: {detail}")

    return result.stdout


def dropped(path: str) -> bool:
    """Whether ``path`` (relative, "/"-separated) is or lies under an instruction path. Snapshots
    and the juror's /workspace share this matcher."""
    return any(fnmatchcase(part, pattern) for part in path.split("/") for pattern in INSTRUCTION_PATTERNS)


def _entries(repo: Path, sha: str) -> list[tuple[str, str, str]]:
    """(mode, oid, path) for every kept tree entry, trees included, sorted by path."""
    try:
        _git(repo, ["cat-file", "-e", f"{sha}^{{commit}}"])
    except SnapshotError as exc:
        raise SnapshotError(f"commit {sha} not found in {repo}") from exc

    listing = _git(repo, ["ls-tree", "-r", "-t", "-z", "--full-tree", sha])
    entries = []
    for record in listing.split(b"\0"):
        if not record:
            continue
        meta, raw_path = record.split(b"\t", 1)
        mode, _, oid = meta.decode().split(" ")
        path = os.fsdecode(raw_path)
        # git refuses .git entries, but a crafted tree can still hold them.
        if GIT_DIR in path.split("/"):
            continue
        if not dropped(path):
            entries.append((mode, oid, path))

    return sorted(entries, key=lambda entry: entry[2])


def _blobs(repo: Path, oids: list[str]) -> dict[str, bytes]:
    """Read every blob in one ``git cat-file --batch`` call."""
    if not oids:
        return {}

    output = _git(repo, ["cat-file", "--batch"], "".join(f"{oid}\n" for oid in oids).encode())
    blobs: dict[str, bytes] = {}
    offset = 0
    for oid in oids:
        end = output.index(b"\n", offset)
        header = output[offset:end].decode().split(" ")
        if len(header) != 3:
            raise SnapshotError(f"object {oid} missing from repository {repo}")
        size = int(header[2])
        start = end + 1
        blobs[oid] = output[start : start + size]
        # Each object's content is followed by a newline.
        offset = start + size + 1

    return blobs


def build_snapshot(repo: Path, sha: str, dest: Path) -> None:
    """Commit ``sha`` of ``repo`` written out as the new directory ``dest``, instruction paths
    dropped. Files get 0644 or 0755 from their git mode, symlinks stay symlinks, submodules
    become empty directories."""
    entries = _entries(repo, sha)
    blob_oids = sorted({oid for mode, oid, _ in entries if mode not in (MODE_TREE, MODE_GITLINK)})
    blobs = _blobs(repo, blob_oids)

    try:
        _write_tree(dest, sha, entries, blobs)
    except OSError as exc:
        raise SnapshotError(f"cannot write the snapshot of {sha}: {exc}") from exc


def _write_tree(dest: Path, sha: str, entries: list[tuple[str, str, str]], blobs: dict[str, bytes]) -> None:
    os.mkdir(dest, DIR_MODE)
    for mode, oid, path in entries:
        parts = path.split("/")
        if "." in parts or ".." in parts or "" in parts:
            raise SnapshotError(f"commit {sha} holds an unsafe path {path!r}")
        target = dest / path
        # A crafted tree could put an entry under a symlink it also holds; never write through one.
        if any((dest / parent).is_symlink() for parent in list(Path(path).parents)[:-1]):
            raise SnapshotError(f"commit {sha} holds {path!r} under a symlink")
        if mode in (MODE_TREE, MODE_GITLINK):
            os.mkdir(target, DIR_MODE)
            os.chmod(target, DIR_MODE)
        elif mode == MODE_SYMLINK:
            os.symlink(os.fsdecode(blobs[oid]), target)
        else:
            file_mode = EXEC_MODE if mode == MODE_EXECUTABLE else FILE_MODE
            fd = os.open(target, _CREATE, file_mode)
            with os.fdopen(fd, "wb") as handle:
                handle.write(blobs[oid])
                os.fchmod(handle.fileno(), file_mode)
    os.chmod(dest, DIR_MODE)


def load_snapshot(results: Path, repo: Path | None, sha: str | None) -> Path:
    """The task's snapshot directory: empty for greenfield, else built once and reused.

    A build goes into a unique temp directory beside the cache and is then renamed into place,
    so a reader never sees a partial snapshot and concurrent builders never share one."""
    snapshots = results / SNAPSHOTS
    if repo is None or sha is None:
        greenfield = snapshots / GREENFIELD
        greenfield.mkdir(parents=True, exist_ok=True)
        return greenfield

    cached = snapshots / sha
    if cached.is_dir():
        return cached

    snapshots.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{sha}.", suffix=PARTIAL_SUFFIX, dir=snapshots))
    try:
        built = staging / sha
        build_snapshot(repo, sha, built)
        try:
            built.rename(cached)
        except OSError:
            # Another builder renamed its copy first.
            if not cached.is_dir():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return cached


def copy_tree(source: Path, dest: Path, drop: Callable[[str], bool] | None = None) -> None:
    """``source`` copied to the new directory ``dest``: symlinks stay links (never followed), hard
    links stay linked, files keep their permission bits. Paths ``drop`` matches (relative,
    "/"-separated) are left out with their subtrees. Anything else (a fifo, say) is skipped."""
    os.mkdir(dest, DIR_MODE)
    copied: dict[tuple[int, int], Path] = {}
    pending = [("", source, dest)]
    while pending:
        prefix, src_dir, dest_dir = pending.pop()
        with os.scandir(src_dir) as entries:
            found = sorted(entries, key=lambda entry: entry.name)
        for entry in found:
            name = f"{prefix}{entry.name}"
            if drop is not None and drop(name):
                continue
            info = entry.stat(follow_symlinks=False)
            target = dest_dir / entry.name
            if stat.S_ISDIR(info.st_mode):
                os.mkdir(target, DIR_MODE)
                pending.append((f"{name}/", Path(entry.path), target))
            elif stat.S_ISLNK(info.st_mode):
                os.symlink(os.readlink(entry.path), target)
            elif stat.S_ISREG(info.st_mode):
                inode = (info.st_dev, info.st_ino)
                if inode in copied:
                    os.link(copied[inode], target)
                    continue
                shutil.copyfile(entry.path, target, follow_symlinks=False)
                os.chmod(target, stat.S_IMODE(info.st_mode))
                copied[inode] = target
        os.chmod(dest_dir, stat.S_IMODE(os.lstat(src_dir).st_mode))
