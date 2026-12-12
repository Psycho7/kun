"""Deterministic tar primitives: PAX format, zero mtime and owners, fixed member modes.

Digests (setup contexts, checks/, /kun/input, snapshots) hash these bytes, so changing any
value here rekeys cells and retags images.
"""

from __future__ import annotations

from collections.abc import Iterable
import io
import stat
import tarfile

FORMAT = tarfile.PAX_FORMAT
# A tar is a sequence of 512-byte blocks.
BLOCK = 512
FILE_MODE = 0o644
EXEC_MODE = 0o755
DIR_MODE = 0o755
LINK_MODE = 0o777
EXEC_BITS = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH


def member(name: str, kind: bytes = tarfile.REGTYPE, mode: int = FILE_MODE) -> tarfile.TarInfo:
    """A member header with zero mtime and owners."""
    info = tarfile.TarInfo(name)
    info.type = kind
    info.mode = mode
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def pack(members: Iterable[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    """The tar of ``members`` in order; a member with data gets its size from it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=FORMAT) as archive:
        for info, data in members:
            if data is None:
                archive.addfile(info)
                continue
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()
