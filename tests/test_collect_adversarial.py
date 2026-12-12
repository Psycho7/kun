"""Adversarial tars for the copy-out reader: caps, sparse and PAX tricks, odd names, entry limits."""

from __future__ import annotations

import io
import tarfile

import pytest

from world_fixtures import _tar

from kun import collect
from kun.collect import CollectionError

BLOCK = 512
SIZE_FIELD = slice(124, 136)
CHKSUM_FIELD = slice(148, 156)


def _with_info(*infos: tuple[tarfile.TarInfo, bytes | None], fmt: int = tarfile.PAX_FORMAT) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=fmt) as tar:
        for info, data in infos:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return buffer.getvalue()


def _patch_size(data: bytes, field: bytes) -> bytes:
    """The first header's size field replaced, with its checksum recomputed."""
    header = bytearray(data[:BLOCK])
    header[SIZE_FIELD] = field
    header[CHKSUM_FIELD] = b" " * 8
    header[CHKSUM_FIELD] = b"%06o\0 " % sum(header)
    return bytes(header) + data[BLOCK:]


def _all_readers(data: bytes) -> list:
    """Every strict reader applied to ``data``; each returns or raises on its own."""
    return [lambda: collect.read_tar_files(data, cap=collect.OUTPUT_CAP)]


# --- sizes ------------------------------------------------------------------------------------


BASE256_MINUS_ONE = b"\xff" * 12


def test_negative_size_is_refused():
    """tarfile itself refuses a regular file with a negative size; Kun refuses any member."""
    file_data = _patch_size(_tar(("file", "a", b""), fmt=tarfile.USTAR_FORMAT), BASE256_MINUS_ONE)
    link_data = _patch_size(_tar(("symlink", "l", "t"), fmt=tarfile.USTAR_FORMAT), BASE256_MINUS_ONE)

    for reader in _all_readers(file_data):
        with pytest.raises(CollectionError):
            reader()
    for reader in _all_readers(link_data):
        with pytest.raises(CollectionError, match="negative size"):
            reader()


def test_gnu_sparse_member_is_refused():
    info = tarfile.TarInfo("sparse")
    info.type = tarfile.GNUTYPE_SPARSE
    data = _with_info((info, None), fmt=tarfile.GNU_FORMAT)

    for reader in _all_readers(data):
        with pytest.raises(CollectionError, match="sparse"):
            reader()


def test_pax_sparse_member_is_refused():
    info = tarfile.TarInfo("sparse")
    info.size = 5
    info.pax_headers = {"GNU.sparse.map": "0,5", "GNU.sparse.size": "5"}
    data = _with_info((info, b"12345"))

    for reader in _all_readers(data):
        with pytest.raises(CollectionError, match="sparse"):
            reader()


def test_pax_size_override_is_refused():
    info = tarfile.TarInfo("a")
    info.size = 3
    info.pax_headers = {"size": "3"}
    data = _with_info((info, b"abc"))

    for reader in _all_readers(data):
        with pytest.raises(CollectionError, match="size"):
            reader()


# --- names ------------------------------------------------------------------------------------


def test_gnu_long_names_are_read():
    name = "/".join(["d" * 100] * 3) + "/file.txt"
    data = _tar(("file", name, b"long"), fmt=tarfile.GNU_FORMAT)

    assert collect.read_tar_files(data, cap=1024).files == {name: b"long"}


def test_gnu_long_name_over_the_name_cap_is_refused():
    name = "/".join(["d" * 200] * 30)
    data = _tar(("file", name, b"x"), fmt=tarfile.GNU_FORMAT)

    for reader in _all_readers(data):
        with pytest.raises(CollectionError, match="name"):
            reader()


def test_component_over_name_max_is_refused():
    """A component past NAME_MAX would fail with ENAMETOOLONG on the host; it is refused first."""
    data = _tar(("file", "d/" + "n" * 256, b"x"))

    for reader in _all_readers(data):
        with pytest.raises(CollectionError, match="name"):
            reader()


def test_link_target_over_the_name_cap_is_refused():
    data = _tar(("symlink", "l", "t" * (collect.MAX_NAME_BYTES + 1)))

    with pytest.raises(CollectionError, match="name"):
        collect.read_tar_files(data, cap=1024)


def test_non_utf8_names_never_fail():
    name = "caf\udce9.txt"
    data = _tar(("file", "keep.txt", b"k\n"), ("file", name, b"bonjour\n"), ("symlink", "l\udcff", "t\udcfe"))

    result = collect.read_tar_files(data, cap=1024)

    assert name in result.files
    assert result.files["keep.txt"] == b"k\n"


def test_entry_count_cap(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(collect, "MAX_ENTRIES", 5)
    data = _tar(*[("file", f"f{i}", b"") for i in range(6)])

    for reader in _all_readers(data):
        with pytest.raises(CollectionError, match="entries"):
            reader()


def test_symlink_cycle_is_inert():
    data = _tar(("symlink", "a", "b"), ("symlink", "b", "a"), ("symlink", "c", "c"))

    result = collect.read_tar_files(data, cap=1024)

    assert result.files == {}
    assert {item.reason for item in result.skipped} == {"symlink"}


def test_stream_limit_leaves_room_for_tar_framing():
    assert collect.stream_limit(1000) == 1000 + collect.COPY_SLACK
    assert collect.COPY_SLACK >= collect.MAX_ENTRIES * 2 * BLOCK

