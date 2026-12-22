"""Setup resolution and deterministic context digests."""

import hashlib
import io
import os
from pathlib import Path
import tarfile

import pytest

from kun import setups
from kun.core import InputError
from kun.environment import Environment
from kun.setups import context_tar, new_setup, resolve_guard, resolve_setup

DIGEST16 = 16


def _write(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)


def _make_context(root: Path, order: list[str]) -> Path:
    files = {
        "Dockerfile": (b"FROM scratch\nCOPY . /x\n", 0o644),
        "skills/a.md": (b"skill a\n", 0o600),
        "bin/entry.sh": (b"#!/bin/sh\necho hi\n", 0o755),
        ".dockerignore": (b"skills\n", 0o644),
    }
    for rel in order:
        data, mode = files[rel]
        _write(root / rel, data, mode)
    return root


ORDER = ["Dockerfile", "skills/a.md", "bin/entry.sh", ".dockerignore"]


def _digest(path: Path) -> str:
    return hashlib.sha256(context_tar(path)).hexdigest()


def test_user_setup_resolves_name_digest_and_tag(tmp_path):
    setups = tmp_path / "setups"
    context = _make_context(setups / "mine", ORDER)

    setup = resolve_setup("mine", setups)

    assert setup.name == "mine"
    assert setup.digest == _digest(context)
    assert setup.tag == f"kun-setup/mine:{setup.digest[:DIGEST16]}"


def test_stock_resolves_from_package_data(tmp_path):
    setup = resolve_setup("stock", tmp_path / "setups")

    assert setup.name == "stock"
    assert len(setup.digest) == 64
    assert setup.tag == f"kun-setup/stock:{setup.digest[:DIGEST16]}"
    assert "Dockerfile" in [entry.name for entry in setup.context.iterdir()]


def test_stock_resolves_without_a_user_setups_dir_on_disk(tmp_path):
    assert resolve_setup("stock", tmp_path / "absent").name == "stock"


def test_guard_context_digests_to_guard_tag():
    guard = resolve_guard()

    assert len(guard.digest) == 64
    assert guard.tag == f"kun-guard:{guard.digest[:DIGEST16]}"
    assert guard.digest == hashlib.sha256(context_tar(guard.context)).hexdigest()


def test_digest_ignores_mtime(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", ORDER)
    for path in second.rglob("*"):
        os.utime(path, (1_000_000, 1_000_000))

    assert _digest(first) == _digest(second)


def test_digest_ignores_creation_order(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", list(reversed(ORDER)))

    assert _digest(first) == _digest(second)


def test_digest_ignores_non_exec_mode_bits(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", ORDER)
    (second / "Dockerfile").chmod(0o600)
    (second / "bin" / "entry.sh").chmod(0o700)

    assert _digest(first) == _digest(second)


def test_tar_headers_carry_no_owner_or_time(tmp_path):
    context = _make_context(tmp_path / "a", ORDER)

    with tarfile.open(fileobj=io.BytesIO(context_tar(context))) as archive:
        members = archive.getmembers()

    assert [m.name for m in members] == sorted(m.name for m in members)
    assert ".dockerignore" in [m.name for m in members]
    for member in members:
        assert (member.uid, member.gid, member.uname, member.gname, member.mtime) == (0, 0, "", "", 0)
    modes = {m.name: m.mode for m in members}
    assert modes["Dockerfile"] == 0o644
    assert modes["skills/a.md"] == 0o644
    assert modes["bin/entry.sh"] == 0o755
    assert modes["bin"] == 0o755


@pytest.mark.skipif(os.geteuid() != 0, reason="chown needs root")
def test_digest_ignores_owner(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", ORDER)
    for path in [second, *second.rglob("*")]:
        os.chown(path, 12345, 12345)

    assert _digest(first) == _digest(second)


def test_exec_bit_flip_changes_digest(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", ORDER)
    (second / "Dockerfile").chmod(0o755)

    assert _digest(first) != _digest(second)


def test_content_change_changes_digest(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", ORDER)
    (second / "skills" / "a.md").write_bytes(b"skill b\n")

    assert _digest(first) != _digest(second)


def test_symlink_in_context_is_an_error(tmp_path):
    setups = tmp_path / "setups"
    context = _make_context(setups / "mine", ORDER)
    (context / "skills" / "link.md").symlink_to(context / "skills" / "a.md")

    with pytest.raises(InputError, match="symlink"):
        resolve_setup("mine", setups)


def test_symlinked_context_dir_is_an_error(tmp_path):
    real = _make_context(tmp_path / "real", ORDER)
    setups = tmp_path / "setups"
    setups.mkdir()
    (setups / "mine").symlink_to(real, target_is_directory=True)

    with pytest.raises(InputError, match="symlink"):
        resolve_setup("mine", setups)


def test_user_setup_named_stock_is_an_error(tmp_path):
    setups = tmp_path / "setups"
    _make_context(setups / "stock", ORDER)

    with pytest.raises(InputError, match="stock"):
        resolve_setup("stock", setups)


def test_missing_setup_is_an_error(tmp_path):
    setups = tmp_path / "setups"
    setups.mkdir()

    with pytest.raises(InputError, match="nope"):
        resolve_setup("nope", setups)


def test_setup_name_must_be_an_id(tmp_path):
    with pytest.raises(InputError):
        resolve_setup("../escape", tmp_path / "setups")


@pytest.mark.parametrize("name", ["MySetup", "a..b", "a-", "-a"])
def test_setup_name_must_be_a_docker_component(tmp_path, name):
    setups = tmp_path / "setups"
    _make_context(setups / name, ORDER)

    with pytest.raises(InputError, match="setup name"):
        resolve_setup(name, setups)


@pytest.mark.parametrize("name", ["my-setup", "a.b_c"])
def test_setup_valid_docker_component_names_resolve(tmp_path, name):
    setups = tmp_path / "setups"
    _make_context(setups / name, ORDER)

    assert resolve_setup(name, setups).name == name


# Pinned so a change in tar encoding can't silently rekey every cell.
GOLDEN_CONTEXT_DIGEST = "49e360f550cbb3f596f422706aedf9a96527412a1dd890f6b1a229e9d02873a3"


def test_fixed_context_digest_is_pinned(tmp_path):
    context = _make_context(tmp_path / "golden", ORDER)

    assert _digest(context) == GOLDEN_CONTEXT_DIGEST


def test_link_tar_keeps_symlinks_as_link_members(tmp_path):
    context = _make_context(tmp_path / "checks", ORDER)
    (context / "skills" / "link.md").symlink_to("a.md")
    (context / "linked-dir").symlink_to("skills", target_is_directory=True)

    with tarfile.open(fileobj=io.BytesIO(context_tar(context, symlinks=True))) as archive:
        members = {member.name: member for member in archive.getmembers()}

    link = members["skills/link.md"]
    assert link.issym() and link.linkname == "a.md"
    assert (link.uid, link.gid, link.uname, link.gname, link.mtime) == (0, 0, "", "", 0)
    assert members["linked-dir"].issym() and members["linked-dir"].linkname == "skills"
    assert not any(name.startswith("linked-dir/") for name in members)


def test_link_tar_digest_follows_link_target_text(tmp_path):
    first = _make_context(tmp_path / "a", ORDER)
    second = _make_context(tmp_path / "b", ORDER)
    (first / "link").symlink_to("Dockerfile")
    (second / "link").symlink_to(".dockerignore")

    assert context_tar(first, symlinks=True) != context_tar(second, symlinks=True)


def test_setup_context_tar_still_refuses_symlinks(tmp_path):
    context = _make_context(tmp_path / "ctx", ORDER)
    (context / "link").symlink_to("Dockerfile")

    with pytest.raises(InputError, match="symlink"):
        context_tar(context)


def test_new_setup_keeps_the_exec_bit_of_a_stock_file(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _make_context(data / "setups" / "stock", ORDER)
    monkeypatch.setattr(setups, "_data", lambda: data)

    dest = new_setup("mine", Environment.load(tmp_path / "config"))

    assert (dest / "bin" / "entry.sh").stat().st_mode & 0o777 == 0o755
    assert (dest / "Dockerfile").stat().st_mode & 0o111 == 0


def test_build_args_change_neither_the_digest_nor_the_context_sent_to_docker(tmp_path):
    from kun.runtime import Completed, DockerRuntime

    context = _make_context(tmp_path / "setups" / "mine", ORDER)
    sent: list[tuple[list[str], bytes]] = []

    def runner(argv, *, env, stdin=None, **kwargs):
        if argv[1] == "build":
            sent.append((list(argv), stdin))
            return Completed(0, b"", b"")
        return Completed(0, b'[{"Id": "sha256:x", "Config": {}}]', b"")

    setup = resolve_setup("mine", tmp_path / "setups")
    for uid in (1001, 2002):
        setups.build_image(DockerRuntime(runner=runner, host_env={}, uid=uid, gid=uid), setup, rebuild=True)

    (first, first_tar), (second, second_tar) = sent
    assert "UID=1001" in first and "UID=2002" in second
    assert first_tar == second_tar == context_tar(context)
    assert first[-2] == second[-2] == setup.tag
    assert resolve_setup("mine", tmp_path / "setups").digest == setup.digest == _digest(context)


def test_context_edited_after_resolution_is_not_built_under_the_old_tag(tmp_path):
    from kun.runtime import BuildError, Completed, DockerRuntime

    context = _make_context(tmp_path / "setups" / "mine", ORDER)
    builds: list[list[str]] = []

    def runner(argv, *, env, stdin=None, **kwargs):
        if argv[1] == "build":
            builds.append(list(argv))
            return Completed(0, b"", b"")
        return Completed(0, b'[{"Id": "sha256:x", "Config": {}}]', b"")

    setup = resolve_setup("mine", tmp_path / "setups")
    (context / "Dockerfile").write_bytes(b"FROM scratch\n")

    with pytest.raises(BuildError, match="changed"):
        setups.build_image(DockerRuntime(runner=runner, host_env={}, uid=1, gid=1), setup, rebuild=True)
    assert builds == []
