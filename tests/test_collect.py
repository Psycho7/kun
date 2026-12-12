"""Collection: the post-exit lstat walk of mounted dirs, diff.patch from git, probe-file tars."""

import os
from pathlib import Path
import stat

import pytest

from world_fixtures import _tar

from kun import collect
from kun.collect import CollectionError, Skipped


def _tree(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    root.mkdir(parents=True, exist_ok=True)
    return root


# --- output and session walk ------------------------------------------------------------------


def test_output_walk_keeps_files_and_dirs(tmp_path: Path):
    out = _tree(tmp_path / "output", {"DESIGN.md": b"# hi\n", "sub/a.txt": b"a"})
    (out / "empty").mkdir()

    assert collect.walk_output(out) == []
    assert (out / "DESIGN.md").read_bytes() == b"# hi\n"
    assert (out / "sub" / "a.txt").is_file() and (out / "empty").is_dir()


def test_output_walk_removes_a_fifo_and_a_symlink_and_records_them(tmp_path: Path):
    out = _tree(tmp_path / "output", {"keep.md": b"k"})
    os.mkfifo(out / "pipe")
    (out / "sub").mkdir()
    (out / "sub" / "link").symlink_to("/etc/passwd")

    skipped = collect.walk_output(out)

    assert sorted(skipped, key=lambda s: s.name) == [Skipped("pipe", "fifo"), Skipped("sub/link", "symlink")]
    assert not os.path.lexists(out / "pipe") and not os.path.lexists(out / "sub" / "link")
    assert (out / "keep.md").is_file()


def test_output_walk_never_follows_a_symlinked_dir(tmp_path: Path):
    outside = _tree(tmp_path / "outside", {"secret": b"s"})
    out = _tree(tmp_path / "output", {})
    (out / "escape").symlink_to(outside)

    collect.walk_output(out)

    assert (outside / "secret").read_bytes() == b"s"


def test_output_cap_is_64_mib():
    assert collect.OUTPUT_CAP == 64 * 1024 * 1024


def test_output_walk_over_its_cap_fails_collection(tmp_path: Path):
    out = _tree(tmp_path / "output", {"a": b"x" * 600, "b/c": b"y" * 600})

    with pytest.raises(CollectionError, match="cap"):
        collect.walk_output(out, cap=1000)


def test_output_walk_over_the_64_mib_cap_fails_collection(tmp_path: Path):
    out = _tree(tmp_path / "output", {})
    with (out / "big").open("wb") as handle:
        handle.truncate(collect.OUTPUT_CAP + 1)

    with pytest.raises(CollectionError, match="cap"):
        collect.walk_output(out)


def test_output_walk_opens_an_unreadable_dir(tmp_path: Path):
    out = _tree(tmp_path / "output", {"locked/a.md": b"a"})
    (out / "locked").chmod(0)

    assert collect.walk_output(out) == []
    assert (out / "locked" / "a.md").read_bytes() == b"a"


# --- workspace walk ---------------------------------------------------------------------------


def test_workspace_walk_removes_a_fifo_and_records_it(tmp_path: Path):
    ws = _tree(tmp_path / "workspace", {"a.txt": b"a"})
    os.mkfifo(ws / "pipe")

    skipped = collect.walk_workspace(ws, limit=1000)

    assert skipped == [Skipped("pipe", "fifo")]
    assert not os.path.lexists(ws / "pipe")


def test_workspace_walk_keeps_a_symlink_as_a_link_without_following_it(tmp_path: Path):
    outside = _tree(tmp_path / "outside", {"big": b"x" * 5000})
    ws = _tree(tmp_path / "workspace", {"a.txt": b"a"})
    (ws / "to-outside").symlink_to(outside)
    (ws / "dangling").symlink_to("/kun/checks/run")

    assert collect.walk_workspace(ws, limit=1000) == []

    assert os.readlink(ws / "to-outside") == str(outside)
    assert os.readlink(ws / "dangling") == "/kun/checks/run"


def test_workspace_walk_clears_setuid_and_setgid(tmp_path: Path):
    ws = _tree(tmp_path / "workspace", {"tool": b"#!/bin/sh\n", "d/x": b"x"})
    (ws / "tool").chmod(0o4755)
    (ws / "d").chmod(0o2755)

    collect.walk_workspace(ws, limit=1000)

    assert stat.S_IMODE((ws / "tool").stat().st_mode) == 0o755
    assert not (ws / "d").stat().st_mode & (stat.S_ISUID | stat.S_ISGID)


def test_workspace_walk_makes_dirs_owner_writable(tmp_path: Path):
    ws = _tree(tmp_path / "workspace", {"ro/a": b"a"})
    (ws / "ro").chmod(0o555)

    collect.walk_workspace(ws, limit=1000)

    assert (ws / "ro").stat().st_mode & stat.S_IWUSR


def test_workspace_walk_over_its_limit_fails_collection(tmp_path: Path):
    ws = _tree(tmp_path / "workspace", {"a": b"x" * 600, "deep/b": b"y" * 600})

    with pytest.raises(CollectionError, match="limit"):
        collect.walk_workspace(ws, limit=1000)


def test_workspace_walk_counts_hard_links_once(tmp_path: Path):
    ws = _tree(tmp_path / "workspace", {"a": b"x" * 600})
    for name in ("b", "c", "d"):
        os.link(ws / "a", ws / name)

    assert collect.walk_workspace(ws, limit=1000) == []


# --- remove_tree ------------------------------------------------------------------------------


def test_remove_tree_removes_a_nested_0000_dir_holding_a_file(tmp_path: Path):
    root = _tree(tmp_path / "run", {"a/b/locked/secret.txt": b"s", "a/keep.txt": b"k"})
    (root / "a" / "b" / "locked").chmod(0)

    collect.remove_tree(root)

    assert not os.path.lexists(root)


def test_remove_tree_removes_a_0000_root(tmp_path: Path):
    root = _tree(tmp_path / "run", {"sub/file.txt": b"f"})
    (root / "sub").chmod(0)
    root.chmod(0)

    collect.remove_tree(root)

    assert not os.path.lexists(root)


# --- diff.patch -------------------------------------------------------------------------------


IGNORE = ("node_modules", "__pycache__")


def _pair(tmp_path: Path, old: dict[str, bytes], new: dict[str, bytes]) -> tuple[Path, Path]:
    return _tree(tmp_path / "snapshot", old), _tree(tmp_path / "workspace", new)


def test_diff_unchanged_is_empty(tmp_path: Path):
    snap, work = _pair(tmp_path, {"a.txt": b"one\n"}, {"a.txt": b"one\n"})
    (snap / "d").mkdir()
    (work / "new-empty-dir").mkdir()

    diff = collect.diff_patch(snap, work, IGNORE)

    assert diff == ""
    assert not diff


def test_diff_lists_modification_addition_and_deletion_with_workspace_relative_headers(tmp_path: Path):
    snap, work = _pair(
        tmp_path, {"a.txt": b"one\ntwo\n", "gone.txt": b"bye\n"}, {"a.txt": b"one\nTWO\n", "sub/new.txt": b"hi\n"}
    )

    diff = collect.diff_patch(snap, work, IGNORE)

    assert "--- a/a.txt\n+++ b/a.txt\n" in diff and "-two\n+TWO\n" in diff
    assert "--- a/gone.txt\n+++ /dev/null\n" in diff and "deleted file mode" in diff
    assert "--- /dev/null\n+++ b/sub/new.txt\n" in diff
    assert str(tmp_path) not in diff
    assert diff


def test_diff_skips_ignore_paths_at_any_depth(tmp_path: Path):
    snap, work = _pair(
        tmp_path,
        {"a.txt": b"same\n", "pkg/node_modules/old.js": b"x\n"},
        {"a.txt": b"same\n", "node_modules/lib/index.js": b"y\n", "src/__pycache__/m.pyc": b"\x00\x01"},
    )

    diff = collect.diff_patch(snap, work, IGNORE)

    assert diff == ""
    assert not diff


def test_diff_shows_symlinks_as_links_and_binaries_as_binary(tmp_path: Path):
    snap, work = _pair(tmp_path, {"img.bin": b"\x00\x01"}, {"img.bin": b"\x00\x02"})
    (work / "link").symlink_to("../outside")

    diff = collect.diff_patch(snap, work, ())

    assert "Binary files a/img.bin and b/img.bin differ" in diff
    assert "new file mode 120000" in diff and "+../outside" in diff


def test_diff_ignores_an_in_tree_gitattributes(tmp_path: Path):
    snap, work = _pair(tmp_path, {"m.c": b"int a;\n"}, {"m.c": b"int b;\n", ".gitattributes": b"* binary\n"})

    diff = collect.diff_patch(snap, work, ())

    assert "-int a;\n+int b;\n" in diff
    assert "Binary files" not in diff


def test_diff_ignores_global_and_user_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    (home / ".config" / "git").mkdir(parents=True)
    (home / ".gitconfig").write_text("[diff]\n\tnoprefix = true\n\trenames = copies\n[color]\n\tdiff = always\n")
    (home / ".config" / "git" / "attributes").write_text("* binary\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    snap, work = _pair(tmp_path, {"old.txt": b"same text\n" * 5}, {"new.txt": b"same text\n" * 5})

    diff = collect.diff_patch(snap, work, ())

    assert "\x1b[" not in diff
    assert "--- a/old.txt\n+++ /dev/null\n" in diff
    assert "--- /dev/null\n+++ b/new.txt\n" in diff
    assert "+same text\n" in diff


def test_diff_ends_with_the_truncation_marker_past_its_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(collect, "DIFF_CAP", 2000)
    snap, work = _pair(tmp_path, {}, {"big.txt": b"line\n" * 5000})

    diff = collect.diff_patch(snap, work, ())

    marker = collect.DIFF_TRUNCATED.format(2000)
    assert diff.endswith(marker)
    assert len(diff.encode()) <= 2000 + len(marker)
    assert diff


def test_diff_cap_is_32_mib():
    assert collect.DIFF_CAP == 32 * 1024 * 1024


def test_diff_under_its_cap_has_no_marker(tmp_path: Path):
    snap, work = _pair(tmp_path, {}, {"a.txt": b"line\n"})

    assert "truncated" not in collect.diff_patch(snap, work, ())


def test_diff_failure_is_a_collection_error(tmp_path: Path):
    snap = _tree(tmp_path / "snapshot", {})

    with pytest.raises(CollectionError):
        collect.diff_patch(snap, tmp_path / "missing", ())


def test_diff_git_runs_in_its_own_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # A terminal Ctrl-C signals the foreground process group; git must not die with Kun.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sid_file = tmp_path / "sid"
    fake_git = bin_dir / "git"
    fake_git.write_text(f"#!/bin/sh\nps -o sid= -p $$ > {sid_file}\n")
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    snap, work = _pair(tmp_path, {}, {})

    collect.diff_patch(snap, work, ())

    assert int(sid_file.read_text()) != os.getsid(0)


# --- probe and write-back tars ----------------------------------------------------------------


def test_read_tar_files_returns_regular_files_only():
    data = _tar(
        ("dir", "home", None),
        ("file", "home/.claude/settings.json", b"{}"),
        ("file", "./etc/x.json", b"1"),
        ("symlink", "home/.claude/.credentials.json", "/elsewhere"),
        ("hardlink", "home/h", "home/.claude/settings.json"),
        ("fifo", "pipe", None),
        ("file", "../escape", b"no"),
        ("file", "/abs", b"no"),
    )

    result = collect.read_tar_files(data, cap=1024)

    assert result.files == {"home/.claude/settings.json": b"{}", "etc/x.json": b"1"}
    assert {s.name: s.reason for s in result.skipped} == {
        "home/.claude/.credentials.json": "symlink",
        "home/h": "hardlink",
        "pipe": "fifo",
        "../escape": "unsafe name",
        "/abs": "unsafe name",
    }


def test_read_tar_files_over_cap_raises():
    with pytest.raises(CollectionError, match="cap"):
        collect.read_tar_files(_tar(("file", "a", b"x" * 20), ("file", "b", b"y" * 20)), cap=30)


def test_read_tar_files_corrupt_tar_raises():
    with pytest.raises(CollectionError):
        collect.read_tar_files(b"junk" * 300, cap=10_000)
