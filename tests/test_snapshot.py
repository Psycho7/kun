import os
from pathlib import Path
import stat
import subprocess

import pytest

from kun.snapshot import SnapshotError, build_snapshot, copy_tree, dropped, load_snapshot

MISSING_SHA = "0" * 40
SUBMODULE_SHA = "1234567890abcdef1234567890abcdef12345678"
GIT_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}

DROPPED = [
    "CLAUDE.md",
    "AGENTS.md",
    "AGENTS.override.md",
    ".mcp.json",
    ".claude/settings.json",
    ".codex/config.toml",
    ".agents/a.md",
    ".junie/guidelines.md",
    "sub/CLAUDE.md",
    "sub/AGENTS-extra.md",
    "sub/deep/er/CLAUDE.md",
    "sub/deep/.claude/commands/x.md",
    "sub/deep/.mcp.json",
    "only/CLAUDE.md",
]
KEPT = {
    "README.md": b"hello\n",
    "notes/CLAUDE.md.txt": b"not an instruction file\n",
    "sub/deep/code.py": b"print(1)\n",
    "ignored.txt": b"export-ignore must not apply\n",
    "subst.txt": b"$Format:%H$\n",
    ".gitattributes": b"ignored.txt export-ignore\nsubst.txt export-subst\n",
}
EXECUTABLE = "bin/run.sh"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=GIT_ENV
    )
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "--quiet")
    for name, data in KEPT.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name in DROPPED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("instructions\n")
    script = root / EXECUTABLE
    script.parent.mkdir()
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    (root / "link").symlink_to("README.md")
    _git(root, "add", "-A")
    _git(root, "update-index", "--add", "--cacheinfo", f"160000,{SUBMODULE_SHA},vendor/lib")
    _git(root, "commit", "--quiet", "-m", "fixture")
    return root, _git(root, "rev-parse", "HEAD")


def _names(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*")}


def _built(repo: tuple[Path, str], tmp_path: Path) -> Path:
    dest = tmp_path / "built"
    build_snapshot(*repo, dest)
    return dest


def test_instruction_paths_are_dropped_at_any_depth(repo: tuple[Path, str], tmp_path: Path) -> None:
    built = _built(repo, tmp_path)
    names = _names(built)

    for name in DROPPED:
        assert name not in names
    for name in names:
        parts = name.split("/")
        assert not {"CLAUDE.md", ".claude", ".codex", ".agents", ".junie", ".mcp.json"} & set(parts)
        assert not any(part.startswith("AGENTS") and part.endswith(".md") for part in parts)
    assert "notes/CLAUDE.md.txt" in names
    assert "sub/deep/code.py" in names
    # A directory whose only file was dropped stays as an empty directory, as in the tree.
    assert (built / "only").is_dir() and list((built / "only").iterdir()) == []


def test_files_keep_content_and_git_mode(repo: tuple[Path, str], tmp_path: Path) -> None:
    built = _built(repo, tmp_path)

    assert (built / "README.md").read_bytes() == b"hello\n"
    assert stat.S_IMODE((built / "README.md").stat().st_mode) == 0o644
    assert stat.S_IMODE((built / EXECUTABLE).stat().st_mode) == 0o755
    assert stat.S_IMODE((built / "sub").stat().st_mode) == 0o755


def test_symlink_is_kept_as_a_link(repo: tuple[Path, str], tmp_path: Path) -> None:
    link = _built(repo, tmp_path) / "link"

    assert link.is_symlink()
    assert os.readlink(link) == "README.md"


def test_submodule_is_an_empty_directory(repo: tuple[Path, str], tmp_path: Path) -> None:
    lib = _built(repo, tmp_path) / "vendor" / "lib"

    assert lib.is_dir() and list(lib.iterdir()) == []


def test_export_attributes_have_no_effect(repo: tuple[Path, str], tmp_path: Path) -> None:
    built = _built(repo, tmp_path)

    assert (built / "ignored.txt").read_bytes() == KEPT["ignored.txt"]
    assert (built / "subst.txt").read_bytes() == b"$Format:%H$\n"
    assert (built / ".gitattributes").read_bytes() == KEPT[".gitattributes"]


def test_no_git_dir(repo: tuple[Path, str], tmp_path: Path) -> None:
    names = _names(_built(repo, tmp_path))

    assert not any(".git" in name.split("/") for name in names)


def test_missing_commit_raises_snapshot_error(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, _ = repo

    with pytest.raises(SnapshotError, match=MISSING_SHA):
        build_snapshot(root, MISSING_SHA, tmp_path / "built")


def test_not_a_repository_raises_snapshot_error(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError):
        build_snapshot(tmp_path, MISSING_SHA, tmp_path / "built")


def test_greenfield_is_an_empty_directory(tmp_path: Path) -> None:
    snapshot = load_snapshot(tmp_path / "results", None, None)

    assert snapshot.is_dir() and list(snapshot.iterdir()) == []


def test_snapshot_is_cached_as_a_directory_by_sha(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, sha = repo
    results = tmp_path / "results"

    snapshot = load_snapshot(results, root, sha)

    assert snapshot == results / "snapshots" / sha
    assert snapshot.is_dir() and (snapshot / "README.md").read_bytes() == b"hello\n"
    assert list((results / "snapshots").iterdir()) == [snapshot]


def test_cached_snapshot_is_reused(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, sha = repo
    results = tmp_path / "results"
    cached = results / "snapshots" / sha
    cached.mkdir(parents=True)
    (cached / "cached.txt").write_bytes(b"cached")

    assert load_snapshot(results, root, sha) == cached
    # Reuse never touches git: a missing repository is not consulted.
    assert load_snapshot(results, tmp_path / "gone", sha) == cached
    assert _names(cached) == {"cached.txt"}


def test_failed_build_leaves_no_cache(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, _ = repo
    results = tmp_path / "results"

    with pytest.raises(SnapshotError):
        load_snapshot(results, root, MISSING_SHA)

    snapshots = results / "snapshots"
    assert not snapshots.exists() or list(snapshots.iterdir()) == []


def test_a_partial_build_left_by_a_killed_process_is_not_the_cache(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, sha = repo
    results = tmp_path / "results"
    partial = results / "snapshots" / f".{sha}.dead.partial"
    partial.mkdir(parents=True)

    snapshot = load_snapshot(results, root, sha)

    assert snapshot == results / "snapshots" / sha
    assert (snapshot / "README.md").is_file()


def test_concurrent_builds_leave_one_cache(repo: tuple[Path, str], tmp_path: Path, monkeypatch) -> None:
    import threading

    from kun import snapshot

    root, sha = repo
    results = tmp_path / "results"
    workers = 6
    barrier = threading.Barrier(workers)
    build = snapshot.build_snapshot

    def in_step(repo_path: Path, commit: str, dest: Path) -> None:
        build(repo_path, commit, dest)
        barrier.wait()

    monkeypatch.setattr(snapshot, "build_snapshot", in_step)
    loaded: list[Path] = []
    errors: list[BaseException] = []

    def load() -> None:
        try:
            loaded.append(load_snapshot(results, root, sha))
        except BaseException as exc:  # collected for the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=load) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    snapshots = results / "snapshots"
    assert errors == []
    assert loaded == [snapshots / sha] * workers
    assert list(snapshots.iterdir()) == [snapshots / sha]
    assert _names(snapshots / sha) == _names(_built(repo, tmp_path))


@pytest.mark.parametrize(
    ("path", "is_dropped"),
    [
        ("CLAUDE.md", True),
        ("sub/AGENTS.override.md", True),
        ("a/.claude/settings.json", True),
        (".mcp.json", True),
        ("notes/CLAUDE.md.txt", False),
        ("claude.md", False),
        ("src/app.py", False),
    ],
)
def test_shared_instruction_matcher(path: str, is_dropped: bool) -> None:
    assert dropped(path) is is_dropped


# --- per-run copies ---------------------------------------------------------------------------


def test_copy_keeps_symlinks_as_links_hard_links_and_exec_bits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / "a").write_bytes(b"a")
    os.link(source / "a", source / "sub" / "b")
    (source / "run").write_bytes(b"#!/bin/sh\n")
    (source / "run").chmod(0o755)
    (source / "link").symlink_to("/outside/target")
    (source / "dir-link").symlink_to("sub")

    copy_tree(source, tmp_path / "copy")

    copy = tmp_path / "copy"
    assert os.readlink(copy / "link") == "/outside/target"
    assert os.readlink(copy / "dir-link") == "sub"
    assert (copy / "a").stat().st_ino == (copy / "sub" / "b").stat().st_ino
    assert (copy / "a").stat().st_ino != (source / "a").stat().st_ino
    assert stat.S_IMODE((copy / "run").stat().st_mode) == 0o755


def test_copy_drops_what_the_filter_names_and_keeps_a_link_whose_peer_was_dropped(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / ".claude").mkdir(parents=True)
    (source / ".claude" / "settings.json").write_bytes(b"{}")
    (source / "CLAUDE.md").write_bytes(b"steer")
    os.link(source / "CLAUDE.md", source / "notes.md")

    copy_tree(source, tmp_path / "copy", drop=dropped)

    assert _names(tmp_path / "copy") == {"notes.md"}
    assert (tmp_path / "copy" / "notes.md").read_bytes() == b"steer"


def test_git_dir_is_dropped_at_any_depth(tmp_path: Path) -> None:
    """A crafted tree can hold .git entries below the root; none reaches the snapshot."""
    root = tmp_path / "crafted"
    root.mkdir()
    _git(root, "init", "--quiet")
    blob = subprocess.run(
        ["git", "-C", str(root), "hash-object", "-w", "--stdin"], input=b"[core]\n",
        capture_output=True, check=True, env=GIT_ENV,
    ).stdout.decode().strip()
    keep = subprocess.run(
        ["git", "-C", str(root), "hash-object", "-w", "--stdin"], input=b"kept\n",
        capture_output=True, check=True, env=GIT_ENV,
    ).stdout.decode().strip()

    def mktree(entries: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), "mktree", "--missing"], input=entries.encode(),
            capture_output=True, check=True, env=GIT_ENV,
        ).stdout.decode().strip()

    git_dir = mktree(f"100644 blob {blob}\tconfig\n")
    sub = mktree(f"040000 tree {git_dir}\t.git\n100644 blob {keep}\tkeep.txt\n")
    top = mktree(f"040000 tree {sub}\tsub\n040000 tree {git_dir}\t.git\n")
    commit = subprocess.run(
        ["git", "-C", str(root), "commit-tree", top, "-m", "crafted"],
        capture_output=True, check=True, env=GIT_ENV,
    ).stdout.decode().strip()

    build_snapshot(root, commit, tmp_path / "built")
    names = _names(tmp_path / "built")

    assert names == {"sub", "sub/keep.txt"}
