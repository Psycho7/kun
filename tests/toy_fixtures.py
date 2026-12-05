"""The toy benchmark in fixtures/toy, materialised for a test, and fake harnesses for it.

    fixtures/toy/repos/<id>/  --git commit-->  <tmp>/repos/<id>, pinned in tasks/<id>/task.toml
    fake candidate: makes /workspace equal to tasks/<id>/reference/ (or does less)
    fake check:     copies /workspace and /kun/checks to the host and runs the real checks/run

A task's reference/ is its whole solved workspace, so applying it also deletes what the task
deletes. Host check runs put fixtures/toy-offline first on PATH: its `npm` places a vendored
stub of `ms` instead of reaching the registry, which only the docker tests do.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from world_fixtures import GID, UID, Agent, World, claude_transcript, make_world

from kun.benchmark import Task
from fake_runtime import DIR, FILE, SYMLINK, FakeFs, HarnessCall

FIXTURES = Path(__file__).parent / "fixtures"
TOY = FIXTURES / "toy"
OFFLINE_BIN = FIXTURES / "toy-offline"
REPOS = "repos"
TASK_IDS = ("bug-fix", "deleted-file", "greenfield", "npm-dependency", "symlink")
WORKSPACE = "/workspace"
CHECKS = "/kun/checks"
CHECK_TIMEOUT_S = 120
_GIT = ["git", "-c", "user.name=kun-test", "-c", "user.email=kun-test@example.invalid"]

Change = Callable[[HarnessCall, Task], None]


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run([*_GIT, *args], cwd=repo, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def materialise(root: Path) -> Path:
    """The toy benchmark copied to ``root/bench``, each repo task pinned to a fresh commit."""
    bench = root / "bench"
    shutil.copytree(TOY, bench, symlinks=True, ignore=shutil.ignore_patterns(REPOS))
    for source in sorted((TOY / REPOS).iterdir()):
        repo = root / REPOS / source.name
        shutil.copytree(source, repo, symlinks=True)
        _git(repo, "init", "--quiet")
        _git(repo, "add", "--all")
        _git(repo, "commit", "--quiet", "-m", f"Add {source.name}")
        sha = _git(repo, "rev-parse", "HEAD")
        (bench / "tasks" / source.name / "task.toml").write_text(f'repo = "{repo}"\nsha = "{sha}"\n')
    return bench


def toy_world(tmp_path: Path, change: Change | None = None) -> World:
    """make_world's credentials and images over the toy benchmark; checks run on the host."""
    world = make_world(tmp_path / "world")
    shutil.rmtree(world.root)
    world.root = materialise(tmp_path)
    world.agents["claude"] = candidate(world, change or apply_reference)
    world.check = host_check(tmp_path / "checks")
    return world


def task_of(world: World, call: HarnessCall) -> Task:
    prompt = call.stdin.decode()
    (task,) = [task for task in world.bench().tasks if task.prompt in prompt]
    return task


def candidate(world: World, change: Change) -> Agent:
    def agent(call: HarnessCall) -> int:
        change(call, task_of(world, call))
        call.stdout.write(claude_transcript())
        return 0

    return agent


# --- candidate changes ------------------------------------------------------------------------


def apply_reference(call: HarnessCall, task: Task) -> None:
    for path, _ in list(call.fs.walk(WORKSPACE))[1:]:
        call.fs.remove(path)
    assert task.reference is not None, task.id
    write_tree(call.fs, WORKSPACE, task.reference)


def do_nothing(call: HarnessCall, task: Task) -> None:
    pass


def run_tests_only(call: HarnessCall, task: Task) -> None:
    """What running a project's tests leaves behind: only paths `[output].ignore` skips."""
    call.fs.write(f"{WORKSPACE}/node_modules/ms/index.js", b"module.exports = () => '';\n", uid=UID, gid=GID)
    call.fs.write(f"{WORKSPACE}/__pycache__/test.cpython-312.pyc", b"\x00pyc", uid=UID, gid=GID)


def write_notes_only(call: HarnessCall, task: Task) -> None:
    """A real change that solves nothing, so the task's checks fail."""
    call.fs.write(f"{WORKSPACE}/NOTES.md", b"Looked at it; no fix yet.\n", uid=UID, gid=GID)


# --- trees between the host and a fake container ----------------------------------------------


def _host_entries(source: Path) -> list[Path]:
    """Every path under ``source``, sorted, without following symlinks."""
    entries = []
    for top, dirs, files in os.walk(source):
        entries.extend(Path(top) / name for name in [*dirs, *files])
    return sorted(entries)


def write_tree(fs: FakeFs, root: str, source: Path) -> None:
    for path in _host_entries(source):
        target = f"{root}/{path.relative_to(source).as_posix()}"
        if path.is_symlink():
            fs.symlink(target, os.readlink(path), uid=UID, gid=GID)
        elif path.is_dir():
            fs.mkdir(target, uid=UID, gid=GID)
        else:
            fs.write(target, path.read_bytes(), mode=path.stat().st_mode & 0o777, uid=UID, gid=GID)


def read_tree(fs: FakeFs, root: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for path, node in list(fs.walk(root))[1:]:
        target = dest / path.removeprefix(root + "/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if node.kind == DIR:
            target.mkdir(exist_ok=True)
        elif node.kind == SYMLINK:
            target.symlink_to(node.target)
        elif node.kind == FILE:
            target.write_bytes(node.data)
            target.chmod(node.mode & 0o777)


def view(fs: FakeFs, root: str = WORKSPACE) -> dict[str, tuple[str, bytes | str]]:
    """``root``'s tree as relative path -> (kind, file bytes or link target)."""
    return {
        path.removeprefix(root + "/"): (node.kind, node.target if node.kind == SYMLINK else node.data)
        for path, node in fs.walk(root)
        if path != root and node.kind != DIR
    }


# --- checks on the host -----------------------------------------------------------------------


def run_checks(workspace: Path, checks: Path) -> subprocess.CompletedProcess[bytes]:
    """checks/run as the check container runs it: from the workspace, stderr into stdout."""
    env = {**os.environ, "PATH": f"{OFFLINE_BIN}{os.pathsep}{os.environ.get('PATH', '')}"}
    env["HOME"] = str(workspace.parent / "home")
    script = 'cd "$1" && exec "$2"/run 2>&1'
    return subprocess.run(
        ["/bin/sh", "-c", script, "sh", str(workspace), str(checks)],
        env=env, capture_output=True, timeout=CHECK_TIMEOUT_S, check=False,
    )


def host_check(scratch: Path, seen: list[dict] | None = None) -> Agent:
    """A fake check harness that runs the real checks/run against the container's files."""
    scratch.mkdir(parents=True, exist_ok=True)

    def check(call: HarnessCall) -> int:
        if seen is not None:
            seen.append(view(call.fs))
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            workspace, checks = Path(tmp) / "workspace", Path(tmp) / "checks"
            read_tree(call.fs, WORKSPACE, workspace)
            read_tree(call.fs, CHECKS, checks)
            result = run_checks(workspace, checks)
        call.stdout.write(result.stdout)
        return result.returncode

    return check
