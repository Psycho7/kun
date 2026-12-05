"""`kun init`: copy a shipped example benchmark and clone its task repositories."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import resources
from importlib.resources.abc import Traversable
import os
from pathlib import Path
import subprocess
import tomllib

from kun.core import InputError
from kun.environment import CREDENTIALS, default_config_dir

UPSTREAMS = "upstreams.toml"
TASKS = "tasks"
REPOS = "repos"
CREDENTIALS_MODE = 0o600
CONFIG_DIR_MODE = 0o700

CREDENTIALS_TEMPLATE = """\
# Kun credentials. Host-only; kun refuses this file unless it is mode 0600 and yours.
# Each top-level table is an entry; an entry named after a model family is that
# family's default. Uncomment and fill in the entries your lineup needs.

# [anthropic]
# env = { CLAUDE_CODE_OAUTH_TOKEN = "..." }

# [openai]
# files = { ".codex/auth.json" = "~/.config/kun/codex/auth.json" }

# [zhipu]
# env = { ANTHROPIC_AUTH_TOKEN = "...", ANTHROPIC_BASE_URL = "https://api.z.ai/api/anthropic" }
# public = ["ANTHROPIC_BASE_URL"]
"""

# task id -> (clone url, commit sha)
Upstreams = Mapping[str, tuple[str, str]]


def _example(name: str) -> Traversable:
    example = resources.files("kun").joinpath("data", "examples", name)
    if not example.is_dir():
        raise InputError(f"unknown example: {name}")
    return example


def _shipped_upstreams(example: Traversable) -> dict[str, tuple[str, str]]:
    data = tomllib.loads(example.joinpath(UPSTREAMS).read_text(encoding="utf-8"))
    return {task: (spec["url"], spec["sha"]) for task, spec in data.items()}


def _require_empty(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir():
        raise InputError(f"{path}: not a directory")
    if any(path.iterdir()):
        raise InputError(f"{path}: directory is not empty")


def _copy(source: Traversable, dest: Path, skip: frozenset[str] = frozenset()) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        if child.name in skip or child.name == "__pycache__":
            continue
        if child.is_dir():
            _copy(child, dest / child.name)
        else:
            (dest / child.name).write_bytes(child.read_bytes())


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def _clone(task_id: str, url: str, sha: str, dest: Path) -> None:
    """Full clone of ``url`` into ``dest``; the task's commit must be in it."""
    cloned = _git("clone", "--quiet", "--", url, str(dest))
    if cloned.returncode != 0:
        raise InputError(f"{task_id}: git clone {url} failed: {cloned.stderr.strip()}")

    found = _git("-C", str(dest), "cat-file", "-e", f"{sha}^{{commit}}")
    if found.returncode != 0:
        raise InputError(f"{task_id}: commit {sha} not found in {url}")


def _write_credentials_template(config_dir: Path) -> None:
    """Create a commented 0600 template; an existing file is never touched."""
    config_dir.mkdir(parents=True, exist_ok=True, mode=CONFIG_DIR_MODE)
    try:
        fd = os.open(config_dir / CREDENTIALS, os.O_WRONLY | os.O_CREAT | os.O_EXCL, CREDENTIALS_MODE)
    except FileExistsError:
        return

    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        # The umask can only narrow the mode, but set it exactly anyway.
        os.fchmod(handle.fileno(), CREDENTIALS_MODE)
        handle.write(CREDENTIALS_TEMPLATE)


def init(path: Path, name: str, upstreams: Upstreams | None = None) -> Path:
    """Create the benchmark ``name`` at ``path``, which must be absent or empty. Returns the
    credentials file, whose template is written when it does not exist.

    Each task's repository is cloned to ``path/repos/<task-id>`` and its ``task.toml`` points
    there. ``upstreams`` replaces the shipped (url, sha) of the tasks it names.
    """
    example = _example(name)
    _require_empty(path)
    targets = _shipped_upstreams(example)
    unknown = sorted(set(upstreams or {}) - set(targets))
    if unknown:
        raise InputError(f"unknown task(s) in upstreams: {', '.join(unknown)}")
    targets.update(upstreams or {})

    _copy(example, path, skip=frozenset({UPSTREAMS}))
    for task_id, (url, sha) in sorted(targets.items()):
        _clone(task_id, url, sha, path / REPOS / task_id)
        repo = Path("..", "..", REPOS, task_id).as_posix()
        (path / TASKS / task_id / "task.toml").write_text(
            f'repo = "{repo}"\nsha = "{sha}"\n', encoding="utf-8"
        )

    config_dir = default_config_dir()
    _write_credentials_template(config_dir)
    return config_dir / CREDENTIALS
