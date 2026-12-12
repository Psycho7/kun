"""Local bare git repos standing in for the example's upstreams."""

from pathlib import Path
import subprocess

TASK_IDS = ("gocache-bound", "mitt-once", "schedule-async")
_GIT_IDENTITY = ["-c", "user.name=kun-test", "-c", "user.email=kun-test@example.invalid"]


def _git(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *_GIT_IDENTITY, *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def bare_upstreams(root: Path) -> dict[str, tuple[str, str]]:
    """One bare repo per task with one commit each: task id -> (url, sha)."""
    upstreams = {}
    for task_id in TASK_IDS:
        work = root / "work" / task_id
        work.mkdir(parents=True)
        _git("init", "--quiet", cwd=work)
        (work / "README.md").write_text(f"{task_id}\n")
        _git("add", "README.md", cwd=work)
        _git("commit", "--quiet", "-m", f"Add {task_id}", cwd=work)
        sha = _git("rev-parse", "HEAD", cwd=work)

        bare = root / "bare" / f"{task_id}.git"
        _git("clone", "--quiet", "--bare", str(work), str(bare))
        upstreams[task_id] = (str(bare), sha)
    return upstreams
