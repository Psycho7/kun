"""The built wheel runs init and run --dry-run from a venv outside the checkout, offline."""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

from example_fixtures import TASK_IDS, bare_upstreams

from kun.setups import resolve_setup

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INIT = """\
import json
import sys
from pathlib import Path

from kun import example

upstreams = {task: tuple(spec) for task, spec in json.loads(sys.argv[2]).items()}
example.init(Path(sys.argv[1]), "design", upstreams=upstreams)
"""

STOCK_DIGEST = """\
import sys
from pathlib import Path

from kun.setups import resolve_setup

print(resolve_setup("stock", Path(sys.argv[1])).digest)
"""


def _run(argv: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True)
    assert result.returncode == 0, f"{argv}: {result.stdout}\n{result.stderr}"
    return result


def test_installed_wheel_inits_and_dry_runs(tmp_path):
    uv = shutil.which("uv")
    assert uv, "uv must be on PATH"
    work = tmp_path / "outside"
    work.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}
    }
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")

    dist = tmp_path / "dist"
    _run([uv, "build", "--offline", "--wheel", "--out-dir", str(dist), str(PROJECT_ROOT)], work, env)
    (wheel,) = dist.glob("kun_bench-*.whl")
    venv = tmp_path / "venv"
    _run([uv, "venv", "--offline", "--python", sys.executable, str(venv)], work, env)
    python = venv / "bin" / "python"
    # Offline resolution would need registry metadata that the cache may lack, so install the
    # locked dependency pins plus the wheel without resolving, then check the result is consistent.
    requirements = tmp_path / "requirements.txt"
    _run(
        [uv, "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project",
         "--project", str(PROJECT_ROOT), "--output-file", str(requirements)],
        work, env,
    )
    with requirements.open("a") as handle:
        handle.write(f"{wheel}\n")
    _run([uv, "pip", "sync", "--offline", "--python", str(python), str(requirements)], work, env)
    _run([uv, "pip", "check", "--python", str(python)], work, env)

    located = _run([str(python), "-c", "import kun; print(kun.__file__)"], work, env)
    assert Path(located.stdout.strip()).is_relative_to(venv)

    upstreams = bare_upstreams(tmp_path / "upstreams")
    _run([str(python), "-c", INIT, str(tmp_path / "demo"), json.dumps(upstreams)], work, env)
    dry_run = _run([str(venv / "bin" / "kun"), "run", str(tmp_path / "demo"), "--dry-run"], work, env)

    for task_id in TASK_IDS:
        assert task_id in dry_run.stdout

    installed_stock = _run([str(python), "-c", STOCK_DIGEST, str(tmp_path / "no-setups")], work, env)
    assert installed_stock.stdout.strip() == resolve_setup("stock", tmp_path / "no-setups").digest
    assert "no credentials" in dry_run.stdout

    credentials = tmp_path / "xdg" / "kun" / "credentials.toml"
    assert stat.S_IMODE(credentials.stat().st_mode) == 0o600
    credentials.write_text("# filled in\n")
    _run([str(python), "-c", INIT, str(tmp_path / "again"), json.dumps(upstreams)], work, env)
    assert credentials.read_text() == "# filled in\n"

    refused = subprocess.run(
        [str(venv / "bin" / "kun"), "init", str(tmp_path / "demo"), "--example", "design"],
        cwd=work, env=env, capture_output=True, text=True,
    )
    assert refused.returncode == 2
    assert refused.stderr.startswith("kun: ")
