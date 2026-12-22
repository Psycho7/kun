"""No credential secret reaches an exception, a repr, a plan or dry-run output."""

import dataclasses
import json
from pathlib import Path
import traceback

import pytest

from world_fixtures import _write

from kun.benchmark import load_benchmark
from kun.cli import main
from kun.core import InputError
from kun.credentials import load_credentials
from kun.environment import Environment
from kun.planning import plan

SENTINEL = "SENTINEL-c0ffee"

VALID = f"""\
[anthropic]
env = {{ CLAUDE_CODE_OAUTH_TOKEN = "{SENTINEL}-oauth", BASE = "https://example.test" }}
public = ["BASE"]
files = {{ ".claude/creds.json" = "/srv/{SENTINEL}-host/creds.json" }}

[openai]
env = {{ OPENAI_API_KEY = "{SENTINEL}-openai" }}

[setups.my-setup]
env = {{ GITHUB_TOKEN = "{SENTINEL}-gh" }}
"""

MALFORMED = {
    "public not in env": f'[a]\nenv = {{ TOKEN = "{SENTINEL}" }}\npublic = ["OTHER"]\n',
    "bad env name": f'[a]\nenv = {{ "1TOKEN" = "{SENTINEL}" }}\n',
    "unknown key": f'[a]\nenv = {{ TOKEN = "{SENTINEL}" }}\ntoken = "{SENTINEL}"\n',
    "non-string env value": f'[a]\nenv = {{ TOKEN = ["{SENTINEL}"] }}\n',
    "bad setup key": f'[setups.s]\nenv = {{ TOKEN = "{SENTINEL}" }}\npublic = ["{SENTINEL}"]\n',
    "bad concurrency": f'[a]\nenv = {{ TOKEN = "{SENTINEL}" }}\nconcurrency = "{SENTINEL}"\n',
    "toml syntax": f'[a]\nenv = {{ TOKEN = "{SENTINEL} }}\n',
    "token typed as a key": f'[a]\n{SENTINEL} = 1\n{SENTINEL} = 2\n',
    "token typed as a table": f'[{SENTINEL}]\n[{SENTINEL}]\n',
    "token typed as an unknown key": f'[a]\n{SENTINEL} = 1\n',
    "token typed at top level": f'{SENTINEL} = 1\n',
    "token typed as a setup": f'[setups]\n{SENTINEL} = 1\n',
    "token typed as an entry name": f'["{SENTINEL}/x"]\nenv = {{}}\n',
    "token typed as an env name": f'[a]\nenv = {{ {SENTINEL} = "x" }}\n',
    "token typed as a destination": f'[a]\nfiles = {{ {SENTINEL} = 1 }}\n',
    "reserved setups": f'[setups]\nconcurrency = "{SENTINEL}"\n',
}

BENCHMARK = """\
[output]
files = ["DESIGN.md"]

[[rubric]]
id = "fit"
text = "Fits the task."

[candidates.opus]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[jurors.sol]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
"""


def _chain(exc: BaseException) -> list[BaseException]:
    """Every exception reachable through __cause__ and __context__, suppressed or not."""
    seen: list[BaseException] = []
    pending = [exc]
    while pending:
        current = pending.pop()
        if current is None or any(current is other for other in seen):
            continue
        seen.append(current)
        pending.extend([current.__cause__, current.__context__])
    return seen


def _bench(root: Path) -> Path:
    _write(root / "benchmark.toml", BENCHMARK)
    _write(root / "candidate.md", "${task_prompt}\n")
    _write(root / "juror.md", "${task_prompt}\n${checklist}\n")
    _write(root / "tasks" / "cache" / "task.toml", "")
    _write(root / "tasks" / "cache" / "prompt.md", "Design a cache.")
    return root


@pytest.mark.parametrize("text", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_credentials_error_hides_secret(tmp_path: Path, text: str):
    path = _write(tmp_path / "credentials.toml", text, 0o600)

    with pytest.raises(InputError) as caught:
        load_credentials(path)

    for exc in _chain(caught.value):
        assert SENTINEL not in str(exc)
        assert SENTINEL not in repr(exc)
        assert SENTINEL not in "".join(traceback.format_exception(exc))


@pytest.mark.parametrize("text", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_credentials_dry_run_hides_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], text: str
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _write(tmp_path / "xdg" / "kun" / "credentials.toml", text, 0o600)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(_bench(tmp_path / "bench")), "--dry-run"])

    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert SENTINEL not in captured.out + captured.err


def test_valid_credentials_never_reach_repr_or_plan(tmp_path: Path):
    config = tmp_path / "config"
    _write(config / "credentials.toml", VALID, 0o600)

    env = Environment.load(config)
    result = plan(load_benchmark(_bench(tmp_path / "bench")), env)

    assert env.credentials.resolve(None, "anthropic") is not None
    assert SENTINEL not in repr(env)
    assert SENTINEL not in str(env)
    assert SENTINEL not in repr(env.credentials)
    assert SENTINEL not in repr(result)
    assert SENTINEL not in json.dumps(dataclasses.asdict(result))


def test_valid_credentials_never_reach_dry_run_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _write(tmp_path / "xdg" / "kun" / "credentials.toml", VALID, 0o600)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(_bench(tmp_path / "bench")), "--dry-run"])

    captured = capsys.readouterr()
    assert exc.value.code == 0
    assert "candidate opus (credentials anthropic)" in captured.out
    assert SENTINEL not in captured.out + captured.err
