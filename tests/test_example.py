"""The shipped example benchmark, `kun.example.init` and the init/run CLI."""

from importlib import resources
from pathlib import Path
from string import Template
import stat
import tomllib

import pytest

from example_fixtures import TASK_IDS, bare_upstreams
from kun import cli, example
from kun.benchmark import load_benchmark
from kun.cli import main
from kun.core import InputError

SHIPPED_UPSTREAMS = {
    "mitt-once": ("https://github.com/developit/mitt", "6b41670516ed8e8b738612f60491995470aa63b3"),
    "schedule-async": (
        "https://github.com/dbader/schedule",
        "82a43db1b938d8fdf60103bd41f329e06c8d3651",
    ),
    "gocache-bound": (
        "https://github.com/patrickmn/go-cache",
        "46f407853014144407b6c2ec7ccc76bf67958d93",
    ),
}


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    home = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    return home


@pytest.fixture
def upstreams(tmp_path):
    return bare_upstreams(tmp_path / "upstreams")


def _example_dir():
    return resources.files("kun").joinpath("data", "examples", "design")


def _identifiers(text: str) -> set[str]:
    return set(Template(text).get_identifiers())


def test_example_ships_upstreams_and_prompts():
    shipped = tomllib.loads(_example_dir().joinpath("upstreams.toml").read_text(encoding="utf-8"))

    assert {task: (spec["url"], spec["sha"]) for task, spec in shipped.items()} == SHIPPED_UPSTREAMS
    for task_id in TASK_IDS:
        assert _example_dir().joinpath("tasks", task_id, "prompt.md").read_text(encoding="utf-8")


def test_example_templates_use_role_variables():
    candidate = _example_dir().joinpath("candidate.md").read_text(encoding="utf-8")
    juror = _example_dir().joinpath("juror.md").read_text(encoding="utf-8")

    assert _identifiers(candidate) == {"task_prompt", "output_path"}
    assert _identifiers(juror) == {"task_prompt", "checklist", "output_id", "output_path", "document"}


def test_init_copies_example_and_clones_upstreams(tmp_path, config_home, upstreams):
    bench_dir = tmp_path / "demo"

    example.init(bench_dir, "design", upstreams=upstreams)

    bench = load_benchmark(bench_dir)
    assert bench.output.files == ("DESIGN.md",)
    assert bench.output.workspace is False
    assert [item.id for item in bench.rubric] == ["recommendation", "grounding", "tradeoffs", "plan"]
    assert len(bench.candidates) == 2
    assert len(bench.jurors) == 2
    for entries in (bench.candidates, bench.jurors):
        assert sorted(entry.harness for entry in entries.values()) == ["claude-code", "codex"]
    assert [task.id for task in bench.tasks] == sorted(TASK_IDS)
    for task in bench.tasks:
        assert task.repo == (bench_dir / "repos" / task.id).resolve()
        assert task.sha == upstreams[task.id][1]
        assert (task.repo / "README.md").read_text() == f"{task.id}\n"
        spec = tomllib.loads((bench_dir / "tasks" / task.id / "task.toml").read_text())
        assert spec["repo"] == f"../../repos/{task.id}"
    assert not (bench_dir / "upstreams.toml").exists()


def test_init_into_empty_existing_dir(tmp_path, config_home, upstreams):
    bench_dir = tmp_path / "demo"
    bench_dir.mkdir()

    example.init(bench_dir, "design", upstreams=upstreams)

    assert (bench_dir / "benchmark.toml").is_file()


def test_init_refuses_non_empty_dir(tmp_path, config_home, upstreams):
    bench_dir = tmp_path / "demo"
    bench_dir.mkdir()
    (bench_dir / "keep.txt").write_text("mine")

    with pytest.raises(InputError, match="not empty"):
        example.init(bench_dir, "design", upstreams=upstreams)

    assert sorted(path.name for path in bench_dir.iterdir()) == ["keep.txt"]


def test_init_rejects_unknown_example(tmp_path, config_home, upstreams):
    with pytest.raises(InputError, match="unknown example"):
        example.init(tmp_path / "demo", "nope", upstreams=upstreams)


def test_init_rejects_sha_missing_from_clone(tmp_path, config_home, upstreams):
    url, _ = upstreams["mitt-once"]
    broken = {**upstreams, "mitt-once": (url, "0" * 40)}

    with pytest.raises(InputError, match="mitt-once"):
        example.init(tmp_path / "demo", "design", upstreams=broken)


def test_credentials_template_is_0600_and_kept(tmp_path, config_home, upstreams):
    example.init(tmp_path / "one", "design", upstreams=upstreams)
    credentials = config_home / "kun" / "credentials.toml"

    assert stat.S_IMODE(credentials.stat().st_mode) == 0o600
    tomllib.loads(credentials.read_text())
    credentials.write_text("# filled in\n")

    example.init(tmp_path / "two", "design", upstreams=upstreams)

    assert credentials.read_text() == "# filled in\n"


def test_cli_init_into_non_empty_dir_exits_2(tmp_path, config_home, capsys):
    bench_dir = tmp_path / "demo"
    bench_dir.mkdir()
    (bench_dir / "keep.txt").write_text("mine")

    with pytest.raises(SystemExit) as exc:
        main(["init", str(bench_dir), "--example", "design"])

    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("kun: ")
    assert not (config_home / "kun" / "credentials.toml").exists()


def test_cli_init_defaults_to_the_design_example(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_init(bench_dir, name):
        calls.append((bench_dir, name))
        return Path("creds")

    monkeypatch.setattr(cli, "init_example", fake_init)

    with pytest.raises(SystemExit) as exc:
        main(["init", str(tmp_path / "demo")])

    assert exc.value.code == 0
    assert calls == [(tmp_path / "demo", "design")]


def test_cli_init_help_names_the_default_example(capsys):
    with pytest.raises(SystemExit):
        main(["init", "--help"])

    assert "default: design" in " ".join(capsys.readouterr().out.split())


def test_cli_run_without_dry_run_exits_2(tmp_path, config_home, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", str(tmp_path)])

    assert exc.value.code == 2
    assert "benchmark.toml" in capsys.readouterr().err


def test_cli_run_dry_run_prints_missing_cells(tmp_path, config_home, upstreams, capsys):
    bench_dir = tmp_path / "demo"
    example.init(bench_dir, "design", upstreams=upstreams)
    bench = load_benchmark(bench_dir)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(bench_dir), "--dry-run"])

    out = capsys.readouterr().out
    assert exc.value.code == 0
    for name in [*bench.candidates, *bench.jurors]:
        assert name in out
    for task_id in TASK_IDS:
        assert task_id in out
    assert "no credentials" in out
    assert not (bench_dir / "results").exists()
