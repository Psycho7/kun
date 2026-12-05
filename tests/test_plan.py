"""validate and plan: missing cells per entry, no credentials, no Docker, no writes."""

from contextlib import closing
import fcntl
from pathlib import Path
import shutil
import sqlite3

import pytest

from world_fixtures import _write

from kun import store
from kun.benchmark import load_benchmark
from kun.core import InputError
from kun.environment import Environment
from kun.keys import entry_identity, juror_key
from kun.planning import Plan, plan, validate
from kun.setups import resolve_setup

CANDIDATE = """
[candidates.opus]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"
"""
JUROR = """
[jurors.sol]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
"""
SECOND_JUROR = """
[jurors.luna]
harness = "codex"
model = "gpt-6-luna"
effort = "low"
"""


def _set_toml(root: Path, lineup: str, samples: int = 1) -> None:
    _write(
        root / "benchmark.toml",
        f'samples = {samples}\n\n[output]\nfiles = ["DESIGN.md"]\n\n'
        f'[[rubric]]\nid = "fit"\ntext = "Fits the task."\n{lineup}',
    )


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    root = tmp_path / "bench"
    _set_toml(root, CANDIDATE + JUROR)
    _write(root / "candidate.md", "${task_prompt}\nWrite ${output_path}.\n")
    _write(root / "juror.md", "${task_prompt}\n${checklist}\n${output_id}\n${document}\n")
    _write(root / "tasks" / "cache" / "task.toml", "")
    _write(root / "tasks" / "cache" / "prompt.md", "Design a cache.")
    _write(root / "tasks" / "cache" / "checks" / "run", "#!/bin/sh\ntrue\n", 0o755)
    _write(root / "tasks" / "queue" / "task.toml", "")
    _write(root / "tasks" / "queue" / "prompt.md", "Design a queue.")
    return root


@pytest.fixture
def no_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))


def _entry(result: Plan, name: str):
    return next(entry for entry in result.entries if entry.name == name)


def _record_ok_candidate(bench: Path, key: str, output_id: str, document: str | None = "A design.") -> None:
    results = store.results_dir(bench)
    if document is not None:
        _write(results / "runs" / output_id / "output" / "DESIGN.md", document)
    with store.open_writer(results) as conn:
        conn.execute(
            """INSERT INTO runs (key, kind, task_id, task_key, sample, output_id, entry_name,
                   status, artifact_dir)
               VALUES (?, 'candidate', 'cache', 'tk', 0, ?, 'opus', 'ok', ?)""",
            (key, output_id, f"runs/{output_id}"),
        )
        conn.commit()


def _cells(result: Plan) -> dict[tuple, str]:
    return {
        (entry.role, entry.name, cell.kind, cell.task_id, cell.sample, cell.output_id): cell.key
        for entry in result.entries
        for cell in entry.missing
    }


def test_plan_without_credentials_docker_or_results(bench: Path, env: Environment, no_docker):
    result = plan(load_benchmark(bench), env)

    opus, sol = _entry(result, "opus"), _entry(result, "sol")
    assert opus.role == "candidate"
    assert [(cell.kind, cell.task_id, cell.sample) for cell in opus.missing] == [
        ("candidate", "cache", 0),
        ("candidate", "queue", 0),
    ]
    # One check waits on the cache candidate; the juror waits on both candidates.
    assert opus.pending == 1
    assert sol.role == "juror"
    assert sol.missing == ()
    assert sol.pending == 2
    assert opus.no_credentials and sol.no_credentials
    assert not (bench / "results").exists()


def test_plan_flags_only_entries_without_credentials(bench: Path, tmp_path: Path, no_docker):
    config = tmp_path / "config"
    _write(config / "credentials.toml", '[anthropic]\nenv = { TOKEN = "x" }\n', 0o600)

    result = plan(load_benchmark(bench), Environment.load(config))

    assert _entry(result, "opus").credentials == "anthropic"
    assert not _entry(result, "opus").no_credentials
    assert _entry(result, "sol").credentials == "openai"
    assert _entry(result, "sol").no_credentials


def test_credentials_override_naming_missing_entry_is_flagged(bench: Path, env: Environment):
    _set_toml(bench, CANDIDATE + 'credentials = "work"\n' + JUROR)

    result = plan(load_benchmark(bench), env)

    assert _entry(result, "opus").credentials == "work"
    assert _entry(result, "opus").no_credentials


def test_ok_candidate_brings_check_and_juror_cells(bench: Path, env: Environment):
    first = plan(load_benchmark(bench), env)
    cache = _entry(first, "opus").missing[0]
    _record_ok_candidate(bench, cache.key, "out1")

    result = plan(load_benchmark(bench), env)

    opus, sol = _entry(result, "opus"), _entry(result, "sol")
    assert [(cell.kind, cell.task_id, cell.output_id) for cell in opus.missing] == [
        ("candidate", "queue", None),
        ("check", "cache", "out1"),
    ]
    assert opus.pending == 0
    assert [(cell.kind, cell.task_id, cell.output_id) for cell in sol.missing] == [
        ("juror", "cache", "out1")
    ]
    assert sol.pending == 1


def _juror_cell(bench: Path, env: Environment):
    return _entry(plan(load_benchmark(bench), env), "sol").missing[0]


def _seed_cache_candidate(bench: Path, env: Environment, **kwargs) -> None:
    first = plan(load_benchmark(bench), env)
    _record_ok_candidate(bench, _entry(first, "opus").missing[0].key, "out1", **kwargs)


def test_juror_key_is_output_identity_template_and_rubric(bench: Path, env: Environment):
    _seed_cache_candidate(bench, env)
    loaded = load_benchmark(bench)

    expected = juror_key(
        "out1",
        entry_identity(loaded.jurors["sol"], resolve_setup("stock", env.setups_dir).digest),
        loaded.juror_template,
        loaded.rubric,
    )

    assert _juror_cell(bench, env).key == expected


def test_editing_literal_juror_text_changes_juror_cells(bench: Path, env: Environment):
    _seed_cache_candidate(bench, env)
    before = _juror_cell(bench, env).key

    text = (bench / "juror.md").read_text(encoding="utf-8")
    _write(bench / "juror.md", "Judge carefully.\n" + text)

    assert _juror_cell(bench, env).key != before


@pytest.mark.parametrize("change", ["edited", "deleted", "unreadable"])
def test_plan_reads_no_candidate_documents(bench: Path, env: Environment, change: str):
    _seed_cache_candidate(bench, env, document="Use an LRU.")
    before = plan(load_benchmark(bench), env)
    runs = store.results_dir(bench) / "runs"

    if change == "edited":
        (runs / "out1" / "output" / "DESIGN.md").write_text("Use a FIFO.")
    elif change == "deleted":
        shutil.rmtree(runs)
    else:
        (runs / "out1" / "output" / "DESIGN.md").unlink()
        (runs / "out1" / "output" / "DESIGN.md").mkdir()
    after = plan(load_benchmark(bench), env)

    assert after == before
    assert [(cell.kind, cell.output_id) for cell in _entry(after, "sol").missing] == [("juror", "out1")]
    assert not hasattr(after, "warnings")


def test_plan_task_filters_to_one_task(bench: Path, env: Environment):
    _seed_cache_candidate(bench, env)

    cache = plan(load_benchmark(bench), env, task="cache")
    queue = plan(load_benchmark(bench), env, task="queue")

    assert {cell.task_id for entry in cache.entries for cell in entry.missing} == {"cache"}
    assert [(cell.kind, cell.task_id) for cell in _entry(queue, "opus").missing] == [
        ("candidate", "queue")
    ]
    assert _entry(queue, "sol").missing == ()
    assert _entry(queue, "sol").pending == 1
    assert _entry(cache, "sol").pending == 0


def test_plan_unknown_task_is_an_input_error(bench: Path, env: Environment):
    with pytest.raises(InputError, match="no task 'nope'"):
        plan(load_benchmark(bench), env, task="nope")


def test_plan_wraps_a_database_error_as_an_input_error(bench: Path, env: Environment):
    # The right schema version but no runs table: the open succeeds and the first query fails.
    results = store.results_dir(bench)
    results.mkdir()
    with closing(sqlite3.connect(results / store.INDEX)) as conn:
        conn.execute(f"PRAGMA user_version = {store.SCHEMA_VERSION}")

    with pytest.raises(InputError, match=f"{store.INDEX}.*no such table: runs"):
        plan(load_benchmark(bench), env)


def test_validate_rejects_unknown_harness(bench: Path, env: Environment):
    _set_toml(bench, CANDIDATE.replace('"claude-code"', '"claude-cod"') + JUROR)

    with pytest.raises(InputError, match="opus.*claude-cod"):
        validate(load_benchmark(bench), env)


def test_plan_takes_no_lock_and_creates_nothing(bench: Path, env: Environment):
    first = plan(load_benchmark(bench), env)
    _record_ok_candidate(bench, _entry(first, "opus").missing[0].key, "out1")
    results = bench / "results"
    before = sorted(results.rglob("*"))

    with (results / "lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan(load_benchmark(bench), env)

    assert sorted(results.rglob("*")) == before


def test_validate_rejects_unknown_model(bench: Path, env: Environment):
    _set_toml(bench, CANDIDATE.replace("claude-opus-5-5", "mystery-model") + JUROR)

    with pytest.raises(InputError, match="opus.*mystery-model"):
        validate(load_benchmark(bench), env)


def test_validate_rejects_equal_identities_in_a_role(bench: Path, env: Environment):
    twin = CANDIDATE.replace("[candidates.opus]", "[candidates.twin]") + 'credentials = "other"\n'
    _set_toml(bench, CANDIDATE + twin + JUROR)

    with pytest.raises(InputError, match="opus, twin"):
        validate(load_benchmark(bench), env)


def test_validate_allows_equal_identities_across_roles(bench: Path, env: Environment):
    juror_twin = CANDIDATE.replace("[candidates.opus]", "[jurors.opus-juror]")
    _set_toml(bench, CANDIDATE + JUROR + juror_twin)

    validate(load_benchmark(bench), env)


def test_validate_never_fails_on_credentials(bench: Path, env: Environment):
    _set_toml(bench, CANDIDATE + 'credentials = "nowhere"\n' + JUROR)

    validate(load_benchmark(bench), env)


# Setup secrets are not gated, whatever names they set.
@pytest.mark.parametrize("name", ["ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "GITHUB_TOKEN"])
def test_validate_allows_any_setup_secret_name(bench: Path, tmp_path: Path, name: str):
    config = tmp_path / "config"
    _write(config / "credentials.toml", f'[setups.stock]\nenv = {{ {name} = "x" }}\n', 0o600)

    validate(load_benchmark(bench), Environment.load(config))


def _baseline(bench: Path, env: Environment) -> dict[tuple, str]:
    first = plan(load_benchmark(bench), env)
    _record_ok_candidate(bench, _entry(first, "opus").missing[0].key, "out1")
    return _cells(plan(load_benchmark(bench), env))


def test_adding_an_entry_adds_only_its_cells(bench: Path, env: Environment):
    before = _baseline(bench, env)

    _set_toml(bench, CANDIDATE + JUROR + SECOND_JUROR)
    after = _cells(plan(load_benchmark(bench), env))

    added = {cell: key for cell, key in after.items() if cell not in before}
    assert {cell: after[cell] for cell in before} == before
    assert added and {cell[1] for cell in added} == {"luna"}
    assert not set(added.values()) & set(before.values())


def test_removing_an_entry_removes_only_its_cells(bench: Path, env: Environment):
    _set_toml(bench, CANDIDATE + JUROR + SECOND_JUROR)
    before = _baseline(bench, env)

    _set_toml(bench, CANDIDATE + JUROR)
    after = _cells(plan(load_benchmark(bench), env))

    assert after == {cell: key for cell, key in before.items() if cell[1] != "luna"}


def test_adding_a_sample_adds_only_its_cells(bench: Path, env: Environment):
    before = _baseline(bench, env)

    _set_toml(bench, CANDIDATE + JUROR, samples=2)
    after = _cells(plan(load_benchmark(bench), env))

    added = {cell: key for cell, key in after.items() if cell not in before}
    assert {cell: after[cell] for cell in before} == before
    assert added and {(cell[2], cell[4]) for cell in added} == {("candidate", 1)}


def test_removing_a_sample_removes_only_its_cells(bench: Path, env: Environment):
    _set_toml(bench, CANDIDATE + JUROR, samples=2)
    before = _baseline(bench, env)

    _set_toml(bench, CANDIDATE + JUROR)
    after = _cells(plan(load_benchmark(bench), env))

    assert after == {cell: key for cell, key in before.items() if cell[4] != 1}
