"""Reruns through plan(): which cells a definition edit brings back, against a seeded index.

Only plan() and the store are used, so these hold whatever computes the keys.
"""

from pathlib import Path
import shutil

import pytest

from world_fixtures import _write

from kun import store
from kun.benchmark import load_benchmark
from kun.environment import Environment
from kun.cells import Cell
from kun.planning import Plan, plan

CANDIDATES = ("opus", "sonnet")
JUROR = "sol"
TASKS = ("cache", "queue")
CHECKED_TASK = "cache"

LINEUP = """
[candidates.opus]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[candidates.sonnet]
harness = "claude-code"
model = "claude-sonnet-5-5"
effort = "high"

[jurors.sol]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
"""
OUTPUT = '[output]\nfiles = ["DESIGN.md"]\n'
RUBRIC = '[[rubric]]\nid = "fit"\ntext = "Fits the task."\n'


def _set_toml(root: Path, output: str = OUTPUT, rubric: str = RUBRIC, lineup: str = LINEUP) -> None:
    _write(root / "benchmark.toml", f"{output}\n{rubric}\n{lineup}")


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    root = tmp_path / "bench"
    _set_toml(root)
    _write(root / "candidate.md", "${task_prompt}\nWrite ${output_path}.\n")
    _write(root / "juror.md", "${task_prompt}\n${checklist}\n${output_id}\n${document}\n")
    _write(root / "tasks" / "cache" / "prompt.md", "Design a cache.")
    _write(root / "tasks" / "cache" / "checks" / "run", "#!/bin/sh\ntrue\n", 0o755)
    _write(root / "tasks" / "queue" / "prompt.md", "Design a queue.")
    return root


def _plan(bench: Path, env: Environment) -> Plan:
    return plan(load_benchmark(bench), env)


def _output_id(candidate: str, task_id: str) -> str:
    return f"out-{candidate}-{task_id}"


def _record(bench: Path, entry: str, cell: Cell) -> None:
    results = store.results_dir(bench)
    if cell.kind == "candidate":
        output_id = _output_id(entry, cell.task_id)
        _write(results / "runs" / output_id / "output" / "DESIGN.md", f"Design {output_id}.")
    with store.open_writer(results) as conn, store.transaction(conn):
        if cell.kind == "candidate":
            conn.execute(
                """INSERT INTO runs (key, kind, task_id, task_key, sample, output_id, entry_name,
                       status, artifact_dir)
                   VALUES (?, 'candidate', ?, 'tk', ?, ?, ?, 'ok', ?)""",
                (cell.key, cell.task_id, cell.sample, output_id, entry, f"runs/{output_id}"),
            )
            return

        (parent,) = conn.execute(
            "SELECT id FROM runs WHERE kind = 'candidate' AND output_id = ?", (cell.output_id,)
        ).fetchone()
        conn.execute(
            """INSERT INTO runs (key, kind, task_id, task_key, sample, candidate_run_id, output_id,
                   entry_name, status, verdict, artifact_dir)
               VALUES (?, ?, ?, 'tk', ?, ?, ?, ?, 'ok', ?, 'runs/y')""",
            (
                cell.key, cell.kind, cell.task_id, cell.sample, parent, cell.output_id,
                None if cell.kind == "check" else entry,
                "pass" if cell.kind == "check" else None,
            ),
        )


def _seed(bench: Path, env: Environment, downstream: bool = True) -> None:
    """Every candidate cell ok, then (if ``downstream``) every check and juror cell ok."""
    for entry in _plan(bench, env).entries:
        for cell in entry.missing:
            _record(bench, entry.name, cell)
    if not downstream:
        return
    for entry in _plan(bench, env).entries:
        for cell in entry.missing:
            _record(bench, entry.name, cell)


def _missing(result: Plan) -> dict[tuple, str]:
    """(entry, kind, task, sample, candidate entry) -> key, for every missing cell."""
    return {
        (entry.name, cell.kind, cell.task_id, cell.sample, cell.candidate): cell.key
        for entry in result.entries
        for cell in entry.missing
    }


def _pending(result: Plan) -> dict[str, int]:
    return {entry.name: entry.pending for entry in result.entries}


def _juror_cells(candidates=CANDIDATES) -> set[tuple]:
    return {(JUROR, "juror", task, 0, name) for name in candidates for task in TASKS}


def _check_cells(candidates=CANDIDATES) -> set[tuple]:
    return {(name, "check", CHECKED_TASK, 0, name) for name in candidates}


def _candidate_cells() -> set[tuple]:
    return {(name, "candidate", task, 0, None) for name in CANDIDATES for task in TASKS}


@pytest.fixture
def seeded(bench: Path, env: Environment) -> Path:
    _seed(bench, env)
    result = _plan(bench, env)
    assert _missing(result) == {}
    assert set(_pending(result).values()) == {0}
    return bench


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_juror_md_edit_reruns_only_juror_cells(seeded: Path, env: Environment):
    _replace(seeded / "juror.md", "${checklist}", "Score:\n${checklist}")

    result = _plan(seeded, env)

    assert set(_missing(result)) == _juror_cells()
    assert set(_pending(result).values()) == {0}


def test_rubric_edit_reruns_only_juror_cells(seeded: Path, env: Environment):
    _set_toml(seeded, rubric=RUBRIC.replace("Fits the task.", "Fits the task well."))

    result = _plan(seeded, env)

    assert set(_missing(result)) == _juror_cells()
    assert set(_pending(result).values()) == {0}


def test_rubric_edit_reruns_juror_cells_without_a_checklist_in_the_template(bench: Path, env: Environment):
    _write(bench / "juror.md", "${task_prompt}\n${output_id}\n${document}\n")
    _seed(bench, env)

    _set_toml(bench, rubric=RUBRIC.replace("Fits the task.", "Fits the task well."))
    result = _plan(bench, env)

    assert set(_missing(result)) == _juror_cells()


def _edit_document(bench: Path) -> None:
    _write(store.results_dir(bench) / "runs" / _output_id("opus", "cache") / "output" / "DESIGN.md", "Edited.")


def _delete_runs(bench: Path) -> None:
    shutil.rmtree(store.results_dir(bench) / "runs")


def _edit_reference(bench: Path) -> None:
    _write(bench / "tasks" / "cache" / "reference" / "DESIGN.md", "A reference.")


def _edit_timeout(bench: Path) -> None:
    _set_toml(bench, output="timeout = 60\n" + OUTPUT)


def _rename_juror(bench: Path) -> None:
    _set_toml(bench, lineup=LINEUP.replace("[jurors.sol]", "[jurors.sol-renamed]"))


# Edits outside the juror template and rubric (and outside the inputs that rekey candidates or
# checks) rerun nothing, jurors included: their key holds no prompt or input digest.
@pytest.mark.parametrize(
    "edit", [_edit_document, _delete_runs, _edit_reference, _edit_timeout, _rename_juror]
)
def test_other_edits_rerun_nothing(seeded: Path, env: Environment, edit):
    edit(seeded)

    result = _plan(seeded, env)

    assert _missing(result) == {}
    assert set(_pending(result).values()) == {0}


@pytest.mark.parametrize("edit", ["candidate.md", "output"])
def test_candidate_input_edit_reruns_candidates_and_parks_downstream(
    seeded: Path, env: Environment, edit: str
):
    if edit == "candidate.md":
        _replace(seeded / "candidate.md", "Write", "Please write")
    else:
        _set_toml(seeded, output=OUTPUT + 'ignore = ["dist"]\n')

    result = _plan(seeded, env)

    # The old outputs no longer belong to any planned candidate cell, so their checks and
    # juror cells leave the plan and wait on the new candidates instead.
    assert set(_missing(result)) == _candidate_cells()
    assert _pending(result) == {"opus": 1, "sonnet": 1, JUROR: len(CANDIDATES) * len(TASKS)}


@pytest.mark.parametrize("edit", ["checks", "check_timeout"])
def test_check_input_edit_reruns_only_check_cells(seeded: Path, env: Environment, edit: str):
    task_dir = seeded / "tasks" / CHECKED_TASK
    if edit == "checks":
        _write(task_dir / "checks" / "run", "#!/bin/sh\nexit 0\n", 0o755)
    else:
        _write(task_dir / "task.toml", "check_timeout = 900\n")

    result = _plan(seeded, env)

    assert set(_missing(result)) == _check_cells()
    assert set(_pending(result).values()) == {0}


def test_checks_symlink_is_hashed_and_its_target_reruns_checks(seeded: Path, env: Environment):
    checks = seeded / "tasks" / CHECKED_TASK / "checks"
    (checks / "fixture").symlink_to("run")
    linked = _missing(_plan(seeded, env))
    for entry in _plan(seeded, env).entries:
        for cell in entry.missing:
            _record(seeded, entry.name, cell)

    (checks / "fixture").unlink()
    (checks / "fixture").symlink_to("other")
    relinked = _missing(_plan(seeded, env))

    assert set(linked) == set(relinked) == _check_cells()
    assert not set(linked.values()) & set(relinked.values())


def test_removing_a_candidate_drops_its_pending_downstream_cells(bench: Path, env: Environment):
    _seed(bench, env, downstream=False)
    before = _missing(_plan(bench, env))
    assert set(before) == _check_cells() | _juror_cells()

    _set_toml(bench, lineup=LINEUP.split("[candidates.sonnet]")[0] + "[jurors.sol]" +
              LINEUP.split("[jurors.sol]")[1])
    after = _missing(_plan(bench, env))

    kept = _check_cells(("opus",)) | _juror_cells(("opus",))
    assert set(after) == kept
    assert after == {cell: key for cell, key in before.items() if cell in kept}
