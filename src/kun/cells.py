"""Current cells: every cell the benchmark and environment key today, for both plan and report.

Reads only the run index and the inputs the keys need (setup contexts, ``checks/`` trees);
never a stored candidate document.
"""

from __future__ import annotations

from dataclasses import dataclass
import sqlite3
from typing import Literal

from kun import store
from kun.benchmark import Benchmark, Task
from kun.core import InputError
from kun.environment import Environment
from kun.keys import (
    candidate_key,
    check_key,
    checks_digest,
    entry_identities,
    juror_key,
    reject_equal_identities,
    task_key,
)

Kind = Literal["candidate", "check", "juror"]


@dataclass(frozen=True)
class Cell:
    """``sample`` is the candidate sample; ``output_id`` the output a check or juror takes, and
    ``candidate`` the candidate entry that produced it. ``entry`` runs the cell (None for a
    check). ``done`` is whether the cell has an ok row."""

    kind: Kind
    task_id: str
    sample: int
    key: str
    output_id: str | None = None
    candidate: str | None = None
    entry: str | None = None
    done: bool = False


def select_tasks(bench: Benchmark, task: str | None) -> list[Task]:
    """Every task, or only ``task``; an unknown id is an InputError."""
    tasks = [item for item in bench.tasks if task is None or item.id == task]
    if task is not None and not tasks:
        raise InputError(f"no task {task!r} in {bench.root}")
    return tasks


def current_cells(
    conn: sqlite3.Connection | None, bench: Benchmark, env: Environment, tasks: list[Task]
) -> list[Cell]:
    """Candidates of ``tasks``, then after each ok candidate its check and juror cells, in lineup,
    task and sample order. ``conn`` is None without an index: no cell is done. Entries of one
    role with equal identities are an InputError: they would share every cell."""
    candidate_ids = entry_identities(bench.candidates, env.setups_dir)
    juror_ids = entry_identities(bench.jurors, env.setups_dir)
    reject_equal_identities("candidates", candidate_ids)
    reject_equal_identities("jurors", juror_ids)
    task_keys = {task.id: task_key(task) for task in tasks}
    check_digests = {task.id: checks_digest(task.checks) for task in tasks if task.checks}
    ok = {} if conn is None else store.ok_outputs(conn)

    cells: list[Cell] = []
    for name in bench.candidates:
        for task in tasks:
            for sample in range(bench.samples):
                key = candidate_key(
                    task_keys[task.id], candidate_ids[name], bench.candidate_template, bench.output, sample
                )
                cells.append(Cell("candidate", task.id, sample, key, entry=name, done=key in ok))
                if key not in ok:
                    continue
                output_id = ok[key]

                downstream: list[tuple[Kind, str, str | None]] = []
                if task.id in check_digests:
                    check = check_key(output_id, check_digests[task.id], task.check_timeout)
                    downstream.append(("check", check, None))
                for juror, identity in juror_ids.items():
                    downstream.append(
                        ("juror", juror_key(output_id, identity, bench.juror_template, bench.rubric), juror)
                    )
                for kind, cell_key, entry in downstream:
                    cells.append(Cell(kind, task.id, sample, cell_key, output_id, name, entry, cell_key in ok))
    return cells
