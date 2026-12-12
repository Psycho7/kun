"""validate and plan: the cells a run would execute, per entry, without running or writing anything."""

from __future__ import annotations

from dataclasses import dataclass
import sqlite3
from typing import Literal

from kun import store
from kun.adapters import ADAPTERS
from kun.benchmark import Benchmark, Entry
from kun.cells import Cell, current_cells, select_tasks
from kun.core import InputError
from kun.environment import Environment
from kun.keys import entry_identities, reject_equal_identities

Role = Literal["candidate", "juror"]


@dataclass(frozen=True)
class EntryPlan:
    """``pending`` counts downstream cells waiting on candidates that have not run yet."""

    role: Role
    name: str
    credentials: str
    no_credentials: bool
    missing: tuple[Cell, ...]
    pending: int


@dataclass(frozen=True)
class Plan:
    entries: tuple[EntryPlan, ...]


def _family(env: Environment, role: str, name: str, entry: Entry) -> str:
    try:
        family, _ = env.catalog.lookup(entry.model)
    except InputError as exc:
        raise InputError(f"{role}.{name}: {exc}") from exc
    return family


def validate(bench: Benchmark, env: Environment) -> None:
    """Checks that need the environment: every model is in the catalog, every harness has
    an adapter, and no two entries in a role share an identity. Credentials entries and
    setup secrets are never checked here."""
    for role, entries in (("candidates", bench.candidates), ("jurors", bench.jurors)):
        for name, entry in entries.items():
            _family(env, role, name, entry)
            if entry.harness not in ADAPTERS:
                raise InputError(
                    f"{role}.{name}: unknown harness {entry.harness!r} "
                    f"(known: {', '.join(sorted(ADAPTERS))})"
                )
        reject_equal_identities(role, entry_identities(entries, env.setups_dir))


def _entry_plan(
    role: Role, name: str, entry: Entry, env: Environment, missing: list[Cell], pending: int
) -> EntryPlan:
    credentials, resolved = env.credentials_for(entry)
    return EntryPlan(
        role=role,
        name=name,
        credentials=credentials,
        no_credentials=resolved is None,
        missing=tuple(missing),
        pending=pending,
    )


def plan(bench: Benchmark, env: Environment, task: str | None = None) -> Plan:
    """Missing cells per entry: candidates, plus checks and jurors of existing ok candidates;
    only ``task``'s cells when given. A candidate entry lists its candidate cells, then its
    checks.

    Takes no lock and creates nothing; the index is read read-only when present.
    """
    tasks = select_tasks(bench, task)
    validate(bench, env)

    results = store.results_dir(bench.root)
    with store.open_reader(results) as conn:
        try:
            cells = current_cells(conn, bench, env, tasks)
        except sqlite3.Error as exc:
            raise InputError(f"{results / store.INDEX}: {exc}") from exc

    checked = {item.id for item in tasks if item.checks}
    candidates: dict[str, list[Cell]] = {name: [] for name in bench.candidates}
    checks: dict[str, list[Cell]] = {name: [] for name in bench.candidates}
    jurors: dict[str, list[Cell]] = {name: [] for name in bench.jurors}
    candidate_pending = dict.fromkeys(bench.candidates, 0)
    juror_pending = 0
    for cell in cells:
        if cell.done:
            continue
        if cell.kind == "candidate":
            candidates[cell.entry].append(cell)
            # The check and juror cells this candidate's output will bring.
            candidate_pending[cell.entry] += int(cell.task_id in checked)
            juror_pending += 1
        elif cell.kind == "check":
            checks[cell.candidate].append(cell)
        else:
            jurors[cell.entry].append(cell)

    entries = [
        _entry_plan(
            "candidate", name, entry, env, candidates[name] + checks[name], candidate_pending[name]
        )
        for name, entry in bench.candidates.items()
    ] + [
        _entry_plan("juror", name, entry, env, jurors[name], juror_pending)
        for name, entry in bench.jurors.items()
    ]
    return Plan(tuple(entries))
