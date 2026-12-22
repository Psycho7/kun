"""The report: statistics over the current cells of the run index, and their text rendering.

Current cells are the ones the benchmark and environment key today, as ``plan`` sees them; rows
of any other key (an edited prompt, a removed entry) are left out. Reads only, without a lock.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
import sqlite3
from typing import Any

from kun import store
from kun.benchmark import Benchmark, Task
from kun.cells import Cell, current_cells, select_tasks
from kun.core import InputError
from kun.environment import Environment
from kun.roles import SEVERITIES

USAGE_TOKENS = ("input", "cached_input", "cache_write", "output")
LOAD_FAILURES = ("failed",)


@dataclass(frozen=True)
class ItemStats:
    """Scores from jurors of other families; ``family`` holds those from jurors of the candidate's
    own family, which the statistics leave out."""

    item_id: str
    mean: float | None
    low: int | None
    high: int | None
    count: int
    family: tuple[int, ...]


@dataclass(frozen=True)
class Checks:
    passed: int
    total: int


@dataclass(frozen=True)
class CandidateReport:
    """One candidate entry on one task, over its ok samples.

    ``mean`` is the mean of the other-family item means; ``sample_means`` is that per ok sample,
    and ``low``/``high`` their min and max. ``checks`` is None for a task without checks.
    Flag counts are ``(yes, known)`` over the ok samples. ``outputs`` is (sample, output id,
    artifact dir) per ok sample.
    """

    entry: str
    samples: int
    planned: int
    items: tuple[ItemStats, ...]
    mean: float | None
    sample_means: tuple[float | None, ...]
    low: float | None
    high: float | None
    findings: dict[str, int]
    checks: Checks | None
    model_mismatch: tuple[int, int]
    outputs: tuple[tuple[int, str | None, str], ...]


@dataclass(frozen=True)
class TaskReport:
    task_id: str
    candidates: tuple[CandidateReport, ...]


@dataclass(frozen=True)
class UsageGroup:
    """Token sums over an entry's runs in one role, failed ones included; a sum is None when any
    started run lacks that count, its tokens unknown (None) included. A run that never started, or
    whose harness reported zero tokens ({}), counts as 0 tokens and 0 usd; ``usd`` is None
    when any other run lacks a priced count or a rate. A ``running`` row, in progress or left by a
    process that died, has no counts yet and is left out of the sums."""

    role: str
    entry: str
    runs: int
    input: int | None
    cached_input: int | None
    cache_write: int | None
    output: int | None
    usd: float | None


@dataclass(frozen=True)
class FailureGroup:
    """A cell with failed runs and no ok run. ``entry`` is None for a check."""

    kind: str
    entry: str | None
    candidate: str
    task_id: str
    sample: int
    output_id: str | None
    failures: int
    latest_class: str


@dataclass(frozen=True)
class Side:
    """One entry of a setup comparison on one task. ``mean`` and ``checks`` come from its
    candidate report; ``load`` names each failed component of its candidate runs; ``components``
    are the component names its ok candidate runs reported, e.g. ``skill review``."""

    entry: str
    setup: str
    mean: float | None
    checks: Checks | None
    versions: tuple[str, ...]
    load: tuple[str, ...]
    components: frozenset[str]


@dataclass(frozen=True)
class TaskComparison:
    """``delta`` is other minus base: the task mean with jurors, else the check pass rate; None
    when either side has nothing to compare. ``only_base`` and ``only_other`` name the components
    reported on that side only."""

    task_id: str
    base: Side
    other: Side
    delta: float | None
    load: bool
    version: bool
    only_base: tuple[str, ...]
    only_other: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    base: str
    base_setup: str
    other: str
    other_setup: str
    harness: str
    model: str
    effort: str
    jurors: bool
    tasks: tuple[TaskComparison, ...]


@dataclass(frozen=True)
class Report:
    warnings: tuple[str, ...]
    jurors: bool
    tasks: tuple[TaskReport, ...]
    failures: tuple[FailureGroup, ...]
    usage: tuple[UsageGroup, ...]
    comparisons: tuple[Comparison, ...]


@dataclass(frozen=True)
class _Row:
    id: int
    cell: Cell
    status: str
    failure_class: str | None
    verdict: str | None
    harness_version: str | None
    image_digest: str | None
    started: int
    model_mismatch: int | None
    components: dict[str, dict[str, str] | None] | None
    tokens: dict[str, dict[str, Any]] | None
    output_id: str | None
    artifact_dir: str


def _rows(conn: sqlite3.Connection, cells: Mapping[str, Cell]) -> list[_Row]:
    rows = []
    for values in store.report_rows(conn):
        (run_id, key, status, failure_class, verdict, version, image, started, mismatch, components,
         tokens, output_id, artifact_dir) = values
        cell = cells.get(key)
        if cell is None:
            continue
        rows.append(_Row(
            run_id, cell, status, failure_class, verdict, version, image, started,
            mismatch, json.loads(components or "null"), json.loads(tokens or "null"), output_id, artifact_dir,
        ))
    return rows


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _stats(item_id: str, values: list[int], family: list[int]) -> ItemStats:
    return ItemStats(
        item_id, _mean(values), min(values, default=None), max(values, default=None), len(values), tuple(family)
    )


def _flag_count(values: list[int | None]) -> tuple[int, int]:
    known = [value for value in values if value is not None]
    return sum(1 for value in known if value), len(known)


def _checks(task: Task, rows: list[_Row]) -> Checks | None:
    if task.checks is None:
        return None
    verdicts = [row.verdict for row in rows if row.cell.kind == "check" and row.status == store.OK]
    return Checks(verdicts.count("pass"), len(verdicts))


def _candidate_report(
    conn: sqlite3.Connection, bench: Benchmark, families: Mapping[str, str], task: Task, entry: str,
    rows: list[_Row],
) -> CandidateReport:
    """``rows`` are the current rows of ``entry``'s cells on ``task``."""
    family = families[entry]
    ok = sorted(
        (row for row in rows if row.cell.kind == "candidate" and row.status == store.OK),
        key=lambda row: row.cell.sample,
    )
    others: dict[str, list[int]] = {}
    same_family: dict[str, list[int]] = {}
    per_sample: dict[int, dict[str, list[int]]] = {}
    findings = dict.fromkeys(SEVERITIES, 0)
    for row in rows:
        if row.cell.kind != "juror" or row.status != store.OK:
            continue
        own = families[row.cell.entry] == family
        for severity, count in store.finding_counts(conn, row.id):
            findings[severity] += count
        for item_id, score in store.scores(conn, row.id):
            if own:
                same_family.setdefault(item_id, []).append(score)
                continue
            others.setdefault(item_id, []).append(score)
            per_sample.setdefault(row.cell.sample, {}).setdefault(item_id, []).append(score)

    items = tuple(
        _stats(item.id, others.get(item.id, []), same_family.get(item.id, [])) for item in bench.rubric
    )
    # Per ok sample: the mean of that sample's other-family item means.
    sample_means = tuple(
        _mean(sum(scores) / len(scores) for scores in per_sample.get(row.cell.sample, {}).values())
        for row in ok
    )
    known = [mean for mean in sample_means if mean is not None]
    return CandidateReport(
        entry=entry, samples=len(ok), planned=bench.samples, items=items,
        mean=_mean(item.mean for item in items if item.mean is not None), sample_means=sample_means,
        low=min(known, default=None), high=max(known, default=None), findings=findings,
        checks=_checks(task, rows),
        model_mismatch=_flag_count([row.model_mismatch for row in ok]),
        outputs=tuple((row.cell.sample, row.output_id, row.artifact_dir) for row in ok),
    )


def _never_started(row: _Row) -> bool:
    """A failed run whose container was never started, whatever its class."""
    return row.status == store.FAILED and not row.started


def _usage(env: Environment, bench: Benchmark, rows: list[_Row]) -> tuple[UsageGroup, ...]:
    """Every run of a current candidate or juror cell counts, failed ones too: each spent tokens."""
    roles = [("candidate", name) for name in bench.candidates] + [("juror", name) for name in bench.jurors]
    groups = []
    for role, entry in roles:
        runs = [row for row in rows if row.cell.kind == role and row.cell.entry == entry]
        if not runs:
            continue
        sums: dict[str, int | None] = dict.fromkeys(USAGE_TOKENS, 0)
        usd: float | None = 0.0
        for row in runs:
            if _never_started(row) or row.status == store.RUNNING or row.tokens == {}:
                continue
            models = list((row.tokens or {}).values())
            for name in USAGE_TOKENS:
                values = [tokens.get(name) for tokens in models]
                if not values or not all(type(value) is int for value in values):
                    sums[name] = None
                elif sums[name] is not None:
                    sums[name] += sum(values)
            run_usd = env.catalog.usd(row.tokens or {})
            usd = None if usd is None or run_usd is None else usd + run_usd
        groups.append(UsageGroup(role, entry, len(runs), *sums.values(), usd))
    return tuple(groups)


def _failures(rows: list[_Row]) -> tuple[FailureGroup, ...]:
    """Cells with failed runs and no ok run, by their first failure; the latest class is kept."""
    done = {row.cell for row in rows if row.status == store.OK}
    groups: dict[Cell, list] = {}
    for row in rows:
        if row.status != store.FAILED or row.cell in done:
            continue
        group = groups.setdefault(row.cell, [0, None])
        group[0] += 1
        group[1] = row.failure_class
    return tuple(
        FailureGroup(
            cell.kind, cell.entry, cell.candidate or cell.entry, cell.task_id, cell.sample, cell.output_id,
            count, latest,
        )
        for cell, (count, latest) in groups.items()
    )


def _warnings(bench: Benchmark, rows: list[_Row]) -> tuple[str, ...]:
    entries = {**bench.candidates, **bench.jurors}
    agent_rows = [row for row in rows if row.cell.entry is not None]
    warnings = []
    for name, entry in entries.items():
        runs = [row for row in agent_rows if row.cell.entry == name]
        versions = sorted({row.harness_version for row in runs if row.harness_version})
        if len(versions) > 1:
            warnings.append(f"entry {name} ran on several harness versions: {', '.join(versions)}")
        images = sorted({row.image_digest for row in runs if row.image_digest})
        if len(images) > 1:
            warnings.append(f"entry {name} ran on several images of setup {entry.setup}: {', '.join(images)}")
    return tuple(warnings)


def recorded(
    conn: sqlite3.Connection, bench: Benchmark, cells: Iterable[Cell]
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """The report's warnings over the stored rows of ``cells``, and the image IDs each entry's
    rows recorded."""
    rows = _rows(conn, {cell.key: cell for cell in cells})
    images = {
        name: tuple(sorted({row.image_digest for row in rows if row.cell.entry == name and row.image_digest}))
        for name in {**bench.candidates, **bench.jurors}
    }
    return _warnings(bench, rows), images


def _side(entry: str, setup: str, report: CandidateReport, rows: list[_Row]) -> Side:
    runs = [row for row in rows if row.cell.kind == "candidate"]
    load: set[str] = set()
    components: set[str] = set()
    for row in runs:
        for kind, statuses in (row.components or {}).items():
            for component, status in (statuses or {}).items():
                if status in LOAD_FAILURES:
                    load.add(f"{kind} {component} {status}")
                if row.status == store.OK:
                    components.add(f"{kind} {component}")

    return Side(
        entry=entry, setup=setup, mean=report.mean, checks=report.checks,
        versions=tuple(sorted({row.harness_version for row in runs if row.harness_version})),
        load=tuple(sorted(load)), components=frozenset(components),
    )


def _rate(checks: Checks | None) -> float | None:
    if checks is None or not checks.total:
        return None
    return checks.passed / checks.total


def _delta(base: Side, other: Side, jurors: bool) -> float | None:
    """With jurors, the difference of task means; without, of check pass rates."""
    if jurors:
        if base.mean is None or other.mean is None:
            return None
        return other.mean - base.mean

    base_rate, other_rate = _rate(base.checks), _rate(other.checks)
    if base_rate is None or other_rate is None:
        return None
    return other_rate - base_rate


def _comparisons(
    bench: Benchmark, tasks: list[TaskReport], rows_by: Mapping[tuple[str, str], list[_Row]]
) -> tuple[Comparison, ...]:
    """Every candidate pair equal in harness, model and effort but not in setup, in lineup order."""
    names = list(bench.candidates)
    jurors = bool(bench.jurors)
    comparisons = []
    for index, base in enumerate(names):
        for other in names[index + 1:]:
            left, right = bench.candidates[base], bench.candidates[other]
            same = (left.harness, left.model, left.effort) == (right.harness, right.model, right.effort)
            if not same or left.setup == right.setup:
                continue

            compared = []
            for task in tasks:
                reports = {report.entry: report for report in task.candidates}
                one, two = (
                    _side(name, entry.setup, reports[name], rows_by.get((name, task.task_id), []))
                    for name, entry in ((base, left), (other, right))
                )
                compared.append(TaskComparison(
                    task.task_id, one, two, _delta(one, two, jurors),
                    load=bool(one.load or two.load),
                    version=bool(one.versions and two.versions and one.versions != two.versions),
                    only_base=tuple(sorted(one.components - two.components)),
                    only_other=tuple(sorted(two.components - one.components)),
                ))
            comparisons.append(Comparison(
                base, left.setup, other, right.setup, left.harness, left.model, left.effort, jurors,
                tuple(compared),
            ))
    return tuple(comparisons)


def _report(conn: sqlite3.Connection, bench: Benchmark, env: Environment, tasks: list[Task]) -> Report:
    entries = {**bench.candidates, **bench.jurors}
    families = {name: env.catalog.lookup(entry.model)[0] for name, entry in entries.items()}
    cells = {cell.key: cell for cell in current_cells(conn, bench, env, tasks)}
    rows = _rows(conn, cells)
    rows_by: dict[tuple[str, str], list[_Row]] = {}
    for row in rows:
        rows_by.setdefault((row.cell.candidate or row.cell.entry, row.cell.task_id), []).append(row)

    task_reports = [
        TaskReport(task.id, tuple(
            _candidate_report(conn, bench, families, task, name, rows_by.get((name, task.id), []))
            for name in bench.candidates
        ))
        for task in tasks
    ]
    return Report(
        warnings=_warnings(bench, rows), jurors=bool(bench.jurors), tasks=tuple(task_reports),
        failures=_failures(rows), usage=_usage(env, bench, rows),
        comparisons=_comparisons(bench, task_reports, rows_by),
    )


def read_report(bench: Benchmark, env: Environment, task: str | None = None) -> Report:
    """Summarize the current rows, of one task when ``task`` is given. Reads the index read-only,
    takes no lock and never creates it."""
    tasks = select_tasks(bench, task)

    results = store.results_dir(bench.root)
    with store.open_reader(results) as conn:
        if conn is None:
            raise InputError(f"no results index in {results}; run the benchmark first")
        try:
            return _report(conn, bench, env, tasks)
        except sqlite3.Error as exc:
            raise InputError(f"{results / store.INDEX}: {exc}") from exc


# --- render -----------------------------------------------------------------------------------


def _number(value: int | None) -> str:
    return "-" if value is None else str(value)


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _checks_text(checks: Checks | None) -> str:
    return "-" if checks is None else f"{checks.passed}/{checks.total}"


def _flag_text(name: str, counts: tuple[int, int], samples: int) -> str:
    yes, known = counts
    text = f"{name} {yes}/{known}"
    return text if known == samples else f"{text} ({samples - known} unknown)"


def _candidate_lines(candidate: CandidateReport, jurors: bool) -> list[str]:
    parts = [f"candidate {candidate.entry}", f"samples {candidate.samples}/{candidate.planned}"]
    if jurors:
        parts += [
            f"mean {_score(candidate.mean)}", f"min {_score(candidate.low)}", f"max {_score(candidate.high)}"
        ]
    parts += [
        f"checks {_checks_text(candidate.checks)}",
        _flag_text("model_mismatch", candidate.model_mismatch, candidate.samples),
    ]
    lines = ["  " + "  ".join(parts)]
    lines += [f"    sample {sample}  output {output_id}  {path}" for sample, output_id, path in candidate.outputs]
    if not jurors:
        return lines

    # family: scores from jurors of the candidate's own family, left out of the rest.
    rows = [("item", "mean", "min", "max", "n", "family")] + [
        (item.item_id, _score(item.mean), _number(item.low), _number(item.high), str(item.count),
         ",".join(map(str, item.family)))
        for item in candidate.items
    ]
    width = max(len(row[0]) for row in rows)
    for item_id, mean, low, high, count, family in rows:
        lines.append(f"    {item_id:<{width}}  {mean:>5}  {low:>3}  {high:>3}  {count:>2}  {family}".rstrip())
    counts = "  ".join(f"{severity} {count}" for severity, count in candidate.findings.items())
    lines.append(f"    findings  {counts}")
    return lines


def _failure_line(group: FailureGroup) -> str:
    where = f"{group.task_id} sample {group.sample}"
    if group.kind == "candidate":
        what = f"candidate {group.entry} {where}"
    elif group.kind == "check":
        what = f"check {where} of {group.candidate} ({group.output_id})"
    else:
        what = f"juror {group.entry} on {group.output_id} ({group.candidate} {where})"
    return f"  {what}: {group.failures} failed, latest {group.latest_class}"


def _usage_table(usage: tuple[UsageGroup, ...]) -> list[str]:
    """Token sums and their list-price USD from the catalog rates, blank without one."""
    header = ("role", "entry", "runs", *USAGE_TOKENS, "usd")
    rows = [header] + [
        (group.role, group.entry, str(group.runs), _number(group.input), _number(group.cached_input),
         _number(group.cache_write), _number(group.output),
         "" if group.usd is None else f"{group.usd:.4f}")
        for group in usage
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    # Text columns align left, counts right.
    return [
        "  " + "  ".join(
            cell.ljust(width) if column < 2 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths))
        ).rstrip()
        for row in rows
    ]


def _side_text(side: Side, jurors: bool) -> str:
    """The juror mean with jurors, plus the check counts when the task has checks, so a split
    between the two shows; else the check counts alone."""
    if not jurors:
        return f"{side.entry} {_checks_text(side.checks)}"
    text = f"{side.entry} {_score(side.mean)}"
    return text if side.checks is None else f"{text} checks {_checks_text(side.checks)}"


def _comparison_lines(comparison: Comparison) -> list[str]:
    """One line per task with both sides, the delta, the flags and one-side components."""
    lines = [
        f"setup comparison {comparison.base} ({comparison.base_setup}) vs "
        f"{comparison.other} ({comparison.other_setup}): "
        f"{comparison.harness} {comparison.model} {comparison.effort}"
    ]
    for task in comparison.tasks:
        delta = "-" if task.delta is None else f"{task.delta:+.2f}"
        parts = [
            f"task {task.task_id}", _side_text(task.base, comparison.jurors),
            _side_text(task.other, comparison.jurors), f"delta {delta}",
        ]
        parts += [flag for flag, on in (("load!", task.load), ("version!", task.version)) if on]
        for side, only in ((task.base, task.only_base), (task.other, task.only_other)):
            if only:
                parts.append(f"only {side.entry}: {', '.join(only)}")
        lines.append("  " + "  ".join(parts))
    return lines


def render(report: Report) -> str:
    lines = [f"warning: {warning}" for warning in report.warnings]

    def section(body: list[str]) -> None:
        if lines and lines[-1]:
            lines.append("")
        lines.extend(body)

    for task in report.tasks:
        body = [f"task {task.task_id}"]
        for candidate in task.candidates:
            body += _candidate_lines(candidate, report.jurors)
        section(body)
    if report.failures:
        section(["failures", *(_failure_line(group) for group in report.failures)])
    if report.usage:
        section(["tokens", *_usage_table(report.usage)])
    for comparison in report.comparisons:
        section(_comparison_lines(comparison))
    return "\n".join(lines) + "\n" if lines else ""
