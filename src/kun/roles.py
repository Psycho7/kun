"""Roles as data: the prompt each role renders, the juror's /kun/input view, and each role's validator."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import re
from string import Template
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from kun.benchmark import Benchmark, Output, RubricItem, Task
from kun.core import DATE_SUFFIX, InputError

# Fixed container paths, so a rendered prompt is final.
OUTPUT_DIR = "/kun/output"
INPUT_DIR = "/kun/input"
SCORES_FILE = "scores.json"
DIFF_FILE = "diff.patch"
# A run's collected output files, under its artifact dir.
OUTPUT_ARTIFACT = "output"

FailureClass = Literal["missing_output", "invalid_scores"]

Severity = Literal["critical", "major", "should-fix", "nit"]
SEVERITIES: tuple[str, ...] = get_args(Severity)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Finding(_Strict):
    severity: Severity
    item: str = Field(min_length=1)
    # Omitted for a missing element.
    quote: str | None = None
    evidence: str = Field(min_length=1)
    issue: str = Field(min_length=1)


class ScoreItem(_Strict):
    id: str = Field(min_length=1)
    score: int = Field(ge=1, le=10)
    why: str = Field(min_length=1)


class Scores(_Strict):
    findings: list[Finding]
    items: list[ScoreItem]
    summary: str = Field(min_length=1)


def validate_scores(raw_json: str | bytes, expected_ids: Iterable[str]) -> Scores:
    """Parse a fixed score shape and require each checklist id exactly once."""
    expected = list(expected_ids)
    scores = Scores.model_validate_json(raw_json)
    actual = Counter(item.id for item in scores.items)
    missing = sorted(set(expected) - actual.keys())
    extra = sorted(actual.keys() - set(expected))
    duplicate = sorted(item_id for item_id, count in actual.items() if count > 1)
    if missing or extra or duplicate:
        raise ValueError(
            f"checklist ids mismatch: missing={missing}, extra={extra}, duplicate={duplicate}"
        )
    unknown = sorted({finding.item for finding in scores.findings} - set(expected))
    if unknown:
        raise ValueError(f"findings name unknown item(s): {unknown}")
    return scores


# Claude Code's 1M-context marker, e.g. glm-5.3[1m].
_CONTEXT_SUFFIX = re.compile(r"\[1m\]$", re.IGNORECASE)


def strip_context_suffix(model: str) -> str:
    return _CONTEXT_SUFFIX.sub("", model)


def model_mismatch(reported: str | None, expected: str | None) -> bool | None:
    """False for the configured model or a dated variant of it, True otherwise, None when unknown.

    claude-haiku-4-5-20251001 matches claude-haiku-4-5; glm-5.3-flash does not match glm-5.3.
    """
    if not reported or not expected:
        return None
    reported = strip_context_suffix(reported)
    expected = strip_context_suffix(expected)
    return re.fullmatch(re.escape(expected) + f"(?:{DATE_SUFFIX})?", reported) is None


def format_checklist(rubric: Iterable[RubricItem]) -> str:
    return json.dumps(
        [{"id": item.id, "text": item.text} for item in rubric], ensure_ascii=False, indent=2
    )


def _substitute(name: str, template: str, values: dict[str, str]) -> str:
    # load_benchmark already rejects identifiers a role can't have; this keeps render consistent.
    try:
        return Template(template).substitute(values)
    except (KeyError, ValueError) as exc:
        raise InputError(f"{name}: template variable not available: {exc}") from exc


def _single_output_path(bench: Benchmark) -> dict[str, str]:
    if len(bench.output.files) != 1:
        return {}
    return {"output_path": f"{OUTPUT_DIR}/{bench.output.files[0]}"}


def render_candidate(bench: Benchmark, task: Task) -> str:
    """The candidate prompt exactly as it goes on stdin."""
    values = {"task_prompt": task.prompt.strip(), "output_dir": OUTPUT_DIR, **_single_output_path(bench)}
    return _substitute("candidate.md", bench.candidate_template, values)


def render_juror(bench: Benchmark, task: Task, output_id: str, document: str | None) -> str:
    """The juror prompt exactly as it goes on stdin; ``document`` is the single output file's text."""
    values = {
        "task_prompt": task.prompt.strip(),
        "checklist": format_checklist(bench.rubric),
        "output_id": output_id,
        "output_dir": OUTPUT_DIR,
        "output_path": f"{OUTPUT_DIR}/{SCORES_FILE}",
        "diff_path": f"{INPUT_DIR}/{DIFF_FILE}",
    }
    if document is not None:
        values["document"] = document
    return _substitute("juror.md", bench.juror_template, values)


def candidate_document(results: Path, bench: Benchmark, run_id: int, artifact_dir: str) -> str | None:
    """The stored candidate run's single output file as text, for ``${document}``; None when the
    juror template doesn't use it."""
    if "document" not in Template(bench.juror_template).get_identifiers():
        return None

    path = results / artifact_dir / OUTPUT_ARTIFACT / bench.output.files[0]
    try:
        # Bytes, not read_text: newline translation would hand jurors LF for a CRLF document.
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError as exc:
        raise InputError(f"run {run_id}: cannot read candidate output {path}: {exc.strerror}") from exc


def check_juror_input(outputs_dir: Path) -> None:
    """Collected outputs become the juror's /kun/input next to ``diff.patch``: no output may take
    that name, and only regular files and directories go in."""
    if (outputs_dir / DIFF_FILE).exists() or (outputs_dir / DIFF_FILE).is_symlink():
        raise ValueError(f"an output file is named {DIFF_FILE}, which /kun/input reserves")
    for path in outputs_dir.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"{path}: collected outputs hold only regular files and directories")


@dataclass(frozen=True)
class CandidateResult:
    failure: FailureClass | None
    error: str | None


@dataclass(frozen=True)
class JurorResult:
    failure: FailureClass | None
    error: str | None
    scores: Scores | None


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_size > 0


def validate_candidate(output: Output, outputs_dir: Path, diff: str) -> CandidateResult:
    """The output spec decides failure: every declared item must hold, the files and, with
    ``workspace``, a changed workspace.

    ``diff`` is the ignore-filtered diff.patch.
    """
    missing = [name for name in output.files if not _nonempty_file(outputs_dir / name)]
    if missing:
        error = f"declared output missing or empty: {', '.join(missing)}"
        return CandidateResult("missing_output", error)
    # The workspace counts as changed only when the ignore-filtered diff is non-empty.
    if output.workspace and not diff:
        return CandidateResult("missing_output", "workspace unchanged")
    return CandidateResult(None, None)


def validate_juror(outputs_dir: Path, expected_ids: Iterable[str]) -> JurorResult:
    """scores.json must exist and validate."""
    path = outputs_dir / SCORES_FILE
    if not _nonempty_file(path):
        return JurorResult("missing_output", f"{SCORES_FILE} is missing or empty", None)
    try:
        scores = validate_scores(path.read_bytes(), expected_ids)
    except ValueError as exc:
        return JurorResult("invalid_scores", str(exc), None)
    return JurorResult(None, None, scores)
