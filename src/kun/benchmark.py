"""The benchmark definition: benchmark.toml, the role templates and tasks/<id>/, validated per file."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
from string import Template
from typing import Annotated, Self

from pydantic import Field, TypeAdapter, ValidationError, field_validator, model_validator

from kun.core import Id, InputError, SetupName, StrictModel, load_toml

DEFAULT_IGNORE = ("node_modules", "__pycache__", ".venv", "target")
DEFAULT_SETUP = "stock"
DEFAULT_CHECK_TIMEOUT_S = 600

# Docker's size syntax for --memory and tmpfs sizes, e.g. "512m", "4g".
_SIZE_PATTERN = r"^[1-9][0-9]*[bkmgBKMG]?$"
# Its suffixes: binary units.
SIZE_UNITS = {"": 1, "b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}
_SHA_PATTERN = r"^[0-9a-f]{40}$"

_CANDIDATE_IDENTIFIERS = frozenset({"task_prompt", "output_dir", "output_path"})
_JUROR_IDENTIFIERS = frozenset(
    {"task_prompt", "checklist", "output_id", "output_dir", "output_path", "diff_path", "document"}
)
# Identifiers that name the candidate's single output file, so they need exactly one in [output].files.
_SINGLE_FILE_IDENTIFIERS = {"candidate.md": {"output_path"}, "juror.md": {"document"}}

Size = Annotated[str, Field(pattern=_SIZE_PATTERN)]


def size_bytes(size: str) -> int:
    """Docker's size syntax ("512m", "2g") in bytes."""
    suffix = size[-1].lower() if size[-1].isalpha() else ""
    return int(size[: len(size) - len(suffix)]) * SIZE_UNITS[suffix]


class Limits(StrictModel):
    memory: Size = "4g"
    cpus: Annotated[int | float, Field(gt=0)] = 2
    pids: Annotated[int, Field(gt=0)] = 2048
    workspace: Size = "2g"


class Output(StrictModel):
    files: tuple[str, ...] = ()
    workspace: bool = False
    ignore: tuple[str, ...] = DEFAULT_IGNORE

    @field_validator("files")
    @classmethod
    def _relative_unique(cls, files: tuple[str, ...]) -> tuple[str, ...]:
        # Normalized first, so "./A.md" and "A.md" are one file and the key sees one spelling.
        normalized = []
        for name in files:
            path = PurePosixPath(name)
            if not path.parts or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"output file must be a relative path inside the output dir: {name!r}")
            normalized.append(path.as_posix())
        _reject_duplicates("output file", normalized)
        return tuple(normalized)

    @model_validator(mode="after")
    def _declares_something(self) -> Self:
        if not self.files and not self.workspace:
            raise ValueError("[output] must declare files, workspace = true, or both")
        return self


class RubricItem(StrictModel):
    id: Id
    text: Annotated[str, Field(min_length=1)]


class Entry(StrictModel):
    """A candidate or juror. credentials None means the model family's default entry."""

    harness: Id
    model: Annotated[str, Field(min_length=1)]
    effort: Annotated[str, Field(min_length=1)]
    setup: SetupName = DEFAULT_SETUP
    credentials: Id | None = None


class _BenchmarkFile(StrictModel):
    samples: Annotated[int, Field(gt=0)] = 1
    timeout: Annotated[int, Field(gt=0)] = 3600
    limits: Limits = Limits()
    # Validating the empty default rejects a missing [output] like an empty one.
    output: Output = Field(default={}, validate_default=True)
    rubric: tuple[RubricItem, ...] = ()
    candidates: dict[Id, Entry] = Field(default_factory=dict)
    jurors: dict[Id, Entry] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        _reject_duplicates("rubric id", [item.id for item in self.rubric])
        if self.jurors and not self.rubric:
            raise ValueError("a benchmark with jurors needs at least one [[rubric]] item")
        both = sorted(self.candidates.keys() & self.jurors.keys())
        if both:
            raise ValueError(f"names must be unique across candidates and jurors: {', '.join(both)}")
        return self


class _TaskFile(StrictModel):
    repo: Path | None = None
    sha: Annotated[str, Field(pattern=_SHA_PATTERN)] | None = None
    check_timeout: Annotated[int, Field(gt=0)] = DEFAULT_CHECK_TIMEOUT_S

    @model_validator(mode="after")
    def _repo_with_sha(self) -> Self:
        if (self.repo is None) != (self.sha is None):
            raise ValueError("repo and sha must be given together, or neither (greenfield)")
        return self


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    repo: Path | None
    sha: str | None
    check_timeout: int
    checks: Path | None
    reference: Path | None


@dataclass(frozen=True)
class Benchmark:
    root: Path
    samples: int
    timeout: int
    limits: Limits
    output: Output
    rubric: tuple[RubricItem, ...]
    candidates: dict[str, Entry]
    jurors: dict[str, Entry]
    candidate_template: str
    juror_template: str
    tasks: tuple[Task, ...]


def _reject_duplicates(what: str, values) -> None:
    duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate {what}(s): {', '.join(duplicates)}")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"{path}: {exc}") from exc


def _load_template(path: Path, allowed: frozenset[str], output: Output) -> str:
    text = _read_text(path)
    template = Template(text)
    if not template.is_valid():
        raise InputError(f"{path}: invalid $ placeholder")

    used = set(template.get_identifiers())
    unknown = sorted(used - allowed)
    if unknown:
        raise InputError(f"{path}: unknown template identifier(s): {', '.join(unknown)}")

    single = sorted(used & _SINGLE_FILE_IDENTIFIERS[path.name])
    if single and len(output.files) != 1:
        raise InputError(
            f"{path}: {', '.join(single)} needs exactly one file in [output].files, "
            f"found {len(output.files)}"
        )
    return text


def _load_task(task_dir: Path) -> Task:
    try:
        TypeAdapter(Id).validate_python(task_dir.name)
    except ValidationError as exc:
        raise InputError(f"{task_dir}: task directory name is not a valid id") from exc

    # task.toml is optional: without it the task is greenfield with the defaults.
    spec_path = task_dir / "task.toml"
    spec = load_toml(spec_path, _TaskFile) if spec_path.exists() else _TaskFile()
    prompt = _read_text(task_dir / "prompt.md")

    checks = task_dir / "checks"
    if checks.exists():
        run = checks / "run"
        if not run.is_file() or not os.access(run, os.X_OK):
            raise InputError(f"{run}: checks/run must be an executable file")
    else:
        checks = None

    reference = task_dir / "reference"
    return Task(
        id=task_dir.name,
        prompt=prompt,
        repo=None if spec.repo is None else (task_dir / spec.repo).resolve(),
        sha=spec.sha,
        check_timeout=spec.check_timeout,
        checks=checks,
        reference=reference if reference.exists() else None,
    )


def _load_tasks(tasks_dir: Path) -> tuple[Task, ...]:
    try:
        task_dirs = sorted(path for path in tasks_dir.iterdir() if path.is_dir())
    except OSError as exc:
        raise InputError(f"{tasks_dir}: {exc}") from exc

    tasks = tuple(_load_task(task_dir) for task_dir in task_dirs)

    # Cell keys carry no task id, so two tasks with the same prompt and snapshot would share cells.
    seen: dict[tuple[bytes, str | None], str] = {}
    for task in tasks:
        identity = (task.prompt.encode("utf-8"), task.sha)
        if identity in seen:
            raise InputError(
                f"{tasks_dir}: tasks {seen[identity]} and {task.id} have the same prompt and snapshot"
            )
        seen[identity] = task.id
    return tasks


def load_benchmark(path: Path) -> Benchmark:
    """Read and validate the benchmark directory at ``path``; any problem is an InputError."""
    spec = load_toml(path / "benchmark.toml", _BenchmarkFile)
    candidate_template = _load_template(path / "candidate.md", _CANDIDATE_IDENTIFIERS, spec.output)
    juror_template = _load_template(path / "juror.md", _JUROR_IDENTIFIERS, spec.output)

    return Benchmark(
        root=path,
        samples=spec.samples,
        timeout=spec.timeout,
        limits=spec.limits,
        output=spec.output,
        rubric=spec.rubric,
        candidates=spec.candidates,
        jurors=spec.jurors,
        candidate_template=candidate_template,
        juror_template=juror_template,
        tasks=_load_tasks(path / "tasks"),
    )
