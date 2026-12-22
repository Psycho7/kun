"""Kun: compare model and harness configurations on benchmarks."""

from importlib.metadata import version

from kun.adapters import (
    Adapter,
    Components,
    ParseResult,
    PlacedFile,
    Placement,
    ProbeFacts,
    RunFiles,
    Tokens,
)
from kun.benchmark import Benchmark, load_benchmark
from kun.cells import Cell
from kun.classify import Failure
from kun.core import InputError
from kun.credentials import SetupSecrets
from kun.environment import Environment
from kun.example import init as init_example
from kun.executor import RunOutcome
from kun.planning import Plan, plan
from kun.report import Report, read_report, render
from kun.runner import run
from kun.runtime import Runtime
from kun.scheduler import (
    Dispatched,
    EntryStopped,
    Finished,
    ImageChanged,
    Job,
    NotStarted,
    SchedulerEvent,
    Summary,
    Throttled,
    WriteBack,
)
from kun.setups import SetupImage, build_setup, list_setups, new_setup

__version__ = version("kun-bench")

__all__ = [
    "Adapter",
    "Benchmark",
    "Cell",
    "Components",
    "Dispatched",
    "EntryStopped",
    "Environment",
    "Failure",
    "Finished",
    "ImageChanged",
    "InputError",
    "Job",
    "NotStarted",
    "ParseResult",
    "PlacedFile",
    "Placement",
    "Plan",
    "ProbeFacts",
    "Report",
    "RunFiles",
    "RunOutcome",
    "Runtime",
    "SchedulerEvent",
    "SetupImage",
    "SetupSecrets",
    "Summary",
    "Throttled",
    "Tokens",
    "WriteBack",
    "__version__",
    "build_setup",
    "init_example",
    "list_setups",
    "load_benchmark",
    "new_setup",
    "plan",
    "read_report",
    "render",
    "run",
]
