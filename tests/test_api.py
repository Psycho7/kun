"""The public API in `kun` and the rule that cli.py uses nothing else."""

import ast
from importlib import metadata
import inspect
from pathlib import Path
import sys

import kun
from kun import cli

DESIGN_API = (
    "load_benchmark",
    "Environment",
    "plan",
    "run",
    "read_report",
    "render",
    "build_setup",
    "Adapter",
    "ParseResult",
    "RunFiles",
    "ProbeFacts",
    "InputError",
    "Dispatched",
    "Finished",
    "Throttled",
    "EntryStopped",
    "WriteBack",
    "Summary",
    "Report",
    "Benchmark",
    "RunOutcome",
    "Job",
    "Failure",
    "__version__",
)


def test_build_setup_signature_matches_the_design():
    params = inspect.signature(kun.build_setup).parameters

    assert [(name, param.kind, param.default) for name, param in params.items()] == [
        ("name", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
        ("env", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
        ("rebuild", inspect.Parameter.POSITIONAL_OR_KEYWORD, False),
        ("runtime", inspect.Parameter.KEYWORD_ONLY, None),
    ]


def test_all_resolves_and_covers_the_design_api():
    missing = [name for name in kun.__all__ if not hasattr(kun, name)]

    assert missing == []
    assert len(set(kun.__all__)) == len(kun.__all__)
    assert set(DESIGN_API) <= set(kun.__all__)
    assert "Declared" not in kun.__all__


def test_star_import_gives_exactly_all():
    namespace: dict[str, object] = {}
    exec("from kun import *", namespace)

    assert set(namespace) - {"__builtins__"} == set(kun.__all__)


def test_version_comes_from_package_metadata():
    assert kun.__version__ == metadata.version("kun-bench")


def test_environment_loads():
    assert callable(kun.Environment.load)


def _imports(tree: ast.AST) -> list[tuple[str, tuple[str, ...]]]:
    """Each import as (module, names); a plain ``import a.b`` gives ("a.b", ())."""
    found: list[tuple[str, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, ()) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "cli.py uses a relative import"
            found.append((node.module or "", tuple(alias.name for alias in node.names)))
    return found


def _violations(source: str) -> list[str]:
    bad: list[str] = []
    for module, names in _imports(ast.parse(source)):
        top = module.split(".")[0]
        if module == "kun":
            bad.extend(f"kun.{name}" for name in names if name not in kun.__all__)
        elif top == "kun" or top not in sys.stdlib_module_names and top != "__future__":
            bad.append(module)
    return bad


def test_cli_imports_only_public_kun_names_and_the_stdlib():
    source = Path(cli.__file__).read_text(encoding="utf-8")

    assert _violations(source) == []


def test_the_import_check_catches_internal_and_third_party_imports():
    source = (
        "import os\n"
        "from kun import run, store\n"
        "from kun.runtime import DockerRuntime\n"
        "import kun.cli\n"
        "import pydantic\n"
    )

    assert _violations(source) == ["kun.store", "kun.runtime", "kun.cli", "pydantic"]
