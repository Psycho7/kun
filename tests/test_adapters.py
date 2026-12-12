"""Adapter registry and placement."""

from pathlib import Path

from world_fixtures import make_world, write_output

import kun.adapters
from kun.adapters import ADAPTERS, Adapter, ParseResult, ProbeFacts
from kun.adapters.claude_code import ClaudeCode
from kun.adapters.codex import Codex
from kun.report import read_report


class Pi(Adapter):
    """A third adapter: one module's worth of code, registered by one ADAPTERS line."""

    name = "pi"
    binary = "pi"
    login_paths = (".pi/auth.json",)
    session_paths = (".pi/sessions",)
    config_prefix = ".pi"
    config_env = "PI_HOME"

    def command(self, model, effort):
        return ["pi", "--model", model, "--effort", effort]

    def probe_paths(self, home, image_env):
        return (self.config_dir(home, image_env),)

    def parse_probe(self, files, home, image_env):
        return ProbeFacts(home=home, config_dir=self.config_dir(home, image_env))

    def parse(self, files):
        return ParseResult(reported_model="pi-model")


def test_builtins_are_in_the_static_registry() -> None:
    assert isinstance(ADAPTERS["claude-code"], ClaudeCode)
    assert isinstance(ADAPTERS["codex"], Codex)
    assert {name: adapter.name for name, adapter in ADAPTERS.items()} == {name: name for name in ADAPTERS}


def test_no_entry_point_loader_is_left() -> None:
    assert not hasattr(kun.adapters, "load_adapters")
    assert not hasattr(kun.adapters, "ENTRY_POINT_GROUP")


def test_third_adapter_runs_one_cell_through_plan_executor_and_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(ADAPTERS, "pi", Pi())
    world = make_world(tmp_path)
    toml = world.root / "benchmark.toml"
    toml.write_text(toml.read_text().replace('harness = "claude-code"', 'harness = "pi"', 1))
    seen = {}

    def pi(call) -> int:
        seen["argv"] = call.argv
        write_output(call, "DESIGN.md", b"A pi design.\n")
        return 0

    world.agents["pi"] = pi

    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    assert seen["argv"][:1] == ("pi",)
    report = read_report(world.bench(), world.env())
    (task,) = report.tasks
    (opus,) = task.candidates
    assert (opus.entry, opus.samples) == ("opus", 1)
    assert [(group.role, group.entry, group.runs) for group in report.usage if group.entry == "opus"] == [
        ("candidate", "opus", 1)
    ]


def test_api_key_source_defaults_to_none_on_the_adapter() -> None:
    assert Adapter.api_key_source is None
    assert Codex.api_key_source is None
    assert ClaudeCode.api_key_source == "ANTHROPIC_API_KEY"
