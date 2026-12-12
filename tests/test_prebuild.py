"""Runner: images are built and probed once before scheduling, on FakeRuntime."""

from __future__ import annotations

from pathlib import Path
import re
import threading
import time

import pytest
from world_fixtures import World, _write, make_world
from test_runner import CHECK_RUN, TWO_CANDIDATES, in_thread, run_all, summary

from kun import cli, store
from kun import runtime as kun_runtime
from kun.adapters.claude_code import ClaudeCode
from fake_runtime import Call
from kun.probe import Prober
from kun.runtime import BuildError, Cancelled
from kun.setups import new_setup, resolve_guard, resolve_setup

# Long enough for concurrent first cells to overlap inside a build or a probe.
OVERLAP_S = 0.1
LOG = re.compile(r"builds/\S+\.log")

JUROR_SETUP = """\
[output]
files = ["DESIGN.md"]

[[rubric]]
id = "fit"
text = "Fits the task."

[candidates.opus]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[jurors.sol]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
setup = "jury"

[jurors.ana]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"
setup = "jury"
"""


def stock_tag(world: World) -> str:
    return resolve_setup("stock", world.config / "setups").tag


def fake_build(world: World, fail: set[str] | None = None) -> list[str]:
    """Replaces the runtime's build: records each call (also in runtime.calls, for ordering),
    then registers a working image for the tag, or fails when the tag is in ``fail``."""
    builds: list[str] = []
    fail = fail or set()

    def build(tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        builds.append(tag)
        world.runtime.calls.append(Call("build", {"tag": tag}))
        time.sleep(OVERLAP_S)
        if tag in fail:
            raise BuildError(f"docker build {tag} failed with exit 1", "step 3: boom\n")
        harness = world._guard_harness if tag == resolve_guard().tag else world._image_harness
        world.runtime.register_image(
            tag, id=f"sha256:{tag}", env={"PATH": "/usr/bin"}, user="agent", harness=harness
        )
        return f"built {tag}\n"

    world.runtime.build = build
    return builds


def drop_image(world: World, tag: str) -> None:
    del world.runtime._images[tag]


def created(world: World, role: str) -> list[int]:
    """Indexes in runtime.calls of the containers created with ``role``."""
    return [
        index for index, call in enumerate(world.runtime.calls)
        if call.method == "create" and call.args["spec"].labels.get("kun.role") == role
    ]


def rows(world: World) -> list[tuple]:
    with store.open_reader(world.results) as conn:
        if conn is None:
            return []
        return conn.execute(
            "SELECT kind, status, failure_class, started, error FROM runs ORDER BY id"
        ).fetchall()


def two_candidates(tmp_path: Path, checks: str | None = None) -> World:
    world = make_world(tmp_path, checks=checks)
    _write(world.root / "benchmark.toml", TWO_CANDIDATES)
    credentials = world.config / "credentials.toml"
    _write(credentials, credentials.read_text() + '\n[anthropic-b]\nenv = { CLAUDE_CODE_OAUTH_TOKEN = "b" }\n', 0o600)
    return world


# --- build once -------------------------------------------------------------------------------


def test_concurrent_first_cells_of_one_setup_build_once_before_dispatch(tmp_path: Path):
    world = two_candidates(tmp_path)
    drop_image(world, stock_tag(world))
    builds = fake_build(world)

    events = run_all(world, jobs=4)

    assert builds == [stock_tag(world)]
    assert summary(events).exit_code == 0
    build_index = next(i for i, call in enumerate(world.runtime.calls) if call.method == "build")
    assert build_index < min(created(world, "guard"))


def test_a_failed_build_records_image_build_for_every_pending_cell_with_one_log(tmp_path: Path):
    world = two_candidates(tmp_path, checks=CHECK_RUN)
    # One earlier ok candidate, so its check and juror cells are pending too.
    world.execute("candidate")
    world.runtime.calls.clear()
    tag = stock_tag(world)
    drop_image(world, tag)
    builds = fake_build(world, fail={tag})

    events = run_all(world, jobs=4)

    assert builds == [tag]
    assert world.runtime.calls == [call for call in world.runtime.calls if call.method != "create"]
    found = rows(world)[1:]
    kinds = sorted(kind for kind, *_ in found)
    assert kinds == ["candidate"] * 3 + ["check", "juror"]
    for kind, status, failure_class, started, error in found:
        expected = "check_error" if kind == "check" else "image_build"
        assert (status, failure_class, started) == ("failed", expected, 0), kind
    logs = {LOG.search(error).group(0) for *_, error in found}
    (log,) = logs
    assert "boom" in (world.results / log).read_text()
    result = summary(events)
    assert result.exit_code == 1 and len(result.failed) == len(found)


def test_a_timed_out_build_is_kept_for_every_cell_of_its_tag_with_one_log(tmp_path: Path):
    world = two_candidates(tmp_path)
    tag = stock_tag(world)
    drop_image(world, tag)
    builds: list[str] = []

    def build(tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        builds.append(tag)
        raise kun_runtime.TimedOut(f"docker build -t {tag} - timed out after 3600 s")

    world.runtime.build = build

    events = run_all(world, jobs=4)

    assert builds == [tag]
    found = rows(world)
    assert [kind for kind, *_ in found] == ["candidate"] * 4
    for _, status, failure_class, started, error in found:
        assert (status, failure_class, started) == ("failed", "image_build", 0)
        assert "timed out after 3600 s" in error
    (log,) = {LOG.search(error).group(0) for *_, error in found}
    assert "timed out after 3600 s" in (world.results / log).read_text()
    assert summary(events).exit_code == 1


def test_a_failed_guard_build_is_environment_and_check_error_with_one_log(tmp_path: Path):
    world = make_world(tmp_path, checks=CHECK_RUN)
    world.execute("candidate")
    world.runtime.calls.clear()
    guard = resolve_guard().tag
    drop_image(world, guard)
    builds = fake_build(world, fail={guard})

    events = run_all(world)

    assert builds == [guard]
    assert created(world, "agent") == created(world, "guard") == created(world, "check") == []
    found = sorted(rows(world)[1:])
    assert [(kind, failure_class, started) for kind, _, failure_class, started, _ in found] == [
        ("check", "check_error", 0), ("juror", "environment", 0),
    ]
    assert len({LOG.search(error).group(0) for *_, error in found}) == 1
    assert summary(events).exit_code == 1


# --- probe once -------------------------------------------------------------------------------


def test_probes_run_once_per_image_and_adapter_before_dispatch(tmp_path: Path):
    world = two_candidates(tmp_path, checks=CHECK_RUN)
    run = world.runtime.run

    def slow_probe(cid, stdin, stdout, stderr, timeout_s):
        time.sleep(OVERLAP_S)
        return run(cid, stdin, stdout, stderr, timeout_s)

    world.runtime.run = slow_probe

    events = run_all(world, jobs=4)

    assert summary(events).exit_code == 0
    # Two containers per probe: claude for the candidates and their checks, codex for the jurors.
    probes = created(world, "probe")
    assert len(probes) == 4
    assert probes[1] < min(created(world, "guard"))


def test_the_prober_probes_once_for_concurrent_callers(tmp_path: Path):
    world = make_world(tmp_path)
    run = world.runtime.run

    def slow(cid, stdin, stdout, stderr, timeout_s):
        time.sleep(OVERLAP_S)
        return run(cid, stdin, stdout, stderr, timeout_s)

    world.runtime.run = slow
    prober = Prober(world.runtime)
    threads = [
        threading.Thread(target=prober.probe, args=(stock_tag(world), ClaudeCode())) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(created(world, "probe")) == 2


def test_every_referenced_setup_is_built_and_probed_before_phase_1(tmp_path: Path):
    world = make_world(tmp_path)
    _write(world.root / "benchmark.toml", JUROR_SETUP)
    jury = resolve_setup("jury", new_setup("jury", world.env()).parent).tag
    builds = fake_build(world)

    events = run_all(world, jobs=4)

    # Only jurors use "jury", and none can run before the candidate; it is built up front anyway.
    assert builds == [jury]
    build_index = next(i for i, call in enumerate(world.runtime.calls) if call.method == "build")
    first_agent = min(created(world, "agent"))
    assert build_index < first_agent
    # stock with claude, jury with codex and claude: two containers per probe.
    probes = created(world, "probe")
    assert len(probes) == 6
    assert build_index < min(probes) and max(probes) < first_agent
    jurors = [row for row in rows(world) if row[0] == "juror"]
    assert len(jurors) == 2
    assert all(failure_class != "image_build" for _, _, failure_class, _, _ in jurors)
    # The fake claude writes no scores, so juror ana may fail for that; nothing is left unrun.
    assert len(summary(events).failed) + summary(events).ok == 3


def test_setups_build_one_at_a_time(tmp_path: Path):
    world = make_world(tmp_path)
    _write(world.root / "benchmark.toml", JUROR_SETUP)
    new_setup("jury", world.env())
    drop_image(world, stock_tag(world))
    drop_image(world, resolve_guard().tag)
    running, overlaps = [0], []
    real = fake_build(world)
    build = world.runtime.build

    def serial(tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        running[0] += 1
        overlaps.append(running[0])
        try:
            return build(tag, context_tar, rebuild)
        finally:
            running[0] -= 1

    world.runtime.build = serial

    events = run_all(world, jobs=4)

    assert len(real) == 3
    assert max(overlaps) == 1
    last_build = max(i for i, call in enumerate(world.runtime.calls) if call.method == "build")
    assert last_build < min(created(world, "probe"))
    assert all(failure_class != "image_build" for _, _, failure_class, _, _ in rows(world))
    assert len(summary(events).failed) + summary(events).ok == 3


def test_nothing_is_built_when_no_cell_is_missing(tmp_path: Path):
    world = make_world(tmp_path)
    run_all(world)
    drop_image(world, stock_tag(world))
    builds = fake_build(world)

    events = run_all(world)

    assert builds == []
    assert summary(events).exit_code == 0


# --- executor ---------------------------------------------------------------------------------


def test_the_executor_never_builds(tmp_path: Path):
    world = make_world(tmp_path)
    drop_image(world, stock_tag(world))
    builds = fake_build(world)

    outcome = world.execute("candidate")

    assert builds == []
    assert outcome.failure.failure_class == "image_build"
    assert stock_tag(world) in outcome.failure.error
    assert created(world, "guard") == created(world, "agent") == []


# --- stop and dry run -------------------------------------------------------------------------


def test_a_stop_during_pre_build_returns_promptly_with_no_rows(tmp_path: Path):
    world = two_candidates(tmp_path)
    drop_image(world, stock_tag(world))
    stop = threading.Event()

    def build(tag: str, context_tar: bytes, rebuild: bool = False) -> str:
        stop.set()
        cancel = world.runtime.cancel_event()
        assert cancel is not None and cancel.wait(5)
        raise Cancelled(f"docker build {tag} was cancelled by a stop")

    world.runtime.build = build
    events: list = []
    errors = in_thread(lambda: events.extend(run_all(world, jobs=4, stop=stop)))

    assert errors == []
    assert rows(world) == []
    assert created(world, "probe") == created(world, "guard") == created(world, "agent") == []
    result = summary(events)
    assert result.failed == ()
    assert sorted(item.reason for item in result.not_started) == ["interrupted"] * 4


def test_dry_run_touches_no_runtime(tmp_path: Path, monkeypatch, capsys):
    world = make_world(tmp_path)
    drop_image(world, stock_tag(world))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(cli, "_runtime", lambda: world.runtime)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", str(world.root), "--dry-run"])

    assert exc.value.code == 0
    assert "missing candidate" in capsys.readouterr().out
    assert world.runtime.calls == []
