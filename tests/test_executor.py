"""Executor: one candidate or juror run end to end on FakeRuntime."""

from __future__ import annotations

from contextlib import closing
import dataclasses
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import threading
import time

from fake_runtime import FakeRuntime, HarnessCall
import pytest
from world_fixtures import (
    CANDIDATE,
    CANDIDATE_MODEL,
    COMMAND_NOT_FOUND,
    DESIGN,
    GID,
    HOME,
    JUROR_MODEL,
    KILLED,
    SCORES,
    SENTINEL,
    UID,
    VERSION,
    World,
    _write,
    candidate_ok,
    claude_transcript,
    codex_turn,
    juror_ok,
    make_world,
    write_output,
)

from kun import executor, store
from kun.executor import CHECK_ARGV, KUN_INTERRUPTED, PLACE_PREFIX, Executor
from kun.guard import READY_PATH
from kun.planning import plan
from kun.probe import Prober
from kun.roles import render_candidate, render_juror
from kun.setups import resolve_setup
from kun.writer import Writer



def agent_cid(world: World) -> str:
    # The probe's version container runs first; the agent's run is the last.
    return world.calls("run")[-1].args["cid"]


def agent_copy_in(world: World) -> bytes:
    (copy,) = [call for call in world.calls("copy_in") if call.args["cid"] == agent_cid(world)]
    assert copy.args["dest"] == "/"
    return copy.args["tar_bytes"]


# --- candidate and juror end to end -----------------------------------------------------------


def test_candidate_run_end_to_end(world: World):
    outcome = world.execute("candidate")

    assert outcome.status == "ok" and outcome.failure is None
    assert len(outcome.output_id) == 32
    run_dir = world.run_dir(outcome)
    row = world.row(outcome.row_id)
    assert row["status"] == "ok" and row["failure_class"] is None
    assert row["output_id"] == outcome.output_id
    assert row["artifact_dir"] == f"runs/{outcome.run_id}"
    for name in ("run.json", "prompt.md", "transcript.jsonl", "stderr.log", "diff.patch"):
        assert (run_dir / name).is_file(), name
    assert (run_dir / "workspace").is_dir()
    assert (run_dir / "output" / "DESIGN.md").read_bytes() == DESIGN

    bench = world.bench()
    prompt = render_candidate(bench, bench.tasks[0])
    assert (run_dir / "prompt.md").read_text() == prompt
    run = world.calls("run")[-1]
    assert run.args["stdin"] == prompt.encode()
    assert run.args["timeout_s"] == bench.timeout

    assert "input_digest" not in row.keys() and "input_digest" not in world.run_json(outcome)


def test_agent_container_lifecycle(world: World):
    outcome = world.execute("candidate")

    (guard,) = world.specs("guard")
    (agent,) = world.specs("agent")
    (start,) = world.calls("start")
    guard_cid = start.args["cid"]
    assert guard.cap_add == ("NET_ADMIN",)
    assert guard.dns == world.env().dns
    assert guard.network is None
    assert agent.network == f"container:{guard_cid}"
    assert agent.user == f"{UID}:{GID}"
    # The harness binary is the entrypoint, so an image ENTRYPOINT never wraps it.
    assert agent.entrypoint == "claude"
    assert agent.argv == ("-p", "--output-format", "stream-json", "--verbose",
                          "--dangerously-skip-permissions", "--model", CANDIDATE_MODEL,
                          "--effort", "high")
    assert agent.cap_add == () and agent.dns == ()
    results = str(world.results.resolve())
    for spec in (guard, agent):
        assert spec.labels["kun.results"] == results
        assert spec.labels["kun.run"] == outcome.run_id
    assert agent.limits.memory == "4g"
    assert world.runtime.list({}) == []


def test_agent_sees_credentials_by_env_and_file(world: World):
    seen = {}

    def agent(call: HarnessCall) -> int:
        seen["env"] = dict(call.env)
        seen["file"] = call.fs.read(f"{HOME}/.claude/extra.json")
        seen["mode"] = call.fs.node(f"{HOME}/.claude/extra.json").mode
        return candidate_ok(call)

    world.agents["claude"] = agent
    world.execute("candidate")

    assert seen["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == f"{SENTINEL}-oauth"
    assert seen["env"]["GITHUB_TOKEN"] == f"{SENTINEL}-gh"
    assert SENTINEL.encode() in seen["file"]
    assert seen["mode"] == 0o600
    (agent_spec,) = world.specs("agent")
    assert SENTINEL not in repr(agent_spec)


def test_running_row_exists_during_the_run(world: World):
    statuses = []

    def agent(call: HarnessCall) -> int:
        with store.open_reader(world.results) as conn:
            statuses.extend(conn.execute("SELECT kind, status FROM runs").fetchall())
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert statuses == [("candidate", "running")]
    assert world.row(outcome.row_id)["status"] == "ok"


def test_juror_run_end_to_end(world: World):
    candidate = world.execute("candidate")
    seen = {}

    def juror(call: HarnessCall) -> int:
        seen["input"] = {path: node.data for path, node in call.fs.walk("/kun/input")}
        return juror_ok(call)

    world.agents["codex"] = juror
    outcome = world.execute("juror")

    assert outcome.status == "ok", outcome.failure
    row = world.row(outcome.row_id)
    assert row["candidate_run_id"] == candidate.row_id
    assert row["output_id"] == candidate.output_id
    assert row["reported_model"] == JUROR_MODEL
    assert seen["input"]["/kun/input/DESIGN.md"] == DESIGN
    assert "/kun/input/diff.patch" in seen["input"]

    bench = world.bench()
    prompt = render_juror(bench, bench.tasks[0], candidate.output_id, DESIGN.decode())
    assert (world.run_dir(outcome) / "prompt.md").read_text() == prompt
    with store.open_reader(world.results) as conn:
        scores = conn.execute("SELECT item_id, score FROM scores WHERE run_id = ?",
                              (outcome.row_id,)).fetchall()
    assert scores == [("fit", 9)]

    # plan computes the same juror key, so the cell is done.
    juror_cells = [
        cell for entry in plan(world.bench(), world.env()).entries
        for cell in entry.missing if cell.kind == "juror"
    ]
    assert juror_cells == []


def test_juror_session_files_are_collected(world: World):
    world.execute("candidate")
    outcome = world.execute("juror")

    session = world.run_dir(outcome) / "session"
    assert [path.name for path in session.rglob("*.jsonl")] == ["rollout-x.jsonl"]


# --- failure classes and flags ----------------------------------------------------------------


def test_missing_output(world: World):
    def agent(call: HarnessCall) -> int:
        call.stdout.write(claude_transcript())
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "missing_output"
    row = world.row(outcome.row_id)
    assert (row["status"], row["failure_class"]) == ("failed", "missing_output")
    assert row["output_id"] is None
    assert not (world.run_dir(outcome) / "workspace.tar").exists()


def test_invalid_scores(world: World):
    world.execute("candidate")

    def juror(call: HarnessCall) -> int:
        write_output(call, "scores.json", json.dumps({**SCORES, "items": []}).encode())
        codex_turn(call)
        return 0

    world.agents["codex"] = juror
    outcome = world.execute("juror")

    assert outcome.failure.failure_class == "invalid_scores"
    assert world.row(outcome.row_id)["failure_class"] == "invalid_scores"


def test_timeout(tmp_path: Path):
    world = make_world(tmp_path, timeout=1)

    def hang(call: HarnessCall) -> int:
        call.stopped.wait()
        return KILLED

    world.agents["claude"] = hang
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "timeout"
    assert world.runtime.list({}) == []


def test_stored_login_from_the_image_probe(tmp_path: Path):
    world = make_world(tmp_path)
    world.register_setup_image(files={f"{HOME}/.claude/.credentials.json": b"{}"})

    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "stored_login"
    assert ".credentials.json" in outcome.failure.error
    assert world.specs("agent") == [] and world.specs("guard") == []
    assert world.row(outcome.row_id)["failure_class"] == "stored_login"


def test_stored_login_from_an_unexpected_api_key_source(world: World):
    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.stdout.write(claude_transcript(source="apiKeyHelper"))
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "stored_login"
    assert "apiKeyHelper" in outcome.failure.error


def test_model_mismatch_is_a_flag_on_an_ok_run(world: World):
    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.stdout.write(claude_transcript(model="claude-sonnet-5-5"))
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok"
    row = world.row(outcome.row_id)
    assert (row["model_mismatch"], row["reported_model"]) == (1, "claude-sonnet-5-5")
    assert world.run_json(outcome)["flags"]["model_mismatch"] is True


def test_juror_model_mismatch_is_a_flag_on_an_ok_run(world: World):
    world.execute("candidate")

    def juror(call: HarnessCall) -> int:
        write_output(call, "scores.json", json.dumps(SCORES).encode())
        codex_turn(call, model="gpt-other")
        return 0

    world.agents["codex"] = juror
    outcome = world.execute("juror")

    assert outcome.status == "ok"
    assert world.row(outcome.row_id)["model_mismatch"] == 1


def test_oom_kill_is_environment(world: World):
    def agent(call: HarnessCall) -> int:
        call.oom_killed = True
        return KILLED

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "environment"
    assert outcome.failure.error == "out of memory (limits.memory)"


def test_guard_exiting_is_environment(world: World):
    world.guard = lambda call: 1
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "environment"
    assert "guard" in outcome.failure.error
    assert world.specs("agent") == []
    assert world.runtime.list({}) == []


def test_guard_never_ready_is_environment(world: World):
    def silent(call: HarnessCall) -> int:
        call.stopped.wait()
        return KILLED

    world.guard = silent
    world.guard_ready_s = 0.3
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "environment"
    assert world.specs("agent") == []
    assert world.runtime.list({}) == []


def test_probe_failure_keeps_its_class(world: World):
    world.probe_exit = COMMAND_NOT_FOUND
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "harness_missing"


def test_missing_image_is_image_build_and_never_built(tmp_path: Path):
    """The runner builds before scheduling; the executor only checks the tag exists."""
    world = make_world(tmp_path)
    world.runtime = FakeRuntime()
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "image_build"
    assert resolve_setup("stock", world.config / "setups").tag in outcome.failure.error
    assert world.calls("build") == [] and world.calls("create") == []


def test_workspace_members_match_the_snapshot(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("one\n")
    (repo / "b.txt").write_text("same\n")
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                         text=True).stdout.strip()
    world = make_world(tmp_path, repo=(repo, sha))

    def agent(call: HarnessCall) -> int:
        assert call.fs.read("/workspace/b.txt") == b"same\n"
        call.fs.write("/workspace/a.txt", b"two\n", uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    diff = (world.run_dir(outcome) / "diff.patch").read_text()
    assert "--- a/a.txt" in diff and "+two" in diff
    assert "b.txt" not in diff
    workspace = world.run_dir(outcome) / "workspace"
    assert (workspace / "a.txt").read_bytes() == b"two\n"
    assert (workspace / "b.txt").read_bytes() == b"same\n"


def make_repo_world(tmp_path: Path) -> World:
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("one\n")
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                         text=True).stdout.strip()
    return make_world(tmp_path, repo=(repo, sha))


def leftover_files(run_dir: Path) -> list[str]:
    expected = {"run.json", "prompt.md", "transcript.jsonl", "stderr.log", "diff.patch"}
    return sorted(path.name for path in run_dir.iterdir() if path.is_file() and path.name not in expected)


def test_collection_leaves_no_temp_files_and_copies_nothing_out(world: World):
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    assert leftover_files(world.run_dir(outcome)) == []
    assert sorted(path.name for path in world.run_dir(outcome).iterdir() if path.is_dir()) == [
        "output", "session", "workspace",
    ]
    copies = world.calls("copy_out")
    assert [call for call in copies if call.args["cid"] == agent_cid(world)] == []


def test_an_output_named_like_the_juror_diff_is_recorded_as_collection(world: World):
    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        write_output(call, "diff.patch", b"planted")
        call.stdout.write(claude_transcript())
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "collection"
    assert "diff.patch" in outcome.failure.error


def test_output_over_its_cap_is_recorded_as_collection(world: World, monkeypatch: pytest.MonkeyPatch):
    from kun import executor

    monkeypatch.setattr(executor, "OUTPUT_CAP", 1000)

    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", b"x" * 5000)
        call.stdout.write(claude_transcript())
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "collection"
    assert "output" in outcome.failure.error
    assert not (world.run_dir(outcome) / "workspace").exists()
    assert leftover_files(world.run_dir(outcome)) == []


def test_a_workspace_symlink_to_the_checks_path_stays_an_inert_link(tmp_path: Path):
    world = make_repo_world(tmp_path)

    def agent(call: HarnessCall) -> int:
        call.fs.symlink("/workspace/x", "/kun/checks", uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    assert os.readlink(world.run_dir(outcome) / "workspace" / "x") == "/kun/checks"


def test_non_utf8_workspace_names_do_not_fail_the_run(tmp_path: Path):
    world = make_repo_world(tmp_path)

    def agent(call: HarnessCall) -> int:
        call.fs.write("/workspace/caf\udce9.txt", b"bonjour\n", uid=UID, gid=GID)
        call.fs.write("/workspace/tab\there.txt", b"x\n", uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    diff = (world.run_dir(outcome) / "diff.patch").read_text(encoding="utf-8")
    assert '+++ "b/caf\\351.txt"' in diff
    assert '+++ "b/tab\\there.txt"' in diff
    assert b"caf\xe9.txt" in os.listdir(bytes(world.run_dir(outcome) / "workspace"))


# --- records and secrets ----------------------------------------------------------------------


def test_run_json_records_credentials_image_and_harness(world: World):
    outcome = world.execute("candidate")

    record = world.run_json(outcome)
    assert record["kind"] == "candidate"
    assert record["entry"] == CANDIDATE
    assert (record["harness"], record["model"], record["effort"]) == ("claude-code", CANDIDATE_MODEL, "high")
    assert record["setup"] == "stock"
    assert record["context_digest"] == resolve_setup("stock", world.config / "setups").digest
    assert record["image_digest"] == "sha256:stockimage"
    assert record["harness_version"] == VERSION
    assert record["credentials"] == {
        "entry": "anthropic",
        "env": ["CLAUDE_CODE_OAUTH_TOKEN", "ROUTE"],
        "files": [".claude/extra.json"],
        "public": {"ROUTE": "public-route"},
    }
    assert record["setup_secrets"] == {"env": ["GITHUB_TOKEN"], "files": []}
    assert record["status"] == "ok"
    assert "usage" not in record

    row = world.row(outcome.row_id)
    assert row["credentials_name"] == "anthropic"
    assert row["image_digest"] == "sha256:stockimage"
    assert row["harness_version"] == VERSION
    assert row["context_digest"] == record["context_digest"]


def test_run_json_records_the_effort_the_harness_reported(world: World):
    world.execute("candidate")

    outcome = world.execute("juror")

    assert world.run_json(outcome)["reported_effort"] == {"effort": "max"}


def test_stored_paths_are_relative(world: World):
    world.execute("candidate")
    outcome = world.execute("juror")

    for row_id in (outcome.row_id, outcome.row_id - 1):
        row = world.row(row_id)
        for column in ("artifact_dir", "output_path", "transcript_path", "stderr_path"):
            value = row[column]
            assert value and not value.startswith("/") and (world.results / value).exists(), column
    for path in world.run_json(outcome)["artifacts"].values():
        assert not path.startswith("/") and (world.results / path).exists()


def test_sentinel_secret_reaches_no_artifact_or_index(world: World):
    candidate = world.execute("candidate")
    juror = world.execute("juror")
    assert candidate.status == juror.status == "ok"

    files = [path for path in world.results.rglob("*") if path.is_file()]
    assert any(path.name == "index.sqlite3" for path in files)
    for path in files:
        assert SENTINEL.encode() not in path.read_bytes(), path

    # The destination may be recorded; the content may not.
    assert ".claude/extra.json" in (world.run_dir(candidate) / "run.json").read_text()
    # Codex's auth.json is collected for write-back, in memory only.
    (dest, data) = next(iter(juror.write_back.items()))
    assert dest == f"{HOME}/.codex/auth.json" and SENTINEL.encode() in data
    assert SENTINEL not in repr(juror)


# --- row timing and stop ----------------------------------------------------------------------


class RecordingWriter:
    """Passes calls through and records every run status the index held after each call."""

    def __init__(self, inner: Writer) -> None:
        self.inner = inner
        self.statuses: list[str] = []

    def call(self, fn):
        result = self.inner.call(fn)
        rows = self.inner.call(lambda conn: conn.execute("SELECT status FROM runs").fetchall())
        self.statuses.extend(status for (status,) in rows)
        return result


def _probe_missing(world: World) -> None:
    world.probe_exit = COMMAND_NOT_FOUND


def _guard_exits(world: World) -> None:
    world.guard = lambda call: 1


def _stored_login(world: World) -> None:
    world.register_setup_image(files={f"{HOME}/.claude/.credentials.json": b"{}"})


@pytest.mark.parametrize(
    ("setup", "failure_class"),
    [(_probe_missing, "harness_missing"), (_guard_exits, "environment"), (_stored_login, "stored_login")],
)
def test_preflight_failure_writes_a_failed_row_and_never_a_running_one(world: World, setup, failure_class):
    setup(world)
    recorders: list[RecordingWriter] = []

    def wrap(writer: Writer) -> Writer:
        recorders.append(RecordingWriter(writer))
        return recorders[-1]

    outcome = world.execute("candidate", wrap=wrap)

    assert outcome.failure.failure_class == failure_class
    assert not outcome.started
    assert world.rows() == [("candidate", "failed", failure_class)]
    assert "running" not in recorders[0].statuses


def test_running_row_is_written_only_once_the_agent_container_exists(world: World):
    rows_at_create = []
    create = world.runtime.create

    def recording_create(spec):
        if spec.labels.get("kun.role") == "agent":
            rows_at_create.append(world.rows())
        return create(spec)

    world.runtime.create = recording_create
    outcome = world.execute("candidate")

    assert outcome.status == "ok" and outcome.started
    assert rows_at_create == [[]]


def test_stop_during_the_run_records_interrupted_and_still_collects(world: World):
    stop = threading.Event()

    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        stop.set()
        call.stopped.wait()
        return KILLED

    world.agents["claude"] = agent
    outcome = world.execute("candidate", stop=stop)

    assert outcome.started
    assert outcome.failure.failure_class == "interrupted"
    assert world.rows() == [("candidate", "failed", "interrupted")]
    assert [call.args["cid"] for call in world.calls("stop")] == [agent_cid(world)]
    assert (world.run_dir(outcome) / "output" / "DESIGN.md").read_bytes() == DESIGN
    assert world.run_json(outcome)["failure_class"] == "interrupted"
    assert world.runtime.list({}) == []


def test_stop_after_the_agent_is_created_but_before_start_records_aborted(world: World):
    stop = threading.Event()
    copy_path_in = world.runtime.copy_path_in

    def stopping_copy_path_in(cid, source, dest):
        copy_path_in(cid, source, dest)
        stop.set()

    world.runtime.copy_path_in = stopping_copy_path_in
    outcome = world.execute("candidate", stop=stop)

    assert not outcome.started
    assert outcome.failure.failure_class == "aborted"
    assert world.rows() == [("candidate", "failed", "aborted")]
    assert len(world.specs("agent")) == 1
    # Only the probe's version container ran.
    assert len(world.calls("run")) == 1
    assert world.runtime.list({}) == []


def test_stop_before_the_agent_exists_writes_no_row(world: World):
    stop = threading.Event()
    stop.set()
    outcome = world.execute("candidate", stop=stop)

    assert not outcome.started and outcome.row_id is None
    # The not-started shape the scheduler recognises: interrupted and never started.
    assert outcome.status == "interrupted"
    assert outcome.failure.failure_class == "aborted"
    assert world.rows() == []
    assert world.specs("agent") == []
    assert not world.run_dir(outcome).exists()
    assert world.runtime.list({}) == []


def test_stop_while_waiting_for_the_guard_writes_no_row(world: World):
    stop = threading.Event()

    def guard(call: HarnessCall) -> int:
        stop.set()
        call.stopped.wait()
        return KILLED

    world.guard = guard
    started = time.monotonic()
    outcome = world.execute("candidate", stop=stop)

    assert time.monotonic() - started < world.guard_ready_s / 2
    assert outcome.row_id is None and not outcome.started
    assert world.rows() == []
    assert world.runtime.list({}) == []


def _rate_limited(reset_at: int):
    def agent(call: HarnessCall) -> int:
        event = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": reset_at}}
        call.stdout.write(claude_transcript() + json.dumps(event).encode() + b"\n")
        return 1

    return agent


def test_throttle_wait_comes_from_a_future_reset_time(world: World):
    world.agents["claude"] = _rate_limited(int(time.time()) + 600)
    outcome = world.execute("candidate")

    assert outcome.started
    assert 590 <= outcome.throttle_wait_s <= 600


def test_no_throttle_wait_for_a_past_reset_time(world: World):
    world.agents["claude"] = _rate_limited(int(time.time()) - 600)
    outcome = world.execute("candidate")

    assert outcome.reset_at is not None
    assert outcome.throttle_wait_s is None


# --- placed files with nested destinations ----------------------------------------------------


CONFIG_OUTSIDE_HOME = """\
[anthropic]
env = {{ CLAUDE_CODE_OAUTH_TOKEN = "{sentinel}-oauth" }}
files = {{ ".claude/extra.json" = "{extra}", ".claude/nested/deep.json" = "{extra}" }}

[openai]
env = {{ OPENAI_API_KEY = "{sentinel}-openai" }}
files = {{ ".codex/auth.json" = "{extra}" }}
"""


def _with_nested_credentials(tmp_path: Path, world: World) -> None:
    extra = tmp_path / "secrets" / "extra.json"
    _write(world.config / "credentials.toml", CONFIG_OUTSIDE_HOME.format(sentinel=SENTINEL, extra=extra), 0o600)


# --- exception containment (group 3) ----------------------------------------------------------


OAUTH = f"{SENTINEL}-oauth"


def test_exception_while_finishing_records_an_orchestration_row(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise RuntimeError("diff exploded")

    monkeypatch.setattr(executor, "check_juror_input", broken)
    outcome = world.execute("candidate")

    assert outcome.status == "failed" and outcome.started
    assert outcome.failure.failure_class == "orchestration"
    assert "RuntimeError" in outcome.failure.error and "diff exploded" in outcome.failure.error
    assert world.rows() == [("candidate", "failed", "orchestration")]
    assert world.run_json(outcome)["failure_class"] == "orchestration"
    assert world.runtime.list({}) == []


def test_exception_during_collection_records_an_orchestration_row(world: World, monkeypatch):
    from kun.executor import Executor

    def broken(self, *args, **kwargs):
        raise KeyError("missing piece")

    monkeypatch.setattr(Executor, "_collect", broken)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert "KeyError" in outcome.failure.error
    assert world.rows() == [("candidate", "failed", "orchestration")]
    assert world.runtime.list({}) == []


def test_exception_before_the_container_records_an_orchestration_row(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(executor, "load_snapshot", broken)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert world.rows() == [("candidate", "failed", "orchestration")]
    assert world.specs("agent") == []


def test_exception_in_a_check_records_an_orchestration_row(tmp_path: Path, monkeypatch):
    from kun import executor

    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")

    def broken(*args, **kwargs):
        raise ValueError("log writer broke")

    monkeypatch.setattr(executor, "cap_log", broken)
    outcome = world.execute("check")

    assert outcome.failure.failure_class == "orchestration"
    assert world.rows()[-1] == ("check", "failed", "orchestration")
    assert "running" not in [status for _, status, _ in world.rows()]



def test_exception_while_preparing_records_an_orchestration_row(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise OSError("template unreadable")

    monkeypatch.setattr(executor, "render_candidate", broken)
    outcome = world.execute("candidate")

    assert outcome.status == "failed" and not outcome.started
    assert outcome.failure.failure_class == "orchestration"
    assert "OSError" in outcome.failure.error
    assert world.rows() == [("candidate", "failed", "orchestration")]
    row = world.row(outcome.row_id)
    assert (row["entry_name"], row["task_id"], row["sample"]) == (CANDIDATE, "cache", 0)
    assert world.specs("agent") == []


def test_exception_while_preparing_a_check_records_an_orchestration_row(tmp_path: Path, monkeypatch):
    from kun import executor

    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    candidate = world.execute("candidate")

    def broken(*args, **kwargs):
        raise OSError("checks unreadable")

    monkeypatch.setattr(executor, "checks_digest", broken)
    outcome = world.execute("check")

    assert outcome.failure.failure_class == "orchestration"
    assert world.rows()[-1] == ("check", "failed", "orchestration")
    assert world.row(outcome.row_id)["candidate_run_id"] == candidate.row_id


# --- one record per run: run.json and the runs row agree (F) ----------------------------------


def assert_record_matches_row(world: World, outcome) -> dict:
    """run.json and the row carry the same values for every field they share."""
    record, row = world.run_json(outcome), world.row(outcome.row_id)
    assert (record["status"], record["failure_class"], record["key"]) == (
        row["status"], row["failure_class"], row["key"],
    )
    assert record["entry"] == row["entry_name"]
    tokens = json.loads(row["tokens_json"]) if row["tokens_json"] is not None else None
    assert record["tokens"] == tokens
    for name in row.keys():
        if name in record:
            assert record[name] == row[name], name
    return record


def test_candidate_record_matches_its_row(world: World):
    outcome = world.execute("candidate")

    assert outcome.status == "ok"
    record = assert_record_matches_row(world, outcome)
    assert record["entry"] == CANDIDATE and record["tokens"][CANDIDATE_MODEL]["output"] == 5


def test_juror_record_matches_its_row(world: World):
    world.execute("candidate")
    outcome = world.execute("juror")

    assert outcome.status == "ok", outcome.failure
    assert assert_record_matches_row(world, outcome)["tokens"] is not None


def test_check_record_matches_its_row(tmp_path: Path):
    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")
    outcome = world.execute("check")

    assert outcome.status == "ok", outcome.failure
    record = assert_record_matches_row(world, outcome)
    assert record["entry"] is None and record["verdict"] == "pass"


def test_preparation_failure_record_matches_its_row(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise OSError("template unreadable")

    monkeypatch.setattr(executor, "render_candidate", broken)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert assert_record_matches_row(world, outcome)["entry"] == CANDIDATE


def test_failed_score_insert_leaves_no_ok_row_and_no_scores(world: World):
    """The row update and the scores insert commit together or not at all: when the score insert
    fails, another connection never sees the juror row ok, and no scores remain."""
    world.execute("candidate")
    committed: list[list[tuple]] = []

    def committed_juror_rows() -> None:
        with closing(sqlite3.connect(world.results / store.INDEX)) as other:
            committed.append(other.execute("SELECT status FROM runs WHERE kind = 'juror'").fetchall())

    def failing_scores(writer: Writer) -> Writer:
        def install(conn: sqlite3.Connection) -> None:
            conn.create_function("committed_juror_rows", 0, committed_juror_rows)
            conn.execute(
                """CREATE TEMP TRIGGER no_scores BEFORE INSERT ON scores BEGIN
                       SELECT committed_juror_rows();
                       SELECT RAISE(ABORT, 'scores table gone');
                   END"""
            )

        writer.call(install)
        return writer

    outcome = world.execute("juror", wrap=failing_scores)

    assert committed == [[("running",)]]
    assert outcome.failure.failure_class == "orchestration" and outcome.started
    assert [row for row in world.rows() if row[:2] == ("juror", "ok")] == []
    with store.open_reader(world.results) as conn:
        assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM findings").fetchone()[0] == 0
    record = assert_record_matches_row(world, outcome)
    # What the run produced before the failure stays in run.json.
    assert record["tokens"] is not None and record["artifacts"]


def test_ok_candidate_lookup_runs_on_the_writer_connection(world: World):
    """A reader may open the index immutable and miss what the writer just committed."""
    world.execute("candidate")
    statements: list[str] = []

    def traced(writer: Writer) -> Writer:
        writer.call(lambda conn: conn.set_trace_callback(statements.append))
        return writer

    outcome = world.execute("juror", wrap=traced)

    assert outcome.status == "ok", outcome.failure
    assert any("SELECT" in sql and "output_id" in sql and "status = 'ok'" in sql for sql in statements)


def test_row_has_exactly_the_runs_columns_kun_writes():
    assert set(executor._row({"kind": "candidate"})) == set(store.RUN_COLUMNS)


def test_check_orchestration_failure_record_matches_its_row(tmp_path: Path, monkeypatch):
    from kun import executor

    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")

    def broken(*args, **kwargs):
        raise ValueError("log writer broke")

    monkeypatch.setattr(executor, "cap_log", broken)
    outcome = world.execute("check")

    assert outcome.failure.failure_class == "orchestration"
    assert_record_matches_row(world, outcome)


# --- no row left running (F) ------------------------------------------------------------------


def _prepare_error(world: World, monkeypatch) -> dict:
    from kun import executor

    monkeypatch.setattr(executor, "render_candidate", lambda *args: (_ for _ in ()).throw(OSError("unreadable")))
    return {}


def _image_build_failure(world: World, monkeypatch) -> dict:
    from kun.classify import IMAGE_BUILD, Failure

    return {"failure": Failure(IMAGE_BUILD, "docker build failed; build log: builds/stock.log")}


def _preflight_failure(world: World, monkeypatch) -> dict:
    world.probe_exit = COMMAND_NOT_FOUND
    return {}


def _runtime_failure(world: World, monkeypatch) -> dict:
    from kun.runtime import RuntimeFailure

    run = world.runtime.run

    def failing_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        result = run(cid, stdin, stdout_path, stderr_path, timeout_s)
        if world.runtime._container(cid).spec.labels.get("kun.role") == "agent":
            raise RuntimeFailure("docker start -a timed out")
        return result

    world.runtime.run = failing_run
    return {}


def _finish_exception(world: World, monkeypatch) -> dict:
    from kun import executor

    monkeypatch.setattr(executor, "check_juror_input", lambda *args: (_ for _ in ()).throw(RuntimeError("boom")))
    return {}


@pytest.mark.parametrize(
    ("arrange", "failure_class"),
    [
        (_prepare_error, "orchestration"),
        (_image_build_failure, "image_build"),
        (_preflight_failure, "harness_missing"),
        (_runtime_failure, "transport"),
        (_finish_exception, "orchestration"),
    ],
)
def test_no_row_is_left_running(world: World, monkeypatch, arrange, failure_class):
    events = arrange(world, monkeypatch)
    outcome = world.execute("candidate", **events)

    assert outcome.failure.failure_class == failure_class
    assert world.rows() == [("candidate", "failed", failure_class)]
    assert_record_matches_row(world, outcome)
    assert world.runtime.list({}) == []


def test_an_image_build_failure_runs_no_container(world: World):
    from kun.classify import IMAGE_BUILD, Failure

    outcome = world.execute("candidate", failure=Failure(IMAGE_BUILD, "build failed"))

    assert not outcome.started and outcome.failure.error == "build failed"
    assert world.calls("create") == []


def test_an_image_build_failure_records_a_check_as_check_error(tmp_path: Path):
    from kun.classify import IMAGE_BUILD, Failure

    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")
    creates = len(world.calls("create"))
    outcome = world.execute("check", failure=Failure(IMAGE_BUILD, "build failed"))

    assert outcome.failure.failure_class == "check_error" and outcome.failure.error == "build failed"
    assert world.rows()[-1] == ("check", "failed", "check_error")
    assert len(world.calls("create")) == creates


def _interrupting_run(world: World, role: str) -> None:
    run = world.runtime.run

    def interrupted(cid, stdin, stdout_path, stderr_path, timeout_s):
        if world.runtime._container(cid).spec.labels.get("kun.role") == role:
            raise KeyboardInterrupt
        return run(cid, stdin, stdout_path, stderr_path, timeout_s)

    world.runtime.run = interrupted


def test_a_keyboard_interrupt_after_the_running_row_marks_it_interrupted(world: World):
    _interrupting_run(world, "agent")

    with pytest.raises(KeyboardInterrupt):
        world.execute("candidate")

    assert world.rows() == [("candidate", "failed", "interrupted")]
    assert world.runtime.list({}) == []


def test_a_keyboard_interrupt_in_finish_marks_the_row_interrupted(world: World, monkeypatch):
    from kun import executor

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "check_juror_input", interrupt)

    with pytest.raises(KeyboardInterrupt):
        world.execute("candidate")

    assert world.rows() == [("candidate", "failed", "interrupted")]


def test_a_keyboard_interrupt_in_a_check_marks_its_row_interrupted(tmp_path: Path):
    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")
    _interrupting_run(world, "check")

    with pytest.raises(KeyboardInterrupt):
        world.execute("check")

    assert world.rows()[-1] == ("check", "failed", "interrupted")
    assert world.runtime.list({}) == []


# --- CRLF round trip (group 4) ----------------------------------------------------------------


def test_crlf_reaches_the_juror_exactly_as_stored(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_bytes(b"one\r\n")
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                         text=True).stdout.strip()
    world = make_world(tmp_path, repo=(repo, sha), workspace=True)
    design = b"line one\r\nline two\r\n"

    def candidate(call: HarnessCall) -> int:
        call.fs.write("/workspace/a.txt", b"one\r\ntwo\r\n", uid=UID, gid=GID)
        write_output(call, "DESIGN.md", design)
        call.stdout.write(claude_transcript())
        return 0

    seen = {}

    def juror(call: HarnessCall) -> int:
        seen["prompt"] = call.stdin
        seen["diff"] = call.fs.read("/kun/input/diff.patch")
        seen["design"] = call.fs.read("/kun/input/DESIGN.md")
        return juror_ok(call)

    world.agents.update(claude=candidate, codex=juror)
    first = world.execute("candidate")
    assert first.status == "ok", first.failure
    outcome = world.execute("juror")

    assert outcome.status == "ok", outcome.failure
    candidate_dir = world.run_dir(first)
    assert b"\r\n" in seen["diff"] and seen["diff"] == (candidate_dir / "diff.patch").read_bytes()
    assert seen["design"] == design
    assert design in seen["prompt"]


# --- unredacted logs --------------------------------------------------------------------------


def test_secrets_echoed_by_the_agent_are_stored_byte_for_byte(world: World):
    """Logs are stored exactly as the agent wrote them, secrets included."""
    transcript = claude_transcript() + json.dumps({"type": "assistant", "message": OAUTH}).encode() + b"\n"
    stderr = f"token {OAUTH}\n".encode()

    def echoing(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.stdout.write(transcript)
        call.stderr.write(stderr)
        return 0

    world.agents["claude"] = echoing
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    run_dir = world.run_dir(outcome)
    assert (run_dir / "transcript.jsonl").read_bytes() == transcript
    assert (run_dir / "stderr.log").read_bytes() == stderr


# --- guard and entrypoints (group 8) ----------------------------------------------------------


def test_guard_dying_during_the_run_is_environment_with_its_log_tail(world: World):
    def dying(call: HarnessCall) -> int:
        call.fs.write(READY_PATH, b"")
        call.stderr.write(b"iptables: rule table lost\n")
        return 1

    world.guard = dying
    outcome = world.execute("candidate")

    assert outcome.started
    assert outcome.failure.failure_class == "environment"
    assert "guard" in outcome.failure.error
    assert "iptables: rule table lost" in outcome.failure.error
    assert world.rows() == [("candidate", "failed", "environment")]
    assert world.runtime.list({}) == []


def test_guard_exiting_before_ready_reports_its_log_tail(world: World):
    def failing(call: HarnessCall) -> int:
        call.stderr.write(b"ip6tables: permission denied\n")
        return 1

    world.guard = failing
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "environment"
    assert "ip6tables: permission denied" in outcome.failure.error


def test_check_container_sets_its_entrypoint(tmp_path: Path):
    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")
    outcome = world.execute("check")

    assert outcome.status == "ok", outcome.failure
    (spec,) = world.specs("check")
    assert (spec.entrypoint, *spec.argv) == CHECK_ARGV
    assert spec.entrypoint == "/bin/sh"


def test_a_check_creates_no_placement_staging_dir(tmp_path: Path, monkeypatch):
    import tempfile

    world = make_world(tmp_path, checks="#!/bin/sh\nmake test\n")
    world.execute("candidate")
    staged: list[str] = []
    real_mkdtemp = tempfile.mkdtemp

    def recording(*args, **kwargs):
        staged.append(kwargs.get("prefix", ""))
        return real_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", recording)
    outcome = world.execute("check")

    assert outcome.status == "ok", outcome.failure
    assert PLACE_PREFIX not in staged


# --- transcript and stderr caps ---------------------------------------------------------------


@pytest.mark.parametrize(("cap_name", "artifact"), [("TRANSCRIPT_CAP", "transcript.jsonl"), ("STDERR_CAP", "stderr.log")])
def test_flooded_stream_is_capped_and_recorded_as_collection(world: World, monkeypatch, cap_name, artifact):
    from kun import executor

    cap = 4096
    monkeypatch.setattr(executor, cap_name, cap)

    def flooding(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.stdout.write(claude_transcript())
        stream = call.stdout if artifact == "transcript.jsonl" else call.stderr
        stream.write(b"y" * (cap * 10))
        return 0

    world.agents["claude"] = flooding
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "collection"
    assert artifact in outcome.failure.error
    assert (world.run_dir(outcome) / artifact).stat().st_size <= cap


def test_growing_transcript_stops_the_agent_while_it_streams(world: World, monkeypatch, tmp_path: Path):
    """The watcher stops the container once the file on disk passes the cap, without waiting
    for the agent to finish."""
    from kun import executor

    cap = 4096
    monkeypatch.setattr(executor, "TRANSCRIPT_CAP", cap)
    run = world.runtime.run

    def streaming_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        if world.runtime._container(cid).spec.labels.get("kun.role") == "agent":
            stdout_path.write_bytes(b"z" * (cap * 4))
        return run(cid, stdin, stdout_path, stderr_path, timeout_s)

    def endless(call: HarnessCall) -> int:
        call.stopped.wait()
        return KILLED

    world.runtime.run = streaming_run
    world.agents["claude"] = endless
    started = time.monotonic()
    outcome = world.execute("candidate")

    assert time.monotonic() - started < 10
    assert outcome.failure.failure_class == "collection"
    assert agent_cid(world) in [call.args["cid"] for call in world.calls("stop")]


# --- routes, flags and session reads ----------------------------------------------------------


API_KEY_ROUTE = f"""\
[anthropic]
env = {{ ANTHROPIC_API_KEY = "{SENTINEL}-apikey" }}
"""

ZAI_ROUTE = f"""\
[anthropic]
env = {{ ANTHROPIC_AUTH_TOKEN = "{SENTINEL}-zai", ANTHROPIC_BASE_URL = "https://api.z.ai/api/anthropic" }}
public = ["ANTHROPIC_BASE_URL"]
"""


def test_api_key_route_expects_the_api_key_source(tmp_path: Path):
    world = make_world(tmp_path)
    _write(world.config / "credentials.toml", API_KEY_ROUTE, 0o600)

    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.stdout.write(claude_transcript(source="ANTHROPIC_API_KEY"))
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure


def test_usage_limit_on_a_base_url_route_is_throttled(tmp_path: Path):
    world = make_world(tmp_path)
    _write(world.config / "credentials.toml", ZAI_ROUTE, 0o600)

    def agent(call: HarnessCall) -> int:
        call.stdout.write(claude_transcript())
        result = {"type": "result", "is_error": True, "api_error_status": 429,
                  "result": "API Error: 429 Usage limit reached for 5 hour."}
        call.stdout.write(json.dumps(result).encode() + b"\n")
        return 1

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "throttled"


def test_session_files_are_stored_but_not_read_for_an_adapter_that_ignores_them(world: World, monkeypatch):
    from kun.adapters.claude_code import ClaudeCode

    sessions = []
    parse = ClaudeCode.parse

    def recording(self, files, *args, **kwargs):
        sessions.append(dict(files.session))
        return parse(self, files, *args, **kwargs)

    monkeypatch.setattr(ClaudeCode, "parse", recording)

    def agent(call: HarnessCall) -> int:
        call.fs.write(f"{HOME}/.claude/projects/p/s.jsonl", b'{"type":"x"}\n', uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    assert sessions == [{}]
    assert (world.run_dir(outcome) / "session" / "projects" / "p" / "s.jsonl").is_file()


# --- report data: components, tokens, findings ------------------------------------------------


def test_components_come_from_the_init_event_only(tmp_path: Path):
    """Components the image declares but the harness never reports are not added."""
    world = make_world(tmp_path)
    world.register_setup_image(files={
        f"{HOME}/.claude/skills/review/SKILL.md": b"---\nname: review\n---\n",
        f"{HOME}/.claude/settings.json": json.dumps({"enabledPlugins": {"lint@market": True}}).encode(),
        f"{HOME}/.claude.json": json.dumps({"mcpServers": {"docs": {}, "search": {}}}).encode(),
    })

    def agent(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        init = {
            "type": "system", "subtype": "init", "model": CANDIDATE_MODEL, "apiKeySource": "none",
            "tools": ["Bash"], "mcp_servers": [{"name": "docs", "status": "connected"}],
            "skills": ["bundled-skill"], "claude_code_version": "2.1.287",
        }
        call.stdout.write((json.dumps(init) + "\n").encode())
        return 0

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    expected = {
        "tool": {"Bash": "loaded"},
        "mcp_server": {"docs": "loaded"},
        "plugin": None,
        "skill": {"bundled-skill": "loaded"},
    }
    assert json.loads(world.row(outcome.row_id)["components_json"]) == expected
    assert world.run_json(outcome)["components"] == expected


def test_tokens_json_holds_per_model_counts(world: World):
    outcome = world.execute("candidate")

    tokens = json.loads(world.row(outcome.row_id)["tokens_json"])
    assert tokens == world.run_json(outcome)["tokens"]
    assert tokens[CANDIDATE_MODEL]["input"] == 10
    assert tokens[CANDIDATE_MODEL]["output"] == 5


def test_tokens_json_is_written_for_failed_runs(world: World):
    def agent(call: HarnessCall) -> int:
        call.stdout.write(claude_transcript())
        return 1

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "failed"
    tokens = json.loads(world.row(outcome.row_id)["tokens_json"])
    assert tokens[CANDIDATE_MODEL]["output"] == 5


@pytest.mark.parametrize(("result", "expected"), [
    # A result event with empty modelUsage: the harness reported zero tokens.
    ({"type": "result", "is_error": True, "result": "boom", "modelUsage": {}}, {}),
    # No result event: the harness reported nothing.
    (None, None),
])
def test_tokens_keep_zero_apart_from_unknown(world: World, result: dict | None, expected: dict | None):
    def agent(call: HarnessCall) -> int:
        init = {"type": "system", "subtype": "init", "model": CANDIDATE_MODEL, "apiKeySource": "none"}
        lines = [init] if result is None else [init, result]
        call.stdout.write("".join(json.dumps(line) + "\n" for line in lines).encode())
        return 1

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "failed"
    assert world.run_json(outcome)["tokens"] == expected
    assert world.row(outcome.row_id)["tokens_json"] == (None if expected is None else "{}")


def test_tokens_json_is_null_without_tokens(tmp_path: Path):
    world = make_world(tmp_path)
    world.register_setup_image(files={f"{HOME}/.claude/.credentials.json": b"{}"})

    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "stored_login"
    assert world.row(outcome.row_id)["tokens_json"] is None


FINDING = {
    "severity": "major", "item": "fit", "quote": "bounded", "evidence": "DESIGN.md says bounded.",
    "issue": "No eviction policy.",
}


def test_ok_juror_findings_are_inserted_with_scores_in_one_transaction(world: World):
    world.execute("candidate")

    def juror(call: HarnessCall) -> int:
        write_output(call, "scores.json", json.dumps({**SCORES, "findings": [FINDING]}).encode())
        codex_turn(call)
        return 0

    statements: list[str] = []

    def traced(writer: Writer) -> Writer:
        writer._conn.set_trace_callback(statements.append)
        return writer

    world.agents["codex"] = juror
    outcome = world.execute("juror", wrap=traced)

    assert outcome.status == "ok", outcome.failure
    with store.open_reader(world.results) as conn:
        findings = conn.execute(
            "SELECT severity, item_id, quote, evidence, issue FROM findings WHERE run_id = ?",
            (outcome.row_id,),
        ).fetchall()
    assert findings == [("major", "fit", "bounded", "DESIGN.md says bounded.", "No eviction policy.")]

    # The last transaction holds the final row update, the scores and the findings.
    begin = max(i for i, sql in enumerate(statements) if sql.startswith("BEGIN"))
    last = statements[begin:]
    assert last[-1] == "COMMIT"
    assert any(sql.startswith("INSERT INTO scores") for sql in last)
    assert any("INSERT INTO findings" in sql for sql in last)


def test_failed_juror_inserts_no_findings(world: World):
    world.execute("candidate")

    def juror(call: HarnessCall) -> int:
        write_output(call, "scores.json", json.dumps({**SCORES, "findings": [FINDING]}).encode())
        codex_turn(call)
        return 1

    world.agents["codex"] = juror
    outcome = world.execute("juror")

    assert outcome.status == "failed"
    with store.open_reader(world.results) as conn:
        assert conn.execute("SELECT COUNT(*) FROM findings").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 0


# --- write-back first -------------------------------------------------------------------------

AUTH_DEST = f"{HOME}/.codex/auth.json"
ROTATED_AUTH = b'{"tokens": "rotated-auth-after-refresh-0123456789"}'


def codex_candidate_world(tmp_path: Path) -> World:
    """A workspace benchmark whose candidate runs Codex, so it has a write-back file."""
    world = make_world(tmp_path, workspace=True)
    toml = world.root / "benchmark.toml"
    text = toml.read_text().replace(
        'harness = "claude-code"\nmodel = "claude-opus-5-5"\neffort = "high"',
        'harness = "codex"\nmodel = "gpt-6.1-sol"\neffort = "max"',
    )
    toml.write_text(text)
    return world


def test_write_back_is_copied_out_on_a_stop(world: World):
    assert world.execute("candidate").status == "ok"
    stop = threading.Event()

    def juror(call: HarnessCall) -> int:
        write_output(call, "scores.json", json.dumps(SCORES).encode())
        codex_turn(call)
        call.fs.write(AUTH_DEST, ROTATED_AUTH, uid=UID, gid=GID)
        stop.set()
        call.stopped.wait()
        return KILLED

    world.agents["codex"] = juror
    outcome = world.execute("juror", stop=stop)

    assert outcome.failure.failure_class == "interrupted"
    assert outcome.write_back == {AUTH_DEST: ROTATED_AUTH}
    copies = [call.args["path"] for call in world.calls("copy_out") if call.args["cid"] == agent_cid(world)]
    assert copies == [AUTH_DEST]


def test_write_back_is_copied_out_before_a_failing_workspace_walk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kun import executor
    from kun.collect import CollectionError

    world = codex_candidate_world(tmp_path)

    def candidate(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.fs.write("/workspace/app.py", b"print(1)\n", uid=UID, gid=GID)
        codex_turn(call, model="gpt-6.1-sol")
        call.fs.write(AUTH_DEST, ROTATED_AUTH, uid=UID, gid=GID)
        return 0

    walked: list[int] = []

    def failing(path: Path, limit: int):
        walked.append(len(world.calls("copy_out")))
        raise CollectionError("workspace walk failed")

    world.agents["codex"] = candidate
    monkeypatch.setattr(executor, "walk_workspace", failing)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "collection"
    assert outcome.write_back == {AUTH_DEST: ROTATED_AUTH}
    copies = [call.args["path"] for call in world.calls("copy_out") if call.args["cid"] == agent_cid(world)]
    assert copies == [AUTH_DEST]
    assert walked and walked[0] == len(world.calls("copy_out"))


def test_write_back_is_copied_out_when_the_run_itself_fails_after_start(tmp_path: Path):
    from kun.runtime import RuntimeFailure

    world = codex_candidate_world(tmp_path)

    def candidate(call: HarnessCall) -> int:
        codex_turn(call, model="gpt-6.1-sol")
        call.fs.write(AUTH_DEST, ROTATED_AUTH, uid=UID, gid=GID)
        return 0

    run = world.runtime.run

    def failing_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        result = run(cid, stdin, stdout_path, stderr_path, timeout_s)
        if world.runtime._container(cid).spec.labels.get("kun.role") != "agent":
            return result
        raise RuntimeFailure("docker start -a timed out")

    world.agents["codex"] = candidate
    world.runtime.run = failing_run
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "transport" and outcome.started
    assert outcome.write_back == {AUTH_DEST: ROTATED_AUTH}
    cid = agent_cid(world)
    order = [
        call.method for call in world.runtime.calls
        if call.args.get("cid") == cid and call.method in ("copy_out", "rm")
    ]
    assert order[:2] == ["copy_out", "rm"]
    assert world.runtime.list({}) == []


@pytest.mark.parametrize("kind", ["candidate", "juror"])
def test_output_is_neither_parsed_nor_validated_when_state_fails_after_the_run(
    world: World, monkeypatch, kind: str
):
    """A state failure after the agent ran skips the walks, so the unwalked output (which may
    hold a planted symlink) is never parsed or validated."""
    from kun import executor
    from kun.adapters.claude_code import ClaudeCode
    from kun.adapters.codex import Codex
    from kun.runtime import RuntimeFailure

    if kind == "juror":
        world.execute("candidate")
    called = []

    def recording(name: str):
        def record(*args, **kwargs):
            called.append(name)
            raise AssertionError(f"{name} called")
        return record

    monkeypatch.setattr(executor, "validate_candidate", recording("validate_candidate"))
    monkeypatch.setattr(executor, "validate_juror", recording("validate_juror"))
    monkeypatch.setattr(ClaudeCode, "parse", recording("parse"))
    monkeypatch.setattr(Codex, "parse", recording("parse"))

    ran = set()
    run, state = world.runtime.run, world.runtime.state

    def recording_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        result = run(cid, stdin, stdout_path, stderr_path, timeout_s)
        if world.runtime._container(cid).spec.labels.get("kun.role") == "agent":
            ran.add(cid)
        return result

    def failing_state(cid):
        if cid in ran:
            raise RuntimeFailure("docker inspect failed: daemon gone")
        return state(cid)

    world.runtime.run = recording_run
    world.runtime.state = failing_state
    outcome = world.execute(kind)

    assert outcome.failure.failure_class == "transport" and outcome.started
    assert called == []


# --- runs.started -----------------------------------------------------------------------------


def test_started_is_one_on_a_run_that_started(world: World):
    outcome = world.execute("candidate")

    assert outcome.status == "ok"
    assert world.row(outcome.row_id)["started"] == 1


def test_started_is_zero_on_a_preflight_failure(world: World):
    world.probe_exit = 1
    outcome = world.execute("candidate")

    assert outcome.status == "failed" and not outcome.started
    assert world.row(outcome.row_id)["started"] == 0


def test_started_is_zero_on_a_transport_failure_before_start(world: World):
    from kun.runtime import RuntimeFailure

    copy_path_in = world.runtime.copy_path_in

    def failing(cid, source, dest):
        if world.runtime._container(cid).spec.labels.get("kun.role") == "agent":
            raise RuntimeFailure("docker cp failed with exit 1: daemon gone")
        copy_path_in(cid, source, dest)

    world.runtime.copy_path_in = failing
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "transport"
    assert world.row(outcome.row_id)["started"] == 0


def test_started_is_one_on_a_transport_failure_after_start(world: World):
    from kun.runtime import RuntimeFailure

    run = world.runtime.run

    def failing_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        result = run(cid, stdin, stdout_path, stderr_path, timeout_s)
        if world.runtime._container(cid).spec.labels.get("kun.role") != "agent":
            return result
        raise RuntimeFailure("docker start -a timed out")

    world.runtime.run = failing_run
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "transport"
    assert world.row(outcome.row_id)["started"] == 1


def test_started_is_zero_on_an_orchestration_failure_before_start(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(executor, "load_snapshot", broken)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert world.row(outcome.row_id)["started"] == 0


def test_started_is_zero_on_an_orchestration_failure_while_preparing(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise OSError("template unreadable")

    monkeypatch.setattr(executor, "render_candidate", broken)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert world.row(outcome.row_id)["started"] == 0


def test_started_is_one_on_an_orchestration_failure_after_start(world: World, monkeypatch):
    from kun import executor

    def broken(*args, **kwargs):
        raise RuntimeError("diff exploded")

    monkeypatch.setattr(executor, "check_juror_input", broken)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert world.row(outcome.row_id)["started"] == 1


# --- orchestration rows stay final (item 15) --------------------------------------------------


def test_orchestration_row_is_written_when_run_json_cannot_be(world: World, monkeypatch: pytest.MonkeyPatch):
    real = Path.write_text

    def disk_full(self: Path, *args, **kwargs):
        if self.name == "run.json":
            raise OSError(28, "No space left on device")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", disk_full)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration"
    assert "No space left on device" in outcome.failure.error
    assert world.rows() == [("candidate", "failed", "orchestration")]


# --- scores and findings text -----------------------------------------------------------------

OPENAI_KEY = f"{SENTINEL}-openai"


def test_scores_and_findings_text_is_stored_unchanged_in_the_index(world: World):
    assert world.execute("candidate").status == "ok"
    leaky = {
        "findings": [{
            "severity": "nit", "item": "fit", "quote": f"q {OPENAI_KEY}", "evidence": f"e {OPENAI_KEY}",
            "issue": f"i {OPENAI_KEY}",
        }],
        "items": [{"id": "fit", "score": 9, "why": f"w {OPENAI_KEY}"}],
        "summary": f"s {OPENAI_KEY}",
    }

    def juror(call: HarnessCall) -> int:
        write_output(call, "scores.json", json.dumps(leaky).encode())
        codex_turn(call)
        return 0

    world.agents["codex"] = juror
    outcome = world.execute("juror")

    assert outcome.status == "ok", outcome.failure
    with store.open_reader(world.results) as conn:
        scores = conn.execute("SELECT why FROM scores").fetchall()
        findings = conn.execute("SELECT quote, evidence, issue FROM findings").fetchall()
        summary = conn.execute("SELECT summary FROM runs WHERE id = ?", (outcome.row_id,)).fetchone()
    assert scores == [(f"w {OPENAI_KEY}",)]
    assert findings == [(f"q {OPENAI_KEY}", f"e {OPENAI_KEY}", f"i {OPENAI_KEY}")]
    assert summary == (f"s {OPENAI_KEY}",)


def test_node_modules_collects_and_stays_out_of_the_diff(tmp_path: Path):
    world = make_world(tmp_path, workspace=True)

    def agent(call: HarnessCall) -> int:
        for index in range(50):
            call.fs.write(f"/workspace/node_modules/pkg{index}/index.js", b"x\n", uid=UID, gid=GID)
        call.fs.write("/workspace/app.js", b"run()\n", uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    diff = (world.run_dir(outcome) / "diff.patch").read_text()
    assert "app.js" in diff and "node_modules" not in diff


# --- F9b: write-back on a failing finish, prompt stop, started and row ids -------------------

WAIT_S = 5.0


def test_write_back_survives_a_finish_that_cannot_write_run_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    world = codex_candidate_world(tmp_path)

    def candidate(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        codex_turn(call, model="gpt-6.1-sol")
        call.fs.write(AUTH_DEST, ROTATED_AUTH, uid=UID, gid=GID)
        return 0

    real = Path.write_text

    def disk_full(self: Path, *args, **kwargs):
        if self.name == "run.json":
            raise OSError(28, "No space left on device")
        return real(self, *args, **kwargs)

    world.agents["codex"] = candidate
    monkeypatch.setattr(Path, "write_text", disk_full)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration" and outcome.started
    assert outcome.write_back == {AUTH_DEST: ROTATED_AUTH}


def test_stop_during_a_long_copy_in_returns_promptly_with_no_row(world: World):
    from kun.runtime import Cancelled

    stop = threading.Event()
    copy_path_in = world.runtime.copy_path_in
    scopes: list[threading.Event | None] = []

    def long_copy_in(cid, source, dest):
        if world.runtime._container(cid).spec.labels.get("kun.role") != "agent":
            return copy_path_in(cid, source, dest)
        cancel = world.runtime.cancel_event()
        scopes.append(cancel)
        threading.Timer(0.1, stop.set).start()
        # A docker cp that would run for minutes; only the cancel event ends it.
        if cancel is None or not cancel.wait(WAIT_S):
            raise AssertionError("copy_in ran without the stop as its cancel event")
        raise Cancelled("docker cp killed by a stop")

    world.runtime.copy_path_in = long_copy_in
    started = time.monotonic()
    outcome = world.execute("candidate", stop=stop)

    assert time.monotonic() - started < WAIT_S / 2
    assert scopes == [stop]
    assert outcome.row_id is None and not outcome.started
    assert outcome.status == "interrupted" and outcome.failure.failure_class == "aborted"
    assert world.rows() == []
    assert world.runtime.list({}) == []


def test_the_agent_run_and_collection_are_outside_the_cancel_scope(tmp_path: Path):
    world = codex_candidate_world(tmp_path)

    def candidate(call: HarnessCall) -> int:
        write_output(call, "DESIGN.md", DESIGN)
        call.fs.write("/workspace/app.py", b"print(1)\n", uid=UID, gid=GID)
        codex_turn(call, model="gpt-6.1-sol")
        return 0

    world.agents["codex"] = candidate
    scopes: dict[str, list] = {"run": [], "copy_out": [], "rm": []}
    for method in scopes:
        real = getattr(world.runtime, method)

        def recording(cid, *args, _real=real, _method=method, **kwargs):
            scopes[_method].append((cid, world.runtime.cancel_event()))
            return _real(cid, *args, **kwargs)

        setattr(world.runtime, method, recording)

    outcome = world.execute("candidate", stop=threading.Event())

    assert outcome.status == "ok", outcome.failure
    agent = agent_cid(world)
    # The probe's version container runs in the scope; the agent's run does not.
    assert scopes["run"][0][1] is not None and scopes["run"][-1] == (agent, None)
    write_back = [scope for cid, scope in scopes["copy_out"] if cid == agent]
    assert write_back == [None]
    assert scopes["rm"][-1][1] is None


def test_started_is_zero_when_docker_start_fails_and_the_container_stays_created(world: World):
    from kun.runtime import RuntimeFailure

    run = world.runtime.run

    def failing_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        if world.runtime._container(cid).spec.labels.get("kun.role") != "agent":
            return run(cid, stdin, stdout_path, stderr_path, timeout_s)
        raise RuntimeFailure(f"docker start -ai {cid} failed; container is created")

    world.runtime.run = failing_run
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "transport"
    assert not outcome.started
    assert world.row(outcome.row_id)["started"] == 0


class _CommitFails:
    """A connection whose next COMMIT fails after the statements ran, as a full disk does."""

    def __init__(self, conn: sqlite3.Connection, armed: list[bool]) -> None:
        self._conn = conn
        self._armed = armed

    def execute(self, sql: str, *args):
        if sql == "COMMIT" and self._armed[0]:
            self._armed[0] = False
            self._conn.execute("ROLLBACK")
            raise sqlite3.OperationalError("database or disk is full")
        return self._conn.execute(sql, *args)

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


class CommitFailingWriter:
    def __init__(self, inner: Writer) -> None:
        self.inner = inner
        self.armed = [True]

    def call(self, fn):
        return self.inner.call(lambda conn: fn(_CommitFails(conn, self.armed)))


def test_row_id_is_kept_only_once_its_insert_committed(world: World):
    world.probe_exit = 1

    outcome = world.execute("candidate", wrap=CommitFailingWriter)

    assert outcome.failure.failure_class == "orchestration"
    assert "disk is full" in outcome.failure.error
    assert world.rows() == [("candidate", "failed", "orchestration")]
    assert world.row(outcome.row_id) is not None


# --- bind mounts, placed files and the workspace artifact -------------------------------------


def _mounts(spec) -> list[tuple[Path, str, bool]]:
    return [(mount.source, mount.target, mount.read_only) for mount in spec.mounts]


def test_candidate_create_mounts_exactly_the_runs_dirs_and_no_socket(world: World):
    outcome = world.execute("candidate")

    (agent,) = world.specs("agent")
    run_dir = world.run_dir(outcome)
    assert _mounts(agent) == [
        (run_dir / "workspace", "/workspace", False),
        (run_dir / "output", "/kun/output", False),
        (run_dir / "session" / "projects", f"{HOME}/.claude/projects", False),
    ]
    assert all(mount.source.is_absolute() for mount in agent.mounts)
    assert not any("docker.sock" in f"{mount.source} {mount.target}" for mount in agent.mounts)
    (guard,) = world.specs("guard")
    assert guard.mounts == ()


def test_juror_create_mounts_its_input_read_only(world: World):
    world.execute("candidate")
    outcome = world.execute("juror")

    juror = world.specs("agent")[-1]
    run_dir = world.run_dir(outcome)
    assert _mounts(juror) == [
        (run_dir / "workspace", "/workspace", False),
        (run_dir / "output", "/kun/output", False),
        (run_dir / "input", "/kun/input", True),
        (run_dir / "session" / "sessions", f"{HOME}/.codex/sessions", False),
    ]


def test_every_mount_source_exists_before_create(world: World):
    missing: list[str] = []
    mounts: list[str] = []
    create = world.runtime.create

    def checked(spec):
        mounts.extend(str(mount.source) for mount in spec.mounts)
        missing.extend(str(mount.source) for mount in spec.mounts if not mount.source.is_dir())
        return create(spec)

    world.runtime.create = checked
    assert world.execute("candidate").status == "ok"
    assert world.execute("juror").status == "ok"

    assert len(mounts) == 7
    assert missing == []


def test_agent_writes_land_in_the_run_dir_through_the_mounts(world: World):
    def agent(call: HarnessCall) -> int:
        call.fs.write("/workspace/notes.md", b"notes\n", uid=UID, gid=GID)
        call.fs.write(f"{HOME}/.claude/projects/p/s.jsonl", b"{}\n", uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    run_dir = world.run_dir(outcome)
    assert (run_dir / "workspace" / "notes.md").read_bytes() == b"notes\n"
    assert (run_dir / "session" / "projects" / "p" / "s.jsonl").read_bytes() == b"{}\n"
    assert (run_dir / "output" / "DESIGN.md").read_bytes() == DESIGN


def test_ok_candidate_keeps_a_workspace_dir_and_no_workspace_tar(world: World):
    outcome = world.execute("candidate")

    run_dir = world.run_dir(outcome)
    assert (run_dir / "workspace").is_dir()
    assert not (run_dir / "workspace.tar").exists()
    assert world.run_json(outcome)["artifacts"]["workspace"] == f"runs/{outcome.run_id}/workspace"


def test_juror_keeps_no_workspace_or_input_copy(world: World):
    world.execute("candidate")
    outcome = world.execute("juror")

    run_dir = world.run_dir(outcome)
    assert not (run_dir / "workspace").exists() and not (run_dir / "input").exists()
    assert (run_dir / "output" / "scores.json").is_file()


def _copies_into(world: World, cid: str) -> list:
    return [call for call in world.calls("copy_path_in") if call.args["cid"] == cid]


def test_placed_files_go_in_with_docker_cp_after_create_and_before_the_run(world: World):
    world.execute("candidate")

    cid = agent_cid(world)
    order = [call.method for call in world.runtime.calls if call.args.get("cid") == cid or (
        call.method == "create" and call.args["spec"].labels.get("kun.role") == "agent")]
    assert order.index("create") < order.index("copy_path_in") < order.index("run")
    (copy,) = _copies_into(world, cid)
    assert copy.args["dest"] == HOME
    tree = copy.args["tree"]
    assert tree[".claude"][:2] == ("dir", 0o700)
    kind, mode, data = tree[".claude/extra.json"]
    assert (kind, mode) == ("file", 0o600) and SENTINEL.encode() in data
    assert set(tree) == {".claude", ".claude/extra.json"}


def test_placed_files_and_their_parents_belong_to_the_run_user_in_the_container(world: World):
    seen = {}

    def agent(call: HarnessCall) -> int:
        seen["file"] = call.fs.node(f"{HOME}/.claude/extra.json")
        seen["dir"] = call.fs.node(f"{HOME}/.claude")
        return candidate_ok(call)

    world.agents["claude"] = agent
    world.execute("candidate")

    host = (os.getuid(), os.getgid())
    assert (seen["file"].uid, seen["file"].gid, seen["file"].mode) == (*host, 0o600)
    assert (seen["dir"].uid, seen["dir"].gid, seen["dir"].mode) == (*host, 0o700)


SETUP_FILES = """
[setups.stock]
env = {{ GITHUB_TOKEN = "{sentinel}-gh" }}
files = {{ ".config/gh/hosts.yml" = "{hosts}" }}
"""


def test_setup_secret_files_are_placed_like_credentials_and_staging_is_removed(tmp_path: Path):
    world = make_world(tmp_path)
    hosts = _write(tmp_path / "secrets" / "hosts.yml", f"token: {SENTINEL}-hosts\n")
    credentials = world.config / "credentials.toml"
    text = credentials.read_text().split("[setups.stock]")[0]
    _write(credentials, text + SETUP_FILES.format(sentinel=SENTINEL, hosts=hosts), 0o600)

    staging_modes: list[int] = []
    copy_path_in = world.runtime.copy_path_in

    def checking(cid: str, source: Path, dest: str) -> None:
        (staging,) = [parent for parent in source.parents if parent.name.startswith(PLACE_PREFIX)]
        staging_modes.append(stat.S_IMODE(staging.stat().st_mode))
        copy_path_in(cid, source, dest)

    world.runtime.copy_path_in = checking
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    copies = _copies_into(world, agent_cid(world))
    trees = {key: value for copy in copies for key, value in copy.args["tree"].items()}
    assert trees[".config/gh/hosts.yml"][:2] == ("file", 0o600)
    assert trees[".config"][:2] == trees[".config/gh"][:2] == ("dir", 0o700)
    assert staging_modes and set(staging_modes) == {0o700}
    for copy in copies:
        source = Path(copy.args["source"])
        assert not source.exists()
        assert not source.resolve().is_relative_to(world.results.resolve())


def test_no_secret_file_lands_under_results(world: World):
    world.execute("candidate")
    world.execute("juror")

    for path in world.results.rglob("*"):
        if path.is_file():
            assert SENTINEL.encode() not in path.read_bytes(), path
    assert not [path for path in world.results.rglob("*") if path.name in ("extra.json", "auth.json")]


def test_a_placed_file_outside_home_anchors_at_the_config_dir(tmp_path: Path):
    """CLAUDE_CONFIG_DIR outside $HOME: the config dir and its subdirectories, nothing above."""
    world = make_world(tmp_path)
    _with_nested_credentials(tmp_path, world)
    world.register_setup_image(env={"PATH": "/usr/bin", "CLAUDE_CONFIG_DIR": "/opt/kun/claude"})

    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    (copy,) = _copies_into(world, agent_cid(world))
    assert copy.args["dest"] == "/opt/kun"
    tree = copy.args["tree"]
    assert set(tree) == {"claude", "claude/extra.json", "claude/nested", "claude/nested/deep.json"}
    assert tree["claude/extra.json"][:2] == tree["claude/nested/deep.json"][:2] == ("file", 0o600)


def test_placed_parents_below_home_are_private_and_home_is_left_alone(tmp_path: Path):
    world = make_world(tmp_path)
    _with_nested_credentials(tmp_path, world)

    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    (copy,) = _copies_into(world, agent_cid(world))
    assert copy.args["dest"] == HOME
    tree = copy.args["tree"]
    assert tree[".claude"][:2] == tree[".claude/nested"][:2] == ("dir", 0o700)


def test_juror_placed_files_anchor_below_home(world: World):
    world.execute("candidate")
    world.execute("juror")

    (copy,) = _copies_into(world, agent_cid(world))
    assert copy.args["dest"] == HOME
    assert copy.args["tree"][".codex"][:2] == ("dir", 0o700)
    assert copy.args["tree"][".codex/auth.json"][:2] == ("file", 0o600)


def test_workspace_fifo_is_removed_and_recorded_and_setuid_cleared(tmp_path: Path):
    world = make_repo_world(tmp_path)

    def agent(call: HarnessCall) -> int:
        call.fs.fifo("/workspace/pipe")
        call.fs.write("/workspace/tool", b"#!/bin/sh\n", mode=0o4755, uid=UID, gid=GID)
        call.fs.fifo("/kun/output/pipe")
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.status == "ok", outcome.failure
    run_dir = world.run_dir(outcome)
    assert not os.path.lexists(run_dir / "workspace" / "pipe")
    assert not os.path.lexists(run_dir / "output" / "pipe")
    assert stat.S_IMODE((run_dir / "workspace" / "tool").stat().st_mode) == 0o755
    skipped = {(item["name"], item["reason"]) for item in world.run_json(outcome)["skipped"]}
    assert {("workspace/pipe", "fifo"), ("output/pipe", "fifo")} <= skipped


def test_workspace_over_its_limit_fails_collection_and_keeps_no_workspace(tmp_path: Path):
    world = make_repo_world(tmp_path)
    toml = world.root / "benchmark.toml"
    toml.write_text(toml.read_text().replace("timeout = 60\n", 'timeout = 60\nlimits = { workspace = "1k" }\n'))

    def agent(call: HarnessCall) -> int:
        call.fs.write("/workspace/big.bin", b"x" * 2048, uid=UID, gid=GID)
        return candidate_ok(call)

    world.agents["claude"] = agent
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "collection"
    assert "workspace" in outcome.failure.error
    assert not (world.run_dir(outcome) / "workspace").exists()


# --- characterization: every kind on every path ----------------------------------------------


CHECKS = "#!/bin/sh\nmake test\n"
ROLE = {"candidate": "agent", "juror": "agent", "check": "check"}
INJECTED = "injected failure"
DISK_FULL = "No space left on device"
MASK = "<masked>"


def kind_world(tmp_path: Path, kind: str) -> World:
    """A world with checks; a juror or check gets its ok candidate first."""
    world = make_world(tmp_path, checks=CHECKS)
    if kind != "candidate":
        assert world.execute("candidate").status == "ok"
    return world


def _role(world: World, cid: str) -> str | None:
    return world.runtime._container(cid).spec.labels.get("kun.role")


def _raise_once(real, when=lambda *args, **kwargs: True):
    """``real``, except that the first call ``when`` accepts raises an unexpected exception."""
    fired: list[bool] = []

    def wrapper(*args, **kwargs):
        if not fired and when(*args, **kwargs):
            fired.append(True)
            raise RuntimeError(INJECTED)
        return real(*args, **kwargs)

    return wrapper


def _module(name: str):
    def inject(world: World, monkeypatch, kind: str) -> None:
        monkeypatch.setattr(executor, name, _raise_once(getattr(executor, name)))

    return inject


def _method(name: str):
    def inject(world: World, monkeypatch, kind: str) -> None:
        monkeypatch.setattr(Executor, name, _raise_once(getattr(Executor, name)))

    return inject


def _inject_prepare(world: World, monkeypatch, kind: str) -> None:
    name = {"candidate": "render_candidate", "juror": "render_juror", "check": "checks_digest"}[kind]
    _module(name)(world, monkeypatch, kind)


def _inject_image(world: World, monkeypatch, kind: str) -> None:
    tag = resolve_setup("stock", world.config / "setups").tag
    world.runtime.inspect_image = _raise_once(world.runtime.inspect_image, lambda ref: ref == tag)


def _inject_probe(world: World, monkeypatch, kind: str) -> None:
    monkeypatch.setattr(Prober, "probe", _raise_once(Prober.probe))


def _inject_guard_create(world: World, monkeypatch, kind: str) -> None:
    world.runtime.create = _raise_once(world.runtime.create, lambda spec: spec.labels.get("kun.role") == "guard")


def _inject_guard_ready(world: World, monkeypatch, kind: str) -> None:
    world.runtime.copy_out = _raise_once(
        world.runtime.copy_out, lambda cid, *args: _role(world, cid) == "guard"
    )


def _inject_create(world: World, monkeypatch, kind: str) -> None:
    world.runtime.create = _raise_once(world.runtime.create, lambda spec: spec.labels.get("kun.role") == ROLE[kind])


def _inject_place(world: World, monkeypatch, kind: str) -> None:
    world.runtime.copy_path_in = _raise_once(world.runtime.copy_path_in)


def _inject_run(world: World, monkeypatch, kind: str) -> None:
    world.runtime.run = _raise_once(world.runtime.run, lambda cid, *args: _role(world, cid) == ROLE[kind])


def _inject_walk(world: World, monkeypatch, kind: str) -> None:
    # A check walks nothing; capping its log is its collection step.
    _module("cap_log" if kind == "check" else "walk_output")(world, monkeypatch, kind)


def _inject_rm(world: World, monkeypatch, kind: str) -> None:
    world.runtime.rm = _raise_once(world.runtime.rm, lambda cid: _role(world, cid) == ROLE[kind])


def _inject_run_json(world: World, monkeypatch, kind: str) -> None:
    real = Path.write_text

    def disk_full(self: Path, *args, **kwargs):
        if self.name == "run.json":
            raise OSError(28, DISK_FULL)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", disk_full)


STAGES = {
    "prepare": _inject_prepare,
    "image": _inject_image,
    "probe": _inject_probe,
    "dirs": _module("copy_tree"),
    "guard-create": _inject_guard_create,
    "guard-ready": _inject_guard_ready,
    "create": _inject_create,
    "place": _inject_place,
    "running-insert": _method("_insert_running"),
    "run": _inject_run,
    "walk": _inject_walk,
    "rm": _inject_rm,
    "finish": _module("classify"),
    "run-json": _inject_run_json,
    "store": _method("_store"),
}

# A check places no files, so it has no place stage.
STAGE_CELLS = [
    pytest.param(kind, stage, id=f"{kind}-{stage}")
    for kind in ROLE
    for stage in STAGES
    if (kind, stage) != ("check", "place")
]


@pytest.mark.parametrize(("kind", "stage"), STAGE_CELLS)
def test_an_exception_at_any_stage_leaves_no_row_running(tmp_path: Path, monkeypatch, kind: str, stage: str):
    world = kind_world(tmp_path, kind)
    STAGES[stage](world, monkeypatch, kind)

    outcome = world.execute(kind)

    assert outcome.status == "failed"
    assert outcome.failure.failure_class == "orchestration"
    assert (DISK_FULL if stage == "run-json" else INJECTED) in outcome.failure.error
    assert world.rows()[-1] == (kind, "failed", "orchestration")
    assert "running" not in [status for _, status, _ in world.rows()]


# --- run.json key sets ------------------------------------------------------------------------


def _last_record(world: World) -> tuple[sqlite3.Row, dict]:
    with store.open_reader(world.results) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    return row, json.loads((world.results / row["artifact_dir"] / "run.json").read_text())


def _masked(record: dict) -> dict:
    """``record`` with what changes from run to run masked: the run id, wherever it appears, the
    new output id and the agent's run time."""
    run_id = record["run_id"]
    assert record["artifact_dir"] == f"runs/{run_id}"
    masked = {**record, "run_id": MASK, "artifact_dir": MASK}
    for name in ("output_id", "agent_seconds"):
        if masked.get(name) is not None:
            masked[name] = MASK
    if "artifacts" in masked:
        masked["artifacts"] = {name: path.replace(run_id, MASK) for name, path in masked["artifacts"].items()}
    return masked


def _interrupt_run(world: World, monkeypatch, kind: str) -> None:
    run = world.runtime.run

    def interrupted(cid, *args):
        if _role(world, cid) == ROLE[kind]:
            raise KeyboardInterrupt
        return run(cid, *args)

    world.runtime.run = interrupted


def _no_images(world: World, monkeypatch, kind: str) -> None:
    world.runtime = FakeRuntime(stop_wait_s=0.2)


SCENARIOS = {
    "success": lambda world, monkeypatch, kind: None,
    "preparation": _inject_prepare,
    "preflight": _no_images,
    "orchestration": _module("copy_tree"),
    "interrupt": _interrupt_run,
}

START_KEYS = [
    "run_id", "kind", "key", "task_id", "task_key", "sha", "sample", "entry", "candidate",
    "candidate_run_id", "output_id", "setup", "status", "failure_class", "error", "started", "tokens",
    "artifact_dir",
]
RUN_PREPARED_KEYS = [*START_KEYS, "harness", "model", "effort", "context_digest", "credentials", "setup_secrets"]
RUN_FINISHED_KEYS = [
    *RUN_PREPARED_KEYS, "image_digest", "harness_version", "exit_code", "timed_out", "oom_killed",
    "agent_seconds", "reported_model", "reported_harness_version", "reported_effort", "auth_source",
    "components", "rate_signal", "reset_at", "flags", "summary", "skipped", "artifacts",
]
CHECK_PREPARED_KEYS = [*START_KEYS, "context_digest"]
CHECK_FINISHED_KEYS = [
    *CHECK_PREPARED_KEYS, "image_digest", "check_timeout", "verdict", "exit_code", "timed_out", "warnings",
    "artifacts",
]


def _artifacts(*names: str) -> dict[str, str]:
    return {name: f"runs/{MASK}/{name}" for name in names}


ORCHESTRATED = {"status": "failed", "failure_class": "orchestration", "error": f"RuntimeError: {INJECTED}"}
INTERRUPTED = {"status": "failed", "failure_class": "interrupted", "error": KUN_INTERRUPTED, "started": True}
NOT_RUN = {
    "started": False, "exit_code": None, "agent_seconds": None,
    "flags": {"model_mismatch": None}, "skipped": [],
    "artifacts": _artifacts("prompt.md"),
}
RUN_ARTIFACTS = ("prompt.md", "transcript.jsonl", "stderr.log", "session", "output")

# (kind, scenario) -> (ordered run.json keys, stable values after masking)
RECORD_GOLDENS = {
    ("candidate", "success"): (RUN_FINISHED_KEYS, {
        "output_id": MASK, "status": "ok", "failure_class": None, "error": None, "started": True,
        "exit_code": 0, "agent_seconds": MASK, "flags": {"model_mismatch": False},
        "skipped": [], "artifacts": _artifacts(*RUN_ARTIFACTS, "workspace", "diff.patch"),
    }),
    ("juror", "success"): (RUN_FINISHED_KEYS, {
        "output_id": MASK, "status": "ok", "failure_class": None, "error": None, "started": True,
        "exit_code": 0, "agent_seconds": MASK,
        "flags": {"model_mismatch": False},
        "skipped": [], "artifacts": _artifacts(*RUN_ARTIFACTS),
    }),
    ("check", "success"): (CHECK_FINISHED_KEYS, {
        "output_id": MASK, "status": "ok", "failure_class": None, "error": None, "started": True,
        "verdict": "pass", "exit_code": 0, "warnings": [], "artifacts": _artifacts("check.log"),
    }),
    ("candidate", "preparation"): (RUN_PREPARED_KEYS, {**ORCHESTRATED, "output_id": None, "started": False}),
    ("juror", "preparation"): (RUN_PREPARED_KEYS, {**ORCHESTRATED, "output_id": MASK, "started": False}),
    ("check", "preparation"): (START_KEYS, {**ORCHESTRATED, "output_id": MASK, "started": False}),
    ("candidate", "preflight"): (RUN_FINISHED_KEYS, {
        "status": "failed", "failure_class": "image_build", "output_id": None, **NOT_RUN,
    }),
    ("juror", "preflight"): (RUN_FINISHED_KEYS, {
        "status": "failed", "failure_class": "image_build", "output_id": MASK, **NOT_RUN,
    }),
    ("check", "preflight"): (CHECK_FINISHED_KEYS, {
        "status": "failed", "failure_class": "check_error", "output_id": MASK, "started": False,
        "verdict": None, "exit_code": None, "warnings": [], "artifacts": {},
    }),
    ("candidate", "orchestration"): (RUN_FINISHED_KEYS, {**ORCHESTRATED, "output_id": None, **NOT_RUN}),
    ("juror", "orchestration"): (RUN_FINISHED_KEYS, {**ORCHESTRATED, "output_id": MASK, **NOT_RUN}),
    # The finished check's keys, with what the check got before the exception (its image digest).
    ("check", "orchestration"): (CHECK_FINISHED_KEYS, {
        **ORCHESTRATED, "output_id": MASK, "started": False, "verdict": None, "exit_code": None,
        "warnings": [], "artifacts": {},
    }),
    ("candidate", "interrupt"): (RUN_PREPARED_KEYS, {**INTERRUPTED, "output_id": None}),
    ("juror", "interrupt"): (RUN_PREPARED_KEYS, {**INTERRUPTED, "output_id": MASK}),
    ("check", "interrupt"): (CHECK_PREPARED_KEYS, {**INTERRUPTED, "output_id": MASK}),
}

@pytest.mark.parametrize(
    ("kind", "scenario"),
    [pytest.param(kind, scenario, id=f"{kind}-{scenario}") for kind, scenario in RECORD_GOLDENS],
)
def test_run_json_key_set(tmp_path: Path, monkeypatch, kind: str, scenario: str):
    world = kind_world(tmp_path, kind)
    SCENARIOS[scenario](world, monkeypatch, kind)

    if scenario == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            world.execute(kind)
    else:
        world.execute(kind)

    row, record = _last_record(world)
    keys, values = RECORD_GOLDENS[kind, scenario]
    masked = _masked(record)
    assert row["kind"] == kind
    assert list(masked) == keys
    assert {name: masked[name] for name in values} == values
    if scenario == "preflight":
        assert record["error"].endswith("is missing; it was not built")


# --- stop matrix for jurors and checks --------------------------------------------------------


@pytest.mark.parametrize("kind", ["juror", "check"])
def test_stop_before_the_container_exists_writes_no_row_for_any_kind(tmp_path: Path, kind: str):
    world = kind_world(tmp_path, kind)
    rows, creates = world.rows(), len(world.specs(ROLE[kind]))
    stop = threading.Event()
    stop.set()

    outcome = world.execute(kind, stop=stop)

    assert outcome.row_id is None and not outcome.started
    assert outcome.status == "interrupted" and outcome.failure.failure_class == "aborted"
    assert world.rows() == rows
    assert len(world.specs(ROLE[kind])) == creates
    assert not world.run_dir(outcome).exists()
    assert world.runtime.list({}) == []


@pytest.mark.parametrize("kind", ["juror", "check"])
def test_stop_after_create_before_start_records_aborted_for_any_kind(tmp_path: Path, kind: str):
    world = kind_world(tmp_path, kind)
    stop = threading.Event()
    create = world.runtime.create
    created: list[str] = []

    def stopping_create(spec):
        cid = create(spec)
        if spec.labels.get("kun.role") == ROLE[kind]:
            created.append(cid)
            stop.set()
        return cid

    world.runtime.create = stopping_create
    outcome = world.execute(kind, stop=stop)

    assert not outcome.started
    assert outcome.failure.failure_class == "aborted"
    assert world.rows()[-1] == (kind, "failed", "aborted")
    assert world.row(outcome.row_id)["started"] == 0
    assert len(created) == 1
    assert created[0] not in [call.args["cid"] for call in world.calls("run")]
    assert world.runtime.list({}) == []


@pytest.mark.parametrize("kind", ["juror", "check"])
def test_stop_after_start_records_interrupted_for_any_kind(tmp_path: Path, kind: str):
    world = kind_world(tmp_path, kind)
    stop = threading.Event()

    def stopped(call: HarnessCall) -> int:
        stop.set()
        call.stopped.wait()
        return KILLED

    if kind == "check":
        world.check = stopped
    else:
        world.agents["codex"] = stopped
    outcome = world.execute(kind, stop=stop)

    assert outcome.started
    assert outcome.failure.failure_class == "interrupted"
    assert world.rows()[-1] == (kind, "failed", "interrupted")
    assert world.row(outcome.row_id)["started"] == 1
    assert world.run_json(outcome)["failure_class"] == "interrupted"
    assert agent_cid(world) in [call.args["cid"] for call in world.calls("stop")]
    assert world.runtime.list({}) == []


# --- secret sentinel on failure paths ---------------------------------------------------------


SENTINEL_PATHS = {
    "orchestration-in-run": (_inject_walk, "orchestration"),
    "orchestration-in-finish": (_module("classify"), "orchestration"),
    "interrupt": (_interrupt_run, "interrupted"),
}


@pytest.mark.parametrize("path", list(SENTINEL_PATHS))
@pytest.mark.parametrize("kind", ["candidate", "juror"])
def test_sentinel_secret_stays_out_of_failure_paths(tmp_path: Path, monkeypatch, kind: str, path: str):
    world = kind_world(tmp_path, kind)
    inject, failure_class = SENTINEL_PATHS[path]
    inject(world, monkeypatch, kind)

    if path == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            world.execute(kind)
    else:
        world.execute(kind)

    assert world.rows()[-1] == (kind, "failed", failure_class)
    spec = world.specs("agent")[-1]
    # The secret did reach the agent, by env and by placed file.
    assert any(SENTINEL in value for value in spec.env.values())
    assert world.calls("copy_path_in")
    assert SENTINEL not in " ".join((spec.entrypoint or "", *spec.argv))
    files = [path for path in world.results.rglob("*") if path.is_file()]
    assert any(path.name == "run.json" for path in files)
    assert any(path.name == "index.sqlite3" for path in files)
    for file in files:
        assert SENTINEL.encode() not in file.read_bytes(), file


# --- one executor path for every kind ---------------------------------------------------------


def test_a_check_that_hits_an_unexpected_exception_keeps_its_finished_fields(tmp_path: Path, monkeypatch):
    world = kind_world(tmp_path, "check")
    _module("cap_log")(world, monkeypatch, "check")

    outcome = world.execute("check")

    assert outcome.failure.failure_class == "orchestration" and outcome.started
    record = world.run_json(outcome)
    assert record["image_digest"] == world.row(outcome.row_id)["image_digest"] is not None
    assert record["check_timeout"] == world.bench().tasks[0].check_timeout
    assert record["exit_code"] == 0
    assert record["warnings"] == [] and record["artifacts"] == {}
    assert record["verdict"] is None
    assert world.rows()[-1] == ("check", "failed", "orchestration")


def test_a_stopped_check_that_then_hits_an_exception_is_interrupted(tmp_path: Path, monkeypatch):
    world = kind_world(tmp_path, "check")
    stop = threading.Event()

    def stopped(call: HarnessCall) -> int:
        stop.set()
        call.stopped.wait()
        return KILLED

    world.check = stopped
    _module("cap_log")(world, monkeypatch, "check")
    outcome = world.execute("check", stop=stop)

    assert outcome.failure.failure_class == "interrupted" and outcome.started
    assert world.rows()[-1] == ("check", "failed", "interrupted")
    assert world.run_json(outcome)["failure_class"] == "interrupted"


def test_write_back_is_copied_out_after_an_unexpected_exception_in_the_run(tmp_path: Path):
    world = codex_candidate_world(tmp_path)

    def candidate(call: HarnessCall) -> int:
        codex_turn(call, model="gpt-6.1-sol")
        call.fs.write(AUTH_DEST, ROTATED_AUTH, uid=UID, gid=GID)
        return 0

    run = world.runtime.run

    def failing_run(cid, stdin, stdout_path, stderr_path, timeout_s):
        result = run(cid, stdin, stdout_path, stderr_path, timeout_s)
        if _role(world, cid) != "agent":
            return result
        raise KeyError("lost the result")

    world.agents["codex"] = candidate
    world.runtime.run = failing_run
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "orchestration" and outcome.started
    assert outcome.write_back == {AUTH_DEST: ROTATED_AUTH}
    assert world.runtime.list({}) == []


def test_a_cleanup_error_after_a_run_is_transport(world: World):
    from kun.runtime import RuntimeFailure

    rm = world.runtime.rm

    def failing_rm(cid: str) -> None:
        role = _role(world, cid)
        rm(cid)
        if role == "agent":
            raise RuntimeFailure("docker rm timed out")

    world.runtime.rm = failing_rm
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "transport"
    assert outcome.failure.error == "docker rm timed out"
    assert not (world.run_dir(outcome) / "workspace").exists()


def test_probe_and_run_use_the_recorded_image_when_the_tag_moves(world: World, monkeypatch):
    runtime = world.runtime
    tag = resolve_setup("stock", world.config / "setups").tag
    original = runtime._images[tag]
    real = runtime.inspect_image

    def inspect(ref):
        info = real(ref)
        if ref == tag:
            # Another shell retags between the executor's inspect and its probe.
            runtime._images["kept"] = original
            runtime._images[tag] = dataclasses.replace(original, id="sha256:moved")
        return info

    monkeypatch.setattr(runtime, "inspect_image", inspect)
    outcome = world.execute("candidate")

    assert world.run_json(outcome)["image_digest"] == original.id
    assert "sha256:moved" not in {call.args["spec"].image for call in world.calls("create")}


def test_probe_collection_error_is_an_environment_failure(world: World, monkeypatch):
    from kun.collect import CollectionError

    def failing(self, image, adapter):
        raise CollectionError("probe output too large")

    monkeypatch.setattr(Prober, "probe", failing)
    outcome = world.execute("candidate")

    assert outcome.failure.failure_class == "environment"
    assert "image probe: probe output too large" in outcome.failure.error
