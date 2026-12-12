"""Shared test harness: the FakeRuntime World, agent helpers and file/tar builders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import sqlite3
import tarfile

from fake_runtime import FakeRuntime, HarnessCall

from kun import store
from kun.benchmark import Benchmark, load_benchmark
from kun.environment import Environment
from kun.executor import CHECK_ARGV, Executor, RunOutcome
from kun.guard import READY_PATH, RULES_PATH
from kun.cells import Cell
from kun.planning import plan
from kun.setups import resolve_guard, resolve_setup
from kun.writer import DirectWriter, Writer

SENTINEL = "SENTINEL-5ec7e7"
HOME = "/home/agent"
# The probe requires the image user to be the host user.
UID, GID = os.getuid(), os.getgid()
VERSION = "2.1.287 (Claude Code)"
CANDIDATE = "opus"
CANDIDATE_MODEL = "claude-opus-5-5"
JUROR = "sol"
JUROR_MODEL = "gpt-6.1-sol"
KILLED = 137
COMMAND_NOT_FOUND = 127
SCORES = {"findings": [], "items": [{"id": "fit", "score": 9, "why": "Fits."}], "summary": "Fine."}
DESIGN = b"A bounded cache design.\n"

BENCHMARK = """\
timeout = {timeout}

[output]
files = ["DESIGN.md"]
workspace = {workspace}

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
"""

CREDENTIALS = """\
[anthropic]
env = {{ CLAUDE_CODE_OAUTH_TOKEN = "{sentinel}-oauth", ROUTE = "public-route" }}
public = ["ROUTE"]
files = {{ ".claude/extra.json" = "{claude_file}" }}

[openai]
env = {{ OPENAI_API_KEY = "{sentinel}-openai" }}
files = {{ ".codex/auth.json" = "{codex_auth}" }}

[setups.stock]
env = {{ GITHUB_TOKEN = "{sentinel}-gh" }}
"""

Agent = Callable[[HarnessCall], int]


def claude_transcript(model: str = CANDIDATE_MODEL, source: str = "none") -> bytes:
    init = {
        "type": "system", "subtype": "init", "model": model, "apiKeySource": source,
        "tools": ["Bash"], "mcp_servers": [], "claude_code_version": "2.1.287",
    }
    result = {
        "type": "result", "subtype": "success", "is_error": False, "result": "done",
        "usage": {"input_tokens": 10, "output_tokens": 5}, "total_cost_usd": 0.01,
        "modelUsage": {model: {"inputTokens": 10, "outputTokens": 5}},
    }
    return (json.dumps(init) + "\n" + json.dumps(result) + "\n").encode()


def codex_turn(call: HarnessCall, model: str = JUROR_MODEL) -> None:
    usage = {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5, "reasoning_output_tokens": 1}
    call.stdout.write(json.dumps({"type": "turn.completed", "usage": usage}).encode() + b"\n")
    rollout = [
        {"type": "turn_context", "payload": {"model": model, "effort": "max"}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": usage}}},
    ]
    text = "".join(json.dumps(record) + "\n" for record in rollout)
    call.fs.write(f"{HOME}/.codex/sessions/2026/01/01/rollout-x.jsonl", text.encode(), uid=UID, gid=GID)


def write_output(call: HarnessCall, name: str, data: bytes) -> None:
    call.fs.write(f"/kun/output/{name}", data, uid=UID, gid=GID)


def candidate_ok(call: HarnessCall) -> int:
    write_output(call, "DESIGN.md", DESIGN)
    call.stdout.write(claude_transcript())
    return 0


def juror_ok(call: HarnessCall) -> int:
    write_output(call, "scores.json", json.dumps(SCORES).encode())
    codex_turn(call)
    return 0


def check_pass(call: HarnessCall) -> int:
    call.stdout.write(b"checks passed\n")
    return 0


def ready_guard(call: HarnessCall) -> int:
    if not call.fs.exists(RULES_PATH):
        return 1
    call.fs.write(READY_PATH, b"")
    call.stopped.wait()
    return KILLED


@dataclass
class World:
    root: Path
    config: Path
    runtime: FakeRuntime
    agents: dict[str, Agent] = field(default_factory=lambda: {"claude": candidate_ok, "codex": juror_ok})
    guard: Agent = ready_guard
    check: Agent = check_pass
    probe_exit: int = 0
    guard_ready_s: float = 5.0

    @property
    def results(self) -> Path:
        return store.results_dir(self.root)

    def bench(self) -> Benchmark:
        return load_benchmark(self.root)

    def env(self) -> Environment:
        return Environment.load(self.config)

    def cell(self, kind: str) -> tuple[str, Cell]:
        for entry in plan(self.bench(), self.env()).entries:
            for cell in entry.missing:
                if cell.kind == kind:
                    return entry.name, cell
        raise AssertionError(f"no missing {kind} cell")

    def execute(
        self, kind: str, wrap: Callable[[Writer], Writer] = lambda writer: writer, **events
    ) -> RunOutcome:
        name, cell = self.cell(kind)
        bench, env = self.bench(), self.env()
        with store.open_writer(self.results) as conn:
            writer = wrap(DirectWriter(conn))
            executor = Executor(self.runtime, env, bench, writer, guard_ready_s=self.guard_ready_s)
            return executor.execute(cell, None if kind == "check" else name, **events)

    def rows(self) -> list[tuple]:
        with store.open_reader(self.results) as conn:
            if conn is None:
                return []
            return conn.execute("SELECT kind, status, failure_class FROM runs ORDER BY id").fetchall()

    def row(self, row_id: int) -> sqlite3.Row:
        with store.open_reader(self.results) as conn:
            conn.row_factory = sqlite3.Row
            return conn.execute("SELECT * FROM runs WHERE id = ?", (row_id,)).fetchone()

    def run_dir(self, outcome: RunOutcome) -> Path:
        return self.results / "runs" / outcome.run_id

    def run_json(self, outcome: RunOutcome) -> dict:
        return json.loads((self.run_dir(outcome) / "run.json").read_text())

    def calls(self, method: str) -> list:
        return [call for call in self.runtime.calls if call.method == method]

    def specs(self, role: str) -> list:
        return [
            call.args["spec"] for call in self.calls("create")
            if call.args["spec"].labels.get("kun.role") == role
        ]

    def register_setup_image(self, files: dict[str, bytes] | None = None, env: dict | None = None) -> None:
        tag = resolve_setup("stock", self.config / "setups").tag
        self.runtime.register_image(
            tag, id="sha256:stockimage", env=env or {"PATH": "/usr/bin"}, user="agent",
            files=files or {}, harness=self._image_harness,
        )

    def _image_harness(self, call: HarnessCall) -> int:
        if call.argv == CHECK_ARGV:
            return self.check(call)
        if call.argv[:1] == ("/bin/sh",):
            call.stdout.write(f"{UID}\n{GID}\n{HOME}\n".encode())
            if self.probe_exit == 0:
                call.stdout.write(f"{VERSION}\n".encode())
            return self.probe_exit
        return self.agents[call.argv[0]](call)

    def _guard_harness(self, call: HarnessCall) -> int:
        return self.guard(call)


def _write(path: Path, text: str, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def make_world(
    tmp_path: Path,
    timeout: int = 60,
    repo: tuple[Path, str] | None = None,
    *,
    workspace: bool = False,
    checks: str | None = None,
    check_timeout: int | None = None,
) -> World:
    root = tmp_path / "bench"
    _write(root / "benchmark.toml", BENCHMARK.format(timeout=timeout, workspace=str(workspace).lower()))
    _write(root / "candidate.md", "${task_prompt}\nWrite ${output_path}.\n")
    _write(root / "juror.md", "${task_prompt}\n${checklist}\n${output_id}\n${document}\nDiff: ${diff_path}\n")
    _write(root / "tasks" / "cache" / "prompt.md", "Design a cache.")
    task_toml = ""
    if repo is not None:
        task_toml += f'repo = "{repo[0]}"\nsha = "{repo[1]}"\n'
    if check_timeout is not None:
        task_toml += f"check_timeout = {check_timeout}\n"
    if task_toml:
        _write(root / "tasks" / "cache" / "task.toml", task_toml)
    if checks is not None:
        _write(root / "tasks" / "cache" / "checks" / "run", checks, 0o755)

    config = tmp_path / "config"
    secrets = tmp_path / "secrets"
    _write(secrets / "extra.json", f'{{"token": "{SENTINEL}-file"}}')
    _write(secrets / "auth.json", f'{{"tokens": "{SENTINEL}-codex-auth"}}')
    _write(
        config / "credentials.toml",
        CREDENTIALS.format(
            sentinel=SENTINEL, claude_file=secrets / "extra.json", codex_auth=secrets / "auth.json"
        ),
        0o600,
    )

    world = World(root=root, config=config, runtime=FakeRuntime(stop_wait_s=0.2))
    world.register_setup_image()
    world.runtime.register_image(resolve_guard().tag, id="sha256:guardimage", harness=world._guard_harness)
    return world


def _tar(*members: tuple, fmt: int = tarfile.PAX_FORMAT) -> bytes:
    """Build a tar from (kind, name, payload[, mode]) tuples; payload is bytes, a link target or None.

    Names may hold surrogate-escaped bytes.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=fmt, errors="surrogateescape") as tar:
        for kind, name, payload, *rest in members:
            info = tarfile.TarInfo(name)
            info.mode = rest[0] if rest else 0o644
            data = None
            if kind == "file":
                info.type = tarfile.REGTYPE
                info.size = len(payload)
                data = io.BytesIO(payload)
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                info.mode = rest[0] if rest else 0o755
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = payload
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = payload
            elif kind == "chr":
                info.type = tarfile.CHRTYPE
            elif kind == "blk":
                info.type = tarfile.BLKTYPE
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
            else:
                raise AssertionError(kind)
            tar.addfile(info, data)
    return buffer.getvalue()
