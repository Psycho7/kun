"""The kun command line."""

import dataclasses
import fcntl
from importlib import metadata
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import threading
import time

import pytest
from world_fixtures import KILLED, claude_transcript, make_world
from test_runner import CHECK_RUN, checks_edited_after_planning

from kun import cli, store
from kun.benchmark import load_benchmark
from kun.cli import guard, main
from kun.core import InputError
from kun.environment import Environment
from kun.executor import RESULTS_LABEL
from kun.planning import plan
from kun.runtime import RuntimeFailure

# A stopped run exits well within this; a missed wake-up never does.
PROMPT_EXIT_S = 10


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    assert "kun" in capsys.readouterr().out


def test_version_prints_the_installed_version_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out == f"kun {metadata.version('kun-bench')}\n"


def test_console_script_help_exits_zero():
    kun = Path(sys.executable).with_name("kun")

    result = subprocess.run([str(kun), "--help"], capture_output=True, text=True)

    assert result.returncode == 0
    assert "usage: kun" in result.stdout


SECOND_WRITER = """\
import sys
from pathlib import Path

from kun import cli, store


def open_writer():
    with store.open_writer(Path(sys.argv[1])):
        return 0


cli.guard(open_writer)
"""


def test_second_writer_exits_2_through_guard(tmp_path):
    results = tmp_path / "results"
    results.mkdir()

    with (results / "lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(
            [sys.executable, "-c", SECOND_WRITER, str(results)], capture_output=True, text=True
        )

    assert result.returncode == 2
    assert result.stderr.startswith("kun: ")
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "error", [InputError("bad input"), sqlite3.OperationalError("bad db"), OSError("bad io")]
)
def test_guard_prints_errors_and_exits_2(capsys, error):
    def command() -> int:
        raise error

    with pytest.raises(SystemExit) as exc:
        guard(command)

    assert exc.value.code == 2
    assert capsys.readouterr().err == f"kun: {error}\n"


def test_guard_exits_128_plus_signal_on_interrupt(capsys):
    def command() -> int:
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc:
        guard(command)

    assert exc.value.code == 128 + signal.SIGINT
    assert capsys.readouterr().err == "kun: interrupted\n"


def test_guard_exits_128_plus_signal_on_sigterm():
    script = "import os, signal\nfrom kun import cli\ncli.guard(lambda: os.kill(os.getpid(), signal.SIGTERM))\n"

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert result.returncode == 128 + signal.SIGTERM
    assert "Traceback" not in result.stderr


DRY_RUN_BENCH = """\
[output]
files = ["DESIGN.md"]

[[rubric]]
id = "fit"
text = "Fits the task."

[candidates.opus]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[candidates.sonnet]
harness = "claude-code"
model = "claude-sonnet-5-5"
effort = "high"

[jurors.sol]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
"""


def test_dry_run_names_the_candidate_of_each_check_and_juror_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    bench = tmp_path / "bench"
    (bench / "tasks" / "cache" / "checks").mkdir(parents=True)
    (bench / "benchmark.toml").write_text(DRY_RUN_BENCH)
    (bench / "candidate.md").write_text("${task_prompt}\n")
    (bench / "juror.md").write_text("${task_prompt}\n${checklist}\n")
    (bench / "tasks" / "cache" / "prompt.md").write_text("Design a cache.")
    run = bench / "tasks" / "cache" / "checks" / "run"
    run.write_text("#!/bin/sh\ntrue\n")
    run.chmod(0o755)

    first = plan(load_benchmark(bench), Environment.load())
    with store.open_writer(store.results_dir(bench)) as conn, store.transaction(conn):
        for entry in first.entries:
            for cell in entry.missing:
                conn.execute(
                    """INSERT INTO runs (key, kind, task_id, task_key, sample, output_id,
                           entry_name, status, artifact_dir)
                       VALUES (?, 'candidate', ?, 'tk', 0, ?, ?, 'ok', 'runs/x')""",
                    (cell.key, cell.task_id, f"out-{entry.name}", entry.name),
                )

    with pytest.raises(SystemExit) as exc:
        main(["run", str(bench), "--dry-run"])

    lines = capsys.readouterr().out.splitlines()
    assert exc.value.code == 0
    for kind in ("check", "juror"):
        cell_lines = [line for line in lines if line.strip().startswith(f"missing {kind}")]
        assert len(cell_lines) == 2
        assert any("candidate opus" in line for line in cell_lines)
        assert any("candidate sonnet" in line for line in cell_lines)


# --- kun run ----------------------------------------------------------------------------------

TESTS_DIR = Path(__file__).parent
SIGNAL_WAIT_S = 30

SLOW_RUN = """\
import os
import sys
from pathlib import Path

from world_fixtures import KILLED, claude_transcript, make_world

from kun import cli

base = Path(sys.argv[1])
world = make_world(base)
(base / "xdg").mkdir()
(base / "xdg" / "kun").symlink_to(world.config)
os.environ["XDG_CONFIG_HOME"] = str(base / "xdg")


def slow(call):
    call.stdout.write(claude_transcript())
    (base / "started").touch()
    call.stopped.wait()
    return KILLED


world.agents["claude"] = slow
cli._runtime = lambda: world.runtime
cli.main(["run", str(world.root), "--jobs", "1"])
"""


def fake_cli(tmp_path, monkeypatch, **world_options):
    world = make_world(tmp_path, **world_options)
    (tmp_path / "xdg").mkdir()
    (tmp_path / "xdg" / "kun").symlink_to(world.config)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(cli, "_runtime", lambda: world.runtime)
    return world


def wait_for(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + SIGNAL_WAIT_S
    while not path.exists():
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < deadline, "the fake run never started"
        time.sleep(0.02)


def test_run_renders_events_and_a_summary(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--jobs", "2"])

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "start candidate cache sample 0 (opus)" in out
    assert "ok candidate cache sample 0 (opus)" in out
    assert "start juror cache sample 0 (sol) of candidate opus" in out
    assert out.splitlines()[-1] == "2 ok, 0 failed, 0 not started"


def test_run_prints_a_failed_runs_first_error_line_and_artifact_dir(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)

    def crashing(call) -> int:
        call.stderr.write(b"boom line\nsecond line\n")
        return 1

    world.agents["claude"] = crashing
    with pytest.raises(SystemExit):
        main(["run", str(world.root), "--jobs", "1"])

    out = capsys.readouterr().out
    run_id = next((world.root / "results" / "runs").iterdir()).name
    assert f"failed candidate cache sample 0 (opus): harness_exit: boom line (results/runs/{run_id})" in out


def test_run_prints_a_stale_key_skip_with_its_reason(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch, checks=CHECK_RUN)
    world.execute("candidate")
    checks_edited_after_planning(world, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root)])

    out = capsys.readouterr().out
    assert exc.value.code == 1
    reason = "inputs changed since planning (setup, checks, juror template or rubric)"
    assert f"not started check cache sample 0 of candidate opus: {reason}" in out
    assert "interrupted" not in out and "aborted" not in out


def test_run_task_filter_and_bad_jobs(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--jobs", "0"])
    assert exc.value.code == 2
    assert "--jobs" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--task", "missing-task"])
    assert exc.value.code == 2
    assert "missing-task" in capsys.readouterr().err


OLD_GIT = """#!/bin/sh
echo "fatal: unsupported magic in pathspec" >&2
exit 128
"""


def test_run_stops_before_any_cell_when_git_rejects_exclude_pathspecs(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").write_text(OLD_GIT)
    (bin_dir / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root)])

    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert "git" in captured.err and "unsupported magic in pathspec" in captured.err
    assert captured.out == ""
    assert not world.calls("create")


def test_run_passes_lane_jobs(tmp_path, monkeypatch):
    world = fake_cli(tmp_path, monkeypatch)
    seen = {}
    real = cli.run

    def capture(*args, **kwargs):
        seen.update(kwargs["lane_jobs"])
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "run", capture)
    with pytest.raises(SystemExit):
        main(["run", str(world.root), "--lane-jobs", "anthropic=3", "--lane-jobs", "openai=2"])

    assert seen == {"anthropic": 3, "openai": 2}


@pytest.mark.parametrize("value", ["anthropic", "anthropic=", "=2", "anthropic=x"])
def test_malformed_lane_jobs_is_a_usage_error(tmp_path, monkeypatch, capsys, value):
    world = fake_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--lane-jobs", value])

    assert exc.value.code == 2
    assert "--lane-jobs" in capsys.readouterr().err


def test_run_summary_lists_unstarted_cells_and_exits_1(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)
    credentials = world.config / "credentials.toml"
    credentials.write_text(credentials.read_text().split("[openai]")[0])

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root)])

    out = capsys.readouterr().out
    assert exc.value.code == 1
    assert "stopped openai: no_credentials" in out
    assert "not started juror cache sample 0 (sol) of candidate opus: no_credentials" in out


def test_sigterm_interrupts_the_run_and_a_second_process_exits_2(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(TESTS_DIR)}
    first = subprocess.Popen(
        [sys.executable, "-c", SLOW_RUN, str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        wait_for(tmp_path / "started", first)

        kun = Path(sys.executable).with_name("kun")
        second = subprocess.run(
            [str(kun), "run", str(tmp_path / "bench")], capture_output=True, text=True,
            env={**env, "XDG_CONFIG_HOME": str(tmp_path / "xdg")}, timeout=SIGNAL_WAIT_S,
        )
        assert second.returncode == 2, second.stderr
        assert "another kun process" in second.stderr
        assert first.poll() is None

        first.send_signal(signal.SIGTERM)
        out, err = first.communicate(timeout=SIGNAL_WAIT_S)
    finally:
        if first.poll() is None:
            first.kill()
            first.communicate()

    assert first.returncode == 128 + signal.SIGTERM, err
    assert "Traceback" not in err
    assert "interrupted" in out
    with store.open_reader(store.results_dir(tmp_path / "bench")) as conn:
        rows = conn.execute("SELECT kind, status, failure_class FROM runs").fetchall()
    assert rows == [("candidate", "failed", "interrupted")]


# --- kun report -------------------------------------------------------------------------------


def report_cli(tmp_path, monkeypatch):
    from test_report import CHECKS_GOLDEN, checks_only_scenario

    root, env = checks_only_scenario(tmp_path)
    (tmp_path / "xdg").mkdir()
    (tmp_path / "xdg" / "kun").symlink_to(env.config_dir)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return root, CHECKS_GOLDEN


def test_report_renders_the_report(tmp_path, monkeypatch, capsys):
    root, golden = report_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["report", str(root)])

    assert exc.value.code == 0
    assert capsys.readouterr().out == golden


def test_report_task_filter(tmp_path, monkeypatch, capsys):
    root, _ = report_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["report", str(root), "--task", "queue"])

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "task queue" in out
    assert "task cache" not in out


def test_report_without_an_index_exits_2(tmp_path, monkeypatch, capsys):
    root, _ = report_cli(tmp_path, monkeypatch)
    for path in sorted((root / "results").iterdir()):
        if path.is_file():
            path.unlink()

    with pytest.raises(SystemExit) as exc:
        main(["report", str(root)])

    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("kun: no results index")
    assert not (root / "results" / "index.sqlite3").exists()


def test_dry_run_task_passes_the_task_to_plan(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)
    seen = []

    def spy(bench, env, task=None):
        seen.append(task)
        return plan(bench, env, task=task)

    monkeypatch.setattr(cli, "plan", spy)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--dry-run", "--task", "cache"])
    assert exc.value.code == 0
    assert seen == ["cache"]
    assert "missing candidate cache sample 0" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--dry-run", "--task", "missing-task"])
    assert exc.value.code == 2
    assert "missing-task" in capsys.readouterr().err


def test_run_without_docker_names_the_missing_binary(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_runtime", lambda: None)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root)])

    assert exc.value.code == 2
    assert capsys.readouterr().err == "kun: docker not found: install docker-ce (see README Requirements)\n"


def test_docker_unreachable_at_startup_exits_2_with_one_line(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)

    def unreachable(labels):
        raise RuntimeFailure("cannot run docker: No such file or directory")

    world.runtime.list = unreachable

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root)])

    err = capsys.readouterr().err
    assert exc.value.code == 2
    assert err.startswith("kun: ") and err.count("\n") == 1
    assert "No such file or directory" in err


def test_the_first_signal_stops_and_a_second_changes_nothing():
    stop = threading.Event()
    before = signal.getsignal(signal.SIGTERM)

    with cli._stop_on_signals(stop) as received:
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.wait(SIGNAL_WAIT_S)
        os.kill(os.getpid(), signal.SIGHUP)
        deadline = time.monotonic() + SIGNAL_WAIT_S
        while len(received) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

    assert received == [signal.SIGTERM, signal.SIGHUP]
    assert signal.getsignal(signal.SIGTERM) == before


def test_sigterm_exits_143_and_leaves_no_containers(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch, checks=CHECK_RUN)

    def terminated(call):
        call.stdout.write(claude_transcript())
        os.kill(os.getpid(), signal.SIGTERM)
        call.stopped.wait()
        return KILLED

    world.agents["claude"] = terminated

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--jobs", "1"])

    assert exc.value.code == 128 + signal.SIGTERM
    assert world.rows() == [("candidate", "failed", "interrupted")]
    assert world.runtime.list({RESULTS_LABEL: str(world.results.resolve())}) == []


# The juror's write-back entry waits on an auth.json flock that another process holds, so the
# only pending work is a blocked acquire hook when the signal arrives.
BLOCKED_ACQUIRE_RUN = """\
import os
import subprocess
import sys
from pathlib import Path

from world_fixtures import make_world

from kun import cli
from kun.writeback import SourceLock

HOLDER = '''
import fcntl, sys
with open(sys.argv[1] + ".lock", "ab") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.read()
'''

base = Path(sys.argv[1])
world = make_world(base)
world.execute("candidate")
(base / "xdg").mkdir()
(base / "xdg" / "kun").symlink_to(world.config)
os.environ["XDG_CONFIG_HOME"] = str(base / "xdg")

holder = subprocess.Popen(
    [sys.executable, "-c", HOLDER, str(base / "secrets" / "auth.json")],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
)
assert holder.stdout.readline().strip() == "locked"
acquire = SourceLock.acquire


def marked(self, stop):
    (base / "acquiring").touch()
    return acquire(self, stop)


SourceLock.acquire = marked
cli._runtime = lambda: world.runtime
try:
    cli.main(["run", str(world.root), "--jobs", "1"])
finally:
    holder.stdin.close()
"""


def test_a_signal_while_an_acquire_hook_waits_on_a_foreign_flock_exits_promptly(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(TESTS_DIR)}
    process = subprocess.Popen(
        [sys.executable, "-c", BLOCKED_ACQUIRE_RUN, str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        wait_for(tmp_path / "acquiring", process)
        # Let the scheduler reach its wait on the inbox.
        time.sleep(0.3)
        process.send_signal(signal.SIGTERM)
        out, err = process.communicate(timeout=PROMPT_EXIT_S)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    assert process.returncode == 128 + signal.SIGTERM, err
    assert "Traceback" not in err
    assert "not started juror cache sample 0 (sol) of candidate opus: interrupted" in out


def test_a_signal_exits_128_plus_n_whatever_the_summary_says(tmp_path, monkeypatch, capsys):
    from kun.scheduler import Summary

    sentinel = 99
    monkeypatch.setattr(cli, "load_benchmark", lambda path: None)
    monkeypatch.setattr(cli.Environment, "load", staticmethod(lambda: None))

    def fake_run(bench, env, *, stop, signal_number, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.wait(SIGNAL_WAIT_S)
        yield Summary(0, (), (), sentinel)

    monkeypatch.setattr(cli, "run", fake_run)

    with pytest.raises(SystemExit) as exc:
        main(["run", str(tmp_path)])

    assert exc.value.code == 128 + signal.SIGTERM
    assert capsys.readouterr().err == "kun: interrupted\n"


def test_run_skip_leaves_the_entry_out_of_plan_and_run(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)
    planned, ran = [], []
    real_run = cli.run

    def plan_spy(bench, env, task=None):
        planned.append(bench)
        return plan(bench, env, task=task)

    def run_spy(bench, env, **kwargs):
        ran.append(bench)
        return real_run(bench, env, **kwargs)

    monkeypatch.setattr(cli, "plan", plan_spy)
    monkeypatch.setattr(cli, "run", run_spy)
    for argv in (["--dry-run"], []):
        with pytest.raises(SystemExit):
            main(["run", str(world.root), "--skip", "sol", *argv])

    for bench in (planned[0], ran[0]):
        assert set(bench.candidates) == {"opus"}
        assert bench.jurors == {}
    assert "sol" not in capsys.readouterr().out.split("summary")[0]


def test_report_skip_leaves_the_entry_out(tmp_path, monkeypatch, capsys):
    root, _ = report_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        main(["report", str(root), "--skip", "opus-plug"])

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "opus " in out
    assert "opus-plug" not in out


@pytest.mark.parametrize(
    ("skip", "message"),
    [(["nope"], "no entry named nope"), (["opus"], "no candidates")],
    ids=["unknown name", "every candidate"],
)
@pytest.mark.parametrize("command", ["run", "report"])
def test_bad_skip_is_an_input_error(tmp_path, monkeypatch, capsys, skip, message, command):
    world = fake_cli(tmp_path, monkeypatch)
    argv = [arg for name in skip for arg in ("--skip", name)]

    with pytest.raises(SystemExit) as exc:
        main([command, str(world.root), *argv])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_dry_run_prints_the_plans_warnings(tmp_path, monkeypatch, capsys):
    world = fake_cli(tmp_path, monkeypatch)
    warning = "entry opus ran on several images of setup stock: sha256:a, sha256:b"
    monkeypatch.setattr(cli, "plan", lambda bench, env, task=None: dataclasses.replace(
        plan(bench, env, task=task), warnings=(warning,)))

    with pytest.raises(SystemExit) as exc:
        main(["run", str(world.root), "--dry-run"])

    assert exc.value.code == 0
    assert f"warning {warning}" in capsys.readouterr().out.splitlines()
