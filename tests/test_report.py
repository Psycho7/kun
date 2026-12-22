"""read_report and render: statistics over the current rows of a seeded index, and golden renders."""

import json
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from world_fixtures import _write

from kun import store
from kun.benchmark import load_benchmark
from kun.core import InputError
from kun.environment import Environment
from kun.planning import plan
from kun.report import read_report, render

OPUS = 'harness = "claude-code"\nmodel = "claude-opus-5-5"\neffort = "high"\n'
SOL = 'harness = "codex"\nmodel = "gpt-6.1-sol"\neffort = "max"\n'
LUNA = 'harness = "codex"\nmodel = "gpt-6-luna"\neffort = "low"\n'
FABLE = 'harness = "claude-code"\nmodel = "claude-fable-5-1"\neffort = "high"\n'
FIT = '[[rubric]]\nid = "fit"\ntext = "Fits the task."\n'
CLARITY = '[[rubric]]\nid = "clarity"\ntext = "Reads clearly."\n'

STOCK_COMPONENTS = {"tool": {"Bash": "loaded", "Read": "loaded"}, "mcp_server": {}, "plugin": {}, "skill": {}}


def opus_tokens(input_: int = 1000, cached: int = 0, write: int = 0, output=100):
    return {"claude-opus-5-5": {"input": input_, "cached_input": cached, "cache_write": write, "output": output}}


def make_bench(
    tmp_path: Path, lineup: str, *, samples: int = 1, rubric: str = "", checks: tuple[str, ...] = (),
    tasks: tuple[str, ...] = ("cache",),
) -> Path:
    root = tmp_path / "bench"
    _write(root / "benchmark.toml", f'samples = {samples}\n\n[output]\nfiles = ["DESIGN.md"]\n\n{rubric}{lineup}')
    _write(root / "candidate.md", "${task_prompt}\nWrite ${output_path}.\n")
    _write(root / "juror.md", "${task_prompt}\n${checklist}\n${output_id}\n")
    for task in tasks:
        _write(root / "tasks" / task / "prompt.md", f"Design a {task}.")
        if task in checks:
            _write(root / "tasks" / task / "checks" / "run", "#!/bin/sh\ntrue\n", 0o755)
    return root


def make_env(tmp_path: Path) -> Environment:
    config = tmp_path / "config"
    _write(config / "setups" / "plug" / "Dockerfile", "FROM kun-setup/stock\n")
    return Environment.load(config)


class Seed:
    """Inserts rows under the keys plan() gives, so they are current cells."""

    def __init__(self, root: Path, env: Environment) -> None:
        self.root = root
        self.env = env
        self.results = store.results_dir(root)

    def _cell(self, entry: str, kind: str, task: str, sample: int, candidate: str | None = None):
        result = plan(load_benchmark(self.root), self.env)
        for planned in result.entries:
            if planned.name != entry:
                continue
            for cell in planned.missing:
                if (cell.kind, cell.task_id, cell.sample) == (kind, task, sample) and (
                    candidate is None or cell.candidate == candidate
                ):
                    return cell
        raise AssertionError(f"no missing {kind} cell {entry} {task} {sample}")

    def insert(self, **columns: Any) -> int:
        columns.setdefault("artifact_dir", f"runs/{columns['key'][:12]}-{columns.get('status')}")
        columns.setdefault("task_key", "tk")
        names = ", ".join(columns)
        marks = ", ".join("?" for _ in columns)
        with store.open_writer(self.results) as conn:
            cursor = conn.execute(f"INSERT INTO runs ({names}) VALUES ({marks})", tuple(columns.values()))
            return cursor.lastrowid

    def _candidate_id(self, output_id: str) -> int:
        with store.open_writer(self.results) as conn:
            return conn.execute(
                "SELECT id FROM runs WHERE kind = 'candidate' AND output_id = ? AND status = 'ok'", (output_id,)
            ).fetchone()[0]

    def candidate(
        self, entry: str, task: str, sample: int, output_id: str | None = None, *, failure: str | None = None,
        version: str | None = "2.1.0", image: str | None = "sha256:img", components: dict | None = None,
        tokens: dict | None = None, seconds: float | None = 30.0,
        mismatch: int | None = 0, started: int = 1,
    ) -> int:
        cell = self._cell(entry, "candidate", task, sample)
        ok = failure is None
        return self.insert(
            key=cell.key, kind="candidate", task_id=task, sample=sample, entry_name=entry,
            status="ok" if ok else "failed", failure_class=failure, output_id=output_id if ok else None,
            **({"artifact_dir": f"runs/run-{output_id}"} if ok and output_id else {}),
            harness_version=version, image_digest=image,
            components_json=None if components is None else json.dumps(components),
            tokens_json=None if tokens is None else json.dumps(tokens), agent_seconds=seconds,
            model_mismatch=mismatch, started=started,
        )

    def check(self, candidate: str, task: str, sample: int, verdict: str | None = "pass",
              failure: str | None = None) -> int:
        cell = self._cell(candidate, "check", task, sample)
        return self.insert(
            key=cell.key, kind="check", task_id=task, sample=sample,
            candidate_run_id=self._candidate_id(cell.output_id), output_id=cell.output_id,
            status="failed" if failure else "ok", failure_class=failure, verdict=None if failure else verdict,
        )

    def juror(
        self, entry: str, candidate: str, task: str, sample: int, scores: dict[str, int] | None = None, *,
        findings: tuple[str, ...] = (), failure: str | None = None,
        version: str | None = "0.160.1", tokens: dict | None = None,
    ) -> int:
        cell = self._cell(entry, "juror", task, sample, candidate)
        run_id = self.insert(
            key=cell.key, kind="juror", task_id=task, sample=sample, entry_name=entry,
            candidate_run_id=self._candidate_id(cell.output_id), output_id=cell.output_id,
            status="failed" if failure else "ok", failure_class=failure, harness_version=version,
            tokens_json=None if tokens is None else json.dumps(tokens), agent_seconds=20.0, started=1,
        )
        with store.open_writer(self.results) as conn:
            for item, score in (scores or {}).items():
                conn.execute(
                    "INSERT INTO scores (run_id, item_id, score, why) VALUES (?, ?, ?, ?)",
                    (run_id, item, score, "why"),
                )
            for severity in findings:
                conn.execute(
                    "INSERT INTO findings (run_id, severity, item_id, evidence, issue) VALUES (?, ?, 'fit', 'e', 'i')",
                    (run_id, severity),
                )
        return run_id


def _report(root: Path, env: Environment, task: str | None = None):
    return read_report(load_benchmark(root), env, task=task)


# --- golden renders --------------------------------------------------------------------------


def jurors_scenario(tmp_path: Path) -> tuple[Path, Environment]:
    lineup = f"[candidates.opus]\n{OPUS}\n[jurors.sol]\n{SOL}\n[jurors.fable]\n{FABLE}"
    root = make_bench(tmp_path, lineup, samples=2, rubric=FIT + CLARITY, checks=("cache",), tasks=("cache", "queue"))
    env = make_env(tmp_path)
    seed = Seed(root, env)
    big = opus_tokens(input_=1000, cached=2000, write=100, output=500)
    seed.candidate("opus", "cache", 0, "c0", tokens=big, seconds=60)
    seed.candidate("opus", "cache", 1, "c1", tokens=big, seconds=60)
    seed.candidate("opus", "queue", 0, "q0", tokens=big, seconds=60)
    seed.candidate("opus", "queue", 1, failure="harness_exit", seconds=None)
    seed.candidate("opus", "queue", 1, failure="timeout",
                   tokens=opus_tokens(input_=10, output=5))
    seed.check("opus", "cache", 0, "pass")
    seed.check("opus", "cache", 1, "fail")
    sol = {"gpt-6.1-sol": {"input": 100, "cached_input": 0, "cache_write": 0, "output": 50}}
    fable = {"claude-fable-5-1": {"input": 200, "cached_input": 0, "cache_write": 0, "output": 100}}
    seed.juror("sol", "opus", "cache", 0, {"fit": 8, "clarity": 6}, findings=("major", "nit"), tokens=sol)
    seed.juror("fable", "opus", "cache", 0, {"fit": 9, "clarity": 9}, tokens=fable)
    seed.juror("sol", "opus", "cache", 1, {"fit": 7, "clarity": 8}, findings=("nit",), tokens=sol)
    seed.juror("fable", "opus", "cache", 1, failure="invalid_scores")
    seed.juror("sol", "opus", "queue", 0, {"fit": 6, "clarity": 5}, tokens=sol)
    seed.juror("fable", "opus", "queue", 0, {"fit": 8, "clarity": 7}, tokens=fable)
    return root, env


JURORS_GOLDEN = """\
task cache
  candidate opus  samples 2/2  mean 7.25  min 7.00  max 7.50  checks 1/2  model_mismatch 0/2
    sample 0  output c0  runs/run-c0
    sample 1  output c1  runs/run-c1
    item      mean  min  max   n  family
    fit       7.50    7    8   2  9
    clarity   7.00    6    8   2  9
    findings  critical 0  major 1  should-fix 0  nit 2

task queue
  candidate opus  samples 1/2  mean 5.50  min 5.50  max 5.50  checks -  model_mismatch 0/1
    sample 0  output q0  runs/run-q0
    item      mean  min  max   n  family
    fit       6.00    6    6   1  8
    clarity   5.00    5    5   1  7
    findings  critical 0  major 0  should-fix 0  nit 0

failures
  candidate opus queue sample 1: 2 failed, latest timeout
  juror fable on c1 (opus cache sample 1): 1 failed, latest invalid_scores

tokens
  role       entry  runs  input  cached_input  cache_write  output     usd
  candidate  opus      5      -             -            -       -
  juror      sol       3    300             0            0     150  0.0021
  juror      fable     3      -             -            -       -
"""


def test_golden_with_jurors(tmp_path):
    root, env = jurors_scenario(tmp_path)

    assert render(_report(root, env)) == JURORS_GOLDEN


def test_each_ok_sample_names_its_output_id_and_artifact_dir(tmp_path):
    root, env = jurors_scenario(tmp_path)
    with sqlite3.connect(root / "results" / "index.sqlite3") as conn:
        dirs = dict(conn.execute("SELECT output_id, artifact_dir FROM runs WHERE kind = 'candidate'"))

    lines = render(_report(root, env)).splitlines()

    header = lines.index("task cache") + 1
    assert lines[header + 1:header + 3] == [f"    sample 0  output c0  {dirs['c0']}", f"    sample 1  output c1  {dirs['c1']}"]


def checks_only_scenario(tmp_path: Path) -> tuple[Path, Environment]:
    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
    root = make_bench(tmp_path, lineup, samples=2, checks=("cache", "queue"), tasks=("cache", "queue"))
    env = make_env(tmp_path)
    seed = Seed(root, env)
    plug = {**STOCK_COMPONENTS, "skill": {"review": "loaded"}}
    verdicts = {("opus", "cache"): ("pass", "fail"), ("opus-plug", "cache"): ("pass", "pass"),
                ("opus", "queue"): ("pass", "pass"), ("opus-plug", "queue"): ("pass", "pass")}
    for (entry, task), outcome in verdicts.items():
        for sample, verdict in enumerate(outcome):
            output_id = f"{entry}-{task}-{sample}"
            seed.candidate(entry, task, sample, output_id, tokens=opus_tokens(),
                           components=plug if entry == "opus-plug" else STOCK_COMPONENTS)
            seed.check(entry, task, sample, verdict)
    return root, env


CHECKS_GOLDEN = """\
task cache
  candidate opus  samples 2/2  checks 1/2  model_mismatch 0/2
    sample 0  output opus-cache-0  runs/run-opus-cache-0
    sample 1  output opus-cache-1  runs/run-opus-cache-1
  candidate opus-plug  samples 2/2  checks 2/2  model_mismatch 0/2
    sample 0  output opus-plug-cache-0  runs/run-opus-plug-cache-0
    sample 1  output opus-plug-cache-1  runs/run-opus-plug-cache-1

task queue
  candidate opus  samples 2/2  checks 2/2  model_mismatch 0/2
    sample 0  output opus-queue-0  runs/run-opus-queue-0
    sample 1  output opus-queue-1  runs/run-opus-queue-1
  candidate opus-plug  samples 2/2  checks 2/2  model_mismatch 0/2
    sample 0  output opus-plug-queue-0  runs/run-opus-plug-queue-0
    sample 1  output opus-plug-queue-1  runs/run-opus-plug-queue-1

tokens
  role       entry      runs  input  cached_input  cache_write  output     usd
  candidate  opus          4   4000             0            0     400  0.0240
  candidate  opus-plug     4   4000             0            0     400  0.0240

setup comparison opus (stock) vs opus-plug (plug): claude-code claude-opus-5-5 high
  task cache  opus 1/2  opus-plug 2/2  delta +0.50  only opus-plug: skill review
  task queue  opus 2/2  opus-plug 2/2  delta +0.00  only opus-plug: skill review
"""


def test_golden_checks_only(tmp_path):
    root, env = checks_only_scenario(tmp_path)

    text = render(_report(root, env))

    assert text == CHECKS_GOLDEN


def broken_plugin_scenario(tmp_path: Path) -> tuple[Path, Environment]:
    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n[jurors.sol]\n{SOL}'
    root = make_bench(tmp_path, lineup, samples=2, rubric=FIT)
    env = make_env(tmp_path)
    seed = Seed(root, env)
    broken = {**STOCK_COMPONENTS, "plugin": {"helper": "failed"}, "skill": None}
    web = {**STOCK_COMPONENTS, "tool": {"Bash": "loaded", "Read": "loaded", "WebFetch": "loaded"}}
    seed.candidate("opus", "cache", 0, "o0", version="2.1.0", image="sha256:s", components=web)
    seed.candidate("opus", "cache", 1, "o1", version="2.1.1", image="sha256:s", components=STOCK_COMPONENTS)
    seed.candidate("opus-plug", "cache", 0, "p0", version="2.2.0", image="sha256:a", components=broken)
    seed.candidate("opus-plug", "cache", 1, "p1", version="2.2.0", image="sha256:b", components=broken)
    for candidate, sample, fit in (("opus", 0, 6), ("opus", 1, 7), ("opus-plug", 0, 7), ("opus-plug", 1, 8)):
        seed.juror("sol", candidate, "cache", sample, {"fit": fit})
    return root, env


BROKEN_GOLDEN = """\
warning: entry opus ran on several harness versions: 2.1.0, 2.1.1
warning: entry opus-plug ran on several images of setup plug: sha256:a, sha256:b

task cache
  candidate opus  samples 2/2  mean 6.50  min 6.00  max 7.00  checks -  model_mismatch 0/2
    sample 0  output o0  runs/run-o0
    sample 1  output o1  runs/run-o1
    item   mean  min  max   n  family
    fit    6.50    6    7   2
    findings  critical 0  major 0  should-fix 0  nit 0
  candidate opus-plug  samples 2/2  mean 7.50  min 7.00  max 8.00  checks -  model_mismatch 0/2
    sample 0  output p0  runs/run-p0
    sample 1  output p1  runs/run-p1
    item   mean  min  max   n  family
    fit    7.50    7    8   2
    findings  critical 0  major 0  should-fix 0  nit 0

tokens
  role       entry      runs  input  cached_input  cache_write  output  usd
  candidate  opus          2      -             -            -       -
  candidate  opus-plug     2      -             -            -       -
  juror      sol           4      -             -            -       -

setup comparison opus (stock) vs opus-plug (plug): claude-code claude-opus-5-5 high
  task cache  opus 6.50  opus-plug 7.50  delta +1.00  load!  version!  only opus: tool WebFetch  only opus-plug: plugin helper
"""


def test_golden_broken_plugin_and_versions(tmp_path):
    root, env = broken_plugin_scenario(tmp_path)

    text = render(_report(root, env))

    assert text == BROKEN_GOLDEN
    assert "load!" in text and "version!" in text


@pytest.mark.parametrize("scenario", [jurors_scenario, checks_only_scenario, broken_plugin_scenario])
def test_render_never_shows_dollar_or_cost(tmp_path, scenario):
    root, env = scenario(tmp_path)

    text = render(_report(root, env))

    assert "$" not in text
    assert "cost" not in text.lower()


# --- read_report --------------------------------------------------------------------------------


def test_no_index_is_an_input_error_and_creates_nothing(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")

    with pytest.raises(InputError, match="no results index"):
        _report(root, make_env(tmp_path))

    assert not (root / "results").exists()


def test_read_report_takes_no_lock(tmp_path):
    root, env = checks_only_scenario(tmp_path)
    results = store.results_dir(root)
    (results / "lock").unlink(missing_ok=True)

    with store.open_writer(results):
        _report(root, env)


def test_unknown_task_is_an_input_error(tmp_path):
    root, env = checks_only_scenario(tmp_path)

    with pytest.raises(InputError, match="nope"):
        _report(root, env, task="nope")


def test_entries_with_equal_identities_are_an_input_error(tmp_path):
    root, env = checks_only_scenario(tmp_path)
    toml = root / "benchmark.toml"
    toml.write_text(toml.read_text() + f'\n[candidates.twin]\n{OPUS}credentials = "other"\n')

    with pytest.raises(InputError, match="opus, twin"):
        _report(root, env)


def test_task_filter_keeps_one_task(tmp_path):
    root, env = checks_only_scenario(tmp_path)

    report = _report(root, env, task="queue")

    assert [task.task_id for task in report.tasks] == ["queue"]
    assert [task.task_id for task in report.comparisons[0].tasks] == ["queue"]
    assert {group.runs for group in report.usage} == {2}


def test_rows_of_other_cells_are_left_out(tmp_path):
    root, env = checks_only_scenario(tmp_path)
    seed = Seed(root, env)
    seed.insert(key="stale", kind="candidate", task_id="cache", sample=0, entry_name="opus", status="failed",
                failure_class="timeout", harness_version="1.0.0", tokens_json=json.dumps(opus_tokens()))

    report = _report(root, env)

    assert report.failures == ()
    assert report.warnings == ()
    assert [group.runs for group in report.usage] == [4, 4]


def test_own_family_scores_stay_apart(tmp_path):
    root, env = jurors_scenario(tmp_path)

    cache = _report(root, env).tasks[0].candidates[0]

    fit = cache.items[0]
    assert (fit.item_id, fit.mean, fit.low, fit.high, fit.count, fit.family) == ("fit", 7.5, 7, 8, 2, (9,))
    assert cache.sample_means == (7.0, 7.5)
    assert (cache.low, cache.high) == (7.0, 7.5)


def test_usage_prices_each_model_at_its_own_rates(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    two_models = {
        **opus_tokens(input_=1_000_000, output=0),
        "claude-sonnet-5-5": {"input": 0, "cached_input": 0, "cache_write": 0, "output": 1_000_000},
    }
    seed.candidate("opus", "cache", 0, failure="timeout", tokens=two_models)
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=0, output=1_000_000))

    (group,) = _report(root, env).usage

    # opus input 4.00 + sonnet output 10.00, then opus output 20.00; the failed run counts.
    assert group.runs == 2
    assert group.input == 1_000_000 and group.output == 2_000_000
    assert group.usd == pytest.approx(34.0)


def test_usage_blanks_usd_when_a_priced_count_is_missing(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    tokens = opus_tokens()
    tokens["claude-opus-5-5"]["cache_write"] = None
    seed.candidate("opus", "cache", 0, "c0", tokens=tokens)

    (group,) = _report(root, env).usage

    assert group.input == 1000 and group.cache_write is None
    assert group.usd is None


def test_usage_blanks_usd_without_a_rate(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    _write(env.config_dir / "catalog.toml",
           '[models."claude-opus-5-5"]\nfamily = "anthropic"\nrates = { input = 4.0, output = 20.0 }\n')
    env = Environment.load(env.config_dir)
    Seed(root, env).candidate("opus", "cache", 0, "c0", tokens=opus_tokens())

    (group,) = _report(root, env).usage

    assert group.usd is None


# Any failed run whose container never started counts as zero, transport and orchestration too.
NEVER_STARTED = ("image_build", "harness_missing", "harness_version", "stored_login", "snapshot", "environment",
                 "aborted", "transport", "orchestration")


@pytest.mark.parametrize("failure", NEVER_STARTED)
def test_usage_counts_a_never_started_run_as_zero(tmp_path, failure):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure=failure, seconds=None, version=None, image=None,
                   started=0)
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=1_000_000, output=0))

    (group,) = _report(root, env).usage

    assert group.runs == 2
    assert group.input == 1_000_000 and group.output == 0
    assert group.usd == pytest.approx(4.0)


def test_usage_of_only_never_started_runs_is_zero(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure="image_build", seconds=None, version=None, image=None,
                   started=0)
    seed.candidate("opus", "cache", 0, failure="aborted", seconds=None, started=0)

    (group,) = _report(root, env).usage
    text = render(_report(root, env))

    assert (group.input, group.cached_input, group.cache_write, group.output) == (0, 0, 0, 0)
    assert group.usd == 0.0
    assert "never started" not in text


def test_run_time_stored_login_keeps_its_counts(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    # apiKeySource failed after the harness ran: it started, so its tokens are spent.
    seed.candidate("opus", "cache", 0, failure="stored_login", seconds=12.0,
                   tokens=opus_tokens(input_=1_000_000, output=0))
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=1_000_000, output=0))

    (group,) = _report(root, env).usage

    assert group.input == 2_000_000
    assert group.usd == pytest.approx(8.0)


def test_run_time_stored_login_without_counts_blanks_usd(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure="stored_login", seconds=12.0)
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens())

    (group,) = _report(root, env).usage

    assert group.usd is None


@pytest.mark.parametrize("failure", ["timeout", "harness_exit", "interrupted", "transport", "orchestration"])
def test_started_run_without_counts_blanks_usd(tmp_path, failure):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    # started = 1 decides, not agent_seconds: a transport failure mid-run has no seconds.
    seconds = None if failure in ("transport", "orchestration") else 30.0
    seed.candidate("opus", "cache", 0, failure=failure, seconds=seconds, started=1)
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens())

    (group,) = _report(root, env).usage

    assert group.usd is None


@pytest.mark.parametrize("failure", ["transport", "orchestration"])
def test_failure_after_start_keeps_its_counts(tmp_path, failure):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure=failure, seconds=None, started=1,
                   tokens=opus_tokens(input_=1_000_000, output=0))
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=1_000_000, output=0))

    (group,) = _report(root, env).usage

    assert group.input == 2_000_000
    assert group.usd == pytest.approx(8.0)
    assert "never started" not in render(_report(root, env))


def test_never_started_rule_ignores_agent_seconds(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    # Only started decides: neither the class nor agent_seconds does.
    seed.candidate("opus", "cache", 0, failure="harness_exit", seconds=12.0, started=0)
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=1_000_000, output=0))

    (group,) = _report(root, env).usage

    assert group.input == 1_000_000
    assert group.usd == pytest.approx(4.0)


def test_started_run_with_partial_counts_blanks_usd(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    partial = opus_tokens()
    del partial["claude-opus-5-5"]["output"]
    seed.candidate("opus", "cache", 0, failure="timeout", tokens=partial)
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens())

    (group,) = _report(root, env).usage

    assert group.usd is None


def test_running_rows_stay_out_of_the_sums(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    key = seed._cell("opus", "candidate", "cache", 0).key
    seed.candidate("opus", "cache", 0, "o0", tokens=opus_tokens())
    # A run in progress, or left by a process that died: no counts yet.
    for _ in range(2):
        seed.insert(key=key, kind="candidate", task_id="cache", sample=0, entry_name="opus",
                    status="running", started=1)

    report = _report(root, env)
    (opus,) = report.usage

    assert opus.runs == 3
    assert (opus.input, opus.output) == (1000, 100)
    assert opus.usd is not None
    assert "in progress" not in render(report)


def test_juror_on_a_changed_or_missing_document_stays_current(tmp_path):
    lineup = f"[candidates.opus]\n{OPUS}\n[jurors.sol]\n{SOL}"
    root = make_bench(tmp_path, lineup, rubric=FIT)
    _write(root / "juror.md", "${task_prompt}\n${checklist}\n${output_id}\n${document}\n")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.insert(
        key=seed._cell("opus", "candidate", "cache", 0).key, kind="candidate", task_id="cache", sample=0,
        entry_name="opus", status="ok", output_id="c0", artifact_dir="runs/c0",
    )
    document = seed.results / "runs" / "c0" / "output" / "DESIGN.md"
    _write(document, "Use an LRU.")
    seed.juror("sol", "opus", "cache", 0, {"fit": 8}, tokens={"gpt-6.1-sol": {"input": 1}})

    fresh = _report(root, env)
    _write(document, "Use a ring buffer.")
    edited = _report(root, env)
    document.unlink()
    missing = _report(root, env)

    assert fresh == edited == missing
    assert missing.warnings == ()
    assert missing.tasks[0].candidates[0].mean == 8.0
    assert [group.role for group in missing.usage] == ["candidate", "juror"]


# --- warnings --------------------------------------------------------------------------------------


def test_stock_runs_with_web_tools_or_mcp_servers_raise_no_warning(tmp_path):
    lineup = f"[candidates.opus]\n{OPUS}\n[candidates.opus-low]\n{OPUS.replace('high', 'low')}\n"
    root = make_bench(tmp_path, lineup)
    env = make_env(tmp_path)
    seed = Seed(root, env)
    web = {**STOCK_COMPONENTS, "tool": {"Bash": "loaded", "WebFetch": "loaded"}, "mcp_server": {"github": "loaded"}}
    seed.candidate("opus", "cache", 0, "c0", components=web)
    seed.candidate("opus-low", "cache", 0, "c1", components=STOCK_COMPONENTS)

    assert _report(root, env).warnings == ()


def test_harness_version_spread_counts_failed_runs(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure="timeout", version="2.0.0")
    seed.candidate("opus", "cache", 0, "c0", version="2.1.0")

    assert _report(root, env).warnings == ("entry opus ran on several harness versions: 2.0.0, 2.1.0",)


def test_image_spread_warns_for_every_setup(tmp_path):
    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
    root = make_bench(tmp_path, lineup, samples=2)
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, "o0", image="sha256:s1")
    seed.candidate("opus", "cache", 1, "o1", image="sha256:s2")
    seed.candidate("opus-plug", "cache", 0, "p0", image="sha256:u1")
    seed.candidate("opus-plug", "cache", 1, "p1", image="sha256:u2")

    assert _report(root, env).warnings == (
        "entry opus ran on several images of setup stock: sha256:s1, sha256:s2",
        "entry opus-plug ran on several images of setup plug: sha256:u1, sha256:u2",
    )


# --- setup comparison -------------------------------------------------------------------------------


def test_pairs_need_equal_harness_model_and_effort(tmp_path):
    lineup = (f"[candidates.opus]\n{OPUS}\n[candidates.opus-low]\n{OPUS.replace('high', 'low')}setup = \"plug\"\n"
              f'[candidates.opus-plug]\n{OPUS}setup = "plug"\n')
    root = make_bench(tmp_path, lineup)
    env = make_env(tmp_path)
    Seed(root, env).candidate("opus", "cache", 0, "c0")

    comparisons = _report(root, env).comparisons

    assert [(item.base, item.other) for item in comparisons] == [("opus", "opus-plug")]


def test_juror_mode_delta_is_the_difference_of_task_means(tmp_path):
    lineup = (f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
              f"[jurors.sol]\n{SOL}\n[jurors.luna]\n{LUNA}")
    root = make_bench(tmp_path, lineup, rubric=FIT + CLARITY, tasks=("cache", "list", "queue"))
    env = make_env(tmp_path)
    seed = Seed(root, env)
    # (sol fit, luna fit, sol clarity, luna clarity) per side.
    scores = {
        "cache": ((7, 7, 7, 7), (7, 8, 7, 7)),  # 7.00 vs 7.25
        "queue": ((7, 7, 7, 7), (8, 8, 7, 7)),  # 7.00 vs 7.50
        "list": ((7, 7, 7, 7), (6, 6, 7, 6)),  # 7.00 vs 6.25
    }
    for task, sides in scores.items():
        for entry, (sol_fit, luna_fit, sol_clarity, luna_clarity) in zip(("opus", "opus-plug"), sides):
            seed.candidate(entry, task, 0, f"{entry}-{task}")
            seed.juror("sol", entry, task, 0, {"fit": sol_fit, "clarity": sol_clarity})
            seed.juror("luna", entry, task, 0, {"fit": luna_fit, "clarity": luna_clarity})

    report = _report(root, env)
    (comparison,) = report.comparisons

    deltas = {task.task_id: task.delta for task in comparison.tasks}
    assert deltas == {"cache": pytest.approx(0.25), "list": pytest.approx(-0.75), "queue": pytest.approx(0.5)}
    text = render(report)
    assert "  task cache  opus 7.00  opus-plug 7.25  delta +0.25\n" in text
    assert "W/T/L" not in text and "tie" not in text
    assert not hasattr(comparison, "wins")


def test_checks_mode_delta_is_the_difference_of_pass_rates(tmp_path):
    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
    tasks = ("cache", "list", "tree")
    root = make_bench(tmp_path, lineup, samples=2, checks=("cache", "list"), tasks=tasks)
    env = make_env(tmp_path)
    seed = Seed(root, env)
    verdicts = {
        "cache": (("pass", "fail"), ("pass", "pass")),
        "list": (("pass", "pass"), ("fail", "fail")),
    }
    for task, sides in verdicts.items():
        for entry, outcome in zip(("opus", "opus-plug"), sides):
            for sample, verdict in enumerate(outcome):
                seed.candidate(entry, task, sample, f"{entry}-{task}-{sample}")
                seed.check(entry, task, sample, verdict)
    # A task without checks has no delta.
    seed.candidate("opus", "tree", 0, "t0")
    seed.candidate("opus-plug", "tree", 0, "t1")

    report = _report(root, env)
    (comparison,) = report.comparisons

    assert {task.task_id: task.delta for task in comparison.tasks} == {"cache": 0.5, "list": -1.0, "tree": None}
    text = render(report)
    assert "  task list  opus 2/2  opus-plug 0/2  delta -1.00\n" in text
    assert "  task tree  opus -  opus-plug -  delta -\n" in text


def test_failed_component_raises_load(tmp_path):
    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
    root = make_bench(tmp_path, lineup)
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, "o0", components=STOCK_COMPONENTS)
    seed.candidate("opus-plug", "cache", 0, failure="timeout",
                   components={**STOCK_COMPONENTS, "skill": {"review": "failed"}, "plugin": None})
    seed.candidate("opus-plug", "cache", 0, "p0", components=STOCK_COMPONENTS)

    report = _report(root, env)
    (task,) = report.comparisons[0].tasks

    assert task.load and not task.version
    assert task.other.load == ("skill review failed",)
    assert task.base.load == ()
    assert not hasattr(task.other, "unknown")
    # Only ok runs name components: the failed run's skill is on neither side.
    assert (task.only_base, task.only_other) == ((), ())
    assert "  task cache  opus -  opus-plug -  delta -  load!\n" in render(report)


def test_one_side_components_come_from_ok_runs_of_that_task(tmp_path):
    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
    root = make_bench(tmp_path, lineup, tasks=("cache", "queue"))
    env = make_env(tmp_path)
    seed = Seed(root, env)
    plug = {**STOCK_COMPONENTS, "mcp_server": {"github": "loaded"}, "skill": {"review": "loaded"}}
    seed.candidate("opus", "cache", 0, "o0", components={**STOCK_COMPONENTS, "skill": {"notes": "loaded"}})
    seed.candidate("opus-plug", "cache", 0, "p0", components=plug)
    seed.candidate("opus", "queue", 0, "o1", components=STOCK_COMPONENTS)
    seed.candidate("opus-plug", "queue", 0, "p1", components=STOCK_COMPONENTS)

    cache, queue = _report(root, env).comparisons[0].tasks

    assert cache.only_base == ("skill notes",)
    assert cache.only_other == ("mcp_server github", "skill review")
    assert (queue.only_base, queue.only_other) == ((), ())


def test_usage_sum_is_unknown_when_a_started_run_lacks_the_count(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure="image_build", seconds=None, started=0)
    seed.candidate("opus", "cache", 0, failure="timeout", tokens=opus_tokens(output=None))
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(output=7))

    (group,) = _report(root, env).usage

    assert group.input == 2000
    assert group.output is None


def test_usage_counts_a_zero_token_run_as_zero(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    # The harness reported usage with no models: zero tokens, not unknown.
    seed.candidate("opus", "cache", 0, failure="harness_exit", tokens={})
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=1_000_000, output=0))

    report = _report(root, env)
    (group,) = report.usage

    assert (group.input, group.cached_input, group.cache_write, group.output) == (1_000_000, 0, 0, 0)
    assert group.usd == pytest.approx(4.0)
    assert render(report).splitlines()[-1].split()[3:] == ["1000000", "0", "0", "0", "4.0000"]


def test_usage_sums_are_unknown_beside_a_run_without_tokens(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure="harness_exit")
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens(input_=1_000_000, output=0))

    report = _report(root, env)
    (group,) = report.usage

    assert (group.input, group.cached_input, group.cache_write, group.output, group.usd) == (None,) * 5
    assert render(report).splitlines()[-1].split()[3:] == ["-"] * 4


def test_usage_sums_are_unknown_for_a_started_run_without_tokens(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, failure="aborted", seconds=None, started=0)
    seed.candidate("opus", "cache", 0, failure="harness_exit")

    (group,) = _report(root, env).usage

    assert (group.input, group.cached_input, group.cache_write, group.output) == (None,) * 4
    assert not hasattr(group, "reasoning")


# --- aggregation and end to end -------------------------------------------------------------------


def test_task_mean_pools_item_scores_over_samples(tmp_path):
    lineup = (f"[candidates.opus]\n{OPUS}\n[jurors.sol]\n{SOL}\n[jurors.luna]\n{LUNA}\n"
              f"[jurors.mini]\n{SOL.replace('gpt-6.1-sol', 'gpt-6-mini')}")
    root = make_bench(tmp_path, lineup, samples=2, rubric=FIT + CLARITY)
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, "c0")
    seed.candidate("opus", "cache", 1, "c1")
    # Sample 0: three jurors; sample 1: one juror ok, two failed.
    seed.juror("sol", "opus", "cache", 0, {"fit": 9, "clarity": 9})
    seed.juror("luna", "opus", "cache", 0, {"fit": 9, "clarity": 8})
    seed.juror("mini", "opus", "cache", 0, {"fit": 9, "clarity": 7})
    seed.juror("sol", "opus", "cache", 1, {"fit": 3, "clarity": 4})
    seed.juror("luna", "opus", "cache", 1, failure="invalid_scores")
    seed.juror("mini", "opus", "cache", 1, failure="timeout")

    candidate = _report(root, env).tasks[0].candidates[0]

    # Pooled item means: fit (9+9+9+3)/4 = 7.5, clarity (9+8+7+4)/4 = 7.0, task mean 7.25.
    # The mean of sample means would be (8.5 + 3.5) / 2 = 6.0.
    assert [item.mean for item in candidate.items] == [7.5, 7.0]
    assert [item.count for item in candidate.items] == [4, 4]
    assert candidate.sample_means == (8.5, 3.5)
    assert candidate.mean == 7.25


def test_adapter_components_from_the_init_event_into_the_report(tmp_path):
    from kun.adapters import COMPONENT_KINDS, RunFiles
    from kun.adapters.claude_code import ClaudeCode

    init = json.dumps({
        "type": "system", "subtype": "init", "model": "claude-opus-5-5", "tools": ["Bash", "Read"],
        "mcp_servers": [], "plugins": [{"name": "lint", "path": "/p/lint"}], "plugin_errors": [],
        "skills": ["code-review"],
    })
    ran = ClaudeCode().parse(RunFiles(transcript=(init + "\n").encode())).components
    never_ran = dict.fromkeys(COMPONENT_KINDS)

    lineup = f'[candidates.opus]\n{OPUS}\n[candidates.opus-plug]\n{OPUS}setup = "plug"\n'
    root = make_bench(tmp_path, lineup, checks=("cache",))
    env = make_env(tmp_path)
    seed = Seed(root, env)
    seed.candidate("opus", "cache", 0, "o0", components=STOCK_COMPONENTS)
    seed.check("opus", "cache", 0, "pass")
    seed.candidate("opus-plug", "cache", 0, failure="aborted", started=0, seconds=None, components=never_ran)
    seed.candidate("opus-plug", "cache", 0, "p0", components=ran)
    seed.check("opus-plug", "cache", 0, "pass")

    report = _report(root, env)
    (task,) = report.comparisons[0].tasks

    assert ran["plugin"] == {"lint": "loaded"} and ran["skill"] == {"code-review": "loaded"}
    assert (task.load, task.other.load) == (False, ())
    assert task.only_other == ("plugin lint", "skill code-review")
    assert "load!" not in render(report)


# --- index edge cases -------------------------------------------------------------------------------


def test_zero_byte_index_is_an_input_error(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    results = store.results_dir(root)
    results.mkdir(parents=True)
    (results / store.INDEX).write_bytes(b"")

    with pytest.raises(InputError, match="schema version 0"):
        _report(root, make_env(tmp_path))

    assert (results / store.INDEX).read_bytes() == b""


def test_leftover_wal_is_read(tmp_path):
    import shutil

    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")
    env = make_env(tmp_path)
    seed = Seed(root, env)
    results = seed.results
    copy = tmp_path / "copy"
    seed.candidate("opus", "cache", 0, "c0", tokens=opus_tokens())
    # Snapshot the index while a writer holds it open, so the copy has a -wal a crashed writer left.
    # The token update lives only in that -wal: a reader that skips it sees input 1000.
    with store.open_writer(results) as conn:
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        conn.execute("UPDATE runs SET tokens_json = ?", (json.dumps(opus_tokens(input_=4321)),))
        conn.commit()
        shutil.copytree(results, copy)
    shutil.rmtree(results)
    copy.rename(results)
    assert (results / f"{store.INDEX}-wal").stat().st_size > 0

    report = _report(root, env)
    (group,) = report.usage
    (candidate,) = report.tasks[0].candidates

    assert group.runs == 1 and group.input == 4321
    assert " 4321 " in render(report)
    assert candidate.samples == 1


def test_current_cells_reads_ok_rows_in_one_query(tmp_path):
    from kun.cells import current_cells

    root, env = jurors_scenario(tmp_path)
    bench = load_benchmark(root)
    statements: list[str] = []
    with store.open_reader(store.results_dir(root)) as conn:
        conn.set_trace_callback(statements.append)
        cells = current_cells(conn, bench, env, list(bench.tasks))

    assert sum(cell.done for cell in cells) > 1
    assert len([sql for sql in statements if "FROM runs" in sql]) == 1


def test_setup_comparison_with_jurors_shows_check_counts_too():
    from kun.report import Checks, Comparison, Report, Side, TaskComparison

    def side(entry: str, setup: str, mean: float, checks: Checks | None) -> Side:
        return Side(entry, setup, mean, checks, ("1.0.0",), (), frozenset())

    tasks = (
        TaskComparison("cache", side("opus", "stock", 7.8, Checks(5, 6)), side("opus-plug", "plug", 8.1, Checks(6, 6)),
                       0.3, False, False, (), ()),
        TaskComparison("queue", side("opus", "stock", 7.0, None), side("opus-plug", "plug", 7.5, None),
                       0.5, False, False, (), ()),
    )
    comparison = Comparison("opus", "stock", "opus-plug", "plug", "claude-code", "claude-opus-5-5", "high", True, tasks)

    text = render(Report((), True, (), (), (), (comparison,)))

    assert "task cache  opus 7.80 checks 5/6  opus-plug 8.10 checks 6/6  delta +0.30" in text
    assert "task queue  opus 7.00  opus-plug 7.50  delta +0.50" in text


def test_plan_repeats_the_reports_warnings_from_stored_rows(tmp_path):
    root, env = broken_plugin_scenario(tmp_path)

    warnings = _report(root, env).warnings

    assert any("several images" in warning for warning in warnings)
    assert plan(load_benchmark(root), env).warnings == warnings


def test_plan_without_an_index_has_no_warnings(tmp_path):
    root = make_bench(tmp_path, f"[candidates.opus]\n{OPUS}")

    assert plan(load_benchmark(root), make_env(tmp_path)).warnings == ()
