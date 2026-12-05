"""Cell keys: what each edit to a benchmark reruns, identity clashes and determinism."""

from collections.abc import Callable
import hashlib
import inspect
import os
from pathlib import Path

import pytest

from world_fixtures import _write

from kun import keys
from kun.benchmark import Benchmark, Output, RubricItem, load_benchmark
from kun.core import InputError
from kun.keys import (
    candidate_key,
    check_key,
    checks_digest,
    entry_identity,
    juror_key,
    reject_equal_identities,
    sha256_json,
    task_key,
)
from kun.setups import resolve_setup

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "89abcdef0123456789abcdef0123456789abcdef"

BENCHMARK_TOML = """\
samples = 2
timeout = 3600
limits = {{ memory = "4g", cpus = 2, pids = 2048, workspace = "2g" }}

[output]
files = ["DESIGN.md"]

[[rubric]]
id = "recommendation"
text = "Recommends one option."

[candidates.{candidate}]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"
setup = "my-setup"
{extra_candidate}
[jurors.sol-max]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
{extra_juror}"""

CANDIDATE_MD = "Task:\n${task_prompt}\nWrite ${output_path}.\n"
JUROR_MD = "${task_prompt}\n${checklist}\n${output_id}\n${document}\n"

KINDS = ("task", "candidate_identity", "candidate", "check", "juror_identity", "juror")
DOWNSTREAM = {"candidate", "check", "juror"}


def _benchmark_toml(root: Path, candidate="opus-high", extra_candidate="", extra_juror=""):
    text = BENCHMARK_TOML.format(
        candidate=candidate, extra_candidate=extra_candidate, extra_juror=extra_juror
    )
    _write(root / "benchmark.toml", text)


@pytest.fixture
def world(tmp_path: Path) -> tuple[Path, Path]:
    bench = tmp_path / "bench"
    setups = tmp_path / "setups"

    _benchmark_toml(bench)
    _write(bench / "candidate.md", CANDIDATE_MD)
    _write(bench / "juror.md", JUROR_MD)

    task = bench / "tasks" / "cache"
    _write(task / "task.toml", f'repo = "repo"\nsha = "{SHA}"\n')
    _write(task / "prompt.md", "Design a cache.")
    _write(task / "checks" / "run", "#!/bin/sh\ntest -f DESIGN.md\n", 0o755)
    _write(task / "checks" / "data.txt", "expected\n")
    _write(task / "reference" / "DESIGN.md", "A reference design.\n")

    _write(setups / "my-setup" / "Dockerfile", "FROM debian:stable-slim\n")
    _write(setups / "my-setup" / "settings.json", "{}\n")
    return bench, setups


def _stand_in_output_id(candidate: str) -> str:
    # A rerun candidate gets a new random output id; derive it from the key so edits propagate.
    return hashlib.sha256(f"output:{candidate}".encode()).hexdigest()


def _all_keys(bench_dir: Path, setups_dir: Path) -> dict[str, set[str]]:
    bench: Benchmark = load_benchmark(bench_dir)
    found: dict[str, set[str]] = {kind: set() for kind in KINDS}

    def identity(entry) -> str:
        return entry_identity(entry, resolve_setup(entry.setup, setups_dir).digest)

    juror_ids = {name: identity(entry) for name, entry in bench.jurors.items()}
    found["juror_identity"] = set(juror_ids.values())

    for task in bench.tasks:
        tkey = task_key(task)
        found["task"].add(tkey)

        for entry in bench.candidates.values():
            cid = identity(entry)
            found["candidate_identity"].add(cid)

            for sample in range(bench.samples):
                ckey = candidate_key(tkey, cid, bench.candidate_template, bench.output, sample)
                found["candidate"].add(ckey)
                output_id = _stand_in_output_id(ckey)

                if task.checks is not None:
                    found["check"].add(
                        check_key(output_id, checks_digest(task.checks), task.check_timeout)
                    )

                for jid in juror_ids.values():
                    found["juror"].add(
                        juror_key(output_id, jid, bench.juror_template, bench.rubric)
                    )
    return found


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {path}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _task_dir(bench: Path) -> Path:
    return bench / "tasks" / "cache"


Edit = Callable[[Path, Path], None]


def _edit_prompt(bench, setups):
    _write(_task_dir(bench) / "prompt.md", "Design a faster cache.")


def _edit_sha(bench, setups):
    _replace(_task_dir(bench) / "task.toml", SHA, OTHER_SHA)


def _edit_setup_context(bench, setups):
    _write(setups / "my-setup" / "settings.json", '{"model": "x"}\n')


def _rebuild_unchanged_context(bench, setups):
    # A rebuild leaves the context bytes alone; only times move.
    for path in (setups / "my-setup").iterdir():
        os.utime(path, (1, 1))


def _edit_candidate_md(bench, setups):
    _write(bench / "candidate.md", CANDIDATE_MD + "Be brief.\n")


def _edit_output(bench, setups):
    _replace(bench / "benchmark.toml", 'files = ["DESIGN.md"]', 'files = ["DESIGN.md"]\nignore = ["dist"]')


def _edit_juror_md(bench, setups):
    _write(bench / "juror.md", JUROR_MD + "Be strict.\n")


def _edit_rubric(bench, setups):
    _replace(bench / "benchmark.toml", "Recommends one option.", "Recommends exactly one option.")


def _edit_checks(bench, setups):
    _write(_task_dir(bench) / "checks" / "data.txt", "changed\n")


def _flip_checks_exec_bit(bench, setups):
    (_task_dir(bench) / "checks" / "data.txt").chmod(0o755)


def _edit_check_timeout(bench, setups):
    _replace(_task_dir(bench) / "task.toml", f'sha = "{SHA}"', f'sha = "{SHA}"\ncheck_timeout = 900')


def _rename_entries(bench, setups):
    _benchmark_toml(bench, candidate="opus-renamed")
    _replace(bench / "benchmark.toml", "[jurors.sol-max]", "[jurors.sol-renamed]")


def _rename_task_dir(bench, setups):
    _task_dir(bench).rename(bench / "tasks" / "renamed")


def _rename_setup(bench, setups):
    (setups / "my-setup").rename(setups / "other-setup")
    _replace(bench / "benchmark.toml", 'setup = "my-setup"', 'setup = "other-setup"')


def _edit_credentials(bench, setups):
    _replace(bench / "benchmark.toml", 'setup = "my-setup"', 'setup = "my-setup"\ncredentials = "zhipu"')
    _replace(bench / "benchmark.toml", 'effort = "max"', 'effort = "max"\ncredentials = "openai-api"')


def _edit_rates(bench, setups):
    # Rates live in the catalog override, which no key reads.
    _write(setups.parent / "catalog.toml", '[models."claude-opus-5-5"]\nfamily = "anthropic"\n')


def _edit_timeout(bench, setups):
    _replace(bench / "benchmark.toml", "timeout = 3600", "timeout = 60")


def _edit_limits(bench, setups):
    _replace(bench / "benchmark.toml", 'memory = "4g", cpus = 2', 'memory = "8g", cpus = 4')


def _edit_reference(bench, setups):
    _write(_task_dir(bench) / "reference" / "DESIGN.md", "Another reference.\n")


def _add_sample(bench, setups):
    _replace(bench / "benchmark.toml", "samples = 2", "samples = 3")


def _remove_sample(bench, setups):
    _replace(bench / "benchmark.toml", "samples = 2", "samples = 1")


def _add_candidate(bench, setups):
    _benchmark_toml(
        bench,
        extra_candidate='\n[candidates.sonnet]\nharness = "claude-code"\nmodel = "claude-sonnet-5"\neffort = "high"\n',
    )


def _add_juror(bench, setups):
    _benchmark_toml(
        bench,
        extra_juror='\n[jurors.opus-judge]\nharness = "claude-code"\nmodel = "claude-opus-5-5"\neffort = "max"\n',
    )


def _remove_juror(bench, setups):
    _benchmark_toml(bench)
    text = (bench / "benchmark.toml").read_text(encoding="utf-8")
    _write(bench / "benchmark.toml", text.split("[jurors.sol-max]")[0])


NOTHING: set[str] = set()

# (edit, rekeyed kinds, added-only kinds, removed-only kinds), one row per design edit-table row.
EDIT_TABLE = [
    pytest.param(_edit_prompt, {"task"} | DOWNSTREAM, NOTHING, NOTHING, id="task-prompt"),
    pytest.param(_edit_sha, {"task"} | DOWNSTREAM, NOTHING, NOTHING, id="task-sha"),
    pytest.param(
        _edit_setup_context, {"candidate_identity"} | DOWNSTREAM, NOTHING, NOTHING, id="setup-context"
    ),
    pytest.param(_rebuild_unchanged_context, NOTHING, NOTHING, NOTHING, id="rebuild-unchanged-context"),
    pytest.param(_edit_candidate_md, DOWNSTREAM, NOTHING, NOTHING, id="candidate-md"),
    pytest.param(_edit_output, DOWNSTREAM, NOTHING, NOTHING, id="output"),
    pytest.param(_edit_juror_md, {"juror"}, NOTHING, NOTHING, id="juror-md"),
    pytest.param(_edit_rubric, {"juror"}, NOTHING, NOTHING, id="rubric"),
    pytest.param(_edit_checks, {"check"}, NOTHING, NOTHING, id="checks"),
    pytest.param(_flip_checks_exec_bit, {"check"}, NOTHING, NOTHING, id="checks-exec-bit"),
    pytest.param(_edit_check_timeout, {"check"}, NOTHING, NOTHING, id="check-timeout"),
    pytest.param(_rename_entries, NOTHING, NOTHING, NOTHING, id="names"),
    pytest.param(_rename_setup, NOTHING, NOTHING, NOTHING, id="setup-name"),
    pytest.param(_rename_task_dir, NOTHING, NOTHING, NOTHING, id="task-dir-name"),
    pytest.param(_edit_credentials, NOTHING, NOTHING, NOTHING, id="credentials"),
    pytest.param(_edit_rates, NOTHING, NOTHING, NOTHING, id="rates"),
    pytest.param(_edit_timeout, NOTHING, NOTHING, NOTHING, id="timeout"),
    pytest.param(_edit_limits, NOTHING, NOTHING, NOTHING, id="limits"),
    pytest.param(_edit_reference, NOTHING, NOTHING, NOTHING, id="reference"),
    pytest.param(_add_sample, NOTHING, DOWNSTREAM, NOTHING, id="samples-added"),
    pytest.param(_remove_sample, NOTHING, NOTHING, DOWNSTREAM, id="samples-removed"),
    pytest.param(
        _add_candidate, NOTHING, {"candidate_identity"} | DOWNSTREAM, NOTHING, id="lineup-candidate-added"
    ),
    pytest.param(_add_juror, NOTHING, {"juror_identity", "juror"}, NOTHING, id="lineup-juror-added"),
    pytest.param(_remove_juror, NOTHING, NOTHING, {"juror_identity", "juror"}, id="lineup-juror-removed"),
]


@pytest.mark.parametrize(("edit", "rekeyed", "added", "removed"), EDIT_TABLE)
def test_edit_table(world, edit: Edit, rekeyed: set[str], added: set[str], removed: set[str]):
    bench, setups = world
    before = _all_keys(bench, setups)
    assert all(before[kind] for kind in KINDS)

    edit(bench, setups)
    after = _all_keys(bench, setups)

    gone = {kind for kind in KINDS if before[kind] - after[kind]}
    new = {kind for kind in KINDS if after[kind] - before[kind]}
    assert gone == rekeyed | removed
    assert new == rekeyed | added


def test_every_key_includes_the_protocol_version(world, monkeypatch):
    bench, setups = world
    before = _all_keys(bench, setups)

    monkeypatch.setattr(keys, "PROTOCOL_VERSION", keys.PROTOCOL_VERSION + 1)
    after = _all_keys(bench, setups)

    for kind in KINDS:
        assert before[kind].isdisjoint(after[kind]), kind


def test_keys_are_deterministic(world):
    bench, setups = world
    assert _all_keys(bench, setups) == _all_keys(bench, setups)


def test_canonical_json_ignores_dict_order():
    assert sha256_json({"a": 1, "b": [1, 2]}) == sha256_json({"b": [1, 2], "a": 1})
    assert sha256_json({"a": 1}) != sha256_json({"a": 2})


def test_output_field_order_does_not_matter():
    one = Output(files=("DESIGN.md",), workspace=True)
    two = Output(workspace=True, files=("DESIGN.md",))
    assert candidate_key("t", "i", "tpl", one, 0) == candidate_key("t", "i", "tpl", two, 0)


def test_rubric_edit_rekeys_jurors_when_template_has_no_checklist(world):
    bench, setups = world
    _write(bench / "juror.md", "${task_prompt}\n${output_id}\n${document}\n")
    before = _all_keys(bench, setups)

    _edit_rubric(bench, setups)
    after = _all_keys(bench, setups)

    changed = {kind for kind in KINDS if before[kind] != after[kind]}
    assert changed == {"juror"}


def test_juror_key_depends_on_each_argument():
    rubric = (RubricItem(id="r", text="Recommends one option."),)
    edited = (RubricItem(id="r", text="Recommends exactly one option."),)
    base = juror_key("out", "ident", "template", rubric)

    assert juror_key("other-out", "ident", "template", rubric) != base
    assert juror_key("out", "other-ident", "template", rubric) != base
    assert juror_key("out", "ident", "other-template", rubric) != base
    assert juror_key("out", "ident", "template", edited) != base


def test_juror_key_takes_only_output_identity_template_and_rubric():
    # Juror sample 0 is the module constant; no prompt or input digest enters the key.
    assert list(inspect.signature(juror_key).parameters) == ["output_id", "identity", "template", "rubric"]


def test_identity_ignores_name_credentials_and_setup_name(world):
    bench, setups = world
    loaded = load_benchmark(bench)
    entry = loaded.candidates["opus-high"]
    other = entry.model_copy(update={"credentials": "zhipu", "setup": "renamed"})
    assert entry_identity(entry, "d" * 64) == entry_identity(other, "d" * 64)


def test_equal_identity_in_one_role_is_an_error():
    # Names, credentials and setup names don't enter the identity, so only it is compared.
    with pytest.raises(InputError, match="opus-a.*opus-b|opus-b.*opus-a"):
        reject_equal_identities("candidates", {"opus-a": "id1", "opus-b": "id1", "sonnet": "id2"})


def test_equal_identity_from_different_names_credentials_and_setups_is_an_error(world):
    bench, setups = world
    _write(setups / "copy-setup" / "Dockerfile", "FROM debian:stable-slim\n")
    _write(setups / "copy-setup" / "settings.json", "{}\n")
    _benchmark_toml(
        bench,
        extra_candidate=(
            '\n[candidates.opus-copy]\nharness = "claude-code"\nmodel = "claude-opus-5-5"\n'
            'effort = "high"\nsetup = "copy-setup"\ncredentials = "anthropic-api"\n'
        ),
    )
    loaded = load_benchmark(bench)
    identities = {
        name: entry_identity(entry, resolve_setup(entry.setup, setups).digest)
        for name, entry in loaded.candidates.items()
    }

    with pytest.raises(InputError):
        reject_equal_identities("candidates", identities)


def test_juror_sample_is_part_of_the_juror_key(monkeypatch):
    # A later juror_samples setting relies on sample 0 being keyed, so sample 1 gets new cells.
    rubric = (RubricItem(id="r", text="Rubric."),)
    args = ("output", "identity", "template", rubric)
    sample_zero = juror_key(*args)

    monkeypatch.setattr(keys, "JUROR_SAMPLE", 1)

    assert juror_key(*args) != sample_zero


def test_distinct_identities_pass():
    reject_equal_identities("jurors", {"a": "id1", "b": "id2"})
    reject_equal_identities("jurors", {})


# --- goldens: literal keys from the fixed world benchmark --------------------------------------

GOLDEN_OUTPUT_ID = "0" * 32
GOLDEN_SETUP_DIGEST = "57dbebe18bf1ce2631a28f8b05168c455b3af56608cba56d54b3083de96ae18e"
GOLDEN_TASK_KEY = "2d339ae79d3c354f258c9e8639af0fcc030270fd3869f4404ead0613249d4524"
GOLDEN_CANDIDATE_IDENTITY = "21a351439d3928154705f1baa6ca479d82c631d23b48b051c4c262caeec388a1"
GOLDEN_JUROR_IDENTITY = "525055f5d762b87982f77088d726fe174487551753b8c281f6fd517876215962"
GOLDEN_CANDIDATE_KEY = "b4eb67787d48f63cade033dc92d214b3aa117fe6159762085d77057b737ccbf9"
GOLDEN_CHECK_KEY = "2e771b7635c8787787d086f28e33c0a166bcdcd4f3ff05903caffeb7f1ef40bb"
GOLDEN_JUROR_KEY = "b24d64ab2300742514135a58ab57751bb4bd8f44e1d3915a6cd0da4ef3398996"


def test_key_goldens(world):
    bench_dir, setups = world
    bench = load_benchmark(bench_dir)
    (task,) = bench.tasks
    candidate, juror = bench.candidates["opus-high"], bench.jurors["sol-max"]
    setup_digest = resolve_setup(candidate.setup, setups).digest
    assert setup_digest == GOLDEN_SETUP_DIGEST

    tkey = task_key(task)
    candidate_identity = entry_identity(candidate, setup_digest)
    juror_identity = entry_identity(juror, resolve_setup(juror.setup, setups).digest)
    assert tkey == GOLDEN_TASK_KEY
    assert candidate_identity == GOLDEN_CANDIDATE_IDENTITY
    assert juror_identity == GOLDEN_JUROR_IDENTITY

    assert candidate_key(tkey, candidate_identity, bench.candidate_template, bench.output, 1) == GOLDEN_CANDIDATE_KEY
    assert check_key(GOLDEN_OUTPUT_ID, checks_digest(task.checks), task.check_timeout) == GOLDEN_CHECK_KEY
    assert juror_key(GOLDEN_OUTPUT_ID, juror_identity, bench.juror_template, bench.rubric) == GOLDEN_JUROR_KEY
