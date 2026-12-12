"""Benchmark loader: benchmark.toml, templates and tasks/<id>/."""

from pathlib import Path

import pytest

from kun.benchmark import DEFAULT_IGNORE, load_benchmark
from kun.core import InputError

SHA = "0123456789abcdef0123456789abcdef01234567"

BENCHMARK_TOML = """\
[output]
files = ["DESIGN.md"]

[[rubric]]
id = "recommendation"
text = "Recommends one option."

[candidates.opus-high]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[jurors.sol-max]
harness = "codex"
model = "gpt-6.1-sol"
effort = "max"
"""

CANDIDATE_MD = "Task:\n${task_prompt}\nWrite ${output_path} in ${output_dir}. Costs $$5.\n"
JUROR_MD = (
    "${task_prompt}\n${checklist}\n${output_id}\n${output_dir}\n${output_path}\n"
    "${diff_path}\n${document}\n"
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _task(root: Path, task_id: str, prompt: str = "Design a cache.", toml: str = "") -> Path:
    task_dir = root / "tasks" / task_id
    _write(task_dir / "task.toml", toml)
    _write(task_dir / "prompt.md", prompt)
    return task_dir


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    _write(tmp_path / "benchmark.toml", BENCHMARK_TOML)
    _write(tmp_path / "candidate.md", CANDIDATE_MD)
    _write(tmp_path / "juror.md", JUROR_MD)
    _task(tmp_path, "greenfield")
    return tmp_path


def _set_toml(root: Path, text: str) -> None:
    _write(root / "benchmark.toml", text)


def test_loads_minimal_benchmark_with_defaults(bench: Path):
    loaded = load_benchmark(bench)

    assert loaded.root == bench
    assert loaded.samples == 1
    assert loaded.timeout == 3600
    assert loaded.limits.memory == "4g"
    assert loaded.limits.cpus == 2
    assert loaded.limits.pids == 2048
    assert loaded.limits.workspace == "2g"
    assert loaded.output.files == ("DESIGN.md",)
    assert loaded.output.workspace is False
    assert loaded.output.ignore == DEFAULT_IGNORE
    assert [(item.id, item.text) for item in loaded.rubric] == [
        ("recommendation", "Recommends one option.")
    ]

    candidate = loaded.candidates["opus-high"]
    assert (candidate.harness, candidate.model, candidate.effort) == (
        "claude-code", "claude-opus-5-5", "high"
    )
    assert candidate.setup == "stock"
    assert candidate.credentials is None
    assert loaded.jurors["sol-max"].harness == "codex"

    assert loaded.candidate_template == CANDIDATE_MD
    assert loaded.juror_template == JUROR_MD

    (task,) = loaded.tasks
    assert task.id == "greenfield"
    assert task.prompt == "Design a cache."
    assert task.repo is None and task.sha is None
    assert task.check_timeout == 600
    assert task.checks is None and task.reference is None


def test_loads_full_benchmark(bench: Path):
    _set_toml(bench, """\
samples = 3
timeout = 120
limits = { memory = "8g", cpus = 4, pids = 100, workspace = "1g" }

[output]
files = ["A.md", "B.md"]
workspace = true
ignore = ["dist"]

[candidates.a]
harness = "claude-code"
model = "m"
effort = "low"
setup = "my-setup"
credentials = "anthropic-api"
""")
    _write(bench / "candidate.md", "${task_prompt} ${output_dir}")
    _write(bench / "juror.md", "${task_prompt} ${checklist} ${diff_path}")
    task_dir = _task(bench, "repo-task", prompt="Fix it.",
                     toml=f'repo = "../../repo"\nsha = "{SHA}"\ncheck_timeout = 30\n')
    run = _write(task_dir / "checks" / "run", "#!/bin/sh\nexit 0\n")
    run.chmod(0o755)
    (task_dir / "reference").mkdir()

    loaded = load_benchmark(bench)

    assert (loaded.samples, loaded.timeout) == (3, 120)
    assert loaded.limits.cpus == 4
    assert loaded.output.files == ("A.md", "B.md")
    assert loaded.output.workspace is True
    assert loaded.output.ignore == ("dist",)
    assert loaded.rubric == ()
    assert loaded.candidates["a"].setup == "my-setup"
    assert loaded.candidates["a"].credentials == "anthropic-api"
    assert loaded.jurors == {}

    task = next(task for task in loaded.tasks if task.id == "repo-task")
    assert task.repo == (bench / "repo").resolve()
    assert task.sha == SHA
    assert task.check_timeout == 30
    assert task.checks == task_dir / "checks"
    assert task.reference == task_dir / "reference"


def test_tasks_are_sorted_by_id(bench: Path):
    _task(bench, "a-task", prompt="Other.")

    assert [task.id for task in load_benchmark(bench).tasks] == ["a-task", "greenfield"]


@pytest.mark.parametrize("extra", [
    "colour = 1\n",
    "[output]\nfiles = [\"X\"]\nbogus = 1\n",
    "limits = { memory = \"4g\", gpus = 1 }\n",
])
def test_unknown_benchmark_key_is_input_error(bench: Path, extra: str):
    text = BENCHMARK_TOML.replace("[output]\nfiles = [\"DESIGN.md\"]\n", "") if "[output]" in extra \
        else BENCHMARK_TOML
    _set_toml(bench, extra + text)

    with pytest.raises(InputError):
        load_benchmark(bench)


def test_unknown_entry_key_is_input_error(bench: Path):
    _set_toml(bench, BENCHMARK_TOML + 'provider = "x"\n')

    with pytest.raises(InputError, match="provider"):
        load_benchmark(bench)


def test_unknown_task_key_is_input_error(bench: Path):
    _task(bench, "greenfield", toml="type = \"design\"\n")

    with pytest.raises(InputError, match="type"):
        load_benchmark(bench)


@pytest.mark.parametrize("toml", ['repo = "../repo"\n', f'sha = "{SHA}"\n'])
def test_repo_and_sha_must_come_together(bench: Path, toml: str):
    _task(bench, "greenfield", toml=toml)

    with pytest.raises(InputError, match="repo"):
        load_benchmark(bench)


@pytest.mark.parametrize("sha", [SHA[:39], SHA + "0", SHA.upper(), "g" * 40, ""])
def test_sha_must_be_40_hex(bench: Path, sha: str):
    _task(bench, "greenfield", toml=f'repo = "../repo"\nsha = "{sha}"\n')

    with pytest.raises(InputError, match="sha"):
        load_benchmark(bench)


@pytest.mark.parametrize("output", [
    "[output]\nfiles = []\nworkspace = false\n",
    "[output]\n",
    "",
])
def test_empty_output_spec_is_input_error(bench: Path, output: str):
    _set_toml(bench, BENCHMARK_TOML.replace("[output]\nfiles = [\"DESIGN.md\"]\n", output))
    _write(bench / "candidate.md", "${task_prompt}")
    _write(bench / "juror.md", "${task_prompt}")

    with pytest.raises(InputError, match="output"):
        load_benchmark(bench)


def test_workspace_only_output_is_valid(bench: Path):
    _set_toml(bench, BENCHMARK_TOML.replace(
        "[output]\nfiles = [\"DESIGN.md\"]\n", "[output]\nworkspace = true\n"))
    _write(bench / "candidate.md", "${task_prompt}")
    _write(bench / "juror.md", "${task_prompt} ${diff_path}")

    assert load_benchmark(bench).output.files == ()


@pytest.mark.parametrize("files", ['["A.md", "A.md"]', '["/abs.md"]', '["../x.md"]', '[""]'])
def test_bad_output_files_are_input_error(bench: Path, files: str):
    _set_toml(bench, BENCHMARK_TOML.replace('["DESIGN.md"]', files))
    _write(bench / "candidate.md", "${task_prompt}")
    _write(bench / "juror.md", "${task_prompt}")

    with pytest.raises(InputError):
        load_benchmark(bench)


def test_duplicate_name_across_roles_is_input_error(bench: Path):
    _set_toml(bench, BENCHMARK_TOML + """
[jurors.opus-high]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"
""")

    with pytest.raises(InputError, match="opus-high"):
        load_benchmark(bench)


@pytest.mark.parametrize("field", ["harness", "setup", "credentials"])
def test_entry_ids_must_be_path_safe(bench: Path, field: str):
    text = BENCHMARK_TOML.replace('harness = "codex"\n', "")
    values = {"harness": "codex", "setup": "stock", "credentials": "openai"} | {field: "../x"}
    _set_toml(bench, text + "".join(f'{key} = "{value}"\n' for key, value in values.items()))

    with pytest.raises(InputError, match=field):
        load_benchmark(bench)


def test_entry_name_must_be_path_safe(bench: Path):
    _set_toml(bench, BENCHMARK_TOML.replace("[candidates.opus-high]", '[candidates."a/b"]'))

    with pytest.raises(InputError):
        load_benchmark(bench)


def test_same_prompt_greenfield_tasks_are_input_error(bench: Path):
    _task(bench, "copy")

    with pytest.raises(InputError, match="copy"):
        load_benchmark(bench)


def test_same_prompt_same_sha_tasks_are_input_error(bench: Path):
    toml = f'repo = "../../repo"\nsha = "{SHA}"\n'
    _task(bench, "one", prompt="Fix.", toml=toml)
    _task(bench, "two", prompt="Fix.", toml=toml.replace("../../repo", "../../other"))

    with pytest.raises(InputError, match="one"):
        load_benchmark(bench)


def test_same_prompt_different_snapshot_is_valid(bench: Path):
    _task(bench, "one", toml=f'repo = "../../repo"\nsha = "{SHA}"\n')

    assert len(load_benchmark(bench).tasks) == 2


def test_non_executable_checks_run_is_input_error(bench: Path):
    _write(bench / "tasks" / "greenfield" / "checks" / "run", "#!/bin/sh\n").chmod(0o644)

    with pytest.raises(InputError, match="checks/run"):
        load_benchmark(bench)


def test_checks_without_run_is_input_error(bench: Path):
    (bench / "tasks" / "greenfield" / "checks").mkdir()

    with pytest.raises(InputError, match="checks/run"):
        load_benchmark(bench)


def test_invalid_task_dir_name_is_input_error(bench: Path):
    _task(bench, ".hidden")

    with pytest.raises(InputError, match=".hidden"):
        load_benchmark(bench)


@pytest.mark.parametrize("missing", ["benchmark.toml", "candidate.md", "juror.md",
                                     "tasks/greenfield/prompt.md"])
def test_missing_file_is_input_error(bench: Path, missing: str):
    (bench / missing).unlink()

    with pytest.raises(InputError):
        load_benchmark(bench)


@pytest.mark.parametrize(("name", "text"), [
    ("candidate.md", "${task_prompt} ${unknown}"),
    ("candidate.md", "${task_prompt} ${checklist}"),
    ("candidate.md", "${document}"),
    ("candidate.md", "${diff_path}"),
    ("juror.md", "${input_dir}"),
    ("juror.md", "${task_prompt} $nope"),
    ("candidate.md", "${task_prompt} $"),
])
def test_unknown_or_invalid_template_identifier_is_input_error(bench: Path, name: str, text: str):
    _write(bench / name, text)

    with pytest.raises(InputError, match=name):
        load_benchmark(bench)


@pytest.mark.parametrize(("files", "name", "text"), [
    ("[]", "candidate.md", "${output_path}"),
    ('["A.md", "B.md"]', "candidate.md", "${output_path}"),
    ("[]", "juror.md", "${document}"),
    ('["A.md", "B.md"]', "juror.md", "${document}"),
])
def test_single_file_identifier_needs_exactly_one_output_file(
    bench: Path, files: str, name: str, text: str
):
    _set_toml(bench, BENCHMARK_TOML.replace(
        '[output]\nfiles = ["DESIGN.md"]\n', f"[output]\nfiles = {files}\nworkspace = true\n"))
    _write(bench / "candidate.md", "${task_prompt}")
    _write(bench / "juror.md", "${task_prompt}")
    _write(bench / name, text)

    with pytest.raises(InputError, match=name):
        load_benchmark(bench)


def test_juror_output_path_is_allowed_without_single_file(bench: Path):
    _set_toml(bench, BENCHMARK_TOML.replace(
        '[output]\nfiles = ["DESIGN.md"]\n', "[output]\nworkspace = true\n"))
    _write(bench / "candidate.md", "${task_prompt} ${output_dir}")
    _write(bench / "juror.md", "${output_path} ${output_dir} ${output_id}")

    assert load_benchmark(bench).juror_template.startswith("${output_path}")


def test_jurors_with_empty_rubric_is_input_error(bench: Path):
    rubric = '[[rubric]]\nid = "recommendation"\ntext = "Recommends one option."\n'
    _set_toml(bench, BENCHMARK_TOML.replace(rubric, ""))

    with pytest.raises(InputError, match="rubric"):
        load_benchmark(bench)


def test_empty_rubric_without_jurors_is_valid(bench: Path):
    _set_toml(bench, BENCHMARK_TOML.split("[[rubric]]")[0])

    loaded = load_benchmark(bench)

    assert loaded.rubric == ()
    assert loaded.jurors == {}


def test_duplicate_rubric_ids_are_input_error(bench: Path):
    _set_toml(bench, BENCHMARK_TOML + '\n[[rubric]]\nid = "recommendation"\ntext = "Again."\n')

    with pytest.raises(InputError, match="recommendation"):
        load_benchmark(bench)


@pytest.mark.parametrize("setting", ["samples = 0", "timeout = 0", "limits = { cpus = 0 }",
                                     "limits = { memory = \"lots\" }"])
def test_bad_settings_are_input_error(bench: Path, setting: str):
    _set_toml(bench, setting + "\n" + BENCHMARK_TOML)

    with pytest.raises(InputError):
        load_benchmark(bench)


def test_task_without_task_toml_is_greenfield_with_defaults(bench: Path):
    (bench / "tasks" / "greenfield" / "task.toml").unlink()

    (task,) = load_benchmark(bench).tasks

    assert task.prompt == "Design a cache."
    assert task.repo is None and task.sha is None
    assert task.check_timeout == 600


@pytest.mark.parametrize("files", ['["."]', '["./"]', '["A.md", "./A.md"]', '["a/../A.md"]',
                                   '["d/A.md", "d//A.md"]', '["/abs.md"]', '[" "]'])
def test_output_files_are_normalized_before_checks(bench: Path, files: str):
    _set_toml(bench, BENCHMARK_TOML.replace('["DESIGN.md"]', files))
    _write(bench / "candidate.md", "${task_prompt}")
    _write(bench / "juror.md", "${task_prompt}")

    with pytest.raises(InputError, match="output"):
        load_benchmark(bench)


def test_output_files_hold_normalized_paths(bench: Path):
    _set_toml(bench, BENCHMARK_TOML.replace('["DESIGN.md"]', '["./DESIGN.md", "docs//NOTES.md"]'))
    _write(bench / "candidate.md", "${task_prompt}")
    _write(bench / "juror.md", "${task_prompt}")

    assert load_benchmark(bench).output.files == ("DESIGN.md", "docs/NOTES.md")


@pytest.mark.parametrize("name", ["MySetup", "a..b", "a-", "-a"])
def test_entry_setup_must_be_a_docker_component(bench: Path, name: str):
    _set_toml(bench, BENCHMARK_TOML + f'setup = "{name}"\n')

    with pytest.raises(InputError, match="setup"):
        load_benchmark(bench)


@pytest.mark.parametrize("name", ["stock", "my-setup", "a.b_c"])
def test_entry_setup_valid_names_load(bench: Path, name: str):
    _set_toml(bench, BENCHMARK_TOML + f'setup = "{name}"\n')

    assert load_benchmark(bench).jurors["sol-max"].setup == name
