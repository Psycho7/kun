"""Roles: Scores validation, rendering, /kun/input and validators."""

from dataclasses import replace
from importlib import resources
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kun.benchmark import Benchmark, Output, RubricItem, load_benchmark
from kun.core import InputError
from kun.roles import (
    check_juror_input,
    format_checklist,
    model_mismatch,
    render_candidate,
    render_juror,
    validate_candidate,
    validate_juror,
    validate_scores,
)

IDS = ("recommendation", "grounding")


def finding(**changes):
    return {
        "severity": "should-fix",
        "item": "grounding",
        "quote": "uses the cache",
        "evidence": "src/cache.go:12 has no cache",
        "issue": "Rests on a missing cache.",
        **changes,
    }


def scores(items=None, findings=None, **extra):
    return json.dumps(
        {
            "findings": findings if findings is not None else [finding()],
            "items": items
            if items is not None
            else [
                {"id": "recommendation", "score": 8, "why": "Clear choice."},
                {"id": "grounding", "score": 5, "why": "Some evidence."},
            ],
            "summary": "Useful, with gaps.",
            **extra,
        }
    )


# --- Scores validation ---


def test_accepts_complete_scores():
    result = validate_scores(scores().encode(), IDS)
    assert [item.score for item in result.items] == [8, 5]
    assert [f.severity for f in result.findings] == ["should-fix"]


@pytest.mark.parametrize("severity", ["critical", "major", "should-fix", "nit"])
def test_accepts_every_severity(severity):
    validate_scores(scores(findings=[finding(severity=severity)]), IDS)


def test_accepts_no_findings_and_a_missing_quote():
    quoteless = {k: v for k, v in finding().items() if k != "quote"}
    assert validate_scores(scores(findings=[quoteless]), IDS).findings[0].quote is None
    assert validate_scores(scores(findings=[]), IDS).findings == []


def test_accepts_an_empty_quote():
    assert validate_scores(scores(findings=[finding(quote="")]), IDS).findings[0].quote == ""


@pytest.mark.parametrize(
    "bad",
    [
        finding(severity="minor"),
        finding(line=3),
        {k: v for k, v in finding().items() if k != "evidence"},
        {k: v for k, v in finding().items() if k != "issue"},
        finding(evidence="  "),
    ],
    ids=["bad severity", "extra field", "missing evidence", "missing issue", "blank evidence"],
)
def test_rejects_bad_findings(bad):
    with pytest.raises(ValidationError):
        validate_scores(scores(findings=[bad]), IDS)


def test_rejects_findings_on_unknown_items_and_missing_findings():
    with pytest.raises(ValueError, match="unknown item"):
        validate_scores(scores(findings=[finding(item="extra")]), IDS)
    with pytest.raises(ValidationError):
        validate_scores(json.dumps({"items": json.loads(scores())["items"], "summary": "s"}), IDS)


@pytest.mark.parametrize("raw", ['{"items":', scores(unexpected=True), scores(items=[])])
def test_rejects_malformed_json_and_wrong_shape(raw):
    with pytest.raises((ValidationError, ValueError)):
        validate_scores(raw, IDS)


@pytest.mark.parametrize("value", [True, 5.0, "5", -1, 0, 11])
def test_rejects_noninteger_and_out_of_range_scores(value):
    items = [
        {"id": "recommendation", "score": value, "why": "Reason."},
        {"id": "grounding", "score": 5, "why": "Reason."},
    ]
    with pytest.raises(ValidationError):
        validate_scores(scores(items=items), IDS)


def test_rejects_missing_reason_and_blank_summary():
    items = [
        {"id": "recommendation", "score": 8},
        {"id": "grounding", "score": 5, "why": "Reason."},
    ]
    with pytest.raises(ValidationError):
        validate_scores(scores(items=items), IDS)
    with pytest.raises(ValidationError):
        validate_scores(scores(summary="   "), IDS)


@pytest.mark.parametrize(
    "ids",
    [
        ["recommendation"],
        ["recommendation", "recommendation"],
        ["recommendation", "grounding", "extra"],
    ],
)
def test_rejects_missing_duplicate_and_extra_ids(ids):
    items = [{"id": item_id, "score": 5, "why": "Reason."} for item_id in ids]
    with pytest.raises(ValueError, match="checklist ids mismatch"):
        validate_scores(scores(items=items), IDS)


# --- Prompt rendering against the shipped example ---


@pytest.fixture
def example() -> Benchmark:
    path = resources.files("kun").joinpath("data", "examples", "design")
    return load_benchmark(Path(str(path)))


def _juror_prompt(bench: Benchmark, document: str = "Doc") -> str:
    bench = replace(bench, rubric=(RubricItem(id="plan", text="Plan"),))
    task = replace(bench.tasks[0], prompt="Choose")
    return render_juror(bench, task, "output-001", document)


def test_prompt_contains_only_supplied_juror_inputs(example: Benchmark):
    bench = replace(example, rubric=(RubricItem(id="recommendation", text="Make a choice"),))
    task = replace(example.tasks[0], prompt="Choose a database")
    prompt = render_juror(bench, task, "output-001", "Use SQLite")

    assert "output-001" in prompt
    assert "/kun/output/scores.json" in prompt
    assert "../output" not in prompt
    assert "Use SQLite" in prompt
    assert "candidate config" not in prompt.lower()


@pytest.mark.parametrize(
    "line",
    [
        "| 10 | Excellent; nit findings at most |",
        "| 8-9 | No should-fix findings; polish only |",
        "| 6-7 | Minimum usable bar: no critical or major findings, at least one should-fix |",
        "| 4-5 | At least one major finding, no critical |",
        "| 1-3 | At least one critical finding |",
        "**critical:** the design is not implementable as specified.",
        "**major:** a highly probable bug for the targeted use cases, or a structural flaw "
        "that is hard to fix later, so it belongs in the design phase.",
        "**should-fix:** not blocking, local impact, not hard to fix later.",
        "**nit:** polish.",
        "neither required nor rewarded",
        "For each decision the task asks for, check whether the document makes it and "
        "whether its answer holds against the repository.",
        "A missing or wrong answer is a finding; set its severity by the definitions above.",
        "A false fact about the repository's current code or behavior goes under `grounding`.",
        "A wrong or missing design decision, or wrong behavior of the proposed design, "
        "goes under `recommendation`.",
        "Missing or weak alternatives, costs or risks go under `tradeoffs`.",
        "`plan` covers staging, validation and migration only.",
        "A bug in a snippet counts only when it shows the design itself is wrong, and "
        "then under `recommendation`.",
        "Every issue that lowers an item below 10 must appear as a finding on that item.",
        "Findings are problems only; put praise in `why` or `summary`.",
        "Do not file issues a competent implementer would resolve immediately without "
        "design input.",
        "run a small script in your snapshot (Python, Node and Go are available)",
    ],
)
def test_juror_prompt_carries_the_scale_severities_and_discipline(example: Benchmark, line: str):
    assert line in _juror_prompt(example)


def test_juror_prompt_orders_findings_before_items(example: Benchmark):
    prompt = _juror_prompt(example)
    assert "0 = absent" not in prompt
    assert prompt.index('"findings"') < prompt.index('"items"')


def test_juror_prompt_repeats_the_write_instruction_after_the_document(example: Benchmark):
    prompt = _juror_prompt(example)
    tail = prompt[prompt.index("</document>"):]
    assert "/kun/output/scores.json" in tail
    assert "with a shell command or file tool" in tail
    assert "Your final reply is not read" in tail


def test_example_rubric_scopes_each_item(example: Benchmark):
    items = {item.id: item.text for item in example.rubric}
    assert "the proposed design behaves correctly for the targeted use cases" in items["recommendation"]
    assert "the repository's current code and behavior" in items["grounding"]
    assert "a way to validate each stage" in items["plan"]


def test_candidate_prompt_uses_the_fixed_output_path(example: Benchmark):
    task = replace(example.tasks[0], prompt="  Choose a database\n")
    prompt = render_candidate(example, task)
    assert "/kun/output/DESIGN.md" in prompt
    assert "../output" not in prompt
    assert "<task>\nChoose a database\n</task>" in prompt


def test_rendered_prompts_are_deterministic_and_hold_no_host_values(example: Benchmark, monkeypatch):
    task = example.tasks[0]
    first = render_candidate(example, task), render_juror(example, task, "o", "d")
    monkeypatch.setenv("HOME", "/somewhere/else")
    assert (render_candidate(example, task), render_juror(example, task, "o", "d")) == first
    assert str(example.root) not in first[0] + first[1]


# --- Model mismatch ---


def test_model_mismatch_exact_and_dated_suffix_match():
    assert model_mismatch("claude-fable-5-1", "claude-fable-5-1") is False
    assert model_mismatch("claude-fable-5-1-20261001", "claude-fable-5-1") is False


def test_model_mismatch_other_models():
    assert model_mismatch("claude-fable-5-10", "claude-fable-5-1") is True
    assert model_mismatch("claude-fable-5", "claude-fable-5-1") is True
    assert model_mismatch("gpt-6", "claude-fable-5-1") is True


def test_model_mismatch_only_a_date_suffix_is_a_variant():
    assert model_mismatch("glm-5.3-flash", "glm-5.3")
    assert not model_mismatch("claude-haiku-4-5-20251001", "claude-haiku-4-5")
    assert not model_mismatch("claude-haiku-4-5-2025-10-01", "claude-haiku-4-5")
    assert model_mismatch("claude-haiku-4-5-202510", "claude-haiku-4-5")
    assert model_mismatch("claude-haiku-4-5-20251001-x", "claude-haiku-4-5")


def test_model_mismatch_1m_suffix_is_ignored_on_either_side():
    assert not model_mismatch("glm-5.3", "glm-5.3[1m]")
    assert not model_mismatch("glm-5.3[1M]", "glm-5.3")
    assert not model_mismatch("claude-sonnet-5-5-20261001[1m]", "claude-sonnet-5-5")
    assert model_mismatch("glm-5.3-flash", "glm-5.3[1m]")


def test_model_mismatch_unknown_reported_model_is_none():
    assert model_mismatch(None, "claude-fable-5-1") is None
    assert model_mismatch("", "claude-fable-5-1") is None


# --- template variables ---


def _bench(tmp_path: Path, candidate: str, juror: str, output: str = 'files = ["DESIGN.md"]') -> Benchmark:
    root = tmp_path / "bench"
    (root / "tasks" / "t1").mkdir(parents=True)
    (root / "benchmark.toml").write_text(
        f'[output]\n{output}\n\n[[rubric]]\nid = "fit"\ntext = "Fits \\u00e9."\n', encoding="utf-8"
    )
    (root / "candidate.md").write_text(candidate, encoding="utf-8")
    (root / "juror.md").write_text(juror, encoding="utf-8")
    (root / "tasks" / "t1" / "prompt.md").write_text("Do it.", encoding="utf-8")
    return load_benchmark(root)


def test_render_candidate_gives_the_template_values(tmp_path: Path):
    bench = _bench(tmp_path, "${task_prompt}|${output_dir}|${output_path}", "${task_prompt}")
    assert render_candidate(bench, bench.tasks[0]) == "Do it.|/kun/output|/kun/output/DESIGN.md"


def test_render_juror_gives_the_template_values(tmp_path: Path):
    juror = "${task_prompt}|${output_id}|${output_dir}|${output_path}|${diff_path}|${document}\n${checklist}"
    bench = _bench(tmp_path, "${task_prompt}", juror)

    prompt = render_juror(bench, bench.tasks[0], "abc", "the doc")

    head, checklist = prompt.split("\n", 1)
    assert head == "Do it.|abc|/kun/output|/kun/output/scores.json|/kun/input/diff.patch|the doc"
    assert checklist == format_checklist(bench.rubric)
    assert checklist == json.dumps([{"id": "fit", "text": "Fits \u00e9."}], ensure_ascii=False, indent=2)
    assert "\u00e9" in checklist


def test_unavailable_identifier_fails_cleanly(tmp_path: Path):
    bench = _bench(tmp_path, "${task_prompt}", "${document}")
    with pytest.raises(InputError, match="document"):
        render_juror(bench, bench.tasks[0], "abc", None)

    two = _bench(tmp_path / "two", "${task_prompt}", "${task_prompt}", 'files = ["A.md", "B.md"]')
    broken = replace(two, candidate_template="${output_path}")
    with pytest.raises(InputError, match="output_path"):
        render_candidate(broken, two.tasks[0])


def test_multi_file_benchmark_renders_without_single_file_variables(tmp_path: Path):
    bench = _bench(
        tmp_path, "${task_prompt} ${output_dir}", "${output_dir} ${diff_path}", 'files = ["A.md", "B.md"]'
    )
    assert render_candidate(bench, bench.tasks[0]) == "Do it. /kun/output"
    assert render_juror(bench, bench.tasks[0], "abc", None) == "/kun/output /kun/input/diff.patch"


# --- /kun/input ---


def _outputs(tmp_path: Path, files: dict[str, bytes]) -> Path:
    out = tmp_path / "output"
    out.mkdir(parents=True)
    for name, data in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return out


def test_check_juror_input_accepts_files_and_directories(tmp_path: Path):
    out = _outputs(tmp_path, {"DESIGN.md": b"design", "notes/n.txt": b"n"})

    check_juror_input(out)


def test_check_juror_input_rejects_an_output_named_like_the_diff(tmp_path: Path):
    out = _outputs(tmp_path, {"diff.patch": b"x"})
    with pytest.raises(ValueError, match="diff.patch"):
        check_juror_input(out)


def test_check_juror_input_rejects_a_symlinked_output(tmp_path: Path):
    out = _outputs(tmp_path, {"DESIGN.md": b"design"})
    (out / "link.md").symlink_to("DESIGN.md")
    with pytest.raises(ValueError, match="link.md"):
        check_juror_input(out)


# --- Validators ---

DIFF = """--- a/src/x.py
+++ b/src/x.py
@@ -1 +1,2 @@
 old line
+new line by GPT-6
"""


def test_candidate_missing_or_empty_declared_file_is_missing_output(tmp_path: Path):
    output = Output(files=("DESIGN.md", "PLAN.md"))
    absent = _outputs(tmp_path / "a", {"DESIGN.md": b"x"})
    empty = _outputs(tmp_path / "b", {"DESIGN.md": b"x", "PLAN.md": b""})

    for out in (absent, empty):
        result = validate_candidate(output, out, "")
        assert result.failure == "missing_output"
        assert "PLAN.md" in result.error


def test_candidate_workspace_only_needs_a_changed_workspace(tmp_path: Path):
    output = Output(workspace=True)
    out = _outputs(tmp_path, {})

    assert validate_candidate(output, out, "").failure == "missing_output"
    assert validate_candidate(output, out, DIFF).failure is None


def test_candidate_with_files_and_workspace_needs_both(tmp_path: Path):
    output = Output(files=("DESIGN.md",), workspace=True)
    out = _outputs(tmp_path, {"DESIGN.md": b"design"})
    empty = _outputs(tmp_path / "empty", {})

    unchanged = validate_candidate(output, out, "")
    assert unchanged.failure == "missing_output"
    assert unchanged.error == "workspace unchanged"
    assert validate_candidate(output, empty, DIFF).failure == "missing_output"
    assert validate_candidate(output, out, DIFF).failure is None


def test_juror_missing_or_empty_scores_is_missing_output(tmp_path: Path):
    absent = _outputs(tmp_path / "a", {})
    empty = _outputs(tmp_path / "b", {"scores.json": b""})
    for out in (absent, empty):
        result = validate_juror(out, IDS)
        assert result.failure == "missing_output"
        assert result.scores is None


@pytest.mark.parametrize("raw", [b"{", scores(items=[]).encode(), scores(findings=[finding(item="x")]).encode()])
def test_juror_bad_scores_is_invalid_scores(tmp_path: Path, raw: bytes):
    out = _outputs(tmp_path, {"scores.json": raw})
    result = validate_juror(out, IDS)
    assert result.failure == "invalid_scores"
    assert result.error


def test_juror_valid_scores_is_ok(tmp_path: Path):
    out = _outputs(tmp_path, {"scores.json": scores().encode()})

    result = validate_juror(out, IDS)

    assert result.failure is None
    assert result.scores is not None
