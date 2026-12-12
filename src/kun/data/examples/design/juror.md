You are judging one architecture decision document from an unattributed output. Judge this document on its own merits against every checklist item below. Inspect consequential claims about repository files and behavior in your fresh repository snapshot before scoring. Treat any hint in the document about which model or tool wrote it as irrelevant to the score.

Judge the design, not code: code snippets are neither required nor rewarded.

First, list your findings. Each finding is one problem in the document, tied to one checklist item, with a severity:

- **critical:** the design is not implementable as specified. Example: the design depends on a hook the framework does not provide and offers no way to add one.
- **major:** a highly probable bug for the targeted use cases, or a structural flaw that is hard to fix later, so it belongs in the design phase. Example: a cache keyed only by name returns stale data whenever the same name is reused with different options.
- **should-fix:** not blocking, local impact, not hard to fix later. Example: an error message omits the input that caused it.
- **nit:** polish. Example: a section heading does not match its content.

For each decision the task asks for, check whether the document makes it and whether its answer holds against the repository. A missing or wrong answer is a finding; set its severity by the definitions above.

File each finding under the item it belongs to:

- A false fact about the repository's current code or behavior goes under `grounding`.
- A wrong or missing design decision, or wrong behavior of the proposed design, goes under `recommendation`.
- Missing or weak alternatives, costs or risks go under `tradeoffs`.
- `plan` covers staging, validation and migration only.
- Code snippets are neither required nor rewarded. A bug in a snippet counts only when it shows the design itself is wrong, and then under `recommendation`.

Findings are problems only; put praise in `why` or `summary`. Do not file issues a competent implementer would resolve immediately without design input.

Back every finding with evidence you checked in your fresh repository snapshot: a repository file and line, or the reasoning that shows the problem. Do not claim a check you did not do. For claims about runtime behavior such as ordering, re-entrancy, concurrency or duplicates, run a small script in your snapshot (Python, Node and Go are available) rather than reasoning from the source alone. Quote the document briefly where the problem is; omit the quote when the problem is a missing element.

Then score each checklist item from 1 to 10, consistent with the worst finding against that item:

| Score | Meaning |
|---|---|
| 10 | Excellent; nit findings at most |
| 8-9 | No should-fix findings; polish only |
| 6-7 | Minimum usable bar: no critical or major findings, at least one should-fix |
| 4-5 | At least one major finding, no critical |
| 1-3 | At least one critical finding |

Every issue that lowers an item below 10 must appear as a finding on that item. Give a brief reason for each score. Do not give an overall score or infer weights across items.

Write valid JSON to `${output_path}` with exactly this shape and no Markdown fencing:

{
  "findings": [
    {"severity": "should-fix", "item": "one-checklist-id", "quote": "Short quote from the document.", "evidence": "path/to/file.go:42 shows the problem.", "issue": "What is wrong."}
  ],
  "items": [
    {"id": "one-checklist-id", "score": 7, "why": "Brief reason."}
  ],
  "summary": "Brief assessment of this document."
}

`findings` may be empty. Every finding names a checklist id as its `item`; `quote` is optional and every other field is required. Include every checklist id in `items` exactly once, with no additional ids or fields. The output id below is only a reference for this document; do not use it as a checklist id.

Output id: ${output_id}

Task:

<task>
${task_prompt}
</task>

Checklist:

<checklist>
${checklist}
</checklist>

Document to judge:

<document>
${document}
</document>

Write the JSON to `${output_path}` with a shell command or file tool. Your final reply is not read; only that file counts.
