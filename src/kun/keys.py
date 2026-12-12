"""Cell keys: SHA-256 over canonical JSON of exactly the inputs that decide a cell's result."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import Any

from kun.benchmark import Entry, Output, RubricItem, Task
from kun.core import InputError
from kun.setups import context_tar, resolve_setup

# Bump to rekey every cell when the meaning of a key's inputs changes.
PROTOCOL_VERSION = 1

GREENFIELD_SNAPSHOT = "empty"
# Juror cells are not sampled; a later juror_samples setting adds cells without rekeying these.
JUROR_SAMPLE = 0


def sha256_json(value: Any) -> str:
    """SHA-256 of ``value`` as canonical JSON (sorted keys, no whitespace, UTF-8)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _key(kind: str, fields: dict[str, Any]) -> str:
    return sha256_json({"protocol": PROTOCOL_VERSION, "kind": kind, **fields})


def task_key(task: Task) -> str:
    """Prompt bytes plus the snapshot SHA; the task id and directory name are left out."""
    prompt = hashlib.sha256(task.prompt.encode("utf-8")).hexdigest()
    return _key("task", {"prompt_sha256": prompt, "snapshot": task.sha or GREENFIELD_SNAPSHOT})


def entry_identity(entry: Entry, setup_digest: str) -> str:
    """Harness, model, effort and setup context digest; name, credentials and setup name are left out."""
    return _key(
        "identity",
        {
            "harness": entry.harness,
            "model": entry.model,
            "effort": entry.effort,
            "setup_digest": setup_digest,
        },
    )


def entry_identities(entries: Mapping[str, Entry], setups_dir: Path) -> dict[str, str]:
    """``entry_identity`` per entry name, each setup context digested once."""
    digests: dict[str, str] = {}
    identities: dict[str, str] = {}
    for name, entry in entries.items():
        if entry.setup not in digests:
            digests[entry.setup] = resolve_setup(entry.setup, setups_dir).digest
        identities[name] = entry_identity(entry, digests[entry.setup])
    return identities


def candidate_key(
    task_key: str, identity: str, candidate_template: str, output: Output, sample: int
) -> str:
    return _key(
        "candidate",
        {
            "task": task_key,
            "identity": identity,
            "template": candidate_template,
            "output": output.model_dump(mode="json"),
            "sample": sample,
        },
    )


def checks_digest(checks: Path) -> str:
    """SHA-256 of the deterministic tar of ``checks/``, symlinks kept as links, so exec bits
    and link targets count."""
    return hashlib.sha256(context_tar(checks, symlinks=True)).hexdigest()


def check_key(output_id: str, checks_digest: str, check_timeout: int) -> str:
    return _key(
        "check",
        {"output_id": output_id, "checks_digest": checks_digest, "check_timeout": check_timeout},
    )


def juror_key(output_id: str, identity: str, template: str, rubric: tuple[RubricItem, ...]) -> str:
    """The output id fixes every other juror prompt input (task prompt, outputs, diff). The rubric
    is keyed explicitly, so a template without ${checklist} can't hide a rubric edit."""
    return _key(
        "juror",
        {
            "output_id": output_id,
            "identity": identity,
            "template": template,
            "rubric": [item.model_dump(mode="json") for item in rubric],
            "sample": JUROR_SAMPLE,
        },
    )


def reject_equal_identities(role: str, identities: Mapping[str, str]) -> None:
    """Within one role, entries named in ``identities`` (name -> identity) must differ."""
    names_by_identity: dict[str, list[str]] = defaultdict(list)
    for name, identity in identities.items():
        names_by_identity[identity].append(name)

    clashes = [sorted(names) for names in names_by_identity.values() if len(names) > 1]
    if clashes:
        groups = "; ".join(", ".join(names) for names in sorted(clashes))
        raise InputError(
            f"{role}: entries with the same harness, model, effort and setup context: {groups}"
        )
