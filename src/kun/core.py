"""Primitives shared by every input module: errors, strict models, id rules, TOML and JSON
loading, byte sizes and error tails."""

from __future__ import annotations

import json
from pathlib import Path
import tomllib
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

MIB = 1024 * 1024
# Characters of an error's end kept with it.
TAIL_CHARS = 2000
# Host variables the docker CLI may need to find and authenticate to the daemon.
CLI_ENV_NAMES = ("PATH", "HOME", "XDG_RUNTIME_DIR")
CLI_ENV_PREFIX = "DOCKER_"


class InputError(ValueError):
    """An input file could not be read or validated."""


# A path-safe name: no separators, and no leading dot, dash or underscore.
Id = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
# A setup name, usable as a Docker repository path component: lowercase, separators between.
SetupName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+([._-][a-z0-9]+)*$")]
# A shell variable name.
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
# A model id's date suffix: -YYYYMMDD or -YYYY-MM-DD.
DATE_SUFFIX = r"-(?:\d{8}|\d{4}-\d{2}-\d{2})"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)


def error_details(exc: ValidationError) -> str:
    """Each error's location and message; input values are left out."""
    return "; ".join(
        f"{'.'.join(map(str, error['loc'])) or '<root>'}: {error['msg']}"
        for error in exc.errors()
    )


def load_toml[M: StrictModel](path: Path, model: type[M]) -> M:
    """Read ``path`` as TOML into ``model``; any failure is an InputError naming the file."""
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise InputError(f"{path}: {exc}") from exc

    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise InputError(f"{path}: {error_details(exc)}") from exc


def json_object(data: bytes | None) -> dict[str, Any] | None:
    """``data`` parsed as a JSON object; None when absent, unparsable (deeply nested included) or
    not an object."""
    if data is None:
        return None
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def tail(text: str) -> str:
    """The last TAIL_CHARS characters of ``text``, stripped."""
    return text.strip()[-TAIL_CHARS:]
