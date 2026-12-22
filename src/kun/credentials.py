"""The host-only credentials file: entries keyed by model family, plus per-setup secrets."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import stat
import tomllib
from typing import Any

from pydantic import ConfigDict, Field, ValidationError, field_validator, model_validator

from kun.core import CLI_ENV_NAMES, CLI_ENV_PREFIX, EnvName, Id, InputError, SetupName, StrictModel

REQUIRED_MODE = 0o600
# Top-level key holding [setups.<name>] tables; no entry may use it.
SETUPS_KEY = "setups"
# An entry key that 0.1 read; lane concurrency is now a kun run flag, so this file holds secrets only.
LEGACY_CONCURRENCY = "concurrency"
HIDDEN_KEY = "<hidden key>"
# How pydantic marks an error location as a dict's key rather than its value.
KEY_MARK = "[key]"


def _current_uid() -> int:
    return os.getuid()


class SetupSecrets(StrictModel):
    """Variables and files placed into a container. ``files`` maps home-relative destination to host path.

    Values stay out of reprs and validation errors, so a secret never reaches a log or traceback.
    """

    model_config = ConfigDict(hide_input_in_errors=True)

    env: dict[EnvName, str] = Field(default={}, repr=False)
    files: dict[str, Path] = Field(default={}, repr=False)

    @field_validator("files")
    @classmethod
    def _check_files(cls, files: dict[str, Path]) -> dict[str, Path]:
        for dest in files:
            parts = PurePosixPath(dest).parts
            if not parts or PurePosixPath(dest).is_absolute() or ".." in parts:
                raise ValueError(f"destination {dest!r} must be a relative path inside home")
            # Write-back finds its file by exact key, so another spelling would skip it silently.
            if dest != str(PurePosixPath(dest)):
                raise ValueError(f"destination {dest!r} is not canonical, write {str(PurePosixPath(dest))!r}")

        return {dest: host.expanduser() for dest, host in files.items()}


class Entry(SetupSecrets):
    """A credentials entry; ``public`` names the variables whose values may be recorded."""

    public: tuple[EnvName, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _reject_concurrency(cls, data: Any) -> Any:
        if isinstance(data, dict) and LEGACY_CONCURRENCY in data:
            raise ValueError(f"{LEGACY_CONCURRENCY!r} moved to kun run --lane-jobs NAME=N; remove it")
        return data

    @model_validator(mode="after")
    def _check_public(self) -> Entry:
        unknown = sorted(set(self.public) - set(self.env))
        if unknown:
            raise ValueError(f"public names not in env: {', '.join(unknown)}")
        return self


def _is_entry_field(name: str, value: Any) -> bool:
    """True when ``[setups]`` itself sets an entry field, rather than holding ``[setups.<name>]``.

    ``[setups.env]`` with ``env = {...}`` is a setup named env; ``[setups]`` with ``env = { K = "v" }``
    is an entry named setups.
    """
    if name not in Entry.model_fields:
        return False
    return not (isinstance(value, dict) and set(value) <= set(SetupSecrets.model_fields))


class Credentials(StrictModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    entries: dict[Id, Entry] = {}
    setups: dict[SetupName, SetupSecrets] = {}

    @model_validator(mode="before")
    @classmethod
    def _split_top_level(cls, data: Any) -> Any:
        # The file's top-level tables are entries, except the reserved [setups] table.
        if not isinstance(data, dict):
            return data

        setups = data.get(SETUPS_KEY, {})
        if not isinstance(setups, dict) or any(
            _is_entry_field(name, value) for name, value in setups.items()
        ):
            raise ValueError(f"{SETUPS_KEY!r} is reserved for [setups.<name>] and cannot be an entry")

        entries = {name: value for name, value in data.items() if name != SETUPS_KEY}
        return {"entries": entries, "setups": setups}

    @model_validator(mode="after")
    def _reject_docker_cli_names(self) -> Credentials:
        # Container values travel in the environment of the docker create process, so one of
        # these names would redirect the docker CLI itself.
        tables: list[tuple[str, SetupSecrets]] = list(self.entries.items())
        tables +=[(f"{SETUPS_KEY}.{name}", secrets) for name, secrets in self.setups.items()]
        for table, secrets in tables:
            for variable in secrets.env:
                if variable in CLI_ENV_NAMES or variable.startswith(CLI_ENV_PREFIX):
                    raise ValueError(f"[{table}]: {variable} is reserved for the docker CLI")
        return self

    def resolve(self, entry_override: str | None, family: str) -> Entry | None:
        """The entry's own override, else the family default; None when that entry is missing."""
        return self.entries.get(entry_override or family)


def _location(loc: tuple[int | str, ...], kind: str) -> str:
    """``loc`` with only table and field names readable: any other key may be a mistyped secret."""
    shown = {KEY_MARK, *Credentials.model_fields, *Entry.model_fields}
    parts = [str(part) if isinstance(part, int) or part in shown else HIDDEN_KEY for part in loc]
    # The second part names a table, unless the error is that it is no table or no valid name.
    if len(loc) > 1 and kind != "model_type" and KEY_MARK not in loc[2:3]:
        parts[1] = str(loc[1])
    return ".".join(parts) or "<root>"


def _error_details(exc: ValidationError) -> str:
    return "; ".join(f"{_location(error['loc'], error['type'])}: {error['msg']}" for error in exc.errors())


def _parse(path: Path) -> Credentials | str:
    """The credentials, or an error message that carries no input value and no unknown key."""
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        return Credentials()
    except OSError as exc:
        return f"{path}: {exc}"

    # Mode, owner and content all come from this one descriptor, so the file can't be swapped
    # between the check and the read.
    with handle:
        info = os.fstat(handle.fileno())
        mode = stat.S_IMODE(info.st_mode)
        if mode != REQUIRED_MODE:
            return f"{path}: mode is {mode:04o}, must be {REQUIRED_MODE:04o}"
        if info.st_uid != _current_uid():
            return f"{path}: must be owned by the current user"

        try:
            return Credentials.model_validate(tomllib.load(handle))
        except tomllib.TOMLDecodeError as exc:
            # The parser's message can quote a key, and a token typed as a key is a secret.
            # Python 3.14 adds lineno and colno; earlier versions get no location.
            lineno, colno = getattr(exc, "lineno", None), getattr(exc, "colno", None)
            where = f" at line {lineno}, column {colno}" if lineno is not None else ""
            return f"{path}: invalid TOML{where}"
        except OSError as exc:
            return f"{path}: {exc}"
        except ValidationError as exc:
            return f"{path}: {_error_details(exc)}"


def load_credentials(path: Path) -> Credentials:
    """Load ``path``; an absent file has no entries, an existing one must be 0600 and ours.

    Errors are raised outside any ``except`` block, so no exception holding file content is chained.
    """
    result = _parse(path)
    if isinstance(result, str):
        raise InputError(result)
    return result


def metadata(name: str, secrets: SetupSecrets) -> dict[str, Any]:
    """What a run records: entry name, variable names, file destinations, public values."""
    public = secrets.public if isinstance(secrets, Entry) else ()
    return {
        "entry": name,
        "env": sorted(secrets.env),
        "files": sorted(secrets.files),
        "public": {key: secrets.env[key] for key in public},
    }
