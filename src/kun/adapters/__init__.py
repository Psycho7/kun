"""Harness adapters: the base class, its result types and the static registry.

An adapter is pure: it builds argv, names the image paths a probe reads and the
container paths credentials go to, and parses bytes the executor collected. It
never runs Docker itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal

from kun.credentials import SetupSecrets

FILE_MODE = 0o600

RateSignal = Literal["quota", "throttled"]
ComponentKind = Literal["tool", "mcp_server", "plugin", "skill"]
ComponentStatus = Literal["loaded", "failed", "unknown"]
COMPONENT_KINDS: tuple[ComponentKind, ...] = ("tool", "mcp_server", "plugin", "skill")
# Per kind: name -> status, or None when the harness reported nothing for that kind.
Components = dict[ComponentKind, dict[str, ComponentStatus] | None]
# Normalized counts: input, cached_input, cache_write, output. 0 is a
# count the route structurally lacks; None is a count that is unknown.
Tokens = dict[str, int | None]


@dataclass(frozen=True)
class ProbeFacts:
    """What the image probe found. ``config_dir`` is the harness config directory after any remap."""

    home: str
    config_dir: str
    # Login files present in the image, a link or other non-regular file included.
    login_files: tuple[str, ...] = ()
    # Variables set by the image Env or by a settings env block.
    env_names: frozenset[str] = frozenset()
    # Settings files present but not readable; the env block they may set is unknown.
    unreadable: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlacedFile:
    source: Path
    dest: str
    mode: int = FILE_MODE


@dataclass(frozen=True)
class Placement:
    """Variables pass by name only; values stay with the credentials entry."""

    env_names: tuple[str, ...] = ()
    files: tuple[PlacedFile, ...] = ()
    # The subset of ``files`` copied out after the run and written back to their source.
    write_back: tuple[PlacedFile, ...] = ()


@dataclass(frozen=True)
class RunFiles:
    """One run's collected files. ``session`` maps paths relative to the session dirs to bytes.

    ``entry_vars`` names the variables the credentials entry provides (names only, never values),
    for rules that depend on the route.
    """

    transcript: bytes
    stderr: bytes = b""
    session: Mapping[str, bytes] = field(default_factory=dict)
    entry_vars: frozenset[str] = frozenset()


def _unknown_components() -> Components:
    return dict.fromkeys(COMPONENT_KINDS)


@dataclass(frozen=True)
class ParseResult:
    reported_model: str | None = None
    # Claude's init apiKeySource, which the run-time stored-login check compares.
    auth_source: str | None = None
    # The run emitted the event that carries auth_source (Claude's init), so a missing
    # auth_source is itself unexpected.
    auth_event: bool = False
    # Per reported model, for catalog pricing. {} means the harness reported zero tokens;
    # None means it reported no usage at all.
    tokens: dict[str, Tokens] | None = None
    # The transcript's error text, else the stderr tail.
    error: str | None = None
    rate_signal: RateSignal | None = None
    # The credentials were rejected (401, invalid or expired token, reused refresh token).
    auth_error: bool = False
    # Epoch seconds when the harness gave a reset time.
    reset_at: int | None = None
    effort: dict[str, Any] = field(default_factory=dict)
    components: Components = field(default_factory=_unknown_components)
    harness_version: str | None = None


def events(data: bytes) -> Iterator[dict[str, Any]]:
    """JSON object lines; anything else, a line nested too deeply to parse included, is skipped."""
    for line in data.decode(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict):
            yield event


class Adapter(ABC):
    """One harness. Paths in ``login_paths``, ``session_paths`` and ``write_back_paths``
    are relative to the container user's home; ``container_path`` resolves them."""

    name: ClassVar[str]
    binary: ClassVar[str]
    login_paths: ClassVar[tuple[str, ...]]
    session_paths: ClassVar[tuple[str, ...]]
    # Whether ``parse`` reads RunFiles.session; when not, session files are stored but never read.
    parses_session: ClassVar[bool] = True
    write_back_paths: ClassVar[tuple[str, ...]] = ()
    # The home-relative config directory and the variable that relocates it.
    config_prefix: ClassVar[str]
    config_env: ClassVar[str]
    # The auth source a run reports when the entry provides this API-key variable; any other
    # route must report "none". None: the harness reports no auth source, so none is checked.
    api_key_source: ClassVar[str | None] = None

    def config_dir(self, home: str, image_env: Mapping[str, str]) -> str:
        return image_env.get(self.config_env) or str(PurePosixPath(home, self.config_prefix))

    def container_path(self, relative: str, probe: ProbeFacts) -> str:
        """The absolute container path of a home-relative path, following a config remap."""
        path = PurePosixPath(relative)
        prefix = PurePosixPath(self.config_prefix)
        if path.is_relative_to(prefix):
            return str(PurePosixPath(probe.config_dir, path.relative_to(prefix)))

        return str(PurePosixPath(probe.home, path))

    def version_command(self) -> list[str]:
        return [self.binary, "--version"]

    def place(self, entry: SetupSecrets, probe: ProbeFacts) -> Placement:
        files = tuple(
            PlacedFile(source=source, dest=self.container_path(dest, probe))
            for dest, source in sorted(entry.files.items())
        )
        write_back_dests = {self.container_path(path, probe) for path in self.write_back_paths}
        return Placement(
            env_names=tuple(sorted(entry.env)),
            files=files,
            write_back=tuple(placed for placed in files if placed.dest in write_back_dests),
        )

    @abstractmethod
    def command(self, model: str, effort: str) -> list[str]:
        """argv for one run; the prompt goes on stdin."""

    @abstractmethod
    def probe_paths(self, home: str, image_env: Mapping[str, str]) -> tuple[str, ...]:
        """Absolute image paths (files or directories) the probe copies out."""

    @abstractmethod
    def parse_probe(
        self, files: Mapping[str, bytes], home: str, image_env: Mapping[str, str]
    ) -> ProbeFacts:
        """Facts from the regular files found under ``probe_paths``, keyed by absolute path."""

    @abstractmethod
    def parse(self, files: RunFiles) -> ParseResult: ...


# The registry is built after Adapter is defined, since each adapter module imports it.
from kun.adapters.claude_code import ClaudeCode  # noqa: E402
from kun.adapters.codex import Codex  # noqa: E402

ADAPTERS: dict[str, Adapter] = {adapter.name: adapter for adapter in (ClaudeCode(), Codex())}
