"""Refuse an image whose own login file or variables could route a run's auth.

``check_image`` runs on probe facts before anything is placed; ``check_auth_source`` runs on
each parsed run. Both are pure and return a failure or None. Reasons name paths and variables,
never values.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass

from kun.adapters import Adapter, ParseResult, ProbeFacts
from kun.classify import STORED_LOGIN

# The init-event apiKeySource a run must report is NO_AUTH_SOURCE, unless the entry provides
# the adapter's ``api_key_source`` variable; then it is that variable's name.
NO_AUTH_SOURCE = "none"


@dataclass(frozen=True)
class GateFailure:
    reason: str
    failure_class: str = STORED_LOGIN


def check_image(facts: ProbeFacts, image_env: Mapping[str, str], entry_vars: Set[str]) -> GateFailure | None:
    """``stored_login`` when the image holds a login file, has settings Kun cannot read, or sets
    (in ``Env`` or a settings ``env`` block) a variable the credentials entry provides."""
    if facts.login_files:
        return GateFailure(f"login file in image: {', '.join(facts.login_files)}")
    if facts.unreadable:
        return GateFailure(f"unreadable settings in image: {', '.join(facts.unreadable)}")

    blocked = (set(image_env) | facts.env_names) & set(entry_vars)
    if blocked:
        return GateFailure(f"image sets entry variables: {', '.join(sorted(blocked))}")

    return None


def check_auth_source(
    adapter: Adapter, result: ParseResult, entry_vars: Set[str] = frozenset()
) -> GateFailure | None:
    """``stored_login`` when a run reports an auth source other than its route's, or an init
    event without one. ``entry_vars`` are the variables the credentials entry provides."""
    api_key = adapter.api_key_source
    if api_key is None or not result.auth_event:
        return None

    expected = api_key if api_key in entry_vars else NO_AUTH_SOURCE
    if result.auth_source is None:
        return GateFailure(f"init event reported no apiKeySource; expected {expected!r}")
    if result.auth_source != expected:
        return GateFailure(f"unexpected apiKeySource {result.auth_source!r}; expected {expected!r}")

    return None
