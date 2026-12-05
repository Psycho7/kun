"""Model catalog: each model id's family and list-price rates, and per-model USD."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import as_file, files
from pathlib import Path
import re
from typing import Annotated

from pydantic import Field, StringConstraints

from kun.core import DATE_SUFFIX, Id, InputError, StrictModel, load_toml

PRICED_TOKENS = ("input", "cached_input", "cache_write", "output")
TOKENS_PER_RATE_UNIT = 1_000_000

_TRAILING_DATE = re.compile(DATE_SUFFIX + "$")

# A model id as the CLI receives it, e.g. "glm-5.3[1m]", so not an Id.
ModelId = Annotated[str, StringConstraints(min_length=1)]


class Rates(StrictModel):
    """USD per 1M tokens; a missing rate blanks USD."""

    input: float | None = Field(default=None, ge=0)
    cached_input: float | None = Field(default=None, ge=0)
    cache_write: float | None = Field(default=None, ge=0)
    output: float | None = Field(default=None, ge=0)


class Model(StrictModel):
    family: Id
    rates: Rates | None = None


class Catalog(StrictModel):
    models: dict[ModelId, Model] = Field(default_factory=dict)
    prefixes: dict[ModelId, Id] = Field(default_factory=dict)

    def lookup(self, model: str) -> tuple[str, Rates | None]:
        """Family and rates for ``model``: the exact id, else the id without its date
        suffix, else the longest prefix (no rates)."""
        for candidate in (model, _TRAILING_DATE.sub("", model)):
            entry = self.models.get(candidate)
            if entry is not None:
                return entry.family, entry.rates

        matches = [prefix for prefix in self.prefixes if model.startswith(prefix)]
        if not matches:
            raise InputError(f"model {model!r} matches no catalog id or prefix")

        return self.prefixes[max(matches, key=len)], None

    def usd(self, usage: Mapping[str, Mapping[str, object]]) -> float | None:
        """List-price cost of one run's token counts keyed by model.

        Each model is priced at its own rates and the results are summed; any
        unknown model, missing rate or non-integer priced count gives None.
        """
        if not usage:
            return None

        total = 0.0
        for model, tokens in usage.items():
            cost = self._model_usd(model, tokens)
            if cost is None:
                return None
            total += cost

        return total

    def _model_usd(self, model: str, tokens: Mapping[str, object]) -> float | None:
        try:
            _, rates = self.lookup(model)
        except InputError:
            return None
        if rates is None:
            return None

        counts = [tokens.get(name) for name in PRICED_TOKENS]
        prices = [getattr(rates, name) for name in PRICED_TOKENS]
        # bool is an int subclass but never a token count.
        if not all(type(count) is int for count in counts):
            return None
        if any(price is None for price in prices):
            return None

        return sum(count * price for count, price in zip(counts, prices)) / TOKENS_PER_RATE_UNIT


def _shipped() -> Catalog:
    with as_file(files("kun").joinpath("data", "catalog.toml")) as path:
        return load_toml(path, Catalog)


def load_catalog(override_path: Path | None) -> Catalog:
    """The shipped catalog, with ``override_path`` merged over it by model id and prefix."""
    catalog = _shipped()
    if override_path is None:
        return catalog

    override = load_toml(override_path, Catalog)
    return Catalog(
        models={**catalog.models, **override.models},
        prefixes={**catalog.prefixes, **override.prefixes},
    )
