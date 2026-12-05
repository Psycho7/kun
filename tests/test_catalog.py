"""Model catalog: shipped data, lookup, user override and per-model USD."""

import pytest

from kun.catalog import Rates, load_catalog
from kun.core import InputError

EXPECTED_RATES = {
    "claude-fable-5-1": ("anthropic", (10.00, 0.25, 20.00, 50.00)),
    "gpt-6-astra": ("openai", (10.00, 1.00, 12.50, 50.00)),
    "claude-opus-5-5": ("anthropic", (4.00, 0.20, 8.00, 20.00)),
    "claude-sonnet-5-5": ("anthropic", (2.00, 0.20, 4.00, 10.00)),
    "gpt-6.1-sol": ("openai", (2.00, 0.10, 2.50, 10.00)),
    "gpt-6-luna": ("openai", (0.10, 0.01, 0.125, 0.50)),
    "glm-5.3[1m]": ("zhipu", (1.40, 0.26, 0.0, 4.40)),
    "glm-5.3-flash[1m]": ("zhipu", (0.15, 0.03, 0.0, 0.50)),
}


def _tokens(input=0, cached_input=0, cache_write=0, output=0):
    return {
        "input": input,
        "cached_input": cached_input,
        "cache_write": cache_write,
        "output": output,
    }


def _write(tmp_path, text):
    path = tmp_path / "catalog.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize("model", sorted(EXPECTED_RATES))
def test_shipped_catalog_has_expected_rates(model):
    family, (input, cached_input, cache_write, output) = EXPECTED_RATES[model]

    assert load_catalog(None).lookup(model) == (
        family,
        Rates(input=input, cached_input=cached_input, cache_write=cache_write, output=output),
    )


@pytest.mark.parametrize(
    ("model", "family"),
    [("claude-haiku-9", "anthropic"), ("gpt-9-nova", "openai"), ("glm-9", "zhipu")],
)
def test_shipped_prefixes_infer_family_without_rates(model, family):
    assert load_catalog(None).lookup(model) == (family, None)


def test_exact_id_beats_prefix(tmp_path):
    override = _write(
        tmp_path,
        """
[prefixes]
"claude-opus-5-5" = "someone-else"
""",
    )

    family, rates = load_catalog(override).lookup("claude-opus-5-5")

    assert family == "anthropic"
    assert rates is not None


def test_longest_prefix_wins(tmp_path):
    override = _write(
        tmp_path,
        """
[prefixes]
"glm-5.3-flash" = "flash-lab"
""",
    )
    catalog = load_catalog(override)

    assert catalog.lookup("glm-5.3-flash-new") == ("flash-lab", None)
    assert catalog.lookup("glm-5.3-other") == ("zhipu", None)


@pytest.mark.parametrize("model", ["claude-opus-5-5-20261001", "claude-opus-5-5-2026-10-01"])
def test_dated_id_gets_the_bare_entrys_rates(model):
    catalog = load_catalog(None)

    assert catalog.lookup(model) == catalog.lookup("claude-opus-5-5")


def test_date_suffix_is_stripped_only_at_the_end():
    assert load_catalog(None).lookup("claude-opus-5-5-20261001-beta") == ("anthropic", None)


def test_exact_id_beats_stripped_id(tmp_path):
    override = _write(
        tmp_path,
        """
[models."claude-opus-5-5-20261001"]
family = "dated-lab"
rates = { input = 1.0, cached_input = 1.0, cache_write = 1.0, output = 1.0 }
""",
    )

    assert load_catalog(override).lookup("claude-opus-5-5-20261001") == (
        "dated-lab",
        Rates(input=1.0, cached_input=1.0, cache_write=1.0, output=1.0),
    )


def test_stripped_id_beats_longest_prefix(tmp_path):
    override = _write(
        tmp_path,
        """
[prefixes]
"claude-opus-5-5-2026" = "prefix-lab"
""",
    )

    family, rates = load_catalog(override).lookup("claude-opus-5-5-20261001")

    assert family == "anthropic"
    assert rates is not None


def test_dated_id_is_priced():
    usage = {"claude-opus-5-5-20261001": _tokens(input=1_000_000, output=100_000)}

    assert load_catalog(None).usd(usage) == pytest.approx(4.00 + 0.1 * 20.00)


def test_no_match_is_an_input_error():
    with pytest.raises(InputError, match="mystery-1"):
        load_catalog(None).lookup("mystery-1")


def test_override_corrects_a_shipped_rate(tmp_path):
    override = _write(
        tmp_path,
        """
[models."gpt-6-luna"]
family = "openai"
rates = { input = 0.20, cached_input = 0.02, cache_write = 0.25, output = 1.00 }

[models."new-model"]
family = "newlab"

[prefixes]
"glm-" = "zai"
""",
    )
    catalog = load_catalog(override)

    assert catalog.lookup("gpt-6-luna") == (
        "openai",
        Rates(input=0.20, cached_input=0.02, cache_write=0.25, output=1.00),
    )
    assert catalog.lookup("new-model") == ("newlab", None)
    assert catalog.lookup("glm-9") == ("zai", None)
    # Entries the override does not name are kept.
    assert catalog.lookup("gpt-6.1-sol")[1] == Rates(
        input=2.00, cached_input=0.10, cache_write=2.50, output=10.00
    )
    assert catalog.lookup("claude-x") == ("anthropic", None)


@pytest.mark.parametrize(
    "text",
    [
        '[models."m"]\nfamily = "f"\nextra = 1\n',
        '[models."m"]\nfamily = "f"\nrates = { input = -1 }\n',
        '[models."m"]\nrates = { input = 1 }\n',
        '[models."m"]\nfamily = "../x"\n',
        "[prefixes]\n\"p-\" = \"../x\"\n",
        "unknown = 1\n",
        "not toml [",
    ],
)
def test_invalid_override_is_an_input_error(tmp_path, text):
    with pytest.raises(InputError):
        load_catalog(_write(tmp_path, text))


def test_two_model_run_is_priced_per_model_and_summed():
    usage = {
        "claude-opus-5-5": _tokens(input=1_000_000, output=100_000),
        "glm-5.3-flash[1m]": _tokens(input=2_000_000, cached_input=1_000_000, output=1_000_000),
    }

    # opus: 4.00 + 0.1 * 20.00; flash: 2 * 0.15 + 0.03 + 0.50
    assert load_catalog(None).usd(usage) == pytest.approx(6.00 + 0.83)


def test_missing_rate_blanks_usd(tmp_path):
    override = _write(
        tmp_path,
        """
[models."partial"]
family = "anthropic"
rates = { input = 1.0, cached_input = 1.0, output = 1.0 }
""",
    )
    catalog = load_catalog(override)

    assert catalog.usd({"partial": _tokens(input=1)}) is None
    assert catalog.usd({"claude-opus-5-5": _tokens(input=1), "claude-new": _tokens(input=1)}) is None
    assert catalog.usd({"claude-opus-5-5": _tokens(input=1), "mystery-1": _tokens(input=1)}) is None


@pytest.mark.parametrize(
    "tokens",
    [
        {"input": 1, "cached_input": 0, "cache_write": 0},
        {"input": 1, "cached_input": 0, "cache_write": 0, "output": None},
    ],
)
def test_missing_priced_count_blanks_usd(tokens):
    usage = {"claude-opus-5-5": _tokens(input=1), "gpt-6-luna": tokens}

    assert load_catalog(None).usd(usage) is None


def test_empty_usage_has_no_usd():
    assert load_catalog(None).usd({}) is None


def test_shipped_catalog_is_package_data():
    from importlib.resources import files

    assert files("kun").joinpath("data", "catalog.toml").is_file()
