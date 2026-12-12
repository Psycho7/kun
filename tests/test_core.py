"""Shared primitives: the id rule, env names, StrictModel, DATE_SUFFIX and TOML loading."""

import re

from pydantic import TypeAdapter, ValidationError
import pytest

from kun.core import DATE_SUFFIX, EnvName, Id, InputError, StrictModel, json_object, load_toml


class _Item(StrictModel):
    id: Id
    text: str


def test_input_error_is_a_value_error():
    assert issubclass(InputError, ValueError)


@pytest.mark.parametrize("value", ["a", "core", "t1", "mitt-once", "glm-5.3", "A_b.c-d", "0x"])
def test_id_accepts_path_safe_names(value):
    assert TypeAdapter(Id).validate_python(value) == value


@pytest.mark.parametrize("value", ["", "../x", "..", ".hidden", "-x", "_x", "a/b", "a b", "a@b"])
def test_id_rejects_unsafe_names(value):
    with pytest.raises(ValidationError):
        TypeAdapter(Id).validate_python(value)


@pytest.mark.parametrize("value", ["K", "_K", "CLAUDE_CODE_X1", "url"])
def test_env_name_accepts_shell_names(value):
    assert TypeAdapter(EnvName).validate_python(value) == value


@pytest.mark.parametrize("value", ["", "1K", "K-1", "K.1", "K 1", "$K"])
def test_env_name_rejects_other_names(value):
    with pytest.raises(ValidationError):
        TypeAdapter(EnvName).validate_python(value)


def test_strict_model_forbids_extra_fields():
    with pytest.raises(ValidationError):
        _Item(id="core", text="Core", role="architect")


def test_strict_model_strips_strings():
    assert _Item(id="  core ", text="\n Core \n") == _Item(id="core", text="Core")


def test_strict_model_is_frozen():
    item = _Item(id="core", text="Core")
    with pytest.raises(ValidationError):
        item.text = "Other"


@pytest.mark.parametrize("model", ["a-model-20251001", "a-model-2025-10-01"])
def test_date_suffix_matches_both_date_forms(model):
    assert re.fullmatch(rf"a-model{DATE_SUFFIX}", model)


@pytest.mark.parametrize("model", ["a-model-202510", "a-model-2025-1001", "a-model-20251001-x"])
def test_date_suffix_rejects_other_forms(model):
    assert not re.fullmatch(rf"a-model{DATE_SUFFIX}", model)


def test_load_toml_returns_model(tmp_path):
    path = tmp_path / "item.toml"
    path.write_text('id = "core"\ntext = " Core "\n')

    assert load_toml(path, _Item) == _Item(id="core", text="Core")


@pytest.mark.parametrize(
    "text",
    [
        'id = "core"\ntext = "Core"\nrole = "architect"\n',
        'id = "../x"\ntext = "Core"\n',
        'id = "core"\n',
        'id = "core"\ntext = "Core"\n[[items',
    ],
    ids=["extra key", "bad id", "missing field", "malformed toml"],
)
def test_load_toml_bad_input_raises_input_error_naming_file(tmp_path, text):
    path = tmp_path / "item.toml"
    path.write_text(text)

    with pytest.raises(InputError, match=re.escape(str(path))):
        load_toml(path, _Item)


def test_load_toml_missing_file_raises_input_error_naming_file(tmp_path):
    path = tmp_path / "absent.toml"

    with pytest.raises(InputError, match=re.escape(str(path))):
        load_toml(path, _Item)


def test_load_toml_validation_message_names_field(tmp_path):
    path = tmp_path / "item.toml"
    path.write_text('id = "core"\n')

    with pytest.raises(InputError, match="text: Field required"):
        load_toml(path, _Item)


def test_json_object_of_deeply_nested_data_is_none():
    deep = b"[" * 100_000 + b"]" * 100_000

    assert json_object(deep) is None
