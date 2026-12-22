"""`kun setup build|list|new` and the exit codes in `kun --help`."""

from importlib import resources
from pathlib import Path

import pytest

from kun import cli
from kun.cli import main
from fake_runtime import FakeRuntime
from kun.runtime import RuntimeFailure
from kun.setups import STOCK, resolve_setup

USER_DOCKERFILE = b"FROM scratch\n"


class NoDocker(FakeRuntime):
    def inspect_image(self, ref):
        raise RuntimeFailure("cannot run docker: No such file or directory")

    def build(self, tag, context_tar, rebuild=False):
        raise RuntimeFailure("cannot run docker: No such file or directory")


@pytest.fixture
def config(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return tmp_path / "xdg" / "kun"


@pytest.fixture
def runtime(monkeypatch) -> FakeRuntime:
    fake = FakeRuntime()
    monkeypatch.setattr(cli, "_runtime", lambda: fake)
    return fake


def exit_code(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


def user_setup(config: Path, name: str) -> Path:
    context = config / "setups" / name
    context.mkdir(parents=True)
    (context / "Dockerfile").write_bytes(USER_DOCKERFILE)
    return context


def methods(runtime: FakeRuntime) -> list[str]:
    return [call.method for call in runtime.calls]


# --- setup build ----------------------------------------------------------------


def test_setup_build_builds_the_missing_tag_and_runs_nothing(config, runtime, capsys):
    tag = resolve_setup(STOCK, config / "setups").tag

    assert exit_code(["setup", "build", STOCK]) == 0

    builds = [call for call in runtime.calls if call.method == "build"]
    assert [(call.args["tag"], call.args["rebuild"]) for call in builds] == [(tag, False)]
    assert "create" not in methods(runtime)
    assert tag in capsys.readouterr().out


def test_setup_build_keeps_an_existing_tag(config, runtime):
    runtime.register_image(resolve_setup(STOCK, config / "setups").tag)

    assert exit_code(["setup", "build", STOCK]) == 0

    assert "build" not in methods(runtime)


def test_setup_build_rebuild_passes_no_cache_and_pull_and_runs_nothing(config, runtime):
    user_setup(config, "mine")
    tag = resolve_setup("mine", config / "setups").tag
    runtime.register_image(tag)

    assert exit_code(["setup", "build", "mine", "--rebuild"]) == 0

    builds = [call for call in runtime.calls if call.method == "build"]
    assert [(call.args["tag"], call.args["rebuild"]) for call in builds] == [(tag, True)]
    assert "create" not in methods(runtime)


def test_setup_build_of_an_unknown_setup_exits_2(config, runtime, capsys):
    assert exit_code(["setup", "build", "nope"]) == 2
    assert capsys.readouterr().err.startswith("kun: ")


def test_setup_build_without_docker_exits_2(config, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_runtime", NoDocker)

    assert exit_code(["setup", "build", STOCK]) == 2
    err = capsys.readouterr().err
    assert err.startswith("kun: ")
    assert "Traceback" not in err


# --- setup list -----------------------------------------------------------------


def test_setup_list_shows_digest16_and_local_tag_presence(config, runtime, capsys):
    user_setup(config, "mine")
    stock = resolve_setup(STOCK, config / "setups")
    mine = resolve_setup("mine", config / "setups")
    runtime.register_image(stock.tag)

    assert exit_code(["setup", "list"]) == 0

    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["mine", mine.digest[:16], "absent"] in rows
    assert [STOCK, stock.digest[:16], "present"] in rows


def test_setup_list_without_docker_says_unknown_and_exits_0(config, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_runtime", NoDocker)
    user_setup(config, "mine")

    assert exit_code(["setup", "list"]) == 0

    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert {row[0]: row[2] for row in rows if row[0] in {STOCK, "mine"}} == {
        STOCK: "unknown",
        "mine": "unknown",
    }


def test_setup_list_with_no_docker_binary_says_unknown(config, tmp_path, monkeypatch, capsys):
    # The default runtime is the docker CLI; with an empty PATH it cannot be found.
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    assert exit_code(["setup", "list"]) == 0

    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [row[2] for row in rows if row[0] == STOCK] == ["unknown"]


def test_setup_list_marks_malformed_setups_and_exits_2(config, runtime, capsys):
    user_setup(config, "mine")
    (config / "setups" / "Bad").mkdir()
    target = user_setup(config, "real")
    (config / "setups" / "linked").symlink_to(target)
    mine = resolve_setup("mine", config / "setups")

    assert exit_code(["setup", "list"]) == 2

    lines = capsys.readouterr().out.splitlines()
    rows = {line.split()[0]: line for line in lines}
    assert set(rows) == {STOCK, "mine", "real", "Bad", "linked"}
    assert rows["mine"].split() == ["mine", mine.digest[:16], "absent"]
    assert "error: " in rows["Bad"]
    assert "lowercase" in rows["Bad"]
    assert "error: " in rows["linked"]
    assert "symlink" in rows["linked"]
    assert "error" not in rows[STOCK]


# --- setup new ------------------------------------------------------------------


def stock_files() -> dict[str, bytes]:
    root = resources.files("kun") / "data" / "setups" / STOCK
    return {child.name: child.read_bytes() for child in root.iterdir() if child.is_file()}


def test_setup_new_copies_the_stock_context(config, capsys):
    assert exit_code(["setup", "new", "mine"]) == 0

    context = config / "setups" / "mine"
    assert {path.name: path.read_bytes() for path in context.iterdir()} == stock_files()
    assert resolve_setup("mine", config / "setups").digest == resolve_setup(STOCK, config / "setups").digest
    assert str(context) in capsys.readouterr().out


def test_setup_new_refuses_an_existing_name(config, capsys):
    context = user_setup(config, "mine")

    assert exit_code(["setup", "new", "mine"]) == 2

    assert capsys.readouterr().err.startswith("kun: ")
    assert [path.name for path in context.iterdir()] == ["Dockerfile"]
    assert (context / "Dockerfile").read_bytes() == USER_DOCKERFILE


def test_setup_new_refuses_stock(config, capsys):
    assert exit_code(["setup", "new", STOCK]) == 2

    assert capsys.readouterr().err.startswith("kun: ")
    assert not (config / "setups" / STOCK).exists()


@pytest.mark.parametrize("name", ["Mine", "mine-", "a/b", "a..b", ""])
def test_setup_new_refuses_a_bad_name(config, capsys, name):
    assert exit_code(["setup", "new", name]) == 2

    assert capsys.readouterr().err.startswith("kun: ")
    assert not (config / "setups").exists() or list((config / "setups").iterdir()) == []


# --- exit codes -----------------------------------------------------------------


def test_help_epilog_lists_each_exit_code(capsys):
    assert exit_code(["--help"]) == 0

    out = capsys.readouterr().out
    epilog = out[out.index("exit codes:"):].splitlines()[1:]
    codes = [line.split()[0] for line in epilog if line.strip()]
    assert codes == ["0", "1", "2", "128+n"]


def test_a_usage_error_exits_2(capsys):
    assert exit_code(["setup", "frobnicate"]) == 2
    assert exit_code(["nope"]) == 2


def test_setup_help_states_the_image_user_requirement(capsys):
    with pytest.raises(SystemExit):
        main(["setup", "--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert "host user's uid and gid" in out
