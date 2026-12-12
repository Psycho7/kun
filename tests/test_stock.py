"""The bundled stock setup: Dockerfile, Claude settings.json, Codex config.toml."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tomllib

import pytest

from kun.runtime import ContainerSpec, DockerRuntime
from kun.setups import context_tar, resolve_setup

STOCK = Path(__file__).parents[1] / "src" / "kun" / "data" / "setups" / "stock"
DOCKERFILE = (STOCK / "Dockerfile").read_text()


def _arg(name: str) -> str:
    match = re.search(rf"^ARG {name}=(\S+)$", DOCKERFILE, re.MULTILINE)
    assert match, name
    return match.group(1)


def test_dockerfile_pins_the_base_by_digest():
    froms = re.findall(r"^FROM (\S+)", DOCKERFILE, re.MULTILINE)
    assert froms
    for image in froms:
        assert re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image), image


def test_dockerfile_installs_both_harnesses_at_latest_by_arg():
    assert _arg("CLAUDE_CODE_VERSION") == "latest"
    assert _arg("CODEX_VERSION") == "latest"
    assert "${CLAUDE_CODE_VERSION}" in DOCKERFILE
    assert "${CODEX_VERSION}" in DOCKERFILE


def test_dockerfile_runs_as_non_root_agent():
    users = re.findall(r"^USER (\S+)$", DOCKERFILE, re.MULTILINE)
    assert users[-1] == "agent"


def test_dockerfile_creates_agent_from_the_uid_and_gid_build_args():
    """Kun builds with --build-arg UID/GID set to the host user's, so bind mounts stay host-owned."""
    assert re.search(r"^ARG UID=\d+$", DOCKERFILE, re.MULTILINE)
    assert re.search(r"^ARG GID=\d+$", DOCKERFILE, re.MULTILINE)
    assert re.search(r'groupadd [^\n]*--gid "\$\{GID\}" agent', DOCKERFILE)
    assert re.search(r'useradd [^\n]*--uid "\$\{UID\}" --gid "\$\{GID\}"[^\n]* agent', DOCKERFILE)


def test_dockerfile_never_deletes_a_group_or_a_home():
    """A UID clash can be a system user whose home is a system dir (uid 8 `mail` has /var/mail),
    and a GID clash can be another user's primary group (65534 `nogroup` of `nobody`)."""
    assert "groupdel" not in DOCKERFILE
    assert not re.search(r"userdel[^\n]*(--remove|\s-r\b)", DOCKERFILE)


def test_settings_denies_the_web_and_tools_that_act_outside_the_container():
    settings = json.loads((STOCK / "settings.json").read_text())
    assert settings["permissions"]["deny"] == ["WebFetch", "WebSearch", "RemoteTrigger", "SendMessage"]
    assert set(settings["permissions"]) == {"deny"}


def test_settings_ports_the_claude_harness_table():
    settings = json.loads((STOCK / "settings.json").read_text())

    assert settings["disableClaudeAiConnectors"] is True
    assert settings["syncClaudeAiSkills"] is False
    assert settings["syncClaudeAiPlugins"] is False
    assert settings["env"] == {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_UPDATES": "1",
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1",
    }
    # Nothing that the gate treats as a stored login, and no MCP servers.
    assert "apiKeyHelper" not in settings
    assert "mcpServers" not in settings


def test_config_toml_ports_the_codex_harness_table():
    config = tomllib.loads((STOCK / "config.toml").read_text())

    assert config == {
        "web_search": "disabled",
        "check_for_update_on_startup": False,
        "agents": {"enabled": False},
        "features": {"apps": False, "plugins": False, "remote_plugin": False},
    }


def test_dockerfile_installs_settings_and_config_into_agent_home():
    assert re.search(r"^COPY .*settings\.json /home/agent/\.claude/settings\.json$", DOCKERFILE, re.MULTILINE)
    assert re.search(r"^COPY .*config\.toml /home/agent/\.codex/config\.toml$", DOCKERFILE, re.MULTILINE)


def test_dockerfile_creates_config_dirs_as_agent_before_copying_into_them():
    """Created as `agent` right after `USER agent`, so COPY never leaves a root-owned parent."""
    lines = [line.strip() for line in DOCKERFILE.splitlines()]
    user = lines.index("USER agent")
    mkdir = lines.index("RUN mkdir -p ~/.claude ~/.codex")
    copies = [index for index, line in enumerate(lines) if line.startswith("COPY ")]

    assert user < mkdir
    assert all(not line.startswith("USER ") for line in lines[user + 1 : mkdir])
    assert copies and mkdir < min(copies)


def test_stock_context_holds_only_its_files():
    names = sorted(path.name for path in STOCK.iterdir())
    assert names == ["Dockerfile", "config.toml", "settings.json"]


@pytest.mark.docker
def test_docker_stock_builds_with_latest_harnesses_and_tools(tmp_path):
    rt = DockerRuntime()
    setup = resolve_setup("stock", tmp_path / "setups")
    rt.build(setup.tag, context_tar(setup.context))

    script = (
        "id -un; claude --version; codex --version; id -u; id -g; "
        "for tool in python3 node go git rg jq; do command -v $tool >/dev/null || echo missing $tool; done"
    )
    cid = rt.create(ContainerSpec(image=setup.tag, argv=("sh", "-c", script), network="none"))
    try:
        result = rt.run(cid, b"", tmp_path / "out", tmp_path / "err", timeout_s=120)
    finally:
        rt.rm(cid)

    lines = (tmp_path / "out").read_text().splitlines()
    assert result.exit_code == 0, (tmp_path / "err").read_text()
    assert lines[0] == "agent"
    assert re.search(r"\d+\.\d+\.\d+", lines[1]), lines[1]
    assert re.search(r"\d+\.\d+\.\d+", lines[2]), lines[2]
    # DockerRuntime.build passes the host's uid and gid as build args.
    assert lines[3:5] == [str(os.getuid()), str(os.getgid())]
    assert not [line for line in lines if line.startswith("missing")]


@pytest.mark.docker
def test_docker_stock_builds_over_a_system_uid_and_a_shared_gid(tmp_path):
    """UID 8 is `mail` (home /var/mail); GID 65534 is `nogroup`, the primary group of `nobody`."""
    rt = DockerRuntime(uid=8, gid=65534)
    setup = resolve_setup("stock", tmp_path / "setups")
    tag = f"kun-test/stock-uid8:{setup.tag.rsplit(':', 1)[1]}"
    try:
        rt.build(tag, context_tar(setup.context))
        script = "id -un; id -u; id -g; test -d /var/mail && echo mail-kept; stat -c '%u:%g' /workspace"
        cid = rt.create(ContainerSpec(image=tag, entrypoint="sh", argv=("-c", script), network="none"))
        try:
            result = rt.run(cid, b"", tmp_path / "out", tmp_path / "err", timeout_s=120)
        finally:
            rt.rm(cid)
    finally:
        subprocess.run(["docker", "image", "rm", "-f", tag], capture_output=True, check=False)

    assert result.exit_code == 0, (tmp_path / "err").read_text()
    assert (tmp_path / "out").read_text().splitlines() == ["agent", "8", "65534", "mail-kept", "8:65534"]


@pytest.mark.docker
def test_docker_stock_login_shell_keeps_the_tools_on_path(tmp_path):
    """Codex runs every command through `bash -lc`, and Debian's /etc/profile resets PATH."""
    rt = DockerRuntime()
    setup = resolve_setup("stock", tmp_path / "setups")
    rt.build(setup.tag, context_tar(setup.context))
    script = "for tool in claude codex go; do command -v $tool >/dev/null || echo missing $tool; done"
    cid = rt.create(ContainerSpec(image=setup.tag, entrypoint="bash", argv=("-lc", script), network="none"))
    try:
        result = rt.run(cid, b"", tmp_path / "out", tmp_path / "err", timeout_s=120)
    finally:
        rt.rm(cid)

    assert result.exit_code == 0, (tmp_path / "err").read_text()
    assert (tmp_path / "out").read_text() == ""


@pytest.mark.docker
def test_docker_stock_config_dirs_belong_to_agent(tmp_path):
    rt = DockerRuntime()
    setup = resolve_setup("stock", tmp_path / "setups")
    rt.build(setup.tag, context_tar(setup.context))
    script = "stat -c '%U %n' ~/.claude ~/.codex ~/.claude/settings.json ~/.codex/config.toml"
    cid = rt.create(ContainerSpec(image=setup.tag, entrypoint="sh", argv=("-c", script), network="none"))
    try:
        result = rt.run(cid, b"", tmp_path / "out", tmp_path / "err", timeout_s=120)
    finally:
        rt.rm(cid)

    assert result.exit_code == 0, (tmp_path / "err").read_text()
    owners = [line.split(" ", 1)[0] for line in (tmp_path / "out").read_text().splitlines()]
    assert owners == ["agent"] * 4
