"""Probe runner: host-side file reads, the version container, caching and failure mapping."""

import json

import pytest

from kun.adapters.claude_code import ClaudeCode
from kun.adapters.codex import Codex
from fake_runtime import FakeRuntime, HarnessCall
from kun.probe import PROBE_SCRIPT, ProbeError, Prober

HOME = "/home/agent"
IMAGE = "kun-setup/stock:0123456789abcdef"
CLAUDE_VERSION = "2.1.287 (Claude Code)"
COMMAND_NOT_FOUND = 127
HOST_UID, HOST_GID = 4242, 4343


def version_harness(uid=HOST_UID, gid=HOST_GID, home=HOME, version=CLAUDE_VERSION, exit_code=0, stderr=b""):
    def harness(call: HarnessCall) -> int:
        call.stdout.write(f"{uid}\n{gid}\n{home}\n".encode())
        if exit_code == 0:
            call.stdout.write(f"{version}\n".encode())
        call.stderr.write(stderr)
        return exit_code

    return harness


def make_runtime(files=None, env=None, **harness_args) -> FakeRuntime:
    runtime = FakeRuntime()
    runtime.register_image(
        IMAGE, id="sha256:img1", env=env or {"PATH": "/usr/bin"}, user="agent",
        files=files or {}, harness=version_harness(**harness_args),
    )
    return runtime


def prober(runtime: FakeRuntime, **kwargs) -> Prober:
    return Prober(runtime, host_uid=HOST_UID, host_gid=HOST_GID, **kwargs)


def creates(runtime: FakeRuntime):
    return [call.args["spec"] for call in runtime.calls if call.method == "create"]


def test_probe_reports_user_home_and_version():
    result = prober(make_runtime()).probe(IMAGE, ClaudeCode())

    assert (result.image_id, result.uid, result.gid, result.home) == ("sha256:img1", HOST_UID, HOST_GID, HOME)
    assert result.harness_version == CLAUDE_VERSION
    assert result.image_env == {"PATH": "/usr/bin"}


def test_version_container_has_no_network_and_no_credentials():
    runtime = make_runtime()
    prober(runtime, labels={"kun.results": "/r"}).probe(IMAGE, ClaudeCode())

    run_cids = [call.args["cid"] for call in runtime.calls if call.method == "run"]
    assert len(run_cids) == 1
    specs = creates(runtime)
    assert len(specs) == 2
    for spec in specs:
        assert spec.network == "none"
        assert dict(spec.env) == {}
        assert spec.labels == {"kun.results": "/r", "kun.role": "probe"}
        assert spec.user is None
    version_spec = specs[0]
    # The entrypoint is set, so an image ENTRYPOINT never wraps the probe.
    assert version_spec.entrypoint == "/bin/sh"
    assert version_spec.argv == ("-c", PROBE_SCRIPT, "sh", "claude", "--version")
    assert specs[1].entrypoint == "/bin/sh"


def test_files_are_read_host_side_without_starting():
    settings = json.dumps({"env": {"DISABLE_AUTOUPDATER": "1"}}).encode()
    runtime = make_runtime(files={f"{HOME}/.claude/settings.json": settings})
    adapter = ClaudeCode()
    result = prober(runtime).probe(IMAGE, adapter)

    run_cid = next(call.args["cid"] for call in runtime.calls if call.method == "run")
    copied = [call for call in runtime.calls if call.method == "copy_out"]
    file_cids = {call.args["cid"] for call in copied}
    assert len(file_cids) == 1 and run_cid not in file_cids
    file_cid = file_cids.pop()
    assert not [
        call for call in runtime.calls
        if call.method in ("start", "run") and call.args["cid"] == file_cid
    ]
    assert [call.args["path"] for call in copied] == list(adapter.probe_paths(HOME, {"PATH": "/usr/bin"}))
    assert "DISABLE_AUTOUPDATER" in result.facts.env_names
    assert result.facts.login_files == ()
    assert result.facts.unreadable == ()


@pytest.mark.parametrize(("adapter", "env", "paths"), [
    (ClaudeCode(), {}, [f"{HOME}/.claude/.credentials.json", f"{HOME}/.claude/settings.json"]),
    (ClaudeCode(), {"CLAUDE_CONFIG_DIR": "/cfg"}, ["/cfg/.credentials.json", "/cfg/settings.json"]),
    (Codex(), {}, [f"{HOME}/.codex/auth.json"]),
    (Codex(), {"CODEX_HOME": "/ch"}, ["/ch/auth.json"]),
])
def test_probe_copies_only_the_login_and_settings_files(adapter, env, paths):
    runtime = make_runtime(env={"PATH": "/usr/bin", **env})
    prober(runtime).probe(IMAGE, adapter)

    assert [call.args["path"] for call in runtime.calls if call.method == "copy_out"] == paths


def test_probe_removes_its_containers():
    runtime = make_runtime()
    prober(runtime).probe(IMAGE, ClaudeCode())

    removed = {call.args["cid"] for call in runtime.calls if call.method == "rm"}
    assert len(removed) == 2
    assert runtime.list({"kun.role": "probe"}) == []


def test_second_probe_of_same_image_id_creates_no_container():
    runtime = make_runtime()
    probe = prober(runtime)
    first = probe.probe(IMAGE, ClaudeCode())
    count = len(creates(runtime))

    second = probe.probe("sha256:img1", ClaudeCode())

    assert second == first
    assert len(creates(runtime)) == count


def test_cache_is_per_adapter():
    runtime = make_runtime()
    probe = prober(runtime)
    probe.probe(IMAGE, ClaudeCode())
    probe.probe(IMAGE, Codex())

    assert len(creates(runtime)) == 4


def test_version_command_not_found_is_harness_missing():
    runtime = make_runtime(exit_code=COMMAND_NOT_FOUND, stderr=b"sh: exec: claude: not found\n")
    with pytest.raises(ProbeError) as raised:
        prober(runtime).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "harness_missing"
    assert runtime.list({"kun.role": "probe"}) == []


def test_other_version_failure_is_harness_version():
    runtime = make_runtime(exit_code=1, stderr=b"boom\n")
    with pytest.raises(ProbeError) as raised:
        prober(runtime).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "harness_version"
    assert "boom" in str(raised.value)
    assert runtime.list({"kun.role": "probe"}) == []


def test_empty_version_output_is_harness_version():
    runtime = make_runtime(version="")
    with pytest.raises(ProbeError) as raised:
        prober(runtime).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "harness_version"


def test_version_timeout_is_harness_version():
    runtime = FakeRuntime()

    def hang(call: HarnessCall) -> int:
        call.stopped.wait()
        return 0

    runtime.register_image(IMAGE, id="sha256:img1", harness=hang)
    with pytest.raises(ProbeError) as raised:
        prober(runtime, timeout_s=0.05).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "harness_version"
    assert runtime.list({"kun.role": "probe"}) == []


def test_failure_is_cached():
    runtime = make_runtime(exit_code=COMMAND_NOT_FOUND)
    probe = prober(runtime)
    with pytest.raises(ProbeError):
        probe.probe(IMAGE, ClaudeCode())
    count = len(creates(runtime))

    with pytest.raises(ProbeError) as raised:
        probe.probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "harness_missing"
    assert len(creates(runtime)) == count


def test_root_user_is_refused():
    runtime = make_runtime(uid=0, gid=0, home="/root")
    with pytest.raises(ProbeError) as raised:
        prober(runtime).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "environment"
    assert "root" in str(raised.value)


@pytest.mark.parametrize(("uid", "gid"), [(HOST_UID + 1, HOST_GID), (HOST_UID, HOST_GID + 1)])
def test_image_user_other_than_the_host_user_is_refused(uid, gid):
    runtime = make_runtime(uid=uid, gid=gid)
    with pytest.raises(ProbeError) as raised:
        prober(runtime).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "environment"
    assert f"{uid}:{gid}" in str(raised.value)
    assert f"{HOST_UID}:{HOST_GID}" in str(raised.value)


def test_host_ids_default_to_the_current_process(monkeypatch):
    monkeypatch.setattr("os.getuid", lambda: 5151)
    monkeypatch.setattr("os.getgid", lambda: 5252)

    result = Prober(make_runtime(uid=5151, gid=5252)).probe(IMAGE, ClaudeCode())

    assert (result.uid, result.gid) == (5151, 5252)


def test_oversize_probe_file_is_environment_not_transport():
    """A probe path past the copy limit fails closed as the image's problem, not Docker's."""
    from kun.runtime import MEMORY_COPY_LIMIT

    big = b"x" * (MEMORY_COPY_LIMIT + 1)
    runtime = make_runtime(files={f"{HOME}/.claude/settings.json": big})

    with pytest.raises(ProbeError) as raised:
        prober(runtime).probe(IMAGE, ClaudeCode())

    assert raised.value.failure_class == "environment"
    assert "settings.json" in str(raised.value)
    # A probe copy is held in memory, so it is bounded by the in-memory copy limit.
    assert all(call.args["limit"] == MEMORY_COPY_LIMIT for call in runtime.calls if call.method == "copy_out")
