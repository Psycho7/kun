"""DockerRuntime: golden argv and env tests against a recording subprocess runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time

import pytest

from kun import runtime as kun_runtime

from kun.runtime import subprocess_runner
from kun.runtime import (
    BUILD_TIMEOUT_S,
    COPY_TIMEOUT_S,
    DEFAULT_TIMEOUT_S,
    MEMORY_COPY_LIMIT,
    STOP_GRACE_S,
    BuildError,
    Cancelled,
    Completed,
    ContainerSpec,
    ContainerState,
    CopyOutTooLarge,
    DockerRuntime,
    ImageInfo,
    Limits,
    Mount,
    NoSuchContainer,
    NoSuchImage,
    NoSuchPath,
    RunResult,
    RuntimeFailure,
)

CID = "c" * 64
GUARD = "g" * 64
SECRET = "sk-ant-very-secret-value"
HOST_ENV = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/home/me",
    "DOCKER_HOST": "unix:///run/docker.sock",
    "DOCKER_CONFIG": "/home/me/.docker",
    "XDG_RUNTIME_DIR": "/run/user/1000",
    "ANTHROPIC_API_KEY": "host-key-must-not-leak",
    "UNRELATED": "nope",
}
LABELS = {"kun.results": "/abs/results", "kun.run": "run-1", "kun.role": "agent"}
HOST_UID, HOST_GID = 1234, 5678
RUN_DIR = Path("/abs/results/runs/run-1")
MOUNTS = (
    Mount(RUN_DIR / "workspace", "/workspace"),
    Mount(RUN_DIR / "output", "/kun/output"),
    Mount(RUN_DIR / "input", "/kun/input", read_only=True),
    Mount(RUN_DIR / "session" / "projects", "/home/agent/.claude/projects"),
)


@dataclass
class Call:
    argv: list[str]
    env: dict[str, str]
    stdin: bytes | None
    stdout: Path | None
    stderr: Path | None
    timeout: float | None
    stdout_limit: int | None = None
    cancel: threading.Event | None = None


Responder = Callable[[list[str]], Completed]


class RecordingRunner:
    """Records every call; answers from a responder keyed on the docker subcommand."""

    def __init__(self, responder: Responder | None = None) -> None:
        self.calls: list[Call] = []
        self.responder = responder or (lambda argv: Completed(0, b"", b""))

    def __call__(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        stdin: bytes | None = None,
        stdout: Path | None = None,
        stderr: Path | None = None,
        timeout: float | None = None,
        stdout_limit: int | None = None,
        cancel: threading.Event | None = None,
    ) -> Completed:
        call = Call(list(argv), dict(env), stdin, stdout, stderr, timeout, stdout_limit, cancel)
        self.calls.append(call)
        result = self.responder(call.argv)
        if stdout_limit is not None and len(result.stdout) > stdout_limit:
            result = Completed(-9, result.stdout[:stdout_limit], result.stderr, overflow=True)
        if stdout is not None:
            stdout.write_bytes(result.stdout)
            result = Completed(result.returncode, b"", result.stderr, overflow=result.overflow)
        return result


def runtime(responder: Responder | None = None) -> tuple[DockerRuntime, RecordingRunner]:
    runner = RecordingRunner(responder)
    return DockerRuntime(runner=runner, host_env=HOST_ENV, uid=HOST_UID, gid=HOST_GID), runner


def agent_spec(env: Mapping[str, str] | None = None) -> ContainerSpec:
    return ContainerSpec(
        image="kun-setup/stock:0123456789abcdef",
        argv=("claude", "-p", "--output-format", "stream-json"),
        user="1000:1000",
        env={"ANTHROPIC_API_KEY": SECRET} if env is None else env,
        limits=Limits(memory="4g", cpus=2, pids=2048),
        labels=LABELS,
        network=f"container:{GUARD}",
        mounts=MOUNTS,
    )


def create_responder(argv: list[str]) -> Completed:
    return Completed(0, f"{CID}\n".encode(), b"")


# --- create -----------------------------------------------------------------


def test_agent_create_golden_argv():
    rt, runner = runtime(create_responder)

    assert rt.create(agent_spec()) == CID

    assert runner.calls[0].argv == [
        "docker", "create",
        "-i", "--init",
        "--user", "1000:1000",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", "4g", "--memory-swap", "4g",
        "--cpus", "2",
        "--pids-limit", "2048",
        "--label", "kun.results=/abs/results",
        "--label", "kun.run=run-1",
        "--label", "kun.role=agent",
        "--network", f"container:{GUARD}",
        "--mount", f"type=bind,source={RUN_DIR}/workspace,target=/workspace",
        "--mount", f"type=bind,source={RUN_DIR}/output,target=/kun/output",
        "--mount", f"type=bind,source={RUN_DIR}/input,target=/kun/input,readonly",
        "--mount", f"type=bind,source={RUN_DIR}/session/projects,target=/home/agent/.claude/projects",
        "--env", "ANTHROPIC_API_KEY",
        "kun-setup/stock:0123456789abcdef",
        "claude", "-p", "--output-format", "stream-json",
    ]  # fmt: skip


def test_agent_create_has_exactly_the_runs_mounts_and_no_privileges_or_socket():
    rt, runner = runtime(create_responder)

    rt.create(agent_spec())

    argv = runner.calls[0].argv
    mounts = [argv[index + 1] for index, arg in enumerate(argv) if arg == "--mount"]
    assert len(mounts) == len(MOUNTS)
    assert all(mount.startswith(f"type=bind,source={RUN_DIR}/") for mount in mounts)
    assert [mount.endswith(",readonly") for mount in mounts] == [False, False, True, False]
    for banned in ("-v", "--volume", "--privileged", "--volumes-from", "--cap-add"):
        assert banned not in argv
    assert not any("docker.sock" in arg for arg in argv)
    assert not any(arg.startswith(("--volume=", "--mount=", "-v=")) for arg in argv)


def test_a_mount_source_with_a_comma_is_quoted():
    rt, runner = runtime(create_responder)

    rt.create(ContainerSpec(image="img", mounts=(Mount(Path("/r/a,b"), "/workspace"),)))

    argv = runner.calls[0].argv
    assert argv[argv.index("--mount") + 1] == 'type=bind,"source=/r/a,b",target=/workspace'


def test_create_env_passes_names_only_and_values_through_cli_env():
    rt, runner = runtime(create_responder)

    rt.create(agent_spec({"ANTHROPIC_API_KEY": SECRET, "KUN_NOTE": "plain"}))

    call = runner.calls[0]
    env_args = [call.argv[i + 1] for i, arg in enumerate(call.argv) if arg == "--env"]
    assert env_args == ["ANTHROPIC_API_KEY", "KUN_NOTE"]
    assert not any("=" in name for name in env_args)
    assert call.env["ANTHROPIC_API_KEY"] == SECRET
    assert call.env["KUN_NOTE"] == "plain"
    assert not any(arg.startswith(("-e", "--env=")) for arg in call.argv)


def test_guard_create_uses_default_bridge_net_admin_and_dns():
    rt, runner = runtime(create_responder)
    spec = ContainerSpec(
        image="kun-guard:0123456789abcdef",
        argv=("sleep", "infinity"),
        labels={**LABELS, "kun.role": "guard"},
        cap_add=("NET_ADMIN",),
        dns=("1.1.1.1", "8.8.8.8"),
        interactive=False,
    )

    rt.create(spec)

    assert runner.calls[0].argv == [
        "docker", "create",
        "--init",
        "--cap-drop", "ALL",
        "--cap-add", "NET_ADMIN",
        "--security-opt", "no-new-privileges",
        "--label", "kun.results=/abs/results",
        "--label", "kun.run=run-1",
        "--label", "kun.role=guard",
        "--dns", "1.1.1.1",
        "--dns", "8.8.8.8",
        "kun-guard:0123456789abcdef",
        "sleep", "infinity",
    ]  # fmt: skip


def test_probe_create_network_none():
    rt, runner = runtime(create_responder)

    rt.create(ContainerSpec(image="img", argv=("claude", "--version"), network="none"))

    argv = runner.calls[0].argv
    assert argv[argv.index("--network") + 1] == "none"


@pytest.mark.parametrize("name", ["PATH", "HOME", "DOCKER_HOST", "DOCKER_ANYTHING", "XDG_RUNTIME_DIR"])
def test_create_rejects_env_names_the_docker_cli_needs(name):
    rt, runner = runtime(create_responder)

    with pytest.raises(ValueError, match=name):
        rt.create(agent_spec({name: "x"}))
    assert runner.calls == []


def test_create_missing_image_raises_no_such_image():
    def responder(argv):
        return Completed(125, b"", b"Unable to find image 'img:latest' locally\n")

    rt, _ = runtime(responder)

    with pytest.raises(NoSuchImage):
        rt.create(agent_spec())


def test_spec_repr_hides_env_values():
    assert SECRET not in repr(agent_spec())


# --- secrets across the whole lifecycle -------------------------------------


def lifecycle_responder(argv: list[str]) -> Completed:
    sub = argv[1:3]
    if sub[0] == "create":
        return Completed(0, f"{CID}\n".encode(), b"")
    if sub == ["image", "inspect"]:
        return Completed(0, json.dumps([{"Id": "sha256:abc", "Config": {"Env": [], "User": "agent"}}]).encode(), b"")
    if sub[0] == "inspect":
        return Completed(0, json.dumps({"Status": "exited", "ExitCode": 0, "OOMKilled": False}).encode(), b"")
    if sub[0] == "ps":
        return Completed(0, f"{CID}\n".encode(), b"")
    return Completed(0, b"", b"")


def test_no_secret_value_in_any_argv_and_only_in_create_env(tmp_path):
    rt, runner = runtime(lifecycle_responder)

    rt.build("kun-setup/stock:0123456789abcdef", b"context")
    rt.inspect_image("kun-setup/stock:0123456789abcdef")
    cid = rt.create(agent_spec())
    rt.copy_in(cid, b"tar")
    rt.copy_path_in(cid, tmp_path / ".claude", "/home/agent")
    rt.start(cid)
    rt.run(cid, b"prompt", tmp_path / "out", tmp_path / "err", timeout_s=5)
    rt.state(cid)
    rt.stop(cid)
    rt.copy_out(cid, "/kun/output")
    rt.list(LABELS)
    rt.rm(cid)

    assert len(runner.calls) == 12
    for call in runner.calls:
        assert not any(SECRET in arg for arg in call.argv)
        assert "host-key-must-not-leak" not in call.env.values()
    with_secret = [call.argv[1] for call in runner.calls if SECRET in call.env.values()]
    assert with_secret == ["create"]


def test_cli_env_is_minimal():
    rt, runner = runtime()

    rt.start(CID)

    assert runner.calls[0].env == {
        "PATH": "/usr/bin:/bin",
        "HOME": "/home/me",
        "DOCKER_HOST": "unix:///run/docker.sock",
        "DOCKER_CONFIG": "/home/me/.docker",
        "XDG_RUNTIME_DIR": "/run/user/1000",
    }


# --- build and inspect ------------------------------------------------------


def test_build_argv_and_context_on_stdin():
    rt, runner = runtime(lambda argv: Completed(0, b"out", b"progress"))

    log = rt.build("kun-setup/x:0123456789abcdef", b"context-tar")

    call = runner.calls[0]
    assert call.argv == [
        "docker", "build",
        "--build-arg", f"UID={HOST_UID}", "--build-arg", f"GID={HOST_GID}",
        "-t", "kun-setup/x:0123456789abcdef", "-",
    ]  # fmt: skip
    assert call.stdin == b"context-tar"
    assert "progress" in log and "out" in log


def test_rebuild_adds_no_cache_and_pull():
    rt, runner = runtime()

    rt.build("t:1", b"c", rebuild=True)

    assert runner.calls[0].argv == [
        "docker", "build", "--no-cache", "--pull",
        "--build-arg", f"UID={HOST_UID}", "--build-arg", f"GID={HOST_GID}",
        "-t", "t:1", "-",
    ]  # fmt: skip


def test_build_args_default_to_the_host_user_and_leave_the_context_alone():
    runner = RecordingRunner()
    rt = DockerRuntime(runner=runner, host_env=HOST_ENV)
    other = DockerRuntime(runner=runner, host_env=HOST_ENV, uid=4321, gid=8765)

    rt.build("t:1", b"context")
    other.build("t:1", b"context")

    first, second = runner.calls
    assert first.argv[2:6] == ["--build-arg", f"UID={os.getuid()}", "--build-arg", f"GID={os.getgid()}"]
    assert second.argv[2:6] == ["--build-arg", "UID=4321", "--build-arg", "GID=8765"]
    assert first.stdin == second.stdin == b"context"


def test_build_failure_raises_with_log():
    rt, _ = runtime(lambda argv: Completed(1, b"", b"step 3 failed"))

    with pytest.raises(BuildError) as info:
        rt.build("t:1", b"c")
    assert "step 3 failed" in info.value.log


def test_inspect_image_parses_id_and_env():
    payload = [{"Id": "sha256:abc", "Config": {"Env": ["PATH=/bin", "A=b=c"], "User": "agent"}}]
    rt, runner = runtime(lambda argv: Completed(0, json.dumps(payload).encode(), b""))

    info = rt.inspect_image("img")

    assert runner.calls[0].argv == ["docker", "image", "inspect", "img"]
    assert info == ImageInfo(id="sha256:abc", env={"PATH": "/bin", "A": "b=c"})


def test_inspect_image_null_env():
    payload = [{"Id": "sha256:abc", "Config": {"Env": None, "User": ""}}]
    rt, _ = runtime(lambda argv: Completed(0, json.dumps(payload).encode(), b""))

    assert rt.inspect_image("img") == ImageInfo(id="sha256:abc", env={})


def test_inspect_missing_image():
    rt, _ = runtime(lambda argv: Completed(1, b"[]\n", b"Error: No such image: img\n"))

    with pytest.raises(NoSuchImage):
        rt.inspect_image("img")


# --- copy -------------------------------------------------------------------


def test_copy_in_argv_and_stdin():
    rt, runner = runtime()

    rt.copy_in(CID, b"tarbytes")
    rt.copy_in(CID, b"more", dest="/kun/input")

    assert runner.calls[0].argv == ["docker", "cp", "-a", "-", f"{CID}:/"]
    assert runner.calls[0].stdin == b"tarbytes"
    assert runner.calls[1].argv == ["docker", "cp", "-a", "-", f"{CID}:/kun/input"]


def test_copy_path_in_argv_keeps_owners_in_archive_mode(tmp_path):
    rt, runner = runtime()

    rt.copy_path_in(CID, tmp_path / ".claude", "/home/agent")

    call = runner.calls[0]
    assert call.argv == ["docker", "cp", "-a", str(tmp_path / ".claude"), f"{CID}:/home/agent"]
    assert call.stdin is None and call.timeout == COPY_TIMEOUT_S


def test_copy_out_returns_tar_stream():
    rt, runner = runtime(lambda argv: Completed(0, b"TAR", b""))

    assert rt.copy_out(CID, "/kun/output") == b"TAR"
    assert runner.calls[0].argv == ["docker", "cp", f"{CID}:/kun/output", "-"]


@pytest.mark.parametrize(
    "stderr",
    [
        b"Error response from daemon: Could not find the file /kun/output in container abc\n",
        b"Error: No such container:path: abc:/kun/output\n",
    ],
)
def test_copy_out_missing_path(stderr):
    rt, _ = runtime(lambda argv: Completed(1, b"", stderr))

    with pytest.raises(NoSuchPath):
        rt.copy_out(CID, "/kun/output")


def test_copy_out_missing_container():
    rt, _ = runtime(lambda argv: Completed(1, b"", b"Error response from daemon: No such container: abc\n"))

    with pytest.raises(NoSuchContainer):
        rt.copy_out(CID, "/kun/output")


def test_other_failures_raise_runtime_failure_without_secrets():
    rt, _ = runtime(lambda argv: Completed(1, b"", b"daemon exploded"))

    with pytest.raises(RuntimeFailure) as info:
        rt.create(agent_spec())
    assert "daemon exploded" in str(info.value)
    assert SECRET not in str(info.value)


# --- start, run, state, stop, rm, list --------------------------------------


def test_start_detached_argv():
    rt, runner = runtime()

    rt.start(CID)

    assert runner.calls[0].argv == ["docker", "start", CID]


def test_run_attached_streams_to_files(tmp_path):
    rt, runner = runtime(lambda argv: Completed(0, b"{\"type\":\"result\"}\n", b""))

    result = rt.run(CID, b"the prompt", tmp_path / "transcript.jsonl", tmp_path / "stderr.log", timeout_s=60)

    call = runner.calls[0]
    assert call.argv == ["docker", "start", "-ai", CID]
    assert call.stdin == b"the prompt"
    assert call.stdout == tmp_path / "transcript.jsonl"
    assert call.stderr == tmp_path / "stderr.log"
    assert call.timeout == 60
    assert result == RunResult(exit_code=0, timed_out=False)
    assert (tmp_path / "transcript.jsonl").read_bytes() == b"{\"type\":\"result\"}\n"


def test_run_nonzero_takes_exit_code_from_inspect(tmp_path):
    def responder(argv):
        if argv[1] == "start":
            return Completed(1, b"", b"")
        return Completed(0, json.dumps({"Status": "exited", "ExitCode": 3, "OOMKilled": False}).encode(), b"")

    rt, runner = runtime(responder)

    result = rt.run(CID, b"", tmp_path / "o", tmp_path / "e", timeout_s=60)

    assert result == RunResult(exit_code=3, timed_out=False)
    assert runner.calls[1].argv[:2] == ["docker", "inspect"]


def test_run_on_missing_container(tmp_path):
    def responder(argv):
        if argv[1] == "start":
            return Completed(1, b"", b"")
        return Completed(1, b"", b"Error: No such container: abc\n")

    rt, _ = runtime(responder)

    with pytest.raises(NoSuchContainer):
        rt.run(CID, b"", tmp_path / "o", tmp_path / "e", timeout_s=60)


def test_run_that_never_started_is_a_failure(tmp_path):
    def responder(argv):
        if argv[1] == "start":
            return Completed(1, b"", b"")
        return Completed(0, json.dumps({"Status": "created", "ExitCode": 0, "OOMKilled": False}).encode(), b"")

    rt, _ = runtime(responder)

    with pytest.raises(RuntimeFailure):
        rt.run(CID, b"", tmp_path / "o", tmp_path / "e", timeout_s=60)


def test_run_timeout_stops_container(tmp_path):
    def responder(argv):
        if argv[1:3] == ["start", "-ai"]:
            raise subprocess.TimeoutExpired(argv, 5)
        return Completed(0, b"", b"")

    rt, runner = runtime(responder)

    result = rt.run(CID, b"p", tmp_path / "o", tmp_path / "e", timeout_s=5)

    assert result == RunResult(exit_code=None, timed_out=True)
    assert runner.calls[1].argv == ["docker", "stop", "-t", "10", CID]


def test_state_parses_inspect():
    state_json = {"Status": "exited", "Running": False, "ExitCode": 137, "OOMKilled": True}
    rt, runner = runtime(lambda argv: Completed(0, json.dumps(state_json).encode(), b""))

    state = rt.state(CID)

    assert runner.calls[0].argv == ["docker", "inspect", "--type", "container", "--format", "{{json .State}}", CID]
    assert state == ContainerState(status="exited", exit_code=137, oom_killed=True)


def test_state_running_has_no_exit_code():
    state_json = {"Status": "running", "Running": True, "ExitCode": 0, "OOMKilled": False}
    rt, _ = runtime(lambda argv: Completed(0, json.dumps(state_json).encode(), b""))

    assert rt.state(CID) == ContainerState(status="running", exit_code=None, oom_killed=False)


def test_state_missing_container():
    rt, _ = runtime(lambda argv: Completed(1, b"", b"Error: No such container: abc\n"))

    with pytest.raises(NoSuchContainer):
        rt.state(CID)


def test_stop_argv():
    rt, runner = runtime()

    rt.stop(CID)
    rt.stop(CID, grace=3)

    assert runner.calls[0].argv == ["docker", "stop", "-t", "10", CID]
    assert runner.calls[1].argv == ["docker", "stop", "-t", "3", CID]


def test_rm_force_with_volumes_and_idempotent():
    rt, runner = runtime(lambda argv: Completed(1, b"", b"Error response from daemon: No such container: abc\n"))

    rt.rm(CID)

    assert runner.calls[0].argv == ["docker", "rm", "-f", "-v", CID]


def test_list_by_labels():
    rt, runner = runtime(lambda argv: Completed(0, f"{CID}\n{GUARD}\n".encode(), b""))

    ids = rt.list({"kun.results": "/abs/results", "kun.run": "run-1"})

    assert runner.calls[0].argv == [
        "docker", "ps", "-a", "-q", "--no-trunc",
        "--filter", "label=kun.results=/abs/results",
        "--filter", "label=kun.run=run-1",
    ]  # fmt: skip
    assert ids == [CID, GUARD]


def test_list_empty():
    rt, _ = runtime()

    assert rt.list({"kun.run": "x"}) == []


# --- entrypoint, logs ---------------------------------------------------------


def test_entrypoint_goes_before_the_image():
    rt, runner = runtime(create_responder)

    rt.create(ContainerSpec(image="img", entrypoint="claude", argv=("-p", "--verbose"), network="none"))

    argv = runner.calls[0].argv
    assert argv[argv.index("--entrypoint") + 1] == "claude"
    assert argv[-5:] == ["--entrypoint", "claude", "img", "-p", "--verbose"]


def test_no_entrypoint_flag_by_default():
    rt, runner = runtime(create_responder)

    rt.create(ContainerSpec(image="img", argv=("sleep", "1")))

    assert "--entrypoint" not in runner.calls[0].argv


def test_logs_tail_argv_and_text():
    rt, runner = runtime(lambda argv: Completed(0, b"out line\n", b"err line\n"))

    text = rt.logs(CID, tail=50)

    assert runner.calls[0].argv == ["docker", "logs", "--tail", "50", CID]
    assert runner.calls[0].timeout == DEFAULT_TIMEOUT_S
    assert "out line" in text and "err line" in text


def test_logs_missing_container():
    rt, _ = runtime(lambda argv: Completed(1, b"", b"Error: No such container: abc\n"))

    with pytest.raises(NoSuchContainer):
        rt.logs(CID, tail=10)


# --- timeouts and CLI failures ----------------------------------------------------


def test_every_docker_call_has_a_timeout(tmp_path):
    rt, runner = runtime(lifecycle_responder)

    rt.build("t:1", b"context")
    rt.inspect_image("t:1")
    cid = rt.create(agent_spec())
    rt.copy_in(cid, b"tar")
    rt.copy_path_in(cid, tmp_path / "placed", "/home/agent")
    rt.start(cid)
    rt.run(cid, b"prompt", tmp_path / "out", tmp_path / "err", timeout_s=5)
    rt.state(cid)
    rt.logs(cid, tail=5)
    rt.stop(cid)
    rt.copy_out(cid, "/kun/output")
    rt.list(LABELS)
    rt.rm(cid)

    timeouts = {call.argv[1] if call.argv[1] != "image" else "inspect_image": call.timeout for call in runner.calls}
    assert all(call.timeout is not None for call in runner.calls)
    assert timeouts["build"] == BUILD_TIMEOUT_S
    assert timeouts["cp"] == COPY_TIMEOUT_S
    assert timeouts["stop"] == STOP_GRACE_S + DEFAULT_TIMEOUT_S
    for name in ("inspect_image", "create", "inspect", "logs", "ps", "rm"):
        assert timeouts[name] == DEFAULT_TIMEOUT_S
    assert [call.timeout for call in runner.calls if call.argv[1:3] == ["start", "-ai"]] == [5]
    assert [call.timeout for call in runner.calls if call.argv[1:] == ["start", cid]] == [DEFAULT_TIMEOUT_S]


@pytest.mark.parametrize("call", [
    lambda rt, tmp: rt.state(CID),
    lambda rt, tmp: rt.create(agent_spec()),
    lambda rt, tmp: rt.copy_out(CID, "/kun/output"),
    lambda rt, tmp: rt.build("t:1", b"c"),
    lambda rt, tmp: rt.rm(CID),
])
def test_a_hung_cli_call_becomes_a_runtime_failure(tmp_path, call):
    def hang(argv):
        raise subprocess.TimeoutExpired(argv, 1)

    rt, _ = runtime(hang)

    with pytest.raises(RuntimeFailure, match="timed out"):
        call(rt, tmp_path)


def test_a_build_past_its_timeout_is_timed_out():
    def hang(argv):
        raise subprocess.TimeoutExpired(argv, 1)

    rt, _ = runtime(hang)

    with pytest.raises(kun_runtime.TimedOut, match="timed out"):
        rt.build("t:1", b"c")


def test_missing_docker_binary_is_a_runtime_failure(tmp_path):
    rt = DockerRuntime(host_env={"PATH": str(tmp_path)})

    with pytest.raises(RuntimeFailure, match="docker"):
        rt.state(CID)
    with pytest.raises(RuntimeFailure, match="docker"):
        rt.build("t:1", b"c")
    with pytest.raises(RuntimeFailure, match="docker"):
        rt.copy_out(CID, "/kun/output", limit=10)


@pytest.mark.parametrize("payload", [b"not json", b"{}", b"[]", b"null", b'{"Status": "exited"}'])
def test_unparseable_state_is_a_runtime_failure(payload):
    rt, _ = runtime(lambda argv: Completed(0, payload, b""))

    with pytest.raises(RuntimeFailure):
        rt.state(CID)


@pytest.mark.parametrize("payload", [b"not json", b"[]", b"{}", b'[{"Config": {}}]', b'[{"Id": "x", "Config": {"Env": ["NOEQUALS"]}}]'])
def test_unparseable_image_inspect_is_a_runtime_failure(payload):
    rt, _ = runtime(lambda argv: Completed(0, payload, b""))

    with pytest.raises(RuntimeFailure):
        rt.inspect_image("img")


def test_failing_stop_after_timeout_keeps_timed_out_and_rm_cleans_up(tmp_path):
    def responder(argv):
        if argv[1:3] == ["start", "-ai"]:
            raise subprocess.TimeoutExpired(argv, 5)
        if argv[1] == "stop":
            return Completed(1, b"", b"Error response from daemon: cannot stop container")
        return Completed(0, b"", b"")

    rt, runner = runtime(responder)

    result = rt.run(CID, b"p", tmp_path / "o", tmp_path / "e", timeout_s=5)
    rt.rm(CID)

    assert result == RunResult(exit_code=None, timed_out=True)
    assert [call.argv[1] for call in runner.calls] == ["start", "stop", "rm"]
    assert runner.calls[-1].argv == ["docker", "rm", "-f", "-v", CID]


def test_hung_stop_after_timeout_keeps_timed_out(tmp_path):
    def responder(argv):
        raise subprocess.TimeoutExpired(argv, 5)

    rt, _ = runtime(responder)

    assert rt.run(CID, b"p", tmp_path / "o", tmp_path / "e", timeout_s=5).timed_out


# --- bounded copy-out -------------------------------------------------------------


def test_copy_out_in_memory_is_bounded():
    rt, runner = runtime(lambda argv: Completed(0, b"x" * 11, b""))

    with pytest.raises(CopyOutTooLarge):
        rt.copy_out(CID, "/probe/file", limit=10)
    rt.copy_out(CID, "/probe/file")
    assert runner.calls[-1].stdout_limit == MEMORY_COPY_LIMIT


ENDLESS = "import sys\nwhile True:\n    sys.stdout.buffer.write(b'x' * 65536)\n"


def test_runner_bounds_an_in_memory_stream():
    result = subprocess_runner([sys.executable, "-c", ENDLESS], env={}, stdout_limit=100_000, timeout=30)

    assert result.overflow
    assert len(result.stdout) <= 100_000


def test_runner_within_limit_keeps_everything_and_stderr(tmp_path):
    script = "import sys; sys.stdout.write('hello'); sys.stderr.write('warn'); sys.exit(3)"

    result = subprocess_runner([sys.executable, "-c", script], env={}, stdout_limit=100, timeout=30)

    assert (result.returncode, result.stdout, result.stderr, result.overflow) == (3, b"hello", b"warn", False)


def test_runner_with_limit_honours_its_timeout():
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess_runner(
            [sys.executable, "-c", "import time; time.sleep(30)"], env={}, stdout_limit=100, timeout=0.5
        )


SESSION_ID = "import os, sys; sys.stdout.write(str(os.getsid(0)))"


@pytest.mark.parametrize("limit", [None, 100])
def test_runner_starts_the_cli_in_its_own_session(limit):
    """A terminal Ctrl-C goes to Kun's process group, never to a docker CLI child."""
    result = subprocess_runner([sys.executable, "-c", SESSION_ID], env={}, stdout_limit=limit, timeout=30)

    child_session = int(result.stdout)
    assert child_session != os.getsid(0)


def test_runner_starts_an_attached_run_in_its_own_session(tmp_path):
    out, err = tmp_path / "out", tmp_path / "err"

    subprocess_runner([sys.executable, "-c", SESSION_ID], env={}, stdout=out, stderr=err, timeout=30)

    assert int(out.read_bytes()) != os.getsid(0)


def test_endless_docker_cp_is_killed(tmp_path):
    """A stand-in docker binary that streams forever: the copy stops at its limit, never buffered whole."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "docker"
    fake.write_text(f"#!{sys.executable}\n{ENDLESS}")
    fake.chmod(0o755)
    rt = DockerRuntime(host_env={"PATH": str(bin_dir)})

    with pytest.raises(CopyOutTooLarge):
        rt.copy_out(CID, "/workspace/.", limit=2 * 1024 * 1024)


# --- real daemon ------------------------------------------------------------

ALPINE = "alpine:3.24.2@sha256:294b683cb724975bec92580e1e685676bd4b50bda910ddb8c51d4cabeaec77e6"


def tar_of(files: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@pytest.mark.docker
def test_docker_lifecycle(tmp_path):
    rt = DockerRuntime()
    tag = "kun-test/runtime:lifecycle"
    rt.build(tag, tar_of({"Dockerfile": f"FROM {ALPINE}\n".encode()}))
    labels = {"kun.run": "runtime-test", "kun.role": "agent"}
    mounted, readonly, placed = tmp_path / "mounted", tmp_path / "readonly", tmp_path / "placed.txt"
    mounted.mkdir()
    readonly.mkdir()
    (readonly / "ro.txt").write_bytes(b"ro\n")
    placed.write_bytes(b"placed\n")
    script = (
        'cat > /tmp/in; cat /kun/input/ro.txt /tmp/placed.txt > /kun/output/seen; '
        '! touch /kun/input/x 2>/dev/null; echo "$KUN_T"; echo err >&2; exit 3'
    )
    cid = rt.create(
        ContainerSpec(
            image=tag,
            argv=("sh", "-c", script),
            user=f"{os.getuid()}:{os.getgid()}",
            env={"KUN_T": "hidden"},
            limits=Limits(memory="256m", cpus=1, pids=64),
            labels=labels,
            network="none",
            mounts=(Mount(mounted, "/kun/output"), Mount(readonly, "/kun/input", read_only=True)),
        )
    )
    try:
        assert cid in rt.list(labels)
        rt.copy_in(cid, tar_of({"tmp/hello.txt": b"hi"}))
        rt.copy_path_in(cid, placed, "/tmp")
        result = rt.run(cid, b"prompt", tmp_path / "out", tmp_path / "err", timeout_s=60)
        assert result == RunResult(exit_code=3, timed_out=False)
        assert (mounted / "seen").read_bytes() == b"ro\nplaced\n"
        assert (readonly / "ro.txt").read_bytes() == b"ro\n"
        assert (tmp_path / "out").read_bytes() == b"hidden\n"
        assert (tmp_path / "err").read_bytes() == b"err\n"
        assert rt.state(cid) == ContainerState(status="exited", exit_code=3, oom_killed=False)
        with tarfile.open(fileobj=io.BytesIO(rt.copy_out(cid, "/tmp/hello.txt"))) as archive:
            assert archive.getnames() == ["hello.txt"]
        with pytest.raises(NoSuchPath):
            rt.copy_out(cid, "/nope")
    finally:
        rt.rm(cid)
    with pytest.raises(NoSuchContainer):
        rt.state(cid)
    rt.rm(cid)


@pytest.mark.docker
def test_docker_run_timeout(tmp_path):
    rt = DockerRuntime()
    tag = "kun-test/runtime:lifecycle"
    rt.build(tag, tar_of({"Dockerfile": f"FROM {ALPINE}\n".encode()}))
    cid = rt.create(ContainerSpec(image=tag, argv=("sleep", "600"), network="none"))
    try:
        result = rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=2)
        assert result.timed_out
        assert rt.state(cid).status == "exited"
    finally:
        rt.rm(cid)


@pytest.mark.docker
def test_docker_copy_out_over_limit_is_killed(tmp_path):
    rt = DockerRuntime()
    tag = "kun-test/runtime:lifecycle"
    rt.build(tag, tar_of({"Dockerfile": f"FROM {ALPINE}\n".encode()}))
    cid = rt.create(ContainerSpec(
        image=tag, entrypoint="sh", argv=("-c", "dd if=/dev/zero of=/tmp/big bs=1M count=64"), network="none",
    ))
    try:
        assert rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=60).exit_code == 0
        with pytest.raises(CopyOutTooLarge):
            rt.copy_out(cid, "/tmp/big", limit=8 * 1024 * 1024)
    finally:
        rt.rm(cid)


@pytest.mark.docker
def test_docker_entrypoint_and_logs(tmp_path):
    rt = DockerRuntime()
    tag = "kun-test/runtime:entrypoint"
    rt.build(tag, tar_of({"Dockerfile": f'FROM {ALPINE}\nENTRYPOINT ["echo", "wrapped"]\n'.encode()}))
    cid = rt.create(ContainerSpec(image=tag, entrypoint="sh", argv=("-c", "echo direct"), network="none"))
    try:
        rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=60)
        assert (tmp_path / "o").read_bytes() == b"direct\n"
        assert "direct" in rt.logs(cid, tail=10)
    finally:
        rt.rm(cid)


# --- cancel and process groups (F9b) ----------------------------------------------------------

# A docker CLI that never finishes and has a child of its own, as build does with buildx.
LONG_CHILD = """\
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(os.environ["DOCKER_TEST_PIDS"], "w") as out:
    out.write(str(child.pid))
time.sleep(60)
"""
GONE_WAIT_S = 5.0


def _long_docker(tmp_path: Path) -> tuple[DockerRuntime, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "docker"
    fake.write_text(f"#!{sys.executable}\n{LONG_CHILD}")
    fake.chmod(0o755)
    pids = tmp_path / "pids"
    return DockerRuntime(host_env={"PATH": str(bin_dir), "DOCKER_TEST_PIDS": str(pids)}), pids


def _gone(pid: int) -> bool:
    """True once ``pid`` has exited (a zombie waiting for its new parent counts)."""
    deadline = time.monotonic() + GONE_WAIT_S
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def _grandchild(pids: Path) -> int:
    deadline = time.monotonic() + GONE_WAIT_S
    while not pids.exists() or not pids.read_text():
        assert time.monotonic() < deadline, "the fake docker never started its child"
        time.sleep(0.05)
    return int(pids.read_text())


@pytest.mark.parametrize("call", ["build", "copy_in", "copy_out"])
def test_a_cancel_kills_a_long_docker_call_and_its_children(tmp_path, call):
    rt, pids = _long_docker(tmp_path)
    cancel = threading.Event()
    calls = {
        "build": lambda: rt.build("kun-test/long:1", b"context"),
        "copy_in": lambda: rt.copy_in(CID, b"tar"),
        "copy_out": lambda: rt.copy_out(CID, "/probe/file"),
    }

    started = time.monotonic()
    with rt.cancel_on(cancel):
        timer = threading.Timer(0.3, cancel.set)
        timer.start()
        with pytest.raises(Cancelled):
            calls[call]()

    assert time.monotonic() - started < GONE_WAIT_S
    assert _gone(_grandchild(pids))


@pytest.mark.parametrize("limit", [None, 100])
def test_a_timeout_kills_the_child_process_group(tmp_path, limit):
    pids = tmp_path / "pids"

    with pytest.raises(subprocess.TimeoutExpired):
        subprocess_runner(
            [sys.executable, "-c", LONG_CHILD], env={"DOCKER_TEST_PIDS": str(pids)}, stdout_limit=limit,
            timeout=0.5,
        )

    assert _gone(_grandchild(pids))


def test_a_cancel_set_before_the_call_cancels_it_at_once():
    cancel = threading.Event()
    cancel.set()
    started = time.monotonic()

    with pytest.raises(Cancelled):
        subprocess_runner([sys.executable, "-c", "import time; time.sleep(30)"], env={}, timeout=30, cancel=cancel)

    assert time.monotonic() - started < GONE_WAIT_S


def test_only_calls_inside_the_scope_get_the_cancel_event_and_never_rm_or_stop():
    rt, runner = runtime()
    cancel = threading.Event()

    rt.start(CID)
    with rt.cancel_on(cancel):
        rt.build("kun-test/x:1", b"ctx")
        rt.copy_in(CID, b"tar")
        rt.stop(CID)
        rt.rm(CID)
    rt.copy_out(CID, "/x")

    cancels = {call.argv[1]: call.cancel for call in runner.calls}
    assert cancels["build"] is cancel and cancels["cp"] is None
    assert cancels["start"] is None
    assert cancels["stop"] is None and cancels["rm"] is None
    assert [call.cancel for call in runner.calls if call.argv[1] == "cp"] == [cancel, None]


def test_runner_is_a_callable_alias():
    import collections.abc
    import typing

    assert typing.get_origin(kun_runtime.Runner) is collections.abc.Callable


def test_create_is_never_cancelled():
    # A cancelled create can leave a container whose ID was never read, so nothing removes it.
    rt, runner = runtime()
    cancel = threading.Event()

    with rt.cancel_on(cancel):
        rt.create(ContainerSpec(image="kun-test/x:1"))

    (call,) = [call for call in runner.calls if call.argv[1] == "create"]
    assert call.cancel is None
