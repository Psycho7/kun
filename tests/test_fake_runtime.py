"""FakeRuntime: in-memory containers with real tar streams and a fake harness."""

from __future__ import annotations

from collections.abc import Mapping
import io
import os
from pathlib import Path
import stat
import tarfile
import threading
import time

import pytest

from fake_runtime import FakeRuntime, HarnessCall
from kun.runtime import (
    ContainerSpec,
    ContainerState,
    CopyOutTooLarge,
    ImageInfo,
    Mount,
    NoSuchContainer,
    NoSuchImage,
    NoSuchPath,
    Runtime,
    RunResult,
    RuntimeFailure,
)

TAG = "kun-setup/stock:0123456789abcdef"


def tar_of(files: Mapping[str, bytes], *, symlinks: Mapping[str, str] | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(info, io.BytesIO(data))
        for name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            archive.addfile(info)
    return buffer.getvalue()


def members(tar_bytes: bytes) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as archive:
        return {info.name: info for info in archive.getmembers()}


def file_bytes(tar_bytes: bytes, name: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as archive:
        handle = archive.extractfile(name)
        assert handle is not None
        return handle.read()


def echo_harness(call: HarnessCall) -> int:
    call.stdout.write(b"stdin=" + call.stdin)
    call.stderr.write(b"argv=" + " ".join(call.argv).encode())
    call.fs.write("/kun/output/answer.md", call.fs.read("/workspace/task.txt").upper())
    return 0


def make(harness=echo_harness, **image) -> tuple[FakeRuntime, str]:
    rt = FakeRuntime()
    rt.register_image(TAG, harness=harness, **image)
    cid = rt.create(ContainerSpec(image=TAG, argv=("claude", "-p"), user="1000:1000"))
    return rt, cid


def test_is_a_runtime():
    assert isinstance(FakeRuntime(), Runtime)


def test_inspect_registered_and_built_images():
    rt = FakeRuntime()
    rt.register_image(TAG, id="sha256:feed", env={"PATH": "/bin"}, user="agent")

    assert rt.inspect_image(TAG) == ImageInfo(id="sha256:feed", env={"PATH": "/bin"})
    assert rt.inspect_image("sha256:feed").id == "sha256:feed"

    rt.build("kun-setup/other:1", b"ctx")
    built = rt.inspect_image("kun-setup/other:1")
    assert built.id.startswith("sha256:")
    rt.build("kun-setup/other:1", b"ctx")
    assert rt.inspect_image("kun-setup/other:1").id == built.id
    rt.build("kun-setup/other:1", b"ctx", rebuild=True)
    assert rt.inspect_image("kun-setup/other:1").id != built.id


def test_build_keeps_registered_harness_and_settings():
    rt = FakeRuntime()
    rt.register_image(TAG, user="agent", harness=echo_harness)

    rt.build(TAG, b"ctx")

    assert rt._images[TAG].user == "agent"


def test_missing_image():
    rt = FakeRuntime()

    with pytest.raises(NoSuchImage):
        rt.inspect_image("nope")
    with pytest.raises(NoSuchImage):
        rt.create(ContainerSpec(image="nope"))


def test_image_files_seed_each_container_independently():
    rt = FakeRuntime()
    rt.register_image(TAG, files={"/home/agent/.claude/settings.json": b"{}"})
    first = rt.create(ContainerSpec(image=TAG))
    second = rt.create(ContainerSpec(image=TAG))

    rt.fs(first).write("/home/agent/.claude/settings.json", b"changed")

    assert rt.fs(second).read("/home/agent/.claude/settings.json") == b"{}"
    assert file_bytes(rt.copy_out(second, "/home/agent/.claude/settings.json"), "settings.json") == b"{}"


def test_copy_in_and_out_round_trip_real_tar():
    rt, cid = make()
    rt.copy_in(cid, tar_of({"workspace/a.txt": b"A", "workspace/bin/run.sh": b"#!"}, symlinks={"workspace/l": "a.txt"}))

    out = rt.copy_out(cid, "/workspace")

    infos = members(out)
    assert sorted(infos) == ["workspace", "workspace/a.txt", "workspace/bin", "workspace/bin/run.sh", "workspace/l"]
    assert infos["workspace"].isdir()
    assert infos["workspace/l"].issym() and infos["workspace/l"].linkname == "a.txt"
    assert infos["workspace/bin/run.sh"].mode & 0o777 == 0o755
    assert infos["workspace/a.txt"].uid == 1000
    assert file_bytes(out, "workspace/a.txt") == b"A"


def test_copy_out_of_dir_contents_names_members_like_docker():
    rt, cid = make()
    rt.copy_in(cid, tar_of({"workspace/a.txt": b"A", "workspace/sub/b.txt": b"B"}))

    out = rt.copy_out(cid, "/workspace/.")

    infos = members(out)
    assert sorted(infos) == [".", "./a.txt", "./sub", "./sub/b.txt"]
    assert infos["."].isdir()
    assert file_bytes(out, "./a.txt") == b"A"


def test_copy_out_of_a_symlink_is_the_link_itself():
    rt, cid = make()
    rt.fs(cid).symlink("/kun/output", "/etc")

    infos = members(rt.copy_out(cid, "/kun/output"))

    assert list(infos) == ["output"]
    assert infos["output"].issym() and infos["output"].linkname == "/etc"


def test_copy_out_over_its_limit_raises():
    rt, cid = make()
    rt.copy_in(cid, tar_of({"kun/output/big": b"x" * 5000}))

    with pytest.raises(CopyOutTooLarge):
        rt.copy_out(cid, "/kun/output", limit=4096)
    with pytest.raises(NoSuchPath):
        rt.copy_out(cid, "/nope", limit=4096)


def test_logs_tail_of_the_last_run(tmp_path):
    def chatty(call: HarnessCall) -> int:
        call.stdout.write(b"one\ntwo\nthree\n")
        call.stderr.write(b"oops\n")
        return 1

    rt, cid = make(chatty)
    assert rt.logs(cid, tail=5) == ""
    rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=5)

    assert rt.logs(cid, tail=2) == "three\noops\n"
    assert "one" in rt.logs(cid, tail=10)
    with pytest.raises(NoSuchContainer):
        rt.logs("nope", tail=1)


def test_entrypoint_is_argv0_for_the_harness(tmp_path):
    seen = {}

    def harness(call: HarnessCall) -> int:
        seen["argv"] = call.argv
        return 0

    rt = FakeRuntime()
    rt.register_image(TAG, harness=harness)
    cid = rt.create(ContainerSpec(image=TAG, entrypoint="claude", argv=("-p",)))

    rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=5)

    assert seen["argv"] == ("claude", "-p")


def test_copy_in_to_dest():
    rt, cid = make()
    with pytest.raises(NoSuchPath):
        rt.copy_in(cid, tar_of({"brief.md": b"x"}), dest="/kun/input")

    rt.copy_in(cid, tar_of({"kun/input/.keep": b""}))
    rt.copy_in(cid, tar_of({"brief.md": b"x"}), dest="/kun/input")

    assert rt.fs(cid).read("/kun/input/brief.md") == b"x"


def test_copy_in_refuses_escape():
    rt, cid = make()

    with pytest.raises(RuntimeFailure):
        rt.copy_in(cid, tar_of({"../etc/passwd": b"x"}), dest="/kun/input")


def test_copy_out_missing_path_and_container():
    rt, cid = make()

    with pytest.raises(NoSuchPath):
        rt.copy_out(cid, "/kun/output")
    with pytest.raises(NoSuchContainer):
        rt.copy_out("nope", "/kun/output")
    with pytest.raises(NoSuchContainer):
        rt.copy_in("nope", tar_of({}))


def test_run_invokes_harness_with_fs_stdin_env_argv(tmp_path):
    seen = {}

    def harness(call: HarnessCall) -> int:
        seen.update(env=dict(call.env), argv=call.argv)
        return echo_harness(call)

    rt = FakeRuntime()
    rt.register_image(TAG, env={"PATH": "/bin", "HOME": "/home/agent"}, harness=harness)
    cid = rt.create(ContainerSpec(image=TAG, argv=("claude", "-p"), env={"ANTHROPIC_API_KEY": "k"}))
    rt.copy_in(cid, tar_of({"workspace/task.txt": b"do it"}))

    result = rt.run(cid, b"prompt", tmp_path / "out", tmp_path / "err", timeout_s=5)

    assert result == RunResult(exit_code=0, timed_out=False)
    assert seen == {"env": {"PATH": "/bin", "HOME": "/home/agent", "ANTHROPIC_API_KEY": "k"}, "argv": ("claude", "-p")}
    assert (tmp_path / "out").read_bytes() == b"stdin=prompt"
    assert (tmp_path / "err").read_bytes() == b"argv=claude -p"
    assert file_bytes(rt.copy_out(cid, "/kun/output/answer.md"), "answer.md") == b"DO IT"
    assert rt.state(cid) == ContainerState(status="exited", exit_code=0, oom_killed=False)


def test_exit_code_and_oom(tmp_path):
    def oom(call: HarnessCall) -> int:
        call.oom_killed = True
        return 137

    rt, cid = make(oom)

    assert rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=5).exit_code == 137
    assert rt.state(cid) == ContainerState(status="exited", exit_code=137, oom_killed=True)


def test_harness_exception_is_a_failing_exit(tmp_path):
    def boom(call: HarnessCall) -> int:
        raise RuntimeError("bug")

    rt, cid = make(boom)

    assert rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=5).exit_code != 0


def test_no_harness_exits_zero(tmp_path):
    rt, cid = make(None)

    assert rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=5) == RunResult(0, False)


def test_run_timeout_on_hanging_harness_stops_container(tmp_path):
    def hang(call: HarnessCall) -> int:
        call.stdout.write(b"partial")
        call.stopped.wait()
        return 143

    rt, cid = make(hang)

    started = time.monotonic()
    result = rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=0.2)

    assert time.monotonic() - started < 5
    assert result == RunResult(exit_code=None, timed_out=True)
    assert rt.state(cid).status == "exited"
    assert (tmp_path / "o").read_bytes() == b"partial"
    assert [c.method for c in rt.calls][-3:] == ["run", "stop", "state"]


def test_timeout_with_harness_ignoring_stop(tmp_path):
    release = threading.Event()

    def stubborn(call: HarnessCall) -> int:
        release.wait()
        return 0

    rt, cid = make(stubborn)
    try:
        result = rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=0.1)
        assert result.timed_out
        assert rt.state(cid) == ContainerState(status="exited", exit_code=137, oom_killed=False)
    finally:
        release.set()


def test_slow_harness_within_timeout(tmp_path):
    def slow(call: HarnessCall) -> int:
        time.sleep(0.1)
        return 2

    rt, cid = make(slow)

    assert rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=5) == RunResult(2, False)


def test_detached_start_and_stop_from_another_thread(tmp_path):
    def wait_for_stop(call: HarnessCall) -> int:
        call.stopped.wait()
        return 143

    rt, cid = make(wait_for_stop)
    rt.start(cid)
    assert rt.state(cid).status == "running"

    rt.stop(cid)

    assert rt.state(cid) == ContainerState(status="exited", exit_code=143, oom_killed=False)


def test_stop_releases_an_attached_run(tmp_path):
    def wait_for_stop(call: HarnessCall) -> int:
        call.stopped.wait()
        return 143

    rt, cid = make(wait_for_stop)
    timer = threading.Timer(0.1, rt.stop, args=(cid,))
    timer.start()

    result = rt.run(cid, b"", tmp_path / "o", tmp_path / "e", timeout_s=10)

    timer.join()
    assert result == RunResult(exit_code=143, timed_out=False)


def test_env_as_the_container_sees_it_in_detached_start():
    seen = {}

    def harness(call: HarnessCall) -> int:
        seen.update(stdin=call.stdin, env=dict(call.env))
        return 0

    rt = FakeRuntime()
    rt.register_image(TAG, env={"A": "image", "B": "image"}, harness=harness)
    cid = rt.create(ContainerSpec(image=TAG, env={"B": "spec"}))
    rt.start(cid)
    rt.wait(cid)

    assert seen == {"stdin": b"", "env": {"A": "image", "B": "spec"}}


def test_rm_list_and_missing_container_errors():
    rt = FakeRuntime()
    rt.register_image(TAG)
    a = rt.create(ContainerSpec(image=TAG, labels={"kun.run": "r1", "kun.role": "agent"}))
    g = rt.create(ContainerSpec(image=TAG, labels={"kun.run": "r1", "kun.role": "guard"}))
    rt.create(ContainerSpec(image=TAG, labels={"kun.run": "r2", "kun.role": "agent"}))

    assert set(rt.list({"kun.run": "r1"})) == {a, g}
    assert rt.list({"kun.run": "r1", "kun.role": "guard"}) == [g]

    rt.rm(a)
    rt.rm(a)

    assert rt.list({"kun.run": "r1"}) == [g]
    for method in (rt.state, rt.stop, rt.start):
        with pytest.raises(NoSuchContainer):
            method(a)


def test_create_in_missing_guard_netns():
    rt = FakeRuntime()
    rt.register_image(TAG)

    with pytest.raises(NoSuchContainer):
        rt.create(ContainerSpec(image=TAG, network="container:nope"))


def test_records_calls(tmp_path):
    rt, cid = make()
    rt.copy_in(cid, tar_of({"workspace/task.txt": b"t"}))
    rt.run(cid, b"p", tmp_path / "o", tmp_path / "e", timeout_s=5)
    rt.copy_out(cid, "/kun/output")
    rt.rm(cid)

    assert [c.method for c in rt.calls] == ["create", "copy_in", "run", "copy_out", "rm"]
    run = rt.calls[2]
    assert run.args["cid"] == cid and run.args["stdin"] == b"p" and run.args["timeout_s"] == 5
    assert rt.calls[0].args["spec"].image == TAG


# --- hard links -------------------------------------------------------------------------------


def test_fakefs_hard_link_shares_the_node():
    from fake_runtime import FakeFs

    fs = FakeFs()
    fs.write("/w/a.txt", b"A", uid=1000)
    fs.link("/w/b.txt", "/w/a.txt")

    assert fs.node("/w/b.txt") is fs.node("/w/a.txt")
    assert fs.read("/w/b.txt") == b"A"
    clone = fs.copy()
    assert clone.node("/w/b.txt") is clone.node("/w/a.txt")
    assert clone.node("/w/a.txt") is not fs.node("/w/a.txt")
    with pytest.raises(FileNotFoundError):
        fs.link("/w/c.txt", "/w/missing")


def test_copy_out_names_a_second_hard_link_by_the_first_path():
    rt, cid = make()
    rt.fs(cid).write("/workspace/a.txt", b"A")
    rt.fs(cid).link("/workspace/b.txt", "/workspace/a.txt")

    out = rt.copy_out(cid, "/workspace/.")

    infos = members(out)
    assert infos["./a.txt"].isreg()
    assert infos["./b.txt"].islnk() and infos["./b.txt"].linkname == "./a.txt"


def test_copy_in_of_a_hard_link_member_links_the_nodes():
    rt, cid = make()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo("workspace/a.txt")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"A"))
        link = tarfile.TarInfo("workspace/b.txt")
        link.type, link.linkname = tarfile.LNKTYPE, "workspace/a.txt"
        archive.addfile(link)

    rt.copy_in(cid, buffer.getvalue())

    fs = rt.fs(cid)
    assert fs.node("/workspace/b.txt") is fs.node("/workspace/a.txt")


def _mounted(tmp_path, harness=None, *, read_only: bool = False) -> tuple[FakeRuntime, str, Path, Path]:
    workspace, inputs = tmp_path / "workspace", tmp_path / "input"
    workspace.mkdir()
    inputs.mkdir()
    (inputs / "diff.patch").write_bytes(b"diff")
    rt = FakeRuntime()
    rt.register_image(TAG, harness=harness)
    spec = ContainerSpec(
        image=TAG, user="1000:1000",
        mounts=(Mount(workspace, "/workspace"), Mount(inputs, "/kun/input", read_only=True)),
    )
    return rt, rt.create(spec), workspace, inputs


def test_mounts_write_through_to_the_host_dirs(tmp_path):
    def harness(call: HarnessCall) -> int:
        call.fs.write("/workspace/sub/a.txt", call.fs.read("/kun/input/diff.patch") + b"!", mode=0o755)
        call.fs.symlink("/workspace/link", "/etc/passwd")
        call.fs.link("/workspace/b.txt", "/workspace/sub/a.txt")
        call.fs.fifo("/workspace/pipe")
        return 0

    rt, cid, workspace, _ = _mounted(tmp_path, harness)
    rt.run(cid, b"", tmp_path / "out", tmp_path / "err", timeout_s=5)

    assert (workspace / "sub" / "a.txt").read_bytes() == b"diff!"
    assert (workspace / "sub" / "a.txt").stat().st_mode & 0o777 == 0o755
    assert os.readlink(workspace / "link") == "/etc/passwd"
    assert (workspace / "b.txt").stat().st_ino == (workspace / "sub" / "a.txt").stat().st_ino
    assert stat.S_ISFIFO((workspace / "pipe").lstat().st_mode)
    walked = {path for path, _ in rt.fs(cid).walk("/workspace")}
    assert {"/workspace", "/workspace/sub/a.txt", "/workspace/link", "/workspace/b.txt"} <= walked


def test_a_read_only_mount_refuses_writes(tmp_path):
    rt, cid, _, inputs = _mounted(tmp_path)

    with pytest.raises(PermissionError):
        rt.fs(cid).write("/kun/input/diff.patch", b"changed")
    with pytest.raises(PermissionError):
        rt.fs(cid).remove("/kun/input/diff.patch")
    assert (inputs / "diff.patch").read_bytes() == b"diff"


def test_create_fails_when_a_mount_source_is_missing(tmp_path):
    rt = FakeRuntime()
    rt.register_image(TAG)

    with pytest.raises(RuntimeFailure, match="bind source path does not exist"):
        rt.create(ContainerSpec(image=TAG, mounts=(Mount(tmp_path / "missing", "/workspace"),)))


def test_copy_out_of_a_mounted_path_reads_the_host(tmp_path):
    rt, cid, workspace, _ = _mounted(tmp_path)
    (workspace / "a.txt").write_bytes(b"A")

    assert file_bytes(rt.copy_out(cid, "/workspace"), "workspace/a.txt") == b"A"


def test_copy_path_in_copies_a_host_tree_with_its_owners_and_modes(tmp_path):
    rt, cid = make()
    staged = tmp_path / ".claude"
    staged.mkdir(mode=0o700)
    (staged / "token.json").write_bytes(b"secret")
    (staged / "token.json").chmod(0o600)
    rt.fs(cid).mkdir("/home/agent")

    rt.copy_path_in(cid, staged, "/home/agent")

    fs = rt.fs(cid)
    node = fs.node("/home/agent/.claude/token.json")
    assert (node.data, node.mode, node.uid, node.gid) == (b"secret", 0o600, os.getuid(), os.getgid())
    assert fs.node("/home/agent/.claude").mode == 0o700
    (call,) = [call for call in rt.calls if call.method == "copy_path_in"]
    assert call.args["dest"] == "/home/agent"
    assert call.args["tree"][".claude/token.json"] == ("file", 0o600, b"secret")


def test_copy_path_in_needs_an_existing_destination(tmp_path):
    rt, cid = make()
    (tmp_path / "f").write_bytes(b"x")

    with pytest.raises(NoSuchPath):
        rt.copy_path_in(cid, tmp_path / "f", "/nowhere")
