"""Guard egress rules: the pure rule function, the rendered script, and KUN_DNS parsing."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import dataclasses
import ipaddress
from ipaddress import IPv4Address, IPv4Network
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import uuid

import pytest
from world_fixtures import World, make_world

from kun import store
from kun.core import InputError
from kun.guard import (
    DEFAULT_DNS,
    READY_PATH,
    RULES_PATH,
    dns_servers,
    egress_rules,
    non_global_ipv4,
    rejected_ipv4,
    rules_script,
)
from kun.executor import Executor
from kun.runtime import ContainerSpec, DockerRuntime, NoSuchImage, create_argv
from kun.setups import resolve_guard, resolve_setup
from kun.snapshot import load_snapshot
from kun.writer import DirectWriter

RESOLVERS = ("1.1.1.1", "8.8.8.8")
IPV4_LAST = int(IPv4Address("255.255.255.255"))


def _covered(address: IPv4Address, ranges: Sequence[IPv4Network]) -> bool:
    return any(address in net for net in ranges)


def _rejected(rules: Sequence[tuple[str, ...]]) -> list[IPv4Network]:
    return [
        IPv4Network(rule[rule.index("-d") + 1])
        for rule in rules
        if rule[0] == "iptables" and rule[-2:] == ("-j", "REJECT")
    ]


# --- non-global IPv4 ranges -------------------------------------------------


def test_non_global_ranges_include_the_named_ranges():
    ranges = non_global_ipv4()
    for named in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "240.0.0.0/4",
    ):
        net = IPv4Network(named)
        assert any(net.subnet_of(r) for r in ranges), named


def test_non_global_ranges_match_ipaddress_is_global_at_every_boundary():
    ranges = non_global_ipv4()
    stdlib = ipaddress.IPv4Address._constants  # the tables is_global is computed from
    candidates = [*stdlib._private_networks, IPv4Network("100.64.0.0/10")]
    candidates += getattr(stdlib, "_private_networks_exceptions", [])
    candidates += ranges

    # Ranges are unions of intervals, so agreeing at every interval edge (and one past it)
    # means agreeing everywhere in between.
    for net in candidates:
        first, last = int(net.network_address), int(net.broadcast_address)
        for value in (first - 1, first, last, last + 1):
            if not 0 <= value <= IPV4_LAST:
                continue
            address = IPv4Address(value)
            assert _covered(address, ranges) == (not address.is_global), address


def test_metadata_address_and_is_global_exceptions():
    ranges = non_global_ipv4()
    assert _covered(IPv4Address("169.254.169.254"), ranges)
    assert _covered(IPv4Address("100.100.100.100"), ranges)
    assert not _covered(IPv4Address("1.1.1.1"), ranges)
    assert not _covered(IPv4Address("8.8.8.8"), ranges)
    if not IPv4Address("192.0.0.9").is_global:
        pytest.skip("this Python predates the is_private exceptions")
    assert not _covered(IPv4Address("192.0.0.9"), ranges)
    assert not _covered(IPv4Address("192.0.0.10"), ranges)


# --- rule function ----------------------------------------------------------


def test_every_non_global_range_is_rejected():
    rules = egress_rules(RESOLVERS)
    rejected = _rejected(rules)
    assert rejected == rejected_ipv4()
    for net in non_global_ipv4():
        assert any(net.subnet_of(r) for r in rejected), net
    for rule in rules:
        if rule[-2:] == ("-j", "REJECT"):
            assert rule[:4] == ("iptables", "-w", "-A", "OUTPUT")


def test_multicast_and_limited_broadcast_are_rejected():
    rejected = _rejected(egress_rules(RESOLVERS))
    for net in ("224.0.0.0/4", "255.255.255.255/32"):
        assert any(IPv4Network(net).subnet_of(r) for r in rejected), net
    for address in ("224.0.0.251", "239.255.255.250", "255.255.255.255"):
        assert _covered(IPv4Address(address), rejected), address
    # Multicast is an explicit addition: ipaddress counts it as global.
    assert IPv4Address("224.0.0.251").is_global
    assert not _covered(IPv4Address("223.255.255.255"), rejected)


def test_loopback_and_established_come_first():
    rules = egress_rules(RESOLVERS)
    assert rules[0] == ("iptables", "-w", "-A", "OUTPUT", "-o", "lo", "-j", "ACCEPT")
    assert rules[1] == (
        "iptables", "-w", "-A", "OUTPUT",
        "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT",
    )  # fmt: skip


def test_dns_is_accepted_to_the_resolvers_only_before_any_reject():
    resolvers = ("10.0.0.53", "9.9.9.9")
    rules = egress_rules(resolvers)
    dns = [rule for rule in rules if "--dport" in rule]

    assert dns == [
        ("iptables", "-w", "-A", "OUTPUT", "-p", proto, "-d", server, "--dport", "53", "-j", "ACCEPT")
        for server in resolvers
        for proto in ("udp", "tcp")
    ]
    first_reject = min(i for i, rule in enumerate(rules) if rule[-1] == "REJECT")
    assert max(rules.index(rule) for rule in dns) < first_reject
    # A private resolver is reachable on port 53 only because its accept precedes the reject.
    assert _covered(IPv4Address("10.0.0.53"), _rejected(rules))


def test_ipv4_has_no_accept_other_than_loopback_established_and_dns():
    rules = egress_rules(RESOLVERS)
    accepts = [rule for rule in rules if rule[0] == "iptables" and rule[-1] == "ACCEPT"]
    assert len(accepts) == 2 + 2 * len(RESOLVERS)
    assert not any(rule[0] == "iptables" and "-P" in rule for rule in rules)


def test_ipv6_is_dropped():
    rules = egress_rules(RESOLVERS)
    ipv6 = [rule for rule in rules if rule[0] == "ip6tables"]

    assert ipv6 == [
        ("ip6tables", "-w", "-A", "OUTPUT", "-o", "lo", "-j", "ACCEPT"),
        ("ip6tables", "-w", "-P", "OUTPUT", "DROP"),
    ]


# --- rendered script --------------------------------------------------------

def _fake_tool(name: str, fail: bool) -> str:
    # iptables / ip6tables stand-in: log argv; fail always, or on rules containing KUN_TEST_FAIL_ARG.
    return f"""#!/bin/sh
echo "{name} $*" >> "$KUN_TEST_LOG"
{"exit 1" if fail else ""}
if [ -n "${{KUN_TEST_FAIL_ARG:-}}" ]; then
    case "$*" in *"$KUN_TEST_FAIL_ARG"*) exit 1 ;; esac
fi
exit 0
"""


def _run_script(
    tmp_path: Path,
    *,
    ip6_fails: bool = False,
    if_inet6: str | None = "",
    fail_arg: str = "",
) -> tuple[subprocess.CompletedProcess[str], list[str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, fail in (("iptables", False), ("ip6tables", ip6_fails)):
        tool = bin_dir / name
        tool.write_text(_fake_tool(name, fail))
        tool.chmod(0o755)
    sleep = bin_dir / "sleep"
    sleep.write_text('#!/bin/sh\necho "sleep $*" >> "$KUN_TEST_LOG"\n')
    sleep.chmod(0o755)

    inet6 = tmp_path / "if_inet6"
    if if_inet6 is not None:
        inet6.write_text(if_inet6)
    ready = tmp_path / "guard" / "ready"
    ready.parent.mkdir()
    log = tmp_path / "log"
    log.touch()

    script = tmp_path / "rules.sh"
    script.write_text(rules_script(RESOLVERS, ready_path=str(ready), if_inet6=str(inet6)))
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "KUN_TEST_LOG": str(log),
        "KUN_TEST_FAIL_ARG": fail_arg,
    }
    result = subprocess.run(
        ["/bin/sh", str(script)], env=env, capture_output=True, text=True, timeout=30, check=False
    )
    return result, log.read_text().splitlines(), ready


def _logged(rules: Sequence[tuple[str, ...]]) -> list[str]:
    return [" ".join(rule) for rule in rules]


def test_script_applies_every_rule_then_marks_ready_and_sleeps(tmp_path):
    result, log, ready = _run_script(tmp_path)

    assert result.returncode == 0, result.stderr
    assert log[:-1] == _logged(egress_rules(RESOLVERS))
    assert log[-1].startswith("sleep ")
    assert ready.exists()


def test_script_treats_a_netns_without_ipv6_addresses_as_blocked(tmp_path):
    result, log, ready = _run_script(tmp_path, ip6_fails=True, if_inet6="")

    assert result.returncode == 0, result.stderr
    assert ready.exists()
    assert log[-1].startswith("sleep ")
    assert "IPv6" in result.stderr


def test_script_treats_a_kernel_without_ipv6_as_blocked(tmp_path):
    result, _, ready = _run_script(tmp_path, ip6_fails=True, if_inet6=None)

    assert result.returncode == 0, result.stderr
    assert ready.exists()


def test_script_fails_when_ipv6_rules_fail_but_the_netns_has_ipv6(tmp_path):
    has_ipv6 = "00000000000000000000000000000001 01 80 10 80       lo\n"
    result, log, ready = _run_script(tmp_path, ip6_fails=True, if_inet6=has_ipv6)

    assert result.returncode != 0
    assert not ready.exists()
    assert not any(line.startswith("sleep") for line in log)


@pytest.mark.parametrize("fail_arg", ["-o lo", "ESTABLISHED", "--dport 53", "10.0.0.0/8", "240.0.0.0/4"])
def test_script_fails_on_any_ipv4_rule_error(tmp_path, fail_arg):
    result, log, ready = _run_script(tmp_path, fail_arg=fail_arg)

    assert result.returncode != 0
    assert not ready.exists()
    assert not any(line.startswith("sleep") for line in log)


def test_script_defaults_to_the_guard_paths():
    script = rules_script(RESOLVERS)
    assert READY_PATH in script
    assert "/proc/net/if_inet6" in script


def test_guard_entrypoint_runs_the_rules_path():
    files = {path.name: path.read_text() for path in Path(str(resolve_guard().context)).iterdir()}
    assert sorted(files) == ["Dockerfile", "entrypoint.sh"]
    assert f"RULES={RULES_PATH}\n" in files["entrypoint.sh"]
    assert re.search(r"^FROM alpine:[^@\s]+@sha256:[0-9a-f]{64}$", files["Dockerfile"], re.MULTILINE)
    assert re.search(r"^RUN apk add --no-cache iptables$", files["Dockerfile"], re.MULTILINE)


# --- KUN_DNS ----------------------------------------------------------------


def test_dns_defaults():
    assert DEFAULT_DNS == ("1.1.1.1", "8.8.8.8")
    assert dns_servers({}) == DEFAULT_DNS
    assert dns_servers({"KUN_DNS": ""}) == DEFAULT_DNS


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("9.9.9.9", ("9.9.9.9",)),
        ("9.9.9.9,149.112.112.112", ("9.9.9.9", "149.112.112.112")),
        (" 10.0.0.53 , 1.0.0.1 ", ("10.0.0.53", "1.0.0.1")),
    ],
)
def test_dns_parses_comma_separated_ipv4(value, expected):
    assert dns_servers({"KUN_DNS": value}) == expected


@pytest.mark.parametrize(
    "value",
    ["2606:4700:4700::1111", "dns.example", "1.1.1.1,,8.8.8.8", "1.1.1.1,", "1.1.1", "1.1.1.1 8.8.8.8", "01.1.1.1", ","],
)
def test_dns_rejects_invalid_values(value):
    with pytest.raises(InputError, match="KUN_DNS"):
        dns_servers({"KUN_DNS": value})


# --- docker -----------------------------------------------------------------
#
# These drive the production path: the executor's guard creation and readiness, its run dirs,
# agent spec and placed files, and DockerRuntime. Test-only changes (a network, a sysctl, dropped caps)
# go through GuardRuntime, which still builds argv with the production create_argv.

READY_TIMEOUT_S = 60
PROBE_PORT = 18080
V6_SUBNET = "fd00:6b75:6e::/64"
# Node's error codes: REJECT answers with ICMP port unreachable, so connect() fails at once with
# ECONNREFUSED; a packet that OUTPUT drops fails a local connect() with EPERM.
REFUSED = "ECONNREFUSED"
DROPPED = "EPERM"


class GuardRuntime(DockerRuntime):
    """DockerRuntime whose guard container gets extra ``docker create`` flags or other caps."""

    def __init__(self, extra: Sequence[str] = (), cap_add: tuple[str, ...] | None = None) -> None:
        super().__init__()
        self._extra = list(extra)
        self._cap_add = cap_add

    def create(self, spec: ContainerSpec) -> str:
        if spec.labels.get("kun.role") != "guard":
            return super().create(spec)
        if self._cap_add is not None:
            spec = dataclasses.replace(spec, cap_add=self._cap_add)
        argv = create_argv(spec)
        image = argv.index(spec.image)
        argv[image:image] = self._extra
        return self._call(argv, extra_env=spec.env, missing=NoSuchImage).stdout.decode().strip()


def _docker(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True).stdout.strip()


@contextmanager
def _executor(tmp_path: Path, rt: DockerRuntime) -> Iterator[tuple[World, Executor]]:
    world = make_world(tmp_path)
    with store.open_writer(world.results) as conn:
        yield world, Executor(rt, world.env(), world.bench(), DirectWriter(conn), guard_ready_s=READY_TIMEOUT_S)


def _labels(executor: Executor) -> dict[str, str]:
    return {**executor._labels, "kun.run": f"guard-test-{uuid.uuid4().hex[:8]}"}


@contextmanager
def _guard(rt: DockerRuntime, executor: Executor) -> Iterator[str]:
    """A guard from the executor's own builders, ready, removed on exit."""
    guard = executor._create_guard(_labels(executor))
    try:
        executor._ready_guard(guard, threading.Event())
        yield guard
    finally:
        rt.rm(guard)


@dataclasses.dataclass
class _Agent:
    spec: ContainerSpec
    # Copies the run's placed files into a created container, as the executor does.
    place: Callable[[str], None]
    uid: int
    gid: int
    home: str


def _agent(world: World, executor: Executor, guard: str) -> _Agent:
    """The candidate's production run dirs, agent spec and placed files, probed on the stock image."""
    name, cell = world.cell("candidate")
    run = executor._prepare(executor._start(cell, name))
    run.image_digest = executor._image(run.setup, "image_build")
    probe = run.probe = executor._probe_image(run.image_digest, run.adapter)
    run.snapshot = load_snapshot(world.results, None, None)
    placement = run.adapter.place(run.credentials, probe.facts)
    secrets = run.adapter.place(run.secrets, probe.facts)
    executor._prepare_dirs(run, probe)
    spec = executor._spec(run, probe, (placement, secrets), _labels(executor), guard)
    return _Agent(
        spec, lambda cid: executor._place_files(cid, probe, (placement, secrets)), probe.uid, probe.gid, probe.home
    )


def _run(
    rt: DockerRuntime, spec: ContainerSpec, tmp_path: Path, *command: str, place: Callable[[str], None] | None = None
) -> str:
    """``command`` in a container made from ``spec``, its entrypoint replaced; stdout stripped."""
    cid = rt.create(dataclasses.replace(spec, entrypoint=command[0], argv=command[1:]))
    try:
        if place is not None:
            place(cid)
        out, err = tmp_path / f"{cid}.out", tmp_path / f"{cid}.err"
        result = rt.run(cid, b"", out, err, timeout_s=60)
        assert result.exit_code == 0, err.read_text()
        return out.read_text().strip()
    finally:
        rt.rm(cid)


# Prints "open" when a TCP connect succeeds within the timeout, else the error code.
CONNECT_JS = """
const [host, port] = process.argv.slice(1);
const s = require('net').connect({host, port: +port, timeout: 3000});
s.on('connect', () => { console.log('open'); s.destroy(); });
s.on('timeout', () => { console.log('timeout'); s.destroy(); });
s.on('error', e => console.log(e.code));
"""
FETCH_JS = "fetch('https://example.com').then(r => console.log(r.status), e => console.log('error', e.cause?.code))"
LISTEN_JS = "require('net').createServer(s => s.end()).listen({port}, '{host}')"


def _connect(rt: DockerRuntime, spec: ContainerSpec, host: str, port: int, tmp_path: Path) -> str:
    return _run(rt, spec, tmp_path, "node", "-e", CONNECT_JS, host, str(port))


def _host_lan_ip() -> str:
    # The source address the host would use for a public destination; no packet is sent.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("1.1.1.1", 53))
        return probe.getsockname()[0]


def _ip6tables_policy(cid: str) -> str:
    return _docker("exec", cid, "ip6tables", "-S", "OUTPUT")


def _ip6tables_policy_drops(cid: str) -> int:
    """Packets the ip6tables OUTPUT DROP policy has dropped, from its "(policy DROP N packets" header."""
    header = _docker("exec", cid, "ip6tables", "-L", "OUTPUT", "-v", "-n", "-x").splitlines()[0]
    match = re.search(r"policy DROP (\d+) packets", header)
    assert match is not None, header
    return int(match.group(1))


@pytest.mark.docker
@pytest.mark.usefixtures("docker_images")
def test_docker_guard_on_ipv6_disabled_netns(tmp_path):
    rt = GuardRuntime(extra=["--sysctl", "net.ipv6.conf.all.disable_ipv6=1"])
    with _executor(tmp_path, rt) as (_, executor), _guard(rt, executor) as guard:
        assert rt.state(guard).status == "running"


@pytest.mark.docker
@pytest.mark.usefixtures("docker_images")
def test_docker_guard_without_net_admin_is_environment(tmp_path):
    rt = GuardRuntime(cap_add=())
    with _executor(tmp_path, rt) as (_, executor):
        guard = executor._create_guard(_labels(executor))
        try:
            with pytest.raises(Exception) as raised:
                executor._ready_guard(guard, threading.Event())
            assert getattr(raised.value, "failure_class", None) == "environment"
            assert "guard exited" in str(raised.value)
            state = rt.state(guard)
            assert state.status == "exited" and state.exit_code != 0
        finally:
            rt.rm(guard)


def test_agent_helper_builds_the_production_spec_and_placed_files_without_docker(tmp_path):
    """``_agent`` runs on the fake runtime, so its calls into the executor can't drift unseen."""
    world = make_world(tmp_path)
    with store.open_writer(world.results) as conn:
        executor = Executor(world.runtime, world.env(), world.bench(), DirectWriter(conn))
        agent = _agent(world, executor, "guard-cid")
        cid = world.runtime.create(dataclasses.replace(agent.spec, network=None))
        agent.place(cid)

    assert [mount.target for mount in agent.spec.mounts][:2] == ["/workspace", "/kun/output"]
    assert all(mount.source.is_dir() for mount in agent.spec.mounts)
    node = world.runtime.fs(cid).node(f"{agent.home}/.claude/extra.json")
    assert (node.uid, node.gid, node.mode) == (os.getuid(), os.getgid(), 0o600)


@pytest.mark.docker
@pytest.mark.usefixtures("docker_images")
def test_docker_placed_files_and_their_parents_belong_to_the_image_user(tmp_path):
    """The production placed files, copied in with docker cp -a: the files and every parent below
    the anchor are owned by the image user, and so are the bind-mounted run dirs."""
    rt = DockerRuntime()
    with _executor(tmp_path, rt) as (world, executor), _guard(rt, executor) as guard:
        agent = _agent(world, executor, guard)
        home = agent.home
        paths = [home, f"{home}/.claude", f"{home}/.claude/extra.json", "/workspace", "/kun/output"]
        lines = _run(rt, agent.spec, tmp_path, "stat", "-c", "%u:%g %a %n", *paths, place=agent.place)

    stats = {line.split(" ", 2)[2]: tuple(line.split(" ", 2)[:2]) for line in lines.splitlines()}
    owner = f"{agent.uid}:{agent.gid}"
    assert stats[f"{home}/.claude"] == (owner, "700")
    assert stats[f"{home}/.claude/extra.json"] == (owner, "600")
    assert stats["/workspace"][0] == owner
    assert stats["/kun/output"][0] == owner
    # $HOME is the image's own (useradd's); placing files leaves it alone.
    assert stats[home][0] == owner


@pytest.mark.docker
@pytest.mark.usefixtures("docker_images")
def test_docker_reachability_matrix(tmp_path):
    """Design section 3: no gateway, LAN, sibling or metadata; public Node fetch works. Each
    reject is ECONNREFUSED, and reachable targets have positive controls without the guard."""
    rt = DockerRuntime()
    stock = resolve_setup("stock", tmp_path / "setups").tag
    host = socket.create_server(("0.0.0.0", 0))
    host_port = host.getsockname()[1]
    sibling = None
    try:
        with _executor(tmp_path, rt) as (world, executor), _guard(rt, executor) as guard:
            agent = _agent(world, executor, guard)
            guarded, unguarded = agent.spec, dataclasses.replace(agent.spec, network=None)
            sibling = _docker("run", "-d", "--rm", stock, "node", "-e",
                              LISTEN_JS.format(port=PROBE_PORT, host="0.0.0.0"))  # fmt: skip
            sibling_ip = _docker("inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", sibling)
            gateway = _docker("inspect", "-f", "{{range .NetworkSettings.Networks}}{{.Gateway}}{{end}}", guard)
            lan = _host_lan_ip()

            # Positive controls: reachable from an unguarded container on the same bridge.
            assert _connect(rt, unguarded, sibling_ip, PROBE_PORT, tmp_path) == "open"
            host_reachable = _connect(rt, unguarded, gateway, host_port, tmp_path) == "open"

            assert _connect(rt, guarded, sibling_ip, PROBE_PORT, tmp_path) == REFUSED
            if host_reachable:
                assert _connect(rt, guarded, gateway, host_port, tmp_path) == REFUSED
                if not IPv4Address(lan).is_global:
                    assert _connect(rt, guarded, lan, host_port, tmp_path) == REFUSED
            assert _connect(rt, guarded, "10.0.0.1", 80, tmp_path) == REFUSED
            assert _connect(rt, guarded, "169.254.169.254", 80, tmp_path) == REFUSED
            # TCP to a multicast address fails in the kernel before any rule; never open.
            assert _connect(rt, guarded, "239.255.255.250", 1900, tmp_path) != "open"
            assert _run(rt, guarded, tmp_path, "node", "-e", FETCH_JS) == "200"
    finally:
        host.close()
        if sibling is not None:
            _docker("rm", "-f", sibling)


@pytest.mark.docker
@pytest.mark.usefixtures("docker_images")
def test_docker_ipv6_is_dropped_on_an_ipv6_network(tmp_path):
    """On an --ipv6 network a v6 listener is reachable without the guard and dropped with it."""
    network = f"kun-test-v6-{uuid.uuid4().hex[:8]}"
    _docker("network", "create", "--ipv6", "--subnet", V6_SUBNET, network)
    rt = GuardRuntime(extra=["--network", network])
    stock = resolve_setup("stock", tmp_path / "setups").tag
    listener = None
    try:
        with _executor(tmp_path, rt) as (world, executor), _guard(rt, executor) as guard:
            assert "-P OUTPUT DROP" in _ip6tables_policy(guard)
            agent = _agent(world, executor, guard)
            listener = _docker("run", "-d", "--rm", "--network", network, stock, "node", "-e",
                               LISTEN_JS.format(port=PROBE_PORT, host="::"))  # fmt: skip
            address = _docker(
                "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.GlobalIPv6Address}}{{end}}", listener
            )
            assert ipaddress.ip_address(address).version == 6

            unguarded = dataclasses.replace(agent.spec, network=network)
            assert _connect(rt, unguarded, address, PROBE_PORT, tmp_path) == "open"
            # Timeout is accepted: on some kernels (7.0) the drop doesn't return EPERM to connect().
            drops = _ip6tables_policy_drops(guard)
            assert _connect(rt, agent.spec, address, PROBE_PORT, tmp_path) in (DROPPED, "timeout")
            assert _ip6tables_policy_drops(guard) > drops
    finally:
        if listener is not None:
            _docker("rm", "-f", listener)
        _docker("network", "rm", network)
