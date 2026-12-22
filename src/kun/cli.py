"""The kun command line."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
import contextlib
import dataclasses
from datetime import UTC, datetime
from importlib import metadata
import os
from pathlib import Path
import signal
import sqlite3
import sys
import threading
from typing import NoReturn

from kun import (
    Benchmark,
    Cell,
    Dispatched,
    EntryStopped,
    Environment,
    Finished,
    ImageChanged,
    InputError,
    Plan,
    Runtime,
    SchedulerEvent,
    Summary,
    Throttled,
    WriteBack,
    build_setup,
    init_example,
    list_setups,
    load_benchmark,
    new_setup,
    plan,
    read_report,
    render,
    run,
)

# Bad input, a database error or an I/O error, including a results dir held by another process.
INPUT_EXIT = 2
# The shell convention for a process ended by a signal: 128 + its number.
SIGNAL_EXIT_BASE = 128
# Where a run's artifacts live, relative to its benchmark.
RUN_DIRS = "results/runs"
# Stopped like Ctrl-C.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP)
# During a run the first of these stops it; later ones change nothing.
RUN_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
DIGEST16 = 16
DEFAULT_EXAMPLE = "design"
SKIP_HELP = "leave candidate or juror NAME out, as if it were not in benchmark.toml; repeatable"
DOCKER = "docker"
DOCKER_NOT_FOUND = "docker not found: install docker-ce (see README Requirements)"
EXIT_CODES = """\
exit codes:
  0      everything ran ok
  1      a run failed or a cell was not started
  2      bad input or usage, a database, I/O or Docker error before any cell ran
  128+n  stopped by signal n
"""


class _Stopped(KeyboardInterrupt):
    """SIGTERM or SIGHUP, taking the same path as Ctrl-C."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def _stop(signum: int, frame: object) -> None:
    raise _Stopped(signum)


def _docker_missing(exc: BaseException | None) -> bool:
    """Whether ``exc`` was caused, at any depth, by the docker binary not being found."""
    while exc is not None:
        if isinstance(exc, FileNotFoundError) and exc.filename == DOCKER:
            return True
        exc = exc.__cause__
    return False


def guard(command: Callable[[], int]) -> NoReturn:
    """Run ``command`` and exit with its code; expected errors print ``kun: <msg>`` and exit 2."""
    previous = {signum: signal.signal(signum, _stop) for signum in STOP_SIGNALS}
    try:
        code = command()
    except KeyboardInterrupt as exc:
        # After SIGHUP the terminal may be gone; the exit code still matters.
        with contextlib.suppress(OSError):
            print("kun: interrupted", file=sys.stderr)
        code = SIGNAL_EXIT_BASE + getattr(exc, "signum", signal.SIGINT)
    except (InputError, sqlite3.Error, OSError) as exc:
        print(f"kun: {DOCKER_NOT_FOUND if _docker_missing(exc) else exc}", file=sys.stderr)
        code = INPUT_EXIT
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    raise SystemExit(code)


def _init(args: argparse.Namespace) -> int:
    credentials = init_example(args.dir, args.example)
    print(f"created {args.dir}; fill in {credentials}")
    return 0


def _print_plan(result: Plan) -> None:
    for entry in result.entries:
        flag = ", no credentials" if entry.no_credentials else ""
        print(f"{entry.role} {entry.name} (credentials {entry.credentials}{flag})")
        for cell in entry.missing:
            of = f" of candidate {cell.candidate}" if cell.candidate else ""
            print(f"  missing {cell.kind} {cell.task_id} sample {cell.sample}{of}")
        if entry.pending:
            print(f"  pending {entry.pending} cell(s) until their candidates run")
    for warning in result.warnings:
        print(f"warning {warning}")


def _runtime() -> Runtime | None:
    """The container runtime; None is the docker CLI. Tests replace this."""
    return None


def _describe(cell: Cell, entry: str | None) -> str:
    who = f" ({entry})" if entry is not None else ""
    of = f" of candidate {cell.candidate}" if cell.candidate else ""
    return f"{cell.kind} {cell.task_id} sample {cell.sample}{who}{of}"


def _reset(reset_at: int | None) -> str:
    if reset_at is None:
        return ""
    return f", resets {datetime.fromtimestamp(reset_at, UTC).isoformat()}"


def _render(event: SchedulerEvent) -> str:
    match event:
        case Dispatched(cell=cell, entry=entry):
            return f"start {_describe(cell, entry)}"
        case Finished(cell=cell, entry=entry, outcome=outcome):
            if outcome.skip_reason is not None:
                return f"skipped {_describe(cell, entry)}: {outcome.skip_reason}"
            failure = outcome.failure
            if failure is None:
                return f"ok {_describe(cell, entry)}"
            lines = failure.error.splitlines()
            detail = f": {lines[0]}" if lines else ""
            # A run stopped before its row was written has no artifact dir.
            where = f" ({RUN_DIRS}/{outcome.run_id})" if outcome.row_id is not None else ""
            return f"failed {_describe(cell, entry)}: {failure.failure_class}{detail}{where}"
        case Throttled(credentials=name, cell=cell, wait_s=wait_s, attempts=attempts):
            return f"throttled {name}: {_describe(cell, None)} attempt {attempts}, pausing {wait_s:g} s"
        case EntryStopped(credentials=name, reason=reason, reset_at=reset_at):
            return f"stopped {name}: {reason}{_reset(reset_at)}"
        case WriteBack(credentials=name, message=message):
            return f"warning {name}: {message}"
        case ImageChanged(entry=entry, setup=setup, image=image, recorded=recorded):
            return (
                f"warning {entry}: runs on image {image} of setup {setup}, "
                f"its earlier runs on {', '.join(recorded)}"
            )
    raise AssertionError(f"unexpected event {event!r}")


def _print_summary(summary: Summary, warnings: list[WriteBack]) -> None:
    for job in summary.failed:
        print(f"failed {_describe(job.cell, job.entry)}")
    for item in summary.not_started:
        print(f"not started {_describe(item.cell, item.entry)}: {item.reason}{_reset(item.reset_at)}")
    for warning in warnings:
        print(f"warning {warning.credentials}: {warning.message}")
    print(f"{summary.ok} ok, {len(summary.failed)} failed, {len(summary.not_started)} not started")


@contextlib.contextmanager
def _stop_on_signals(stop: threading.Event) -> Iterator[list[int]]:
    """The first signal stops dispatch and running cells, which are still collected. Yields the
    signals received, first first.

    The handler runs on the main thread between bytecodes, possibly while that thread holds
    the lock inside ``stop.wait``, so it only records the number and writes a byte to a pipe:

        signal -> handler (append, write byte) -> pipe -> watcher thread -> stop
    """
    received: list[int] = []
    read_fd, write_fd = os.pipe()

    def handle(signum: int, frame: object) -> None:
        received.append(signum)
        os.write(write_fd, bytes([signum]))

    def watch() -> None:
        # One byte per signal; an empty read means the writing end closed.
        while os.read(read_fd, 1):
            stop.set()

    watcher = threading.Thread(target=watch, name="kun-signals", daemon=True)
    watcher.start()
    previous = {signum: signal.signal(signum, handle) for signum in RUN_SIGNALS}
    try:
        yield received
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        os.close(write_fd)
        watcher.join()
        os.close(read_fd)


def _lane_jobs(text: str) -> tuple[str, int]:
    """``NAME=N`` for --lane-jobs: a credentials entry name and its worker count."""
    name, _, count = text.partition("=")
    if not name or not count.isdigit():
        raise argparse.ArgumentTypeError(f"expected NAME=N, got {text!r}")
    return name, int(count)


def _load(args: argparse.Namespace) -> Benchmark:
    """The benchmark less its --skip entries; the stored rows of a skipped entry stay."""
    bench = load_benchmark(args.bench)
    if not args.skip:
        return bench
    unknown = sorted(set(args.skip) - bench.candidates.keys() - bench.jurors.keys())
    if unknown:
        raise InputError(f"--skip: no entry named {', '.join(unknown)} in {bench.root}")
    candidates = {name: entry for name, entry in bench.candidates.items() if name not in args.skip}
    if not candidates:
        raise InputError("--skip leaves no candidates")
    jurors = {name: entry for name, entry in bench.jurors.items() if name not in args.skip}
    return dataclasses.replace(bench, candidates=candidates, jurors=jurors)


def _run(args: argparse.Namespace) -> int:
    bench, env = _load(args), Environment.load()
    if args.dry_run:
        _print_plan(plan(bench, env, task=args.task))
        return 0

    stop = threading.Event()
    warnings: list[WriteBack] = []
    summary: Summary
    with _stop_on_signals(stop) as received:
        events = run(
            bench, env, jobs=args.jobs, lane_jobs=dict(args.lane_jobs), task=args.task, stop=stop,
            runtime=_runtime(),
            signal_number=lambda: received[0] if received else None,
        )
        # Closed even when printing fails (a broken pipe after SIGHUP), so in-flight runs
        # stop and the runner releases the results lock before the exit.
        with contextlib.closing(events):
            for event in events:
                if isinstance(event, Summary):
                    summary = event
                    continue
                if isinstance(event, WriteBack):
                    warnings.append(event)
                print(_render(event), flush=True)

    _print_summary(summary, warnings)
    if received:
        print("kun: interrupted", file=sys.stderr)
        return SIGNAL_EXIT_BASE + received[0]
    return summary.exit_code


def _report(args: argparse.Namespace) -> int:
    bench, env = _load(args), Environment.load()
    print(render(read_report(bench, env, task=args.task)), end="")
    return 0


def _setup_build(args: argparse.Namespace) -> int:
    image = build_setup(args.name, Environment.load(), args.rebuild, runtime=_runtime())
    print(f"built {image.tag} ({image.image_id})")
    return 0


def _setup_list(args: argparse.Namespace) -> int:
    malformed = False
    for image in list_setups(Environment.load(), _runtime()):
        if image.error is not None:
            malformed = True
            print(f"{image.name}  error: {image.error}")
            continue
        if not image.known:
            local = "unknown"
        else:
            local = "absent" if image.image_id is None else "present"
        print(f"{image.name}  {image.digest[:DIGEST16]}  {local}")
    return INPUT_EXIT if malformed else 0


def _setup_new(args: argparse.Namespace) -> int:
    print(f"created {new_setup(args.name, Environment.load())}")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kun",
        description="Compare model and harness configurations on benchmarks.",
        epilog=EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"kun {metadata.version('kun-bench')}")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="create a benchmark from a shipped example")
    init.add_argument("dir", type=Path)
    init.add_argument(
        "--example", default=DEFAULT_EXAMPLE, choices=["design"], help="shipped example (default: %(default)s)"
    )
    init.set_defaults(handler=_init)

    run = commands.add_parser("run", help="run a benchmark's missing cells")
    run.add_argument("bench", type=Path)
    run.add_argument("--dry-run", action="store_true", help="list the missing cells, run nothing")
    run.add_argument(
        "--jobs", type=int, metavar="N", help="run at most N cells at once (default: from host CPUs and RAM)"
    )
    run.add_argument(
        "--lane-jobs", type=_lane_jobs, action="append", default=[], metavar="NAME=N",
        help="run at most N cells at once on credentials entry NAME (default: 1); repeatable",
    )
    run.add_argument("--task", metavar="ID", help="run only the cells of task ID")
    run.add_argument("--skip", action="append", default=[], metavar="NAME", help=SKIP_HELP)
    run.set_defaults(handler=_run)

    report_parser = commands.add_parser("report", help="print a benchmark's report")
    report_parser.add_argument("bench", type=Path)
    report_parser.add_argument("--task", metavar="ID", help="report only task ID")
    report_parser.add_argument("--skip", action="append", default=[], metavar="NAME", help=SKIP_HELP)
    report_parser.set_defaults(handler=_report)

    setup = commands.add_parser(
        "setup", help="build, list or create setups",
        description="Build, list or create setups. A setup's image must run as a non-root user with "
        "the host user's uid and gid; Kun passes them to the build as the UID and GID build args.",
    )
    setup_commands = setup.add_subparsers(dest="setup_command", required=True)

    setup_build = setup_commands.add_parser("build", help="build a setup's image, running no cells")
    setup_build.add_argument("name")
    setup_build.add_argument(
        "--rebuild", action="store_true", help="build even if the tag exists, with --no-cache --pull"
    )
    setup_build.set_defaults(handler=_setup_build)

    setup_list = setup_commands.add_parser(
        "list", help="list setups with their context digest and whether the image is built"
    )
    setup_list.set_defaults(handler=_setup_list)

    setup_new = setup_commands.add_parser("new", help="create a user setup from stock's context")
    setup_new.add_argument("name")
    setup_new.set_defaults(handler=_setup_new)

    args = parser.parse_args(argv)
    guard(lambda: args.handler(args))
