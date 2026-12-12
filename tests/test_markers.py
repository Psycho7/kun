"""The docker and live markers skip themselves when their environment is missing."""

from pathlib import Path

import pytest

CONFTEST = Path(__file__).with_name("conftest.py")

INI = """
[pytest]
markers =
    docker: needs a working Docker daemon
    live: makes live model calls
"""

MARKED_TESTS = """
import pytest

@pytest.mark.docker
def test_docker():
    pass

@pytest.mark.live
def test_live():
    pass

def test_plain():
    pass
"""


@pytest.fixture
def suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    pytester.makeini(INI)
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makepyfile(test_marked=MARKED_TESTS)
    monkeypatch.delenv("KUN_LIVE", raising=False)
    return pytester


def _fake_docker(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, exit_code: int) -> None:
    bin_dir = pytester.mkdir("fakebin")
    docker = bin_dir / "docker"
    docker.write_text(f"#!/bin/sh\nexit {exit_code}\n")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))


def test_docker_skips_when_docker_is_missing(suite, monkeypatch):
    monkeypatch.setenv("PATH", str(suite.mkdir("emptybin")))
    suite.runpytest("-rs").assert_outcomes(passed=1, skipped=2)


def test_docker_skips_when_docker_info_fails(suite, monkeypatch):
    _fake_docker(suite, monkeypatch, exit_code=1)
    result = suite.runpytest("-rs")
    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines(["*docker info*"])


def test_docker_runs_when_docker_info_succeeds(suite, monkeypatch):
    _fake_docker(suite, monkeypatch, exit_code=0)
    suite.runpytest().assert_outcomes(passed=2, skipped=1)


def test_live_runs_only_with_kun_live_1(suite, monkeypatch):
    _fake_docker(suite, monkeypatch, exit_code=0)
    monkeypatch.setenv("KUN_LIVE", "1")
    suite.runpytest().assert_outcomes(passed=3)


def test_live_skips_for_other_kun_live_values(suite, monkeypatch):
    _fake_docker(suite, monkeypatch, exit_code=0)
    monkeypatch.setenv("KUN_LIVE", "true")
    result = suite.runpytest("-rs")
    result.assert_outcomes(passed=2, skipped=1)
    result.stdout.fnmatch_lines(["*KUN_LIVE=1*"])
