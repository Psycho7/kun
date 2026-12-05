"""Auto-skip rules for the docker and live markers, the docker tests' images, and the shared
world and env fixtures."""

import functools
import os
from pathlib import Path
import subprocess

import pytest
from world_fixtures import World, make_world

from kun.environment import Environment
from kun.runtime import DockerRuntime
from kun.setups import STOCK, build_image, resolve_guard, resolve_setup

DOCKER_INFO_TIMEOUT_S = 30
LIVE_ENV = "KUN_LIVE"


@functools.cache
def docker_available() -> bool:
    try:
        result = subprocess.run(
            ["docker", "info"], capture_output=True, timeout=DOCKER_INFO_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False

    return result.returncode == 0


def live_enabled() -> bool:
    return os.environ.get(LIVE_ENV) == "1"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "docker" in item.keywords and not docker_available():
            item.add_marker(pytest.mark.skip(reason="`docker info` failed"))
        if "live" in item.keywords and not live_enabled():
            item.add_marker(pytest.mark.skip(reason=f"set {LIVE_ENV}=1 to run live tests"))


@pytest.fixture(scope="session")
def docker_images(tmp_path_factory: pytest.TempPathFactory) -> None:
    """The guard and stock images, built when missing, as the runner builds them before dispatch;
    the executor only inspects them."""
    runtime = DockerRuntime()
    build_image(runtime, resolve_guard())
    build_image(runtime, resolve_setup(STOCK, tmp_path_factory.mktemp("setups")))


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


@pytest.fixture
def env(tmp_path: Path) -> Environment:
    return Environment.load(tmp_path / "config")
