"""Setup resolution and the deterministic build-context tar whose SHA-256 keys each image."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from importlib import resources
from importlib.resources.abc import Traversable
import os
from pathlib import Path
import stat
import tarfile
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from kun import tars
from kun.core import InputError, SetupName, tail
from kun.runtime import BuildError, DockerRuntime, NoSuchImage, Runtime, RuntimeFailure

if TYPE_CHECKING:
    from kun.environment import Environment

STOCK = "stock"
DIGEST16 = 16
SETUP_TAG_PREFIX = "kun-setup/"
GUARD_TAG_REPO = "kun-guard"

_SETUP_NAME = TypeAdapter(SetupName)


@dataclass(frozen=True)
class Setup:
    """A resolved build context: ``context`` may be package data, so it is a Traversable."""

    name: str
    context: Traversable
    digest: str
    tag: str


def _data() -> Traversable:
    return resources.files("kun") / "data"


def _entries(context: Traversable, prefix: str = "") -> list[tuple[str, Traversable]]:
    found: list[tuple[str, Traversable]] = []
    for child in context.iterdir():
        rel = f"{prefix}{child.name}"
        found.append((rel, child))
        if child.is_dir() and not (isinstance(child, Path) and child.is_symlink()):
            found.extend(_entries(child, f"{rel}/"))
    return found


def _is_exec(entry: Traversable) -> bool:
    # A non-filesystem Traversable (e.g. a zipped wheel) carries no mode; treat it as plain.
    if not isinstance(entry, Path):
        return False
    return bool(entry.stat().st_mode & tars.EXEC_BITS)


def _is_link(rel: str, entry: Traversable, symlinks: bool) -> bool:
    if not isinstance(entry, Path):
        return False
    mode = entry.lstat().st_mode
    if stat.S_ISLNK(mode):
        if not symlinks:
            raise InputError(f"{entry}: symlink in a setup context")
        return True
    if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
        raise InputError(f"{entry}: {rel} is neither a file nor a directory")
    return False


def context_tar(context: Traversable, *, symlinks: bool = False) -> bytes:
    """Tar ``context`` deterministically: sorted, zero mtime and owners, modes 0644/0755 by exec bit.

    ``.dockerignore`` is not applied; every file counts. A symlink is an error unless ``symlinks``,
    which stores it as a link member (mode 0777, its target text) without following it.
    """
    return tars.pack(_context_members(context, symlinks))


def _context_members(
    context: Traversable, symlinks: bool
) -> Iterator[tuple[tarfile.TarInfo, bytes | None]]:
    for rel, entry in sorted(_entries(context)):
        if _is_link(rel, entry, symlinks):
            info = tars.member(rel, tarfile.SYMTYPE, tars.LINK_MODE)
            info.linkname = os.readlink(entry)
            yield info, None
        elif entry.is_dir():
            yield tars.member(rel, tarfile.DIRTYPE, tars.DIR_MODE), None
        else:
            data = entry.read_bytes()
            yield tars.member(rel, mode=tars.EXEC_MODE if _is_exec(entry) else tars.FILE_MODE), data


def _digest(context: Traversable) -> str:
    return hashlib.sha256(context_tar(context)).hexdigest()


def _user_context(name: str, user_setups_dir: Path) -> Path:
    context = user_setups_dir / name
    if context.is_symlink():
        raise InputError(f"{context}: setup context is a symlink")
    if not context.is_dir():
        raise InputError(f"setup {name!r}: no directory {context}")
    return context


def _check_name(name: str) -> None:
    try:
        _SETUP_NAME.validate_python(name)
    except ValidationError as exc:
        raise InputError(
            f"setup name {name!r} must be lowercase letters and digits, "
            "with single '.', '_' or '-' between them"
        ) from exc


def resolve_setup(name: str, user_setups_dir: Path) -> Setup:
    """Resolve ``name`` to its context: ``stock`` from package data, others from ``user_setups_dir``."""
    _check_name(name)
    if os.path.lexists(user_setups_dir / STOCK):
        raise InputError(f"{user_setups_dir / STOCK}: a user setup may not be named {STOCK!r}")

    if name == STOCK:
        context: Traversable = _data() / "setups" / STOCK
    else:
        context = _user_context(name, user_setups_dir)

    digest = _digest(context)
    return Setup(name, context, digest, f"{SETUP_TAG_PREFIX}{name}:{digest[:DIGEST16]}")


def resolve_guard() -> Setup:
    """The packaged guard context, tagged ``kun-guard:<digest16>``."""
    context = _data() / "guard"
    digest = _digest(context)
    return Setup("guard", context, digest, f"{GUARD_TAG_REPO}:{digest[:DIGEST16]}")


@dataclass(frozen=True)
class SetupImage:
    """A setup's image tag and what Docker holds for it locally."""

    name: str
    digest: str
    tag: str
    # The tag's local image ID; None when it is not built, or when Docker could not be asked.
    image_id: str | None
    # False when Docker could not be asked, so whether the tag exists is unknown.
    known: bool = True
    # Why the setup could not be resolved; digest, tag and image_id are then empty.
    error: str | None = None


def build_image(runtime: Runtime, setup: Setup, *, rebuild: bool = False) -> str:
    """The image ID for ``setup``'s tag, built from its context when missing or when ``rebuild``
    (``--no-cache --pull``). Raises BuildError when the build fails or the context changed
    since resolution."""
    if not rebuild:
        try:
            return runtime.inspect_image(setup.tag).id
        except NoSuchImage:
            pass

    # The tag names the digest taken at resolution; a context edited since would build other
    # bytes under that tag, which later runs then reuse.
    context = context_tar(setup.context)
    if hashlib.sha256(context).hexdigest() != setup.digest:
        message = f"{setup.context}: context changed since {setup.tag} was resolved; run again"
        raise BuildError(message, f"{message}\n")
    runtime.build(setup.tag, context, rebuild=rebuild)
    return runtime.inspect_image(setup.tag).id


def build_setup(
    name: str, env: Environment, rebuild: bool = False, *, runtime: Runtime | None = None
) -> SetupImage:
    """Build setup ``name``'s image when its tag is missing, or always with ``rebuild``.
    Runs no cells. Docker failing, the build included, is an InputError."""
    setup = resolve_setup(name, env.setups_dir)
    try:
        image_id = build_image(runtime or DockerRuntime(), setup, rebuild=rebuild)
    except BuildError as exc:
        raise InputError(f"{exc}\n{tail(exc.log)}") from exc
    except RuntimeFailure as exc:
        raise InputError(str(exc)) from exc
    return SetupImage(setup.name, setup.digest, setup.tag, image_id)


def _setup_names(user_setups_dir: Path) -> list[str]:
    if not user_setups_dir.is_dir():
        return [STOCK]
    # Plain files (editor droppings, notes) are not setups; symlinks are, and fail resolution.
    users = [
        path.name for path in user_setups_dir.iterdir() if path.is_dir() or path.is_symlink()
    ]
    return sorted({STOCK, *users})


def list_setups(env: Environment, runtime: Runtime | None = None) -> list[SetupImage]:
    """Stock and every user setup, by name, with whether each tag is built locally. When Docker
    is missing or not answering, every entry is ``known=False`` instead of an error. A setup
    that fails to resolve is listed with its ``error`` instead of stopping the listing."""
    runtime = runtime or DockerRuntime()
    docker = True
    found: list[SetupImage] = []
    for name in _setup_names(env.setups_dir):
        try:
            setup = resolve_setup(name, env.setups_dir)
        except InputError as exc:
            found.append(SetupImage(name, "", "", None, known=False, error=str(exc)))
            continue

        image_id = None
        if docker:
            try:
                image_id = runtime.inspect_image(setup.tag).id
            except NoSuchImage:
                pass
            except RuntimeFailure:
                docker = False
        found.append(SetupImage(setup.name, setup.digest, setup.tag, image_id, known=docker))
    return found


def new_setup(name: str, env: Environment) -> Path:
    """Copy stock's context to a new user setup ``name``; returns its directory."""
    _check_name(name)
    if name == STOCK:
        raise InputError(f"{STOCK!r} is the shipped setup; pick another name")

    dest = env.setups_dir / name
    if os.path.lexists(dest):
        raise InputError(f"{dest}: setup {name!r} already exists")

    dest.mkdir(parents=True)
    for rel, entry in sorted(_entries(_data() / "setups" / STOCK)):
        target = dest / rel
        if entry.is_dir():
            target.mkdir()
            continue
        target.write_bytes(entry.read_bytes())
        if _is_exec(entry):
            target.chmod(tars.EXEC_MODE)
    return dest
