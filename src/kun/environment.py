"""The user's environment: the kun config dir and what it holds. No Docker, no network."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from kun.benchmark import Entry
from kun.catalog import Catalog, load_catalog
from kun.credentials import Credentials, load_credentials
from kun.credentials import Entry as CredentialsEntry
from kun.guard import dns_servers

APP = "kun"
CATALOG = "catalog.toml"
CREDENTIALS = "credentials.toml"
SETUPS = "setups"


def default_config_dir() -> Path:
    """``$XDG_CONFIG_HOME/kun``, else ``~/.config/kun``; an empty XDG_CONFIG_HOME counts as unset."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / APP


@dataclass(frozen=True)
class Environment:
    config_dir: Path
    catalog: Catalog
    credentials: Credentials
    setups_dir: Path
    # Guard resolvers, from KUN_DNS.
    dns: tuple[str, ...]

    def credentials_for(self, entry: Entry) -> tuple[str, CredentialsEntry | None]:
        """The credentials entry ``entry`` uses, by name (its own, else its model's family), and
        that entry, None when the credentials file has no such entry."""
        family, _ = self.catalog.lookup(entry.model)
        return entry.credentials or family, self.credentials.resolve(entry.credentials, family)

    @classmethod
    def load(cls, config_dir: Path | None = None) -> Environment:
        """Read the config dir; every file in it is optional."""
        root = default_config_dir() if config_dir is None else config_dir
        override = root / CATALOG
        return cls(
            config_dir=root,
            catalog=load_catalog(override if override.exists() else None),
            credentials=load_credentials(root / CREDENTIALS),
            setups_dir=root / SETUPS,
            dns=dns_servers(os.environ),
        )
