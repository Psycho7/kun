# Kun

Compares model and harness configurations on design and coding benchmarks.

## Commands

- `uv sync`: install the package and dev group into `.venv/`
- `uv run pytest`: run the tests; `docker` and `live` tests skip themselves
- `uv run pytest -m docker`: Docker tests; they run only when `docker info` succeeds
- `KUN_LIVE=1 uv run pytest -m live`: live tests (real model calls, real credentials)
- `uv build`: build the sdist and wheel into `dist/`
- `uv run kun --help`: the CLI

## Conventions

- pydantic is the only runtime dependency, and pytest is the only dev dependency. Ask before adding another.
- Docker and git are called as executables, never through Python libraries.
- Write each acceptance criterion as a test before writing the code that meets it.
- Mark tests that need Docker with `docker` and tests that make live calls with `live`. Markers are strict.
- One Conventional Commit per task, scoped by module, e.g. `feat(catalog): ...`.

## Names

| Thing | Name |
|---|---|
| Package and CLI | `kun` |
| User config | `~/.config/kun/` |
| Container paths | `/kun/output`, `/kun/input`, `/kun/checks` |
| DNS env var | `KUN_DNS` |
| Images | `kun-setup/<name>:<digest16>`, `kun-guard:<digest16>` |
| Container labels | `kun.*` |
