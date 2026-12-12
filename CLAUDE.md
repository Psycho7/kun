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

## Workflow

- Branches follow [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow): branch from `main`, open a pull request, and squash-merge it once CI passes. The pull request title becomes the commit message, so write it as a [Conventional Commit](https://www.conventionalcommits.org/).
- Versions follow [SemVer](https://semver.org/).
- To release, merge a pull request that sets `version` in `pyproject.toml`, then tag `main`: `git switch main && git pull && git tag vX.Y.Z && git push origin vX.Y.Z`. The tag starts `.github/workflows/release.yml`, which builds the package and uploads it to PyPI once the `pypi` environment is approved.

## Names

| Thing | Name |
|---|---|
| Package and CLI | `kun` |
| PyPI distribution | `kun-bench` |
| User config | `~/.config/kun/` |
| Container paths | `/kun/output`, `/kun/input`, `/kun/checks` |
| DNS env var | `KUN_DNS` |
| Images | `kun-setup/<name>:<digest16>`, `kun-guard:<digest16>` |
| Container labels | `kun.*` |
