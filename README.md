# Kun

Kun runs coding agents on the same tasks and compares the results.

You describe a benchmark: a few tasks, a rubric, and a set of candidates. A task is a prompt, usually about a git repository at a pinned commit. A candidate is a harness (the agent CLI: Claude Code or Codex), a model and a reasoning effort. Kun runs every candidate on every task, has juror agents score each result against the rubric, and prints a report.

- **Isolated runs.** Each run gets a fresh Docker container that can reach the public internet but not your local network.
- **Scored by agents.** A juror is configured like a candidate. A task can also include hidden check scripts that the candidate never sees, for a pass/fail verdict.
- **Cached.** Results are stored per run. When you change a prompt or add a candidate, only the affected runs are redone.

Kun is alpha software. Its formats and commands may change between releases.

## Requirements

- Linux
- Docker Engine (`docker-ce`), rootful, with your user in the `docker` group so that `docker info` works without sudo. Rootless Docker is not supported.
- Python 3.12 or newer
- git 2.51.2 or newer
- For the example below: the `claude` and `codex` CLIs, to create its two logins

## Install

```sh
uv tool install kun-bench
# or
pipx install kun-bench
```

The package is `kun-bench`; the command it installs is `kun`.

## Quick start

In the shipped example, two models each write a design document for an architecture decision in each of three open-source repositories, and then both models score the documents. It makes real model calls: 6 candidate runs and 12 juror runs.

**1. Create the benchmark.**

```sh
kun init demo
```

This copies the example into `demo/`, clones its three task repositories, and writes a credentials template to `~/.config/kun/credentials.toml`.

**2. Add credentials.** Open that file and fill in the two entries the example needs:

```toml
[anthropic]
env = { CLAUDE_CODE_OAUTH_TOKEN = "..." }    # from `claude setup-token`

[openai]
files = { ".codex/auth.json" = "~/.config/kun/codex/auth.json" }
```

The `openai` entry points at a separate Codex login for Kun. Create it with:

```sh
mkdir -p ~/.config/kun/codex
CODEX_HOME=~/.config/kun/codex codex login
```

Keep it separate from your own `~/.codex`: Kun writes refreshed tokens back to this file.

**3. Run it.**

```sh
kun run demo --dry-run    # lists what would run; needs no Docker
kun run demo
```

To try one task first, add `--task mitt-once`. The first run also builds the Docker image the agents run in. If a run fails or you stop it, run the same command again: failed and unfinished runs are retried, and finished ones are kept.

**4. Read the report.**

```sh
kun report demo
```

For each task and candidate, the report shows the mean score and the score per rubric item, along with failures and token usage. Each run's transcript and output are under `demo/results/runs/`.

## Your own benchmark

A benchmark is plain files. `benchmark.toml` defines the candidates, the jurors and the rubric. It must have an `[output]` table that declares `files`, `workspace = true` or both, and at least one `[[rubric]]` item when it has jurors. Each directory under `tasks/` is one task: a `prompt.md`, a `task.toml` naming the repository and commit, and optionally a hidden check at `checks/run`. Edit them and run `kun run` again.

`kun --help` lists every command.
