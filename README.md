# Kun

Kun benchmarks coding-agent setups: harness, model, effort, and the Docker image the harness runs in. Each candidate run gets a fresh, isolated container with public-internet-only egress. Juror agents score each output against a rubric, and optional hidden checks give a pass/fail verdict. Results are cached per cell, so `kun run` only executes what is missing or invalidated by an edit.

Kun is alpha software: its formats and commands may change between releases.

## Requirements

- Linux
- Rootful `docker-ce` (from Docker's apt repository) with your user in the `docker` group, so `docker info` works without sudo. Rootless Docker is not supported.
- Python 3.12+
- git 2.51.2 or later
- For the Codex ChatGPT route only: `codex` on the host, to create Kun's own login

## Install

```sh
uv tool install kun
# or
pipx install kun
```

## Quick start

```sh
kun init demo                      # copies the example benchmark, clones its 3 task repos,
                                   # writes ~/.config/kun/credentials.toml (0600) if absent
$EDITOR ~/.config/kun/credentials.toml
kun run demo --dry-run             # list missing cells; needs no Docker, flags missing credentials
kun run demo                       # builds the stock image if needed, then runs every missing cell
kun report demo
```

The example needs the `anthropic` and `openai` entries, and the credentials file has a commented template for each. The `anthropic` token comes from `claude setup-token`. Create the Codex login with `mkdir -p ~/.config/kun/codex && CODEX_HOME=~/.config/kun/codex codex login` (Codex won't create the directory itself), and keep it separate from your own `~/.codex`, because Codex rotates refresh tokens.

Results go to `demo/results/`. Run `kun --help` for the other commands.
