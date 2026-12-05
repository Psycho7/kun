# Kun stock setup: Claude Code and Codex on Debian slim with python3, Node, Go, git, ripgrep
# and jq, run as the non-root user `agent`. Copy this context to start a custom setup.
#
# Base: node:24-bookworm-slim (Debian 12 slim plus Node 24), pinned by its multi-arch index
# digest (Docker Hub, looked up 2026-10-10).
FROM node:24-bookworm-slim@sha256:d6aa754f16b3197301076f047b5def2f02ea1dbbc2ca920407d46d7ec7f87b20

# Harness versions; pinning one here is a context edit, so it changes the setup digest.
# Claude Code: the native installer's "latest" channel (https://claude.ai/install.sh).
ARG CLAUDE_CODE_VERSION=latest
# Codex: npm dist-tag "latest" (https://registry.npmjs.org/@openai/codex).
ARG CODEX_VERSION=latest
# Go: official archives and their SHA-256 sums (https://go.dev/dl/?mode=json). Debian 12's
# golang-go is 1.19, which predates go.mod toolchain downloads.
ARG GO_VERSION=1.27.2
ARG GO_SHA256_AMD64=ecbadb99091a3f46e31f5f934b068b1864eafa7995211b39eaddf76996045fe5
ARG GO_SHA256_ARM64=94f3e30b8e374bc285e7dadc11e0865726b9bc6e85b841ccceaabc0214c6b7c8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git jq python3 python3-venv ripgrep \
 && rm -rf /var/lib/apt/lists/*

RUN arch="$(dpkg --print-architecture)" \
 && case "$arch" in \
      amd64) sum="${GO_SHA256_AMD64}" ;; \
      arm64) sum="${GO_SHA256_ARM64}" ;; \
      *) echo "no Go checksum for $arch" >&2; exit 1 ;; \
    esac \
 && curl -fsSL -o /tmp/go.tar.gz "https://go.dev/dl/go${GO_VERSION}.linux-${arch}.tar.gz" \
 && echo "${sum}  /tmp/go.tar.gz" | sha256sum -c - \
 && tar -C /usr/local -xzf /tmp/go.tar.gz \
 && rm /tmp/go.tar.gz

# Codex via npm, an install method in its README (https://github.com/openai/codex).
RUN npm install -g "@openai/codex@${CODEX_VERSION}" \
 && npm cache clean --force

# Kun builds with the host user's uid and gid, so what `agent` writes into bind mounts belongs to
# the host user. An existing user with that uid (the base image's `node` is 1000) is removed,
# its home kept, since it can be a system dir (uid 8 `mail` has /var/mail). An existing group
# with that gid is reused, since it can be another user's primary group (65534 `nogroup`), so
# ownership below is numeric.
ARG UID=1000
ARG GID=1000
RUN if user="$(getent passwd "${UID}")"; then userdel "${user%%:*}"; fi \
 && if ! getent group "${GID}" >/dev/null; then groupadd --gid "${GID}" agent; fi \
 && useradd --create-home --shell /bin/bash --uid "${UID}" --gid "${GID}" agent \
 && mkdir /workspace \
 && chown "${UID}:${GID}" /workspace
ENV PATH=/home/agent/.local/bin:/home/agent/go/bin:/usr/local/go/bin:$PATH
# Codex runs every command through `bash -lc`, and /etc/profile resets PATH; profile.d restores it.
RUN printf 'export PATH=%s\n' "$PATH" > /etc/profile.d/kun-path.sh

USER agent
# Created as agent, so the COPYs below and Kun's copy-in never leave a root-owned config dir.
RUN mkdir -p ~/.claude ~/.codex

# Claude Code via its native installer, the recommended method
# (https://code.claude.com/docs/en/setup); it installs ~/.local/bin/claude for `agent`.
RUN curl -fsSL https://claude.ai/install.sh | bash -s "${CLAUDE_CODE_VERSION}" \
 && rm -rf /home/agent/.claude/downloads

# Harness config: Claude Code's --settings keys and env, with
# permissions.deny naming the web tools plus RemoteTrigger and SendMessage, which reach
# claude.ai routines and other sessions outside the container; Codex's -c keys.
COPY --chown=${UID}:${GID} settings.json /home/agent/.claude/settings.json
COPY --chown=${UID}:${GID} config.toml /home/agent/.codex/config.toml

WORKDIR /workspace
