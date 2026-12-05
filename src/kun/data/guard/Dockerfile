# Kun guard: holds a per-run network namespace and its egress rules for the agent to join.
#
# Base: alpine:3.24.2, pinned by its multi-arch index digest (Docker Hub, looked up 2026-10-10).
FROM alpine:3.24.2@sha256:294b683cb724975bec92580e1e685676bd4b50bda910ddb8c51d4cabeaec77e6

# iptables (nft backend) also provides ip6tables (https://pkgs.alpinelinux.org/package/v3.24/main/x86_64/iptables).
RUN apk add --no-cache iptables

COPY entrypoint.sh /usr/local/lib/kun-guard/entrypoint.sh
# Run through sh: an installed wheel does not keep the script's exec bit.
ENTRYPOINT ["/bin/sh", "/usr/local/lib/kun-guard/entrypoint.sh"]
