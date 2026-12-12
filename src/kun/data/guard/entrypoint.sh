#!/bin/sh
# Runs the rules script Kun copies in before starting the guard; it never returns on success.
RULES=/kun/guard/rules.sh

[ -f "$RULES" ] || { echo "kun-guard: $RULES is missing" >&2; exit 1; }
exec /bin/sh "$RULES"
