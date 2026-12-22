#!/usr/bin/env bash
#
# check-shell-syntax.sh — parse every tracked shell script without running it.
#
# `bash -n` reads only its first file argument (`bash -n scripts/*.sh` checks
# one script), so each script gets a call of its own. Every script is parsed
# even when one fails, so a single run reports every syntax error.

set -euo pipefail

PROGRAM="check-shell-syntax.sh"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

checked=0
failed=0
while IFS= read -r -d '' script; do
    checked=$((checked + 1))
    bash -n "$script" || failed=$((failed + 1))
done < <(git ls-files -z -- '*.sh')

# This script is tracked itself, so an empty list means the listing failed.
if [ "$checked" -eq 0 ]; then
    printf '%s: no tracked shell scripts were listed\n' "$PROGRAM" >&2
    exit 1
fi
if [ "$failed" -gt 0 ]; then
    printf '%s: %d of %d scripts do not parse\n' "$PROGRAM" "$failed" "$checked" >&2
    exit 1
fi
printf '%s: %d scripts parse\n' "$PROGRAM" "$checked"
