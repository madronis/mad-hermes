#!/bin/sh
#
# check-owner-actions.sh — fail closed while a release-blocking owner action is
# still awaiting sign-off.
#
# The owner register carries one release gate table between two exact marker
# lines:
#
#   <!-- release-gate:start -->
#   | Action | Status | Release-blocking sign-off |
#   |---|---|---|
#   | R1 | DONE | ... |
#   | R2 | PENDING | ... |
#   <!-- release-gate:end -->
#
# Only the table between the markers is parsed. The TODO(owner) register and
# the batch lists elsewhere in the document are informational and never block a
# release by themselves. Status is exactly PENDING or DONE, and the table must
# define R1, R2, and R3 exactly once each. Exit status is 0 only when every
# action is DONE; PENDING exits 1 and malformed content exits 2.
#
# Usage:
#   scripts/check-owner-actions.sh [REGISTER]
#
# REGISTER defaults to docs/OWNER_ACTIONS.md.

set -eu

program=check-owner-actions.sh
register=${1:-docs/OWNER_ACTIONS.md}

if [ "$#" -gt 1 ]; then
    printf '%s: usage: %s [REGISTER]\n' "$program" "$0" >&2
    exit 2
fi
if [ -L "$register" ] || [ ! -f "$register" ]; then
    printf '%s: register must be a regular file: %s\n' "$program" "$register" >&2
    exit 2
fi
if [ ! -r "$register" ]; then
    printf '%s: register is not readable: %s\n' "$program" "$register" >&2
    exit 2
fi

status=0
output="$(
awk '
function trim(text) {
    sub(/^[[:space:]]+/, "", text)
    sub(/[[:space:]]+$/, "", text)
    return text
}
BEGIN {
    required_count = split("R1 R2 R3", required, " ")
    for (i = 1; i <= required_count; i++) {
        required_seen[required[i]] = 0
    }
    state = 0
    start_count = 0
    end_count = 0
    malformed = 0
    pending = 0
}
$0 == "<!-- release-gate:start -->" {
    start_count++
    if (start_count > 1) {
        print "ERROR\tduplicate start marker"
        malformed = 1
    }
    state = 1
    next
}
$0 == "<!-- release-gate:end -->" {
    end_count++
    if (state != 1) {
        print "ERROR\tend marker without an open gate table"
        malformed = 1
    }
    state = 2
    next
}
state == 1 {
    line = trim($0)
    if (line == "") {
        next
    }
    if (line ~ /^\|[[:space:]]*Action[[:space:]]*\|[[:space:]]*Status[[:space:]]*\|/) {
        next
    }
    if (line ~ /^\|[[:space:]]*:?-+:?[[:space:]]*\|/) {
        next
    }
    if (line ~ /^\|[[:space:]]*R[0-9]+[[:space:]]*\|[[:space:]]*(PENDING|DONE)[[:space:]]*\|/) {
        split(line, fields, "|")
        action = trim(fields[2])
        action_status = trim(fields[3])
        if (action in seen) {
            print "ERROR\tduplicate action " action
            malformed = 1
            next
        }
        if (!(action in required_seen)) {
            print "ERROR\tunknown action " action
            malformed = 1
            next
        }
        seen[action] = 1
        if (action_status == "PENDING") {
            print "PENDING\t" action
            pending = 1
        }
        next
    }
    print "ERROR\tmalformed gate line: " line
    malformed = 1
}
END {
    if (start_count != 1) {
        print "ERROR\texpected one start marker, found " start_count
        malformed = 1
    }
    if (end_count != 1) {
        print "ERROR\texpected one end marker, found " end_count
        malformed = 1
    }
    for (i = 1; i <= required_count; i++) {
        if (!(required[i] in seen)) {
            print "ERROR\tmissing action " required[i]
            malformed = 1
        }
    }
    exit (malformed ? 2 : (pending ? 3 : 0))
}
' "$register"
)" || status=$?

if [ "$status" -ne 0 ] && [ -n "$output" ]; then
    printf '%s\n' "$output" >&2
fi

case "$status" in
    0)
        printf '%s: all release-blocking owner actions are DONE in %s\n' "$program" "$register"
        exit 0
        ;;
    3)
        printf '%s: release blocked by PENDING owner action(s) in %s\n' "$program" "$register" >&2
        exit 1
        ;;
    *)
        printf '%s: release gate is malformed in %s; fix the table before releasing\n' "$program" "$register" >&2
        exit 2
        ;;
esac
