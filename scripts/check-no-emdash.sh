#!/usr/bin/env bash
#
# check-no-emdash.sh - fail-closed gate forbidding Unicode em-dash (U+2014).
#
# All prose, code, comments, tests, locales, skills, scripts, docs, and
# generated SVG/Markdown assets in this repository use ASCII '-' instead
# of the Unicode em-dash character (U+2014). Code that explicitly parses
# historical U+2014 inputs must spell it as a language escape such as
# '\u{2014}' rather than embedding the literal character.
#
# Determinism: LC_ALL=C, sorted listings, no network, no clock reads.
#
# Usage:
#   scripts/check-no-emdash.sh

set -euo pipefail
export LC_ALL=C

PROGRAM="check-no-emdash.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<USAGE
usage: scripts/${PROGRAM}

  Fail when any tracked or untracked-but-not-ignored text file contains
  a literal Unicode em-dash character (U+2014). Use ASCII '-' instead.
USAGE
    exit 2
}

if [ "$#" -gt 0 ]; then
    case "$1" in
        -h|--help) usage ;;
        *) die "unknown option: $1" ;;
    esac
fi

command -v git >/dev/null 2>&1 || die "git is required"
command -v grep >/dev/null 2>&1 || die "grep is required"
cd "$REPO_ROOT"

EMDASH="$(printf '\342\200\224')"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

git ls-files -z --cached --others --exclude-standard >"$WORK/files.z"
violations=()
checked=0

while IFS= read -r -d '' rel_path; do
    [ -L "$rel_path" ] && continue
    [ -f "$rel_path" ] || continue
    [ -r "$rel_path" ] || die "cannot read ${rel_path}"
    checked=$((checked + 1))
    rc=0
    hits="$(grep -InF -- "$EMDASH" "$rel_path" 2>"$WORK/err")" || rc=$?
    if [ "$rc" -eq 0 ]; then
        while IFS= read -r hit; do
            violations+=("${rel_path}:${hit}")
        done <<<"$hits"
    elif [ "$rc" -ne 1 ]; then
        err_msg="$(tr '\n' ' ' <"$WORK/err")"
        die "scan failed for ${rel_path} (exit ${rc}): ${err_msg}"
    fi
done <"$WORK/files.z"

if [ "${#violations[@]}" -gt 0 ]; then
    printf '%s: found %d literal em-dash (U+2014) occurrence(s); replace with ASCII '\''-'\'':\n' \
        "$PROGRAM" "${#violations[@]}" >&2
    printf '  %s\n' "${violations[@]:0:40}" >&2
    if [ "${#violations[@]}" -gt 40 ]; then
        printf '  ... (%d more omitted)\n' "$((${#violations[@]} - 40))" >&2
    fi
    exit 1
fi

printf 'no-emdash ok: %d file(s) scanned, 0 literal U+2014 occurrences\n' "$checked"
