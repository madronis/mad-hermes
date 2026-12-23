#!/usr/bin/env bash
#
# check-no-python.sh - fail-closed gate on the repository's Python scope.
#
# The shipped product is the Rust workspace. Python is admitted only as
# skill assets under skills/ and optional-skills/ - the user-facing
# scripting surface of optional skills, never part of the runtime.
#
# The gate fails when a .py file is tracked, or appears untracked but not
# ignored (a candidate commit), anywhere outside those two skill trees.
# It also fails when any GitHub workflow invokes a Python interpreter
# (`python`, `python2`, `python3`, `python3.12`, ...) or `PYTHON_BIN` in
# code: workflows call the Rust xtask helper instead.
#
# Determinism: LC_ALL=C, sorted listings, no network, no clock reads.
#
# Usage:
#   scripts/check-no-python.sh

set -euo pipefail
export LC_ALL=C

PROGRAM="check-no-python.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Keep in sync with the classification in scripts/gen-stats.sh, which
# reports the same scope as python_skills_count / python_runtime_core_count.

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<USAGE
usage: scripts/${PROGRAM}

  Fail when any .py file outside skills/ and optional-skills/ is tracked
  or untracked-but-not-ignored, or when any GitHub workflow invokes a
  Python interpreter (python, python2, python3, python3.12, ...) or
  PYTHON_BIN in code.
USAGE
    exit 2
}

case "${1:-}" in
    "") ;;
    -h|--help) usage ;;
    *) printf '%s: unknown argument: %s\n' "$PROGRAM" "${1}" >&2; usage ;;
esac

cd "$REPO_ROOT" || die "cannot enter the repository root"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    || die "not inside a git worktree"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/check-no-python.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

# Candidate scope: every tracked .py file plus every untracked .py file
# git does not ignore (ignored caches such as __pycache__ are out of
# scope, since they never reach a commit).
git ls-files -z -- '*.py' >"$WORK/tracked.py"
git ls-files -z --others --exclude-standard -- '*.py' >"$WORK/untracked.py"
sort -z -o "$WORK/all.py" "$WORK/tracked.py" "$WORK/untracked.py"

skill_count=0
violations=()
while IFS= read -r -d '' py_path; do
    case "$py_path" in
        skills/*|optional-skills/*) skill_count=$((skill_count + 1)) ;;
        *) violations+=("$py_path") ;;
    esac
done <"$WORK/all.py"

if [ "${#violations[@]}" -gt 0 ]; then
    printf '%s: %d Python file(s) outside skills/ and optional-skills/:\n' \
        "$PROGRAM" "${#violations[@]}" >&2
    printf '  %s\n' "${violations[@]}" >&2
    printf '%s: the runtime is Rust-only; keep Python only as skill assets under skills/ or optional-skills/\n' \
        "$PROGRAM" >&2
    exit 1
fi

# Workflow scope: no workflow may invoke Python. Whole-line comments and
# inline comments outside quoted strings are out of scope; a command match
# anywhere else fails closed.
shopt -s nullglob
workflow_files=(.github/workflows/*.yml .github/workflows/*.yaml)
shopt -u nullglob

workflow_violations=()
for workflow in "${workflow_files[@]}"; do
    while IFS= read -r hit; do
        workflow_violations+=("$hit")
    done < <(awk '
        function strip_comment(line,    out, position, character, quote, escaped, previous) {
            out = ""
            quote = ""
            escaped = 0
            for (position = 1; position <= length(line); position++) {
                character = substr(line, position, 1)
                if (quote != "") {
                    out = out character
                    if (escaped) {
                        escaped = 0
                    } else if (character == "\\") {
                        escaped = 1
                    } else if (character == quote) {
                        quote = ""
                    }
                    continue
                }
                if (character == "\"" || character == "\047") {
                    quote = character
                    out = out character
                    continue
                }
                previous = position == 1 ? "" : substr(line, position - 1, 1)
                if (character == "#" && (position == 1 || previous ~ /[[:space:]]/)) {
                    break
                }
                out = out character
            }
            return out
        }
        {
            code = strip_comment($0)
            if (code ~ /(^|[^[:alnum:]_.-])(python([0-9]+(\.[0-9]+)*)?|PYTHON_BIN)([^[:alnum:]_.-]|$)/) {
                printf "%s:%d:%s\n", FILENAME, FNR, $0
            }
        }
    ' "$workflow")
done

if [ "${#workflow_violations[@]}" -gt 0 ]; then
    printf '%s: %d workflow line(s) invoke Python:\n' \
        "$PROGRAM" "${#workflow_violations[@]}" >&2
    printf '  %s\n' "${workflow_violations[@]}" >&2
    printf '%s: workflows must call the Rust xtask helper instead of a Python interpreter or PYTHON_BIN\n' \
        "$PROGRAM" >&2
    exit 1
fi

printf 'python scope ok: %d skill asset(s) under skills/ and optional-skills/, 0 outside skill trees\n' \
    "$skill_count"
