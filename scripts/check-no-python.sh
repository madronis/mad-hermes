#!/usr/bin/env bash
#
# check-no-python.sh — fail-closed gate on the repository's Python scope.
#
# The shipped product is the Rust workspace. Python is admitted only as:
#
#   1. skill assets under skills/ and optional-skills/ — the user-facing
#      scripting surface of optional skills, never part of the runtime;
#   2. the two release build helpers invoked by
#      .github/workflows/release.yml:
#        scripts/generate_cyclonedx_sbom.py  (CycloneDX SBOM generation)
#        scripts/package_archive.py          (release archive packaging)
#
# The gate fails when:
#
#   - a .py file is tracked, or appears untracked but not ignored (a
#     candidate commit), anywhere outside the scope above; or
#   - an allowlisted release build helper is no longer tracked, so the
#     allowlist cannot silently grow stale.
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
BUILD_HELPERS=(
    scripts/generate_cyclonedx_sbom.py
    scripts/package_archive.py
)

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<USAGE
usage: scripts/${PROGRAM}

  Fail when any .py file outside skills/, optional-skills/, and the
  allowlisted release build helpers is tracked or untracked-but-not-ignored.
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
helper_count=0
violations=()
while IFS= read -r -d '' py_path; do
    case "$py_path" in
        skills/*|optional-skills/*) skill_count=$((skill_count + 1)) ;;
        scripts/generate_cyclonedx_sbom.py|scripts/package_archive.py)
            helper_count=$((helper_count + 1)) ;;
        *) violations+=("$py_path") ;;
    esac
done <"$WORK/all.py"

stale_helpers=()
for helper in "${BUILD_HELPERS[@]}"; do
    if ! git ls-files -- "$helper" | grep -q .; then
        stale_helpers+=("$helper")
    fi
done

if [ "${#violations[@]}" -gt 0 ]; then
    printf '%s: %d Python file(s) outside the allowed scope (skills/, optional-skills/, release build helpers):\n' \
        "$PROGRAM" "${#violations[@]}" >&2
    printf '  %s\n' "${violations[@]}" >&2
    printf '%s: the runtime is Rust-only; move the file into skills/ or optional-skills/, or extend the documented allowlist deliberately\n' \
        "$PROGRAM" >&2
    exit 1
fi

if [ "${#stale_helpers[@]}" -gt 0 ]; then
    printf '%s: stale allowlist entries (no longer tracked): %s\n' \
        "$PROGRAM" "${stale_helpers[*]}" >&2
    exit 1
fi

printf 'python scope ok: %d skill asset(s) under skills/ and optional-skills/, %d release build helper(s), 0 outside the allowlist\n' \
    "$skill_count" "$helper_count"
