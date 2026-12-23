#!/bin/sh
#
# test_release_preflight.sh - offline self-tests for the owner sign-off gate.
#
# Proves that scripts/check-owner-actions.sh:
#
#   - passes when all release-blocking actions are DONE, even while the
#     informational TODO(owner) register still lists placeholders;
#   - fails closed when any release-blocking action is PENDING;
#   - fails closed when a required action is missing, duplicated, unknown, or
#     malformed, or when the marker block is absent.
#
# It also checks that .github/workflows/release.yml calls the parser and lists
# the same required workspace check names that rust-workspace.yml produces.
#
# Usage:
#   scripts/test_release_preflight.sh

set -eu

program=test_release_preflight.sh
script_dir=$(CDPATH= cd "$(dirname "$0")" && pwd)
repo_root=$(CDPATH= cd "${script_dir}/.." && pwd)
checker="${repo_root}/scripts/check-owner-actions.sh"
release_yml="${repo_root}/.github/workflows/release.yml"
register="${repo_root}/docs/OWNER_ACTIONS.md"

if [ ! -f "$checker" ]; then
    printf '%s: %s not found\n' "$program" "$checker" >&2
    exit 1
fi
if [ ! -f "$release_yml" ]; then
    printf '%s: %s not found\n' "$program" "$release_yml" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM

passed=0
failed=0

report_pass() {
    passed=$((passed + 1))
    printf 'PASS  %s\n' "$1"
}

report_fail() {
    failed=$((failed + 1))
    printf 'FAIL  %s\n' "$1"
}

last_output=''

run_case() {
    case_label=$1
    expected=$2
    case_file=$3
    case_status=0
    case_output=$(sh "$checker" "$case_file" 2>&1) || case_status=$?
    if [ "$expected" = "pass" ]; then
        if [ "$case_status" -eq 0 ]; then
            report_pass "$case_label"
        else
            report_fail "$case_label (expected success, got exit ${case_status})"
            printf '%s\n' "$case_output"
        fi
    else
        if [ "$case_status" -ne 0 ]; then
            report_pass "$case_label"
        else
            report_fail "$case_label (expected failure, got success)"
        fi
    fi
    last_output=$case_output
}

require_in_release_yml() {
    needle=$1
    if grep -qF -- "$needle" "$release_yml"; then
        report_pass "release.yml contains ${needle}"
    else
        report_fail "release.yml is missing ${needle}"
    fi
}

cat > "$work/all-done.md" <<'EOF'
# Owner actions fixture

## `TODO(owner)` register

| Placeholder | Meaning | Batch | Unblocks |
|---|---|---|---|
| `TODO(owner):project-name` | Final project name | A | Workstream 2 |
| `TODO(owner):security-contact` | Security contact | A | Workstream 1 |
| `TODO(owner):first-release-tag` | First release tag | C | Workstream 4 |

## Release sign-off gate

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R2 | DONE | Repository controls approved |
| R3 | DONE | First release tag approved |
<!-- release-gate:end -->
EOF

cat > "$work/pending.md" <<'EOF'
# Owner actions fixture

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R2 | PENDING | Repository controls still pending |
| R3 | DONE | First release tag approved |
<!-- release-gate:end -->
EOF

cat > "$work/missing.md" <<'EOF'
# Owner actions fixture

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R2 | DONE | Repository controls approved |
<!-- release-gate:end -->
EOF

cat > "$work/malformed.md" <<'EOF'
# Owner actions fixture

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R2 | LATER | This status is not recognized |
| R3 | DONE | First release tag approved |
<!-- release-gate:end -->
EOF

cat > "$work/duplicate.md" <<'EOF'
# Owner actions fixture

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R1 | DONE | Naming and contacts approved again |
| R2 | DONE | Repository controls approved |
| R3 | DONE | First release tag approved |
<!-- release-gate:end -->
EOF

cat > "$work/unknown.md" <<'EOF'
# Owner actions fixture

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R2 | DONE | Repository controls approved |
| R3 | DONE | First release tag approved |
| R4 | DONE | Not part of the release gate |
<!-- release-gate:end -->
EOF

cat > "$work/unmarked.md" <<'EOF'
# Owner actions fixture

| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | DONE | Naming and contacts approved |
| R2 | DONE | Repository controls approved |
| R3 | DONE | First release tag approved |
EOF

run_case "all release-blocking actions DONE" pass "$work/all-done.md"
run_case "PENDING release-blocking action fails closed" fail "$work/pending.md"
case "$last_output" in
    *"PENDING"*"R2"*)
        report_pass "PENDING failure names the blocking action"
        ;;
    *)
        report_fail "PENDING failure does not name the blocking action"
        ;;
esac
run_case "missing required action fails closed" fail "$work/missing.md"
run_case "unrecognized status fails closed" fail "$work/malformed.md"
run_case "duplicate action fails closed" fail "$work/duplicate.md"
run_case "unknown action fails closed" fail "$work/unknown.md"
run_case "missing marker block fails closed" fail "$work/unmarked.md"

register_status=0
register_output=$(sh "$checker" "$register" 2>&1) || register_status=$?
case "$register_status" in
    0|1)
        report_pass "repository owner register parses"
        ;;
    *)
        report_fail "repository owner register is malformed (exit ${register_status})"
        printf '%s\n' "$register_output"
        ;;
esac

require_in_release_yml 'scripts/check-owner-actions.sh'
require_in_release_yml 'checks: read'
require_in_release_yml '"All required checks pass (v2)"'
require_in_release_yml '"Rust"'
require_in_release_yml '"Rust (macOS)"'
require_in_release_yml '"Rust (Windows)"'
require_in_release_yml '"Web"'
require_in_release_yml '"Supply chain"'

if grep -qF 'release_items=' "$release_yml"; then
    report_fail "release.yml still greps the owner register"
else
    report_pass "release.yml no longer greps the owner register"
fi

printf '\n%s: %d passed, %d failed\n' "$program" "$passed" "$failed"
[ "$failed" -eq 0 ]
