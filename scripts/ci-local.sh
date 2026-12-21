#!/usr/bin/env bash
#
# ci-local.sh — one-command local reproduction of the CI gate.
#
# Runs every check the required CI workflow enforces
# (.github/workflows/rust-workspace.yml), so a green run here means a green
# "All required checks pass (v2)" run there:
#
#   1. cargo fmt --all -- --check
#   2. cargo clippy --workspace --all-targets --locked -- -D warnings
#   3. cargo test --workspace --locked
#   4. supply-chain gates: cargo audit, cargo deny check, and
#      cargo vet --locked — each runs when its tool is installed and is
#      skipped with a notice otherwise; skip all three with
#      --skip-supply-chain
#   5. scripts/check-no-python.sh and scripts/gen-stats.sh --check when
#      those scripts are executable (CI runs them the same way)
#
# Usage:
#   scripts/ci-local.sh [--skip-supply-chain]

set -euo pipefail

PROGRAM="ci-local.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_SUPPLY_CHAIN="false"
SKIPPED=()

usage() {
    cat <<USAGE
usage: ${PROGRAM} [--skip-supply-chain]

  Run the full CI gate locally: format check, clippy with --locked and
  -D warnings, the workspace test suite, the supply-chain gates
  (cargo audit / cargo deny check / cargo vet --locked, each only when
  its tool is installed), and the repository hygiene scripts when
  present.

  --skip-supply-chain  do not run cargo audit / cargo deny / cargo vet
  -h, --help           show this help and exit
USAGE
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --skip-supply-chain)
            SKIP_SUPPLY_CHAIN="true"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf '%s: unknown argument: %s\n\n' "$PROGRAM" "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

step() {
    printf '\n==> %s\n' "$*" >&2
}

skip() {
    SKIPPED+=("$1")
    echo "${PROGRAM}: skipping ${1}" >&2
}

run_cargo_tool() {
    # run_cargo_tool <subcommand> [args...] — runs `cargo <subcommand> <args...>`
    # when the matching cargo-<subcommand> binary is on PATH, else records the
    # check as skipped.
    local subcommand="$1"
    shift
    if ! command -v "cargo-${subcommand}" >/dev/null 2>&1; then
        skip "cargo ${subcommand} $* (cargo-${subcommand} is not installed)"
        return 0
    fi
    step "cargo ${subcommand} $*"
    cargo "$subcommand" "$@"
}

cd "$REPO_ROOT"

step "cargo fmt --all -- --check"
cargo fmt --all -- --check

step "cargo clippy --workspace --all-targets --locked -- -D warnings"
cargo clippy --workspace --all-targets --locked -- -D warnings

step "cargo test --workspace --locked"
cargo test --workspace --locked

if [ "$SKIP_SUPPLY_CHAIN" = "true" ]; then
    skip "cargo audit / cargo deny check / cargo vet --locked (--skip-supply-chain)"
else
    # RUSTSEC-2024-0449 (unmaintained unsafe-libyaml 0.2.11) is a known,
    # reviewed advisory that cargo-audit reports as an allowed warning
    # without failing; vulnerabilities and yanked crates still fail.
    run_cargo_tool audit
    run_cargo_tool deny check
    run_cargo_tool vet --locked
fi

if [ -x scripts/check-no-python.sh ]; then
    step "scripts/check-no-python.sh"
    scripts/check-no-python.sh
else
    skip "scripts/check-no-python.sh (not executable in this checkout)"
fi

if [ -x scripts/gen-stats.sh ]; then
    step "scripts/gen-stats.sh --check"
    scripts/gen-stats.sh --check
else
    skip "scripts/gen-stats.sh --check (not executable in this checkout)"
fi

step "summary"
printf 'all CI gate checks passed' >&2
if [ "${#SKIPPED[@]}" -gt 0 ]; then
    printf '; skipped:\n' >&2
    for item in "${SKIPPED[@]}"; do
        printf '  - %s\n' "$item" >&2
    done
else
    printf '\n' >&2
fi
