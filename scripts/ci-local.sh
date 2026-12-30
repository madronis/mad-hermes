#!/usr/bin/env bash
#
# ci-local.sh - one-command local reproduction of the CI gate.
#
# Runs the Rust and repository checks that the required CI workflow
# (.github/workflows/rust-workspace.yml) enforces on Linux:
#
#   1. cargo fmt --check for the workspace, xtask, and fuzz, and a check that
#      fuzz/Cargo.lock matches fuzz/Cargo.toml
#   2. clippy with warnings denied for the workspace and xtask
#   3. cargo doc --workspace --no-deps --locked with warnings denied
#   4. the xtask and workspace test suites
#   5. supply-chain gates: cargo audit, cargo deny check, and
#      cargo vet --locked - each runs when its tool is installed and is
#      skipped with a notice otherwise; skip all three with
#      --skip-supply-chain
#   6. the repository hygiene scripts that are executable in this checkout
#
# CI also scans for secrets, builds the release binary, checks web/ (run
# `make check-all` for that), and tests on macOS and Windows.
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

  Run the CI gate locally: format check, clippy and rustdoc with --locked
  and -D warnings, the xtask and workspace test suites, the supply-chain
  gates (cargo audit / cargo deny check / cargo vet --locked, each only
  when its tool is installed), and the repository hygiene scripts when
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
    # run_cargo_tool <subcommand> [args...] - runs `cargo <subcommand> <args...>`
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

run_script() {
    # run_script <script> [args...] - runs a repository script, or records it
    # as skipped when it is not executable in this checkout.
    if [ ! -x "$1" ]; then
        skip "$* (not executable in this checkout)"
        return 0
    fi
    step "$*"
    "$@"
}

cd "$REPO_ROOT"

step "cargo fmt --check (workspace, xtask, fuzz)"
cargo fmt --all --check
cargo fmt --manifest-path xtask/Cargo.toml --check
cargo fmt --manifest-path fuzz/Cargo.toml --check

step "cargo metadata --locked (fuzz lockfile is up to date)"
cargo metadata --manifest-path fuzz/Cargo.toml --locked --format-version 1 >/dev/null

step "cargo clippy --all-targets --locked -- -D warnings (xtask, workspace)"
cargo clippy --manifest-path xtask/Cargo.toml --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --locked -- -D warnings

step "cargo doc --workspace --no-deps --locked (RUSTDOCFLAGS=-D warnings)"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

step "cargo test --locked --no-fail-fast (xtask, workspace)"
cargo test --manifest-path xtask/Cargo.toml --locked --no-fail-fast
cargo test --workspace --locked --no-fail-fast

if [ "$SKIP_SUPPLY_CHAIN" = "true" ]; then
    skip "cargo audit / cargo deny check / cargo vet --locked (--skip-supply-chain)"
else
    # RUSTSEC-2024-0449 (unmaintained unsafe-libyaml 0.2.11) is a known,
    # reviewed advisory that cargo-audit reports as an allowed warning
    # without failing; vulnerabilities and yanked crates still fail.
    run_cargo_tool audit
    run_cargo_tool audit --file xtask/Cargo.lock
    run_cargo_tool audit --file fuzz/Cargo.lock
    run_cargo_tool deny check
    run_cargo_tool deny --config deny.toml --manifest-path xtask/Cargo.toml check
    run_cargo_tool vet --locked
    run_script scripts/check-vet-ratchet.sh
fi

# The hygiene gates of the supply-chain job, in the same order.
step "git diff --check"
git diff --check
run_script scripts/check-shell-syntax.sh
run_script scripts/check-no-python.sh
run_script scripts/check-no-emdash.sh
run_script scripts/check-live-wiring.sh
run_script scripts/check-fixture-anonymization.sh
run_script scripts/gen-stats.sh --check
run_script scripts/gen-architecture.sh --check
run_script scripts/gen-parity-pages.sh --check
run_script scripts/check-containerfile.sh
run_script scripts/check-oci-smoke.sh --self-test
run_script scripts/check-reproducible-build.sh --self-test
step "cargo run --manifest-path xtask/Cargo.toml --locked -- verify-sbom --self-test"
cargo run --manifest-path xtask/Cargo.toml --locked -- verify-sbom --self-test
run_script benchmarks/bench_hermes.sh --self-test
run_script scripts/test_install.sh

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
