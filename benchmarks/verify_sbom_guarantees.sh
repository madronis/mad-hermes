#!/usr/bin/env bash
#
# verify_sbom_guarantees.sh - fail-closed CycloneDX SBOM guarantee checker.
#
# Guarantees enforced on a release SBOM by `hermes-xtask verify-sbom`:
#   1. Zero banned telemetry SDK components - checked against an exact
#      package-name denylist across every purl ecosystem.
#   2. Zero Python and zero Node.js runtime dependencies (no pypi/npm
#      packages, no python/node runtime components).
#
# Scope: both guarantees describe the resolved runtime dependency SBOM
# of the shipped Rust release binary. Build- and skill-helper scripts
# that exist only in the source repository are not runtime dependencies
# of the shipped binary and are outside these claims.
#
# Fail-closed: a document that cannot be checked (missing file, invalid
# JSON, unsupported specVersion, missing bomFormat/metadata.component,
# empty or purl-less components, malformed or arbitrarily nested
# components[] entries, or a component whose declared name does not
# match its purl package name) is a failed check, not a skipped one.
#
# Usage:
#   benchmarks/verify_sbom_guarantees.sh <sbom.cdx.json>
#   benchmarks/verify_sbom_guarantees.sh --self-test
#
# Set HERMES_XTASK_BIN to a prebuilt `hermes-xtask` binary to skip the
# `cargo run` wrapper during local and release checks.
#
# Exit codes: 0 guarantees hold; 1 violation or structural failure;
# 2 usage error.

set -euo pipefail

PROGRAM="verify_sbom_guarantees.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    echo "usage: ${PROGRAM} <sbom.cdx.json> | ${PROGRAM} --self-test" >&2
    exit 2
}

run_verify() {
    if [ -n "${HERMES_XTASK_BIN:-}" ]; then
        env -u GH_TOKEN -u GITHUB_TOKEN "$HERMES_XTASK_BIN" verify-sbom "$@"
    else
        env -u GH_TOKEN -u GITHUB_TOKEN \
            cargo run --manifest-path "${REPO_ROOT}/xtask/Cargo.toml" --locked -- \
            verify-sbom "$@"
    fi
}

main() {
    if [ "$#" -ne 1 ]; then
        usage
    fi
    case "$1" in
        -h|--help)
            usage
            ;;
        --self-test)
            run_verify --self-test
            ;;
        *)
            run_verify "$1"
            ;;
    esac
}

main "$@"
