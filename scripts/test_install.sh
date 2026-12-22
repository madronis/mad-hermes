#!/usr/bin/env bash
#
# test_install.sh — offline verification suite for scripts/install.sh.
#
# Exercises every fail-closed path of the installer with no network
# access and no cosign binary required:
#
#   - --help exits zero and prints usage;
#   - invalid --version values, including 'v1.2.3..', are rejected;
#   - a missing or unsuffixed SHA256SUMS file fails closed;
#   - a tampered archive fails the SHA-256 checksum (even with
#     --unsafe-skip-signature-verify);
#   - a missing cosign binary fails closed by default;
#   - a missing target checksum bundle or <archive>.bundle fails closed;
#   - a pre-existing destination symlink is refused without changing its target;
#   - a symlinked share/hermes asset destination is refused without
#     replacing an existing binary or touching the symlink target;
#   - replacing an existing installation that carries bundled assets
#     updates both the binary and the share/hermes tree cleanly;
#   - a clean offline install succeeds when
#     --unsafe-skip-signature-verify is supplied with a valid checksum.
#
# Every test runs against --offline-dir fixtures built in a private
# mktemp directory, so the suite never touches the network. The
# missing-cosign test runs the installer under a restricted PATH that
# contains no cosign, keeping the result deterministic on hosts that
# do have cosign installed.
#
# Usage:
#   scripts/test_install.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_SH="${SCRIPT_DIR}/install.sh"
BASH_BIN="$(command -v bash)"

[ -f "$INSTALL_SH" ] || { printf 'test_install.sh: %s not found\n' "$INSTALL_SH" >&2; exit 1; }

FIXTURE_VERSION='v1.2.3-rc.1'
FIXTURE_MARKER='hermes-fixture-ok'

PASS=0
FAIL=0

log() { printf '%s\n' "$*"; }
ok()  { PASS=$((PASS + 1)); printf 'PASS  %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf 'FAIL  %s\n' "$1"; }

# Mirrors the platform mapping in install.sh.
detect_target() {
    case "$(uname -s)/$(uname -m)" in
        Linux/x86_64)               printf 'x86_64-unknown-linux-gnu' ;;
        Linux/aarch64|Linux/arm64)  printf 'aarch64-unknown-linux-gnu' ;;
        Darwin/aarch64|Darwin/arm64) printf 'aarch64-apple-darwin' ;;
        *) return 1 ;;
    esac
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        return 1
    fi
}

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# --- Test harness ------------------------------------------------------------

STATUS=0
OUTPUT=''

run_install() {
    # run_install [--path <dir>] <install.sh args...>
    # Captures combined output in OUTPUT and the exit status in STATUS.
    local path=''
    if [ "${1:-}" = '--path' ]; then
        path="$2"
        shift 2
    fi
    if [ -n "$path" ]; then
        OUTPUT="$(PATH="$path" "$BASH_BIN" "$INSTALL_SH" "$@" 2>&1)" && STATUS=0 || STATUS=$?
    else
        OUTPUT="$("$BASH_BIN" "$INSTALL_SH" "$@" 2>&1)" && STATUS=0 || STATUS=$?
    fi
}

expect_ok() {
    if [ "$STATUS" -eq 0 ]; then
        ok "$1"
    else
        bad "$1 (exit ${STATUS})"
        printf '%s\n' "$OUTPUT" | sed 's/^/      /'
    fi
}

expect_fail() {
    # expect_fail <label> [fixed-string that must appear in the output]
    local label="$1" pattern="${2:-}"
    if [ "$STATUS" -ne 0 ] \
        && { [ -z "$pattern" ] || printf '%s' "$OUTPUT" | grep -Fq -- "$pattern"; }; then
        ok "$label"
    else
        bad "$1 (exit ${STATUS})"
        printf '%s\n' "$OUTPUT" | sed 's/^/      /'
    fi
}

expect_output() {
    # expect_output <label> <fixed-string that must appear in the output>
    if printf '%s' "$OUTPUT" | grep -Fq -- "$2"; then
        ok "$1"
    else
        bad "$1"
        printf '%s\n' "$OUTPUT" | sed 's/^/      /'
    fi
}

# --- Fixtures -----------------------------------------------------------------

make_fixture() {
    # make_fixture <dir> <with-bundles: yes|no> [with-assets: yes|no]
    # Mirrors xtask package: an archive holding hermes, LICENSE,
    # README.md, and optionally the bundled share/hermes tree, plus
    # archive and SBOM rows in SHA256SUMS-${TARGET}.
    local dir="$1" with_bundles="$2" with_assets="${3:-no}"
    local stage="${dir}/.stage"
    mkdir -p "$stage"
    printf '#!/bin/sh\necho %s\n' "$FIXTURE_MARKER" > "${stage}/hermes"
    chmod 0755 "${stage}/hermes"
    printf 'fixture license\n' > "${stage}/LICENSE"
    printf 'fixture readme\n' > "${stage}/README.md"
    if [ "$with_assets" = 'yes' ]; then
        mkdir -p "${stage}/share/hermes/skills"
        printf '# bundled skills\n' > "${stage}/share/hermes/skills/AGENTS.md"
        tar -czf "${dir}/${ARCHIVE}" -C "$stage" \
            hermes LICENSE README.md share/hermes/skills/AGENTS.md
    else
        tar -czf "${dir}/${ARCHIVE}" -C "$stage" hermes LICENSE README.md
    fi
    rm -rf "$stage"
    printf '%s\n' '{"bomFormat":"CycloneDX","specVersion":"1.5","version":1,"components":[]}' > "${dir}/${SBOM}"
    {
        printf '%s  %s\n' "$(sha256_of "${dir}/${ARCHIVE}")" "$ARCHIVE"
        printf '%s  %s\n' "$(sha256_of "${dir}/${SBOM}")" "$SBOM"
    } > "${dir}/${SUMS_FILE}"
    if [ "$with_bundles" = 'yes' ]; then
        printf 'placeholder sigstore bundle (never verified offline)\n' > "${dir}/${SUMS_FILE}.bundle"
        printf 'placeholder sigstore bundle (never verified offline)\n' > "${dir}/${ARCHIVE}.bundle"
    fi
}

FAIL_DEST="${WORK}/dest-fail"
mkdir -p "$FAIL_DEST"

nothing_installed() {
    if [ ! -e "${FAIL_DEST}/hermes" ]; then
        ok "  no binary written to the destination"
    else
        bad "  installer wrote ${FAIL_DEST}/hermes despite failing"
    fi
}

# --- Platform-independent tests ------------------------------------------------

log "== --help =="
run_install --help
expect_ok '--help exits zero'
expect_output '  usage documents --offline-dir' '--offline-dir'
expect_output '  usage documents --unsafe-skip-signature-verify' '--unsafe-skip-signature-verify'

log "== invalid --version values =="
for bad_version in '../evil' ';id' '1.2.3' 'v1.2.3..' 'v1.2.3-' 'v1.2.3-01' 'v1.2.3-rc.' 'v1.2.3-.rc' 'v1.2.3-rc..1' 'v1.2.3-rc.01'; do
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$bad_version" --offline-dir "${WORK}/absent" --dest "$FAIL_DEST"
    expect_fail "--version '${bad_version}' rejected" 'invalid'
    nothing_installed
done

log "== valid SemVer pre-release versions =="
for good_version in 'v1.2.3-alpha' 'v1.2.3-rc1' 'v1.2.3-rc.1'; do
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$good_version" --offline-dir "${WORK}/absent" --dest "$FAIL_DEST"
    if [ "$STATUS" -ne 0 ] && ! printf '%s' "$OUTPUT" | grep -Fq 'invalid'; then
        ok "--version '${good_version}' accepted by version validation"
    else
        bad "--version '${good_version}' was rejected as invalid (exit ${STATUS})"
        printf '%s\n' "$OUTPUT" | sed 's/^/      /'
    fi
    nothing_installed
done

# --- Platform-dependent tests ---------------------------------------------------

if TARGET="$(detect_target)"; then
    ARCHIVE="hermes-${FIXTURE_VERSION#v}-${TARGET}.tar.gz"
    SUMS_FILE="SHA256SUMS-${TARGET}"
    SBOM="sbom-${TARGET}.cdx.json"

    FULL_DIR="${WORK}/rel-full"
    NO_BUNDLES_DIR="${WORK}/rel-no-bundles"
    NO_SUMS_DIR="${WORK}/rel-no-sums"
    LEGACY_SUMS_DIR="${WORK}/rel-legacy-sums"
    NO_SUMS_BUNDLE_DIR="${WORK}/rel-no-sums-bundle"
    NO_ARCHIVE_BUNDLE_DIR="${WORK}/rel-no-archive-bundle"
    TAMPER_DIR="${WORK}/rel-tampered"
    ASSETS_DIR="${WORK}/rel-assets"
    for dir in "$FULL_DIR" "$NO_BUNDLES_DIR" "$NO_SUMS_DIR" "$LEGACY_SUMS_DIR" "$NO_SUMS_BUNDLE_DIR" "$NO_ARCHIVE_BUNDLE_DIR" "$TAMPER_DIR" "$ASSETS_DIR"; do
        mkdir -p "$dir"
    done
    make_fixture "$FULL_DIR" yes
    make_fixture "$NO_BUNDLES_DIR" no
    make_fixture "$ASSETS_DIR" no yes
    make_fixture "$NO_SUMS_DIR" yes
    rm -f "${NO_SUMS_DIR}/${SUMS_FILE}"
    make_fixture "$LEGACY_SUMS_DIR" yes
    mv "${LEGACY_SUMS_DIR}/${SUMS_FILE}" "${LEGACY_SUMS_DIR}/SHA256SUMS"
    mv "${LEGACY_SUMS_DIR}/${SUMS_FILE}.bundle" "${LEGACY_SUMS_DIR}/SHA256SUMS.bundle"
    make_fixture "$NO_SUMS_BUNDLE_DIR" yes
    rm -f "${NO_SUMS_BUNDLE_DIR}/${SUMS_FILE}.bundle"
    make_fixture "$NO_ARCHIVE_BUNDLE_DIR" yes
    rm -f "${NO_ARCHIVE_BUNDLE_DIR}/${ARCHIVE}.bundle"
    make_fixture "$TAMPER_DIR" no
    printf 'tampered' >> "${TAMPER_DIR}/${ARCHIVE}"

    # Restricted PATH without cosign (symlinks to the utilities the
    # installer needs), so the missing-cosign failure is deterministic
    # even on hosts that have cosign installed.
    STUB_BIN="${WORK}/stubbin"
    mkdir -p "$STUB_BIN"
    for tool in uname mktemp awk grep sha256sum shasum cp chmod mkdir install mv tar rm sed head cat; do
        tool_path="$(command -v "$tool" 2>/dev/null || true)"
        [ -n "$tool_path" ] && ln -s "$tool_path" "${STUB_BIN}/${tool}"
    done

    log "== target-specific SHA256SUMS =="
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_SUMS_DIR" --dest "$FAIL_DEST"
    expect_fail "missing ${SUMS_FILE} fails closed" "$SUMS_FILE"
    nothing_installed
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$LEGACY_SUMS_DIR" --dest "$FAIL_DEST"
    expect_fail 'unsuffixed SHA256SUMS and SHA256SUMS.bundle are not accepted' "$SUMS_FILE"
    nothing_installed

    log "== tampered archive =="
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$TAMPER_DIR" --dest "$FAIL_DEST" --unsafe-skip-signature-verify
    expect_fail 'tampered archive fails the SHA-256 checksum even with --unsafe-skip-signature-verify' 'checksum'
    nothing_installed

    log "== missing cosign (default mode) =="
    rm -f "${FAIL_DEST}/hermes"
    run_install --path "$STUB_BIN" --version "$FIXTURE_VERSION" --offline-dir "$FULL_DIR" --dest "$FAIL_DEST"
    expect_fail 'missing cosign fails closed by default' 'cosign'
    nothing_installed

    log "== missing signature bundles (default mode) =="
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_SUMS_BUNDLE_DIR" --dest "$FAIL_DEST"
    expect_fail "missing ${SUMS_FILE}.bundle fails closed" 'bundle'
    nothing_installed
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_ARCHIVE_BUNDLE_DIR" --dest "$FAIL_DEST"
    expect_fail "missing ${ARCHIVE}.bundle fails closed" 'bundle'
    nothing_installed

    log "== symlink destination refusal =="
    SYMLINK_DEST="${WORK}/dest-symlink"
    SYMLINK_TARGET="${WORK}/symlink-target"
    mkdir -p "$SYMLINK_DEST"
    printf 'original destination content\n' > "$SYMLINK_TARGET"
    ln -s "$SYMLINK_TARGET" "${SYMLINK_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_BUNDLES_DIR" --dest "$SYMLINK_DEST" --unsafe-skip-signature-verify
    expect_fail 'pre-existing destination symlink fails closed' 'symlink'
    if [ -L "${SYMLINK_DEST}/hermes" ] && [ "$(cat "$SYMLINK_TARGET")" = 'original destination content' ]; then
        ok '  destination symlink and its target remain unchanged'
    else
        bad '  destination symlink was replaced or its target was modified'
    fi

    log "== symlink asset destination refusal =="
    ASSET_SYMLINK_DEST="${WORK}/dest-asset-symlink"
    ASSET_SYMLINK_TARGET="${WORK}/asset-symlink-target"
    mkdir -p "${ASSET_SYMLINK_DEST}/share" "$ASSET_SYMLINK_TARGET"
    printf '#!/bin/sh\necho "Hermes Rust 0.1.0"\n' > "${ASSET_SYMLINK_DEST}/hermes"
    chmod 0755 "${ASSET_SYMLINK_DEST}/hermes"
    PRE_SYMLINK_HERMES="$(cat "${ASSET_SYMLINK_DEST}/hermes")"
    printf 'original asset target\n' > "${ASSET_SYMLINK_TARGET}/keep.txt"
    ln -s "$ASSET_SYMLINK_TARGET" "${ASSET_SYMLINK_DEST}/share/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$ASSETS_DIR" --dest "$ASSET_SYMLINK_DEST" --unsafe-skip-signature-verify
    expect_fail 'symlinked share/hermes asset destination fails closed' 'symlink'
    if [ ! -L "${ASSET_SYMLINK_DEST}/hermes" ] \
        && [ "$(cat "${ASSET_SYMLINK_DEST}/hermes")" = "$PRE_SYMLINK_HERMES" ]; then
        ok '  pre-existing binary is neither replaced nor deleted'
    else
        bad '  pre-existing binary was replaced or deleted'
    fi
    if [ -L "${ASSET_SYMLINK_DEST}/share/hermes" ] \
        && [ "$(cat "${ASSET_SYMLINK_TARGET}/keep.txt")" = 'original asset target' ]; then
        ok '  asset symlink and its target remain unchanged'
    else
        bad '  asset symlink was replaced or its target was modified'
    fi

    log "== replacing an existing installation with bundled assets =="
    UPGRADE_DEST="${WORK}/dest-upgrade"
    mkdir -p "${UPGRADE_DEST}/share/hermes"
    printf '#!/bin/sh\necho "Hermes Rust 0.1.0"\n' > "${UPGRADE_DEST}/hermes"
    chmod 0755 "${UPGRADE_DEST}/hermes"
    printf 'old asset\n' > "${UPGRADE_DEST}/share/hermes/old.txt"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$ASSETS_DIR" --dest "$UPGRADE_DEST" --unsafe-skip-signature-verify
    expect_ok 'replacing an existing installation with bundled assets succeeds'
    if [ -x "${UPGRADE_DEST}/hermes" ] && [ "$("${UPGRADE_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  upgrade replaced the binary with the new release'
    else
        bad '  upgrade did not replace the binary'
    fi
    if [ -f "${UPGRADE_DEST}/share/hermes/skills/AGENTS.md" ] \
        && [ ! -e "${UPGRADE_DEST}/share/hermes/old.txt" ]; then
        ok '  upgrade replaced the asset tree without leaving stale files'
    else
        bad '  upgrade did not replace the asset tree cleanly'
    fi

    log "== clean offline install with --unsafe-skip-signature-verify =="
    OK_DEST="${WORK}/dest-ok"
    rm -rf "$OK_DEST"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_BUNDLES_DIR" --dest "$OK_DEST" --unsafe-skip-signature-verify
    expect_ok 'clean offline install without bundles succeeds with --unsafe-skip-signature-verify'
    if [ -x "${OK_DEST}/hermes" ] && [ "$("${OK_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  installed binary is executable and runs'
    else
        bad '  installed binary is missing, not executable, or wrong content'
    fi

    rm -rf "$OK_DEST"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$FULL_DIR" --dest "$OK_DEST" --unsafe-skip-signature-verify
    expect_ok 'clean offline install succeeds with bundles present and verification explicitly skipped'
    if [ -x "${OK_DEST}/hermes" ] && [ "$("${OK_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  installed binary is executable and runs'
    else
        bad '  installed binary is missing, not executable, or wrong content'
    fi
else
    log 'SKIP: platform-dependent tests (this platform is not supported by install.sh)'
fi

log ''
log "passed: ${PASS}, failed: ${FAIL}"
if [ "$FAIL" -ne 0 ]; then
    exit 1
fi
log 'all install.sh offline verification tests passed'
