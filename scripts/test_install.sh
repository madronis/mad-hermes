#!/usr/bin/env bash
#
# test_install.sh - offline verification suite for scripts/install.sh.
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
#   - a missing target checksum, archive, or SBOM bundle fails closed;
#   - an invalid SBOM bundle fails closed even when the other bundles are
#     valid, and no binary is installed;
#   - valid checksum, archive, and SBOM bundles allow a clean offline install;
#   - a pre-existing destination symlink is refused without changing its target;
#   - a symlinked install directory, share directory, or share/hermes asset
#     destination (including a dangling symlink) is refused without
#     replacing an existing binary or touching the symlink target;
#   - an existing binary is never executed: without --force the install
#     refuses by path inspection alone, and --force overwrites without
#     running the replaced file;
#   - latest-release resolution only trusts the top-level "tag_name"
#     property of the root object: a "tag_name" quoted inside
#     release-notes "body" text, before or after the real tag, can never
#     downgrade the resolution, and a missing, non-string, or conflicting
#     duplicate "tag_name" fails closed;
#   - release responses are parsed with a strict RFC 8259 grammar:
#     trailing commas, stray tokens, missing commas, unquoted values,
#     invalid numbers or literals, malformed escapes, unbalanced braces
#     or brackets, a raw newline inside a string, or trailing garbage
#     after the root value all fail closed before any download;
#   - release-list resolution is bound to element 0 (the newest entry)
#     alone: a missing, non-string, or invalid newest tag fails closed
#     instead of downgrading to an older release, while a valid newest
#     tag is the one installed;
#   - version tags with leading zeros (v01.2.3) or an embedded newline
#     are rejected, and v0.1.0-style tags are accepted;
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
    #              [version: vX.Y.Z]
    # Mirrors xtask package: an archive holding hermes, LICENSE,
    # README.md, and optionally the bundled share/hermes tree, plus
    # archive and SBOM rows in SHA256SUMS-${TARGET}.
    local dir="$1" with_bundles="$2" with_assets="${3:-no}"
    local version="${4:-$FIXTURE_VERSION}"
    local archive="hermes-${version#v}-${TARGET}.tar.gz"
    local sums_file="SHA256SUMS-${TARGET}"
    local sbom="sbom-${TARGET}.cdx.json"
    local stage="${dir}/.stage"
    mkdir -p "$stage"
    printf '#!/bin/sh\necho %s\n' "$FIXTURE_MARKER" > "${stage}/hermes"
    chmod 0755 "${stage}/hermes"
    printf 'fixture license\n' > "${stage}/LICENSE"
    printf 'fixture readme\n' > "${stage}/README.md"
    if [ "$with_assets" = 'yes' ]; then
        mkdir -p "${stage}/share/hermes/skills"
        printf '# bundled skills\n' > "${stage}/share/hermes/skills/AGENTS.md"
        tar -czf "${dir}/${archive}" -C "$stage" \
            hermes LICENSE README.md share/hermes/skills/AGENTS.md
    else
        tar -czf "${dir}/${archive}" -C "$stage" hermes LICENSE README.md
    fi
    rm -rf "$stage"
    printf '%s\n' '{"bomFormat":"CycloneDX","specVersion":"1.5","version":1,"components":[]}' > "${dir}/${sbom}"
    {
        printf '%s  %s\n' "$(sha256_of "${dir}/${archive}")" "$archive"
        printf '%s  %s\n' "$(sha256_of "${dir}/${sbom}")" "$sbom"
    } > "${dir}/${sums_file}"
    if [ "$with_bundles" = 'yes' ]; then
        printf 'valid offline sigstore bundle\n' > "${dir}/${sums_file}.bundle"
        printf 'valid offline sigstore bundle\n' > "${dir}/${archive}.bundle"
        printf 'valid offline sigstore bundle\n' > "${dir}/${sbom}.bundle"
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
for bad_version in '../evil' ';id' '1.2.3' 'v01.2.3' 'v1.02.3' 'v1.2.03' 'v1.2.3..' 'v1.2.3-' 'v1.2.3-01' 'v1.2.3-rc.' 'v1.2.3-.rc' 'v1.2.3-rc..1' 'v1.2.3-rc.01'; do
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$bad_version" --offline-dir "${WORK}/absent" --dest "$FAIL_DEST"
    expect_fail "--version '${bad_version}' rejected" 'invalid'
    nothing_installed
done

rm -f "${FAIL_DEST}/hermes"
run_install --version "$(printf 'v1.2.3\nignored')" --offline-dir "${WORK}/absent" --dest "$FAIL_DEST"
expect_fail '--version with an embedded newline rejected' 'invalid'
nothing_installed

log "== valid SemVer pre-release versions =="
for good_version in 'v0.1.0' 'v1.2.3-alpha' 'v1.2.3-rc1' 'v1.2.3-rc.1' 'v10.20.30'; do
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
    NO_SBOM_BUNDLE_DIR="${WORK}/rel-no-sbom-bundle"
    INVALID_SBOM_BUNDLE_DIR="${WORK}/rel-invalid-sbom-bundle"
    TAMPER_DIR="${WORK}/rel-tampered"
    ASSETS_DIR="${WORK}/rel-assets"
    for dir in "$FULL_DIR" "$NO_BUNDLES_DIR" "$NO_SUMS_DIR" "$LEGACY_SUMS_DIR" "$NO_SUMS_BUNDLE_DIR" "$NO_ARCHIVE_BUNDLE_DIR" "$NO_SBOM_BUNDLE_DIR" "$INVALID_SBOM_BUNDLE_DIR" "$TAMPER_DIR" "$ASSETS_DIR"; do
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
    make_fixture "$NO_SBOM_BUNDLE_DIR" yes
    rm -f "${NO_SBOM_BUNDLE_DIR}/${SBOM}.bundle"
    make_fixture "$INVALID_SBOM_BUNDLE_DIR" yes
    printf 'invalid offline sigstore bundle\n' > "${INVALID_SBOM_BUNDLE_DIR}/${SBOM}.bundle"
    make_fixture "$TAMPER_DIR" no
    printf 'tampered' >> "${TAMPER_DIR}/${ARCHIVE}"

    # Restricted PATH without cosign (symlinks to the utilities the
    # installer needs), so the missing-cosign failure is deterministic
    # even on hosts that do have cosign installed. The same PATH carries
    # the offline curl stub used by the release-resolution tests below.
    STUB_BIN="${WORK}/stubbin"
    mkdir -p "$STUB_BIN"
    for tool in uname mktemp awk grep sha256sum shasum cp chmod mkdir install mv tar rm sed head cat touch gzip; do
        tool_path="$(command -v "$tool" 2>/dev/null || true)"
        [ -n "$tool_path" ] && ln -s "$tool_path" "${STUB_BIN}/${tool}"
    done

    COSIGN_STUB_BIN="${WORK}/cosign-stubbin"
    mkdir -p "$COSIGN_STUB_BIN"
    cat > "${COSIGN_STUB_BIN}/cosign" <<'STUB'
#!/bin/sh
bundle=''
blob=''
while [ "$#" -gt 0 ]; do
    case "$1" in
        verify-blob) shift ;;
        --bundle) bundle="$2"; shift 2 ;;
        --certificate-oidc-issuer|--certificate-identity-regexp) shift 2 ;;
        *) blob="$1"; shift ;;
    esac
done
[ -n "$bundle" ] && [ -n "$blob" ] && [ -f "$bundle" ] && [ -f "$blob" ] || exit 1
IFS= read -r marker < "$bundle" || exit 1
[ "$marker" = 'valid offline sigstore bundle' ]
STUB
    chmod 0755 "${COSIGN_STUB_BIN}/cosign"

    make_stub_curl() {
        # make_stub_curl <bin-dir> <fixture-dir>: write a curl stub that
        # serves the GitHub API documents and the release files of one
        # fixture directory, so the latest-release resolution paths of
        # install.sh run without network access. Any other URL fails like
        # curl --fail.
        cat > "${1}/curl" <<STUB
#!/bin/sh
dest=''
url=''
while [ \$# -gt 0 ]; do
    case "\$1" in
        -o) dest="\$2"; shift 2 ;;
        -*) shift ;;
        *) url="\$1"; shift ;;
    esac
done
case "\$url" in
    */releases/latest) cat "$2/latest.json" > "\$dest" ;;
    */releases?per_page=100) cat "$2/releases.json" > "\$dest" ;;
    */releases/download/*) cp "$2/\${url##*/}" "\$dest" ;;
    *) exit 22 ;;
esac
STUB
        chmod 0755 "${1}/curl"
    }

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
    rm -f "${FAIL_DEST}/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_SBOM_BUNDLE_DIR" --dest "$FAIL_DEST"
    expect_fail "missing ${SBOM}.bundle fails closed" "missing '${SBOM}.bundle'"
    nothing_installed

    log "== direct SBOM signature verification (default mode) =="
    SIGNATURE_OK_DEST="${WORK}/dest-signature-ok"
    run_install --path "${COSIGN_STUB_BIN}:${PATH}" --version "$FIXTURE_VERSION" --offline-dir "$FULL_DIR" --dest "$SIGNATURE_OK_DEST"
    expect_ok 'valid checksum, archive, and SBOM bundles allow installation'
    if [ -x "${SIGNATURE_OK_DEST}/hermes" ] && [ "$("${SIGNATURE_OK_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  signature-verified install installed the fixture binary'
    else
        bad '  signature-verified install did not install the fixture binary'
    fi

    rm -f "${FAIL_DEST}/hermes"
    run_install --path "${COSIGN_STUB_BIN}:${PATH}" --version "$FIXTURE_VERSION" --offline-dir "$INVALID_SBOM_BUNDLE_DIR" --dest "$FAIL_DEST"
    expect_fail 'invalid SBOM bundle fails after checksum and archive signatures succeed' "cosign signature verification failed for '${SBOM}'"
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
    run_install --version "$FIXTURE_VERSION" --offline-dir "$ASSETS_DIR" --dest "$ASSET_SYMLINK_DEST" --unsafe-skip-signature-verify --force
    expect_fail 'symlinked share/hermes asset destination fails closed' "refusing to install through symlink '${ASSET_SYMLINK_DEST}/share/hermes'"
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
    run_install --version "$FIXTURE_VERSION" --offline-dir "$ASSETS_DIR" --dest "$UPGRADE_DEST" --unsafe-skip-signature-verify --force
    expect_ok 'replacing an existing installation with bundled assets succeeds with --force'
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

    log "== existing binary is never executed =="
    HOSTILE_DEST="${WORK}/dest-hostile"
    HOSTILE_MARKER="${WORK}/hostile-executed-marker"
    mkdir -p "$HOSTILE_DEST"
    printf '#!/bin/sh\nprintf executed > "%s"\n' "$HOSTILE_MARKER" > "${HOSTILE_DEST}/hermes"
    chmod 0755 "${HOSTILE_DEST}/hermes"
    PRE_HOSTILE="$(cat "${HOSTILE_DEST}/hermes")"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_BUNDLES_DIR" --dest "$HOSTILE_DEST" --unsafe-skip-signature-verify
    expect_fail 'existing binary is refused without --force' 'refusing to overwrite the existing'
    if [ ! -e "$HOSTILE_MARKER" ]; then
        ok '  existing binary was not executed during the refusal'
    else
        bad '  existing binary was executed during the refusal'
    fi
    if [ "$(cat "${HOSTILE_DEST}/hermes")" = "$PRE_HOSTILE" ]; then
        ok '  existing binary is left unchanged by the refusal'
    else
        bad '  existing binary was modified by the refusal'
    fi
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_BUNDLES_DIR" --dest "$HOSTILE_DEST" --unsafe-skip-signature-verify --force
    expect_ok '--force overwrites the existing binary'
    if [ ! -e "$HOSTILE_MARKER" ]; then
        ok '  existing binary was not executed even with --force'
    else
        bad '  existing binary was executed with --force'
    fi
    if [ -x "${HOSTILE_DEST}/hermes" ] && [ "$("${HOSTILE_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  --force replaced the binary with the new release'
    else
        bad '  --force did not replace the binary'
    fi

    log "== install directory and share symlink refusals =="
    DIR_SYMLINK_DEST="${WORK}/dest-dir-symlink"
    DIR_SYMLINK_TARGET="${WORK}/dir-symlink-target"
    mkdir -p "$DIR_SYMLINK_TARGET"
    ln -s "$DIR_SYMLINK_TARGET" "$DIR_SYMLINK_DEST"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$NO_BUNDLES_DIR" --dest "$DIR_SYMLINK_DEST" --unsafe-skip-signature-verify
    expect_fail "symlinked install directory fails closed" "refusing to install through symlink '${DIR_SYMLINK_DEST}'"
    if [ -L "$DIR_SYMLINK_DEST" ] && [ ! -e "${DIR_SYMLINK_TARGET}/hermes" ]; then
        ok '  symlinked install directory and its target remain unchanged'
    else
        bad '  symlinked install directory was followed or its target modified'
    fi

    SHARE_SYMLINK_DEST="${WORK}/dest-share-symlink"
    SHARE_SYMLINK_TARGET="${WORK}/share-symlink-target"
    mkdir -p "${SHARE_SYMLINK_DEST}" "$SHARE_SYMLINK_TARGET"
    ln -s "$SHARE_SYMLINK_TARGET" "${SHARE_SYMLINK_DEST}/share"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$ASSETS_DIR" --dest "$SHARE_SYMLINK_DEST" --unsafe-skip-signature-verify
    expect_fail "symlinked share directory fails closed" "refusing to install through symlink '${SHARE_SYMLINK_DEST}/share'"
    if [ -L "${SHARE_SYMLINK_DEST}/share" ] && [ ! -e "$SHARE_SYMLINK_TARGET/hermes" ]; then
        ok '  share symlink and its target remain unchanged'
    else
        bad '  share symlink was followed or its target modified'
    fi

    DANGLING_DEST="${WORK}/dest-dangling"
    mkdir -p "${DANGLING_DEST}/share"
    ln -s "${WORK}/absent-asset-target" "${DANGLING_DEST}/share/hermes"
    run_install --version "$FIXTURE_VERSION" --offline-dir "$ASSETS_DIR" --dest "$DANGLING_DEST" --unsafe-skip-signature-verify
    expect_fail "dangling share/hermes symlink fails closed" "refusing to install through symlink '${DANGLING_DEST}/share/hermes'"
    if [ -L "${DANGLING_DEST}/share/hermes" ]; then
        ok '  dangling share/hermes symlink remains unchanged'
    else
        bad '  dangling share/hermes symlink was replaced'
    fi

    log "== latest-release resolution only trusts top-level tag_name =="
    RESOLVE_DIR="${WORK}/rel-resolve"
    RESOLVE_DEST="${WORK}/dest-resolve"
    mkdir -p "$RESOLVE_DIR"
    make_fixture "$RESOLVE_DIR" no no 'v1.2.3'
    make_stub_curl "$STUB_BIN" "$RESOLVE_DIR"

    # A release note quoting a fake tag (escaped, so the document is
    # valid JSON) before the real top-level tag: a line-regex parser
    # resolves v0.0.1 and downgrades; the strict parser must resolve
    # v1.2.3.
    cat > "${RESOLVE_DIR}/latest.json" <<'JSON'
{
  "url": "https://api.github.com/repos/madronis/mad-hermes/releases/1",
  "body": "release notes quoting \"tag_name\": \"v0.0.1\" verbatim",
  "tag_name": "v1.2.3"
}
JSON
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_ok 'resolution ignores a tag_name quoted inside body before the real tag'
    expect_output '  resolved tag is v1.2.3' 'resolved latest release v1.2.3'
    if [ -x "${RESOLVE_DEST}/hermes" ] && [ "$("${RESOLVE_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  resolved install installed the v1.2.3 binary'
    else
        bad '  resolved install did not install the v1.2.3 binary'
    fi

    # The same injection placed after the real tag, and a valid-JSON
    # document with the fake tag escaped inside body and nested in an
    # object, must both resolve the real top-level tag.
    cat > "${RESOLVE_DIR}/latest.json" <<'JSON'
{
  "tag_name": "v1.2.3",
  "body": "release notes quoting \"tag_name\": \"v0.0.1\" verbatim"
}
JSON
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_ok 'resolution ignores a tag_name quoted inside body after the real tag'
    expect_output '  resolved tag is v1.2.3' 'resolved latest release v1.2.3'

    cat > "${RESOLVE_DIR}/latest.json" <<'JSON'
{"tag_name": "v1.2.3", "assets": [{"tag_name": "v0.0.1"}], "body": "notes with \"tag_name\": \"v0.0.1\" quoted"}
JSON
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_ok 'resolution ignores escaped and nested tag_name occurrences'
    expect_output '  resolved tag is v1.2.3' 'resolved latest release v1.2.3'

    # Release-list resolution (--prerelease): a fake tag quoted inside
    # body strings must not shadow element 0's release tag. Element 0
    # (the newest entry) carries the real tag and the older entry only
    # has body text; a first entry without a usable tag is a fail-closed
    # case covered below.
    cat > "${RESOLVE_DIR}/releases.json" <<'JSON'
[
{
  "tag_name": "v1.2.3",
  "body": "newest notes quoting \"tag_name\": \"v0.0.1\" after the real tag"
},
{
  "body": "older release notes quoting \"tag_name\": \"v0.0.1\" verbatim"
}
]
JSON
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_ok 'release-list resolution ignores tag_name inside body strings'
    expect_output '  resolved tag is v1.2.3' 'resolved latest release v1.2.3'
    if [ -x "${RESOLVE_DEST}/hermes" ] && [ "$("${RESOLVE_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  resolved install installed the v1.2.3 binary'
    else
        bad '  resolved install did not install the v1.2.3 binary'
    fi

    # Full-grammar positive control: element 0 carrying numbers,
    # literals, escapes, and nested structures must still resolve its
    # own tag under the strict RFC 8259 parser.
    printf '%s\n' '[{"tag_name":"v1.2.3","draft":false,"prerelease":true,"id":1001,"assets":[{"name":"hermes.tar.gz","size":0}],"author":{"login":"release-bot"},"body":"esc \"q\" \\ and \u0041"}]' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_ok 'release-list resolution accepts a full-grammar element 0'
    expect_output '  resolved tag is v1.2.3' 'resolved latest release v1.2.3'

    # Release-list binding: the tag is taken from element 0 alone. When
    # element 0 has no usable tag_name (missing or non-string), the
    # resolution must fail closed instead of silently downgrading to
    # element 1's tag, with no binary written.
    printf '%s\n' '[{"body":"newest tag missing"},{"tag_name":"v1.2.3"}]' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'release-list element 0 without tag_name fails closed' 'could not resolve a valid vX.Y.Z release tag'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written when element 0 has no tag_name'
    else
        bad '  installer wrote a binary despite element 0 having no tag_name'
    fi

    printf '%s\n' '[{"tag_name":null},{"tag_name":"v1.2.3"}]' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'release-list element 0 with a non-string tag_name fails closed' 'could not resolve a valid vX.Y.Z release tag'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written when element 0 has a non-string tag_name'
    else
        bad '  installer wrote a binary despite element 0 having a non-string tag_name'
    fi

    # Fail-closed resolution: an invalid tag and a document without any
    # top-level tag_name must both abort before downloading anything.
    printf '%s\n' '{"tag_name": "v1.2.3.."}' > "${RESOLVE_DIR}/latest.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'invalid resolved tag fails closed' 'could not resolve a valid vX.Y.Z release tag'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for an invalid resolved tag'
    else
        bad '  installer wrote a binary despite an invalid resolved tag'
    fi

    printf '%s\n' '{"url": "https://api.github.com/repos/madronis/mad-hermes/releases/1"}' > "${RESOLVE_DIR}/latest.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'missing tag_name fails closed' 'could not resolve a valid vX.Y.Z release tag'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written when tag_name is missing'
    else
        bad '  installer wrote a binary despite a missing tag_name'
    fi

    # Fail-closed JSON scanning: a truncated document, a raw newline
    # inside a JSON string, trailing garbage after the root value, and a
    # malformed escape sequence must all abort the resolution before any
    # download, with no binary written.
    printf '%s' '{"tag_name":"v9.8.7"' > "${RESOLVE_DIR}/latest.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'truncated JSON document fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for a truncated JSON document'
    else
        bad '  installer wrote a binary despite a truncated JSON document'
    fi

    cat > "${RESOLVE_DIR}/latest.json" <<'JSON'
{"tag_name":"v1.2
.3"}
JSON
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'raw newline inside a JSON string fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for a raw newline inside a JSON string'
    else
        bad '  installer wrote a binary despite a raw newline inside a JSON string'
    fi

    printf '%s\n' '{"tag_name":"v1.2.3"} trailing garbage' > "${RESOLVE_DIR}/latest.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'trailing garbage after the root value fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for trailing garbage after the root value'
    else
        bad '  installer wrote a binary despite trailing garbage after the root value'
    fi

    printf '%s\n' '{"tag_name":"v1.2.3\q"}' > "${RESOLVE_DIR}/latest.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'malformed escape sequence fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for a malformed escape sequence'
    else
        bad '  installer wrote a binary despite a malformed escape sequence'
    fi

    # Strict RFC 8259 grammar: trailing commas, stray tokens, a missing
    # comma, an unquoted value, and invalid numbers or literals are all
    # malformed JSON and must abort the resolution before any download,
    # with no binary written.
    for malformed_json in \
        '{"tag_name":"v1.2.3",}' \
        '{"tag_name":"v1.2.3" garbage}' \
        '{"tag_name":"v1.2.3" "other":"x"}' \
        '{"tag_name":v1.2.3}' \
        '{"tag_name":"v1.2.3","n":01}' \
        '{"tag_name":"v1.2.3","b":tru}'; do
        printf '%s\n' "$malformed_json" > "${RESOLVE_DIR}/latest.json"
        rm -rf "$RESOLVE_DEST"
        run_install --path "$STUB_BIN" --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
        expect_fail "malformed JSON (${malformed_json}) fails closed" 'could not parse the releases response'
        if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
            ok '  no binary written for malformed JSON'
        else
            bad '  installer wrote a binary despite malformed JSON'
        fi
    done

    # Release-list resolution (--prerelease): the same fail-closed scan
    # applies, and the newest (first) entry's tag must itself be valid:
    # an invalid newest tag must not downgrade the resolution to an older
    # release.
    printf '%s' '[{"tag_name":"v9.8.7"' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'truncated release list fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for a truncated release list'
    else
        bad '  installer wrote a binary despite a truncated release list'
    fi

    cat > "${RESOLVE_DIR}/releases.json" <<'JSON'
[{"tag_name": "v1.2
.3"}]
JSON
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'raw newline inside a release-list string fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for a raw newline inside a release-list string'
    else
        bad '  installer wrote a binary despite a raw newline inside a release-list string'
    fi

    printf '%s\n' '[{"tag_name":"v1.2.3"},]' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'trailing comma in the release list fails closed' 'could not parse the releases response'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for a trailing comma in the release list'
    else
        bad '  installer wrote a binary despite a trailing comma in the release list'
    fi

    printf '%s\n' '[{"tag_name": "not-semver"}, {"tag_name": "v1.2.3"}]' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_fail 'invalid newest release-list tag fails closed without downgrading' 'could not resolve a valid vX.Y.Z release tag'
    if [ ! -e "${RESOLVE_DEST}/hermes" ]; then
        ok '  no binary written for an invalid newest release-list tag'
    else
        bad '  installer wrote a binary despite an invalid newest release-list tag'
    fi

    # The newest valid tag wins: with v9.8.7 listed first, the installer
    # resolves and installs v9.8.7 instead of downgrading to v1.2.3.
    # (This rebuilds the shared checksum fixtures for v9.8.7; it is the
    # final resolution test, so the earlier v1.2.3 fixtures are not
    # needed again.)
    make_fixture "$RESOLVE_DIR" no no 'v9.8.7'
    printf '%s\n' '[{"tag_name": "v9.8.7"}, {"tag_name": "v1.2.3"}]' > "${RESOLVE_DIR}/releases.json"
    rm -rf "$RESOLVE_DEST"
    run_install --path "$STUB_BIN" --prerelease --dest "$RESOLVE_DEST" --unsafe-skip-signature-verify
    expect_ok 'release-list resolution installs the newest (first) valid tag'
    expect_output '  resolved tag is v9.8.7' 'resolved latest release v9.8.7'
    if [ -x "${RESOLVE_DEST}/hermes" ] && [ "$("${RESOLVE_DEST}/hermes")" = "$FIXTURE_MARKER" ]; then
        ok '  resolved install installed the v9.8.7 binary'
    else
        bad '  resolved install did not install the v9.8.7 binary'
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
