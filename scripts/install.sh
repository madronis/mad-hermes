#!/usr/bin/env bash
#
# install.sh — fail-closed installer for madronis/mad-hermes GitHub Releases.
#
# Downloads the release archive, SHA256SUMS-<target>, and the Sigstore
# .bundle signature files into a private temporary directory and installs
# the hermes binary only after BOTH verification layers pass:
#
#   1. the archive's SHA-256 checksum matches SHA256SUMS-<target>;
#   2. keyless `cosign verify-blob` succeeds for BOTH SHA256SUMS-<target>
#      and the archive, pinned to this repository's release.yml workflow
#      identity and OIDC issuer.
#
# The installer fails closed (non-zero exit) whenever cosign is missing
# or either check fails. The only escape hatch is the explicit
# --unsafe-skip-signature-verify flag, which still enforces the SHA-256
# checksum.
#
# Usage:
#   scripts/install.sh [--version <vX.Y.Z>] [--dest <dir>]
#                      [--offline-dir <dir>] [--unsafe-skip-signature-verify]
#
# Requires curl or wget (download mode only) and sha256sum or shasum
# (always). Requires cosign unless --unsafe-skip-signature-verify is
# passed.

set -euo pipefail

readonly REPO='madronis/mad-hermes'
readonly RELEASES_URL="https://github.com/${REPO}/releases/download"
readonly LATEST_API_URL="https://api.github.com/repos/${REPO}/releases/latest"
readonly OIDC_ISSUER='https://token.actions.githubusercontent.com'
# Anchored to the exact release tag so a signature produced by any other
# workflow, repository, or ref never verifies.
readonly IDENTITY_PREFIX='^https://github\.com/madronis/mad-hermes/\.github/workflows/release\.yml@refs/tags/'
readonly VERSION_PATTERN='^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$'
readonly DEFAULT_DEST='/usr/local/bin'

VERSION=''
DEST="$DEFAULT_DEST"
OFFLINE_DIR=''
SKIP_SIGNATURE_VERIFY='false'
INSTALL_TEMP=''

die() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 1
}

note() {
    printf 'install.sh: %s\n' "$*" >&2
}

usage() {
    cat <<'USAGE'
install.sh — fail-closed installer for madronis/mad-hermes releases.

Usage:
  install.sh [--version <vX.Y.Z>] [--dest <dir>] [--offline-dir <dir>]
             [--unsafe-skip-signature-verify]

Downloads the release archive, SHA256SUMS-<target>, and the Sigstore
.bundle signature files into a private temporary directory and installs
the hermes binary only after BOTH checks pass:

  1. the archive SHA-256 checksum matches SHA256SUMS-<target>;
  2. keyless cosign verify-blob succeeds for SHA256SUMS-<target> and the
     archive, pinned to the release.yml workflow identity.

Options:
  --version <vX.Y.Z>     release tag (default: latest release, resolved
                         via the GitHub Releases API)
  --dest <dir>           installation directory (default: /usr/local/bin)
  --offline-dir <dir>    read the release files from <dir> instead of
                         downloading them; requires --version
  --unsafe-skip-signature-verify
                         skip cosign signature verification; the SHA-256
                         checksum is still enforced
  -h, --help             show this help and exit

The installer fails closed (non-zero exit) if cosign is missing or any
check fails. Requires curl or wget in download mode and sha256sum or
shasum always.
USAGE
}

valid_version() {
    local version="$1"
    local prerelease

    [[ "$version" =~ $VERSION_PATTERN ]] || return 1
    if [[ "$version" == *-* ]]; then
        prerelease="${version#*-}"
        [[ "$prerelease" != *. && "$prerelease" != *- && "$prerelease" != *..* ]] || return 1
    fi
    return 0
}

fetch() {
    # fetch <url> <destination-file>
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --proto '=https' --tlsv1.2 -o "$2" "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --https-only --tries=3 -O "$2" "$1"
    else
        die 'downloading requires curl or wget; neither is installed'
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            [ "$#" -ge 2 ] || die '--version requires a value'
            VERSION="$2"
            shift 2
            ;;
        --dest)
            [ "$#" -ge 2 ] || die '--dest requires a value'
            DEST="$2"
            shift 2
            ;;
        --offline-dir)
            [ "$#" -ge 2 ] || die '--offline-dir requires a value'
            OFFLINE_DIR="$2"
            shift 2
            ;;
        --unsafe-skip-signature-verify)
            SKIP_SIGNATURE_VERIFY='true'
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'install.sh: unknown argument: %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# --- Private working directory ----------------------------------------------

if ! WORK_DIR="$(mktemp -d /tmp/hermes-install.XXXXXX 2>/dev/null)"; then
    WORK_DIR="$(mktemp -d)" || die 'could not create a private temporary directory'
fi
cleanup() {
    if [ -n "$INSTALL_TEMP" ]; then
        rm -f "$INSTALL_TEMP"
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

# --- Resolve the release version --------------------------------------------

if [ -n "$VERSION" ]; then
    valid_version "$VERSION" \
        || die "invalid --version '${VERSION}': expected a vX.Y.Z release tag"
elif [ -n "$OFFLINE_DIR" ]; then
    die '--offline-dir requires --version (the latest release cannot be resolved without network access)'
else
    note "resolving the latest release from ${LATEST_API_URL}"
    fetch "$LATEST_API_URL" "${WORK_DIR}/latest.json" \
        || die "failed to query ${LATEST_API_URL}"
    VERSION="$(sed -n 's/^.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' "${WORK_DIR}/latest.json" | head -n 1)"
    valid_version "$VERSION" \
        || die "could not resolve a valid vX.Y.Z release tag from ${LATEST_API_URL}"
    note "resolved latest release ${VERSION}"
fi

# --- Detect the platform ----------------------------------------------------

case "$(uname -s)/$(uname -m)" in
    Linux/x86_64)               TARGET='x86_64-unknown-linux-gnu' ;;
    Linux/aarch64|Linux/arm64)  TARGET='aarch64-unknown-linux-gnu' ;;
    Darwin/aarch64|Darwin/arm64) TARGET='aarch64-apple-darwin' ;;
    *)
        die "unsupported platform $(uname -s)/$(uname -m); supported targets: x86_64-unknown-linux-gnu, aarch64-unknown-linux-gnu, aarch64-apple-darwin"
        ;;
esac

# --- Stage all release files into the private temporary directory -----------

ARCHIVE="hermes-${VERSION#v}-${TARGET}.tar.gz"
SUMS_FILE="SHA256SUMS-${TARGET}"
VERSION_ESCAPED="${VERSION//./\\.}"
IDENTITY_REGEXP="${IDENTITY_PREFIX}${VERSION_ESCAPED}\$"

REQUIRED_FILES=("$ARCHIVE" "$SUMS_FILE")
if [ "$SKIP_SIGNATURE_VERIFY" != 'true' ]; then
    REQUIRED_FILES+=("${SUMS_FILE}.bundle" "${ARCHIVE}.bundle")
fi

if [ -n "$OFFLINE_DIR" ]; then
    [ -d "$OFFLINE_DIR" ] || die "--offline-dir '${OFFLINE_DIR}' is not a directory"
    for file in "${REQUIRED_FILES[@]}"; do
        [ -f "${OFFLINE_DIR}/${file}" ] \
            || die "missing '${file}' in --offline-dir '${OFFLINE_DIR}'"
        cp "${OFFLINE_DIR}/${file}" "${WORK_DIR}/${file}"
    done
else
    for file in "${REQUIRED_FILES[@]}"; do
        note "downloading ${VERSION}/${file}"
        fetch "${RELEASES_URL}/${VERSION}/${file}" "${WORK_DIR}/${file}" \
            || die "failed to download '${file}' from ${RELEASES_URL}/${VERSION}/"
    done
fi

# --- Check 1: SHA-256 checksum against the target's SHA256SUMS --------------

sum_line="$(awk -v want="$ARCHIVE" 'NF == 2 && $1 ~ /^[0-9a-fA-F]{64}$/ && ($2 == want || $2 == "*" want) { print $1 "  " want; exit }' "${WORK_DIR}/${SUMS_FILE}")"
[ -n "$sum_line" ] || die "${SUMS_FILE} does not list '${ARCHIVE}' with a canonical SHA-256 checksum"
printf '%s\n' "$sum_line" > "${WORK_DIR}/SHA256SUMS.archive"

if command -v sha256sum >/dev/null 2>&1; then
    SHA_CHECK=(sha256sum -c)
elif command -v shasum >/dev/null 2>&1; then
    SHA_CHECK=(shasum -a 256 -c)
else
    die 'neither sha256sum nor shasum is available'
fi
note "verifying the SHA-256 checksum of ${ARCHIVE}"
if ! (cd "$WORK_DIR" && "${SHA_CHECK[@]}" SHA256SUMS.archive); then
    die "SHA-256 checksum mismatch for '${ARCHIVE}'"
fi

# --- Check 2: Sigstore keyless signatures on checksums and the archive ------

if [ "$SKIP_SIGNATURE_VERIFY" = 'true' ]; then
    note 'signature verification SKIPPED via --unsafe-skip-signature-verify (the SHA-256 checksum was still enforced)'
else
    command -v cosign >/dev/null 2>&1 \
        || die 'cosign not found; install it from https://github.com/sigstore/cosign/releases or pass --unsafe-skip-signature-verify (the SHA-256 checksum is still enforced)'
    for blob in "$SUMS_FILE" "$ARCHIVE"; do
        note "verifying the Sigstore keyless signature of ${blob}"
        if ! cosign verify-blob \
                --bundle "${WORK_DIR}/${blob}.bundle" \
                --certificate-oidc-issuer "$OIDC_ISSUER" \
                --certificate-identity-regexp "$IDENTITY_REGEXP" \
                "${WORK_DIR}/${blob}"; then
            die "cosign signature verification failed for '${blob}'"
        fi
    done
fi

# --- Extract and install ----------------------------------------------------

ARCHIVE_MEMBERS="$(tar -tzf "${WORK_DIR}/${ARCHIVE}")" \
    || die "could not list archive '${ARCHIVE}'"
while IFS= read -r member; do
    case "$member" in
        ''|/*|*..*)
            die "archive '${ARCHIVE}' contains an unsafe member path"
            ;;
        hermes|LICENSE|README.md)
            ;;
        *)
            die "archive '${ARCHIVE}' contains a member outside the release allowlist"
            ;;
    esac
done <<< "$ARCHIVE_MEMBERS"

ARCHIVE_METADATA="$(tar -tvzf "${WORK_DIR}/${ARCHIVE}")" \
    || die "could not inspect archive '${ARCHIVE}'"
if ! awk '
    substr($0, 1, 1) != "-" { exit 1 }
    /[[:space:]]hermes$/ { hermes_members++ }
    END { if (hermes_members != 1) exit 1 }
' <<< "$ARCHIVE_METADATA"; then
    die "archive '${ARCHIVE}' must contain only regular files and exactly one 'hermes' binary"
fi

EXTRACT_DIR="${WORK_DIR}/extract"
mkdir "$EXTRACT_DIR"
TAR_EXTRACT_OPTIONS=()
if [[ "$(tar --version 2>/dev/null || true)" == *'GNU tar'* ]]; then
    TAR_EXTRACT_OPTIONS+=(--no-same-owner)
fi
tar -xzf "${WORK_DIR}/${ARCHIVE}" -C "$EXTRACT_DIR" "${TAR_EXTRACT_OPTIONS[@]}"
[ -f "${EXTRACT_DIR}/hermes" ] && [ ! -L "${EXTRACT_DIR}/hermes" ] \
    || die "archive '${ARCHIVE}' does not contain a regular, non-symlink 'hermes' binary"

mkdir -p "$DEST"
[ ! -L "${DEST}/hermes" ] || die "refusing to install through symlink '${DEST}/hermes'"
[ ! -d "${DEST}/hermes" ] || die "refusing to replace directory '${DEST}/hermes'"
INSTALL_TEMP="$(mktemp "${DEST}/.hermes.install.XXXXXX")" \
    || die "could not create a private installation file in '${DEST}'"
install -m 0755 "${EXTRACT_DIR}/hermes" "$INSTALL_TEMP"
[ ! -L "${DEST}/hermes" ] || die "refusing to install through symlink '${DEST}/hermes'"
[ ! -d "${DEST}/hermes" ] || die "refusing to replace directory '${DEST}/hermes'"
mv -f "$INSTALL_TEMP" "${DEST}/hermes"
INSTALL_TEMP=''
note "installed hermes ${VERSION} (${TARGET}) to ${DEST}/hermes"
note "verify with: ${DEST}/hermes --version"
