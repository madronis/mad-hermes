#!/bin/sh
#
# install.sh — fail-closed installer for madronis/mad-hermes GitHub Releases.
#
# Downloads the release archive, the staged CycloneDX SBOM,
# SHA256SUMS-<target>, and the Sigstore .bundle signature files into a
# private temporary directory and installs the hermes binary (plus the
# bundled share/hermes/ runtime assets) only after BOTH verification
# layers pass:
#
#   1. the SHA-256 checksums of BOTH the archive and the SBOM match
#      their SHA256SUMS-<target> rows;
#   2. keyless `cosign verify-blob` succeeds for BOTH SHA256SUMS-<target>
#      and the archive, pinned to this repository's release.yml workflow
#      identity and OIDC issuer. The signed SHA256SUMS-<target> covers
#      the SBOM row as well, so the SBOM bytes are verified against a
#      signed digest.
#
# The installer fails closed (non-zero exit) whenever cosign is missing
# or either check fails. The only escape hatch is the explicit
# --unsafe-skip-signature-verify flag, which still enforces the SHA-256
# checksums. An existing foreign `hermes` at the install path (for
# example a Python shim) is never silently replaced: pass --force or
# choose another --install-dir.
#
# Usage:
#   install.sh [--version <vX.Y.Z>] [--prerelease] [--install-dir <dir>]
#              [--force] [--offline-dir <dir>]
#              [--unsafe-skip-signature-verify]
#
# Requires curl or wget (download mode only) and sha256sum or shasum
# (always). Requires cosign unless --unsafe-skip-signature-verify is
# passed. Runs on POSIX sh.

set -eu

readonly REPO='madronis/mad-hermes'
readonly RELEASES_URL="https://github.com/${REPO}/releases/download"
readonly LATEST_API_URL="https://api.github.com/repos/${REPO}/releases/latest"
readonly RELEASES_LIST_API_URL="https://api.github.com/repos/${REPO}/releases?per_page=100"
readonly OIDC_ISSUER='https://token.actions.githubusercontent.com'
# Anchored to the exact release tag so a signature produced by any other
# workflow, repository, or ref never verifies.
readonly IDENTITY_PREFIX='^https://github\.com/madronis/mad-hermes/\.github/workflows/release\.yml@refs/tags/'
# Release tags are strict vX.Y.Z with an optional SemVer 2.0 pre-release
# made of one or more dot-separated identifiers (v0.1.0-alpha,
# v0.1.0-rc1, v0.1.0-rc.1). Empty identifiers (v0.1.0-rc..1),
# leading-zero numeric identifiers (v0.1.0-01, v0.1.0-rc.01), and
# invalid characters are rejected, mirroring the updater's SemVer
# grammar. Build metadata is never part of a release tag.
readonly VERSION_PATTERN='^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$'
# The first line `hermes --version` prints for a release binary of this
# repository; a foreign hermes prints something else or fails.
readonly OWN_VERSION_PATTERN='^Hermes Rust [0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z.-]+)?$'
readonly DEFAULT_INSTALL_DIR='/usr/local/bin'

VERSION=''
PRERELEASE='false'
INSTALL_DIR="$DEFAULT_INSTALL_DIR"
OFFLINE_DIR=''
FORCE='false'
SKIP_SIGNATURE_VERIFY='false'
INSTALL_TEMP=''
SHARE_TEMP=''
SHARE_BACKUP=''
WORK_DIR=''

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
  install.sh [--version <vX.Y.Z>] [--prerelease] [--install-dir <dir>]
             [--force] [--offline-dir <dir>]
             [--unsafe-skip-signature-verify]

Downloads the release archive, the staged CycloneDX SBOM,
SHA256SUMS-<target>, and the Sigstore .bundle signature files into a
private temporary directory and installs the hermes binary plus the
bundled share/hermes/ runtime assets (skills, optional-skills, locales,
and the web dashboard when the archive carries it) only after BOTH
checks pass:

  1. the SHA-256 checksums of the archive and the SBOM match their
     SHA256SUMS-<target> rows;
  2. keyless cosign verify-blob succeeds for SHA256SUMS-<target> and the
     archive, pinned to the release.yml workflow identity; the signed
     checksum file also covers the SBOM row.

Options:
  --version <vX.Y.Z>     release tag (default: latest stable release,
                         resolved via the GitHub Releases API); SemVer
                         pre-release tags such as v0.1.0-rc1 and
                         v0.1.0-rc.1 are accepted
  --prerelease           resolve the latest release including
                         pre-releases and RCs instead of the latest
                         stable release; ignored when --version is
                         given and incompatible with --offline-dir
  --install-dir <dir>    installation directory (default:
                         /usr/local/bin); the binary lands at
                         <dir>/hermes and the bundled assets at
                         <dir>/share/hermes; --dest is an alias
  --force                replace an existing foreign 'hermes' in the
                         install directory instead of failing
  --offline-dir <dir>    read the release files from <dir> instead of
                         downloading them; requires --version
  --unsafe-skip-signature-verify
                         skip cosign signature verification; the SHA-256
                         checksum is still enforced
  -h, --help             show this help and exit

The installer fails closed (non-zero exit) if cosign is missing, any
check fails, or the install directory already holds a foreign 'hermes'
binary without --force. Requires curl or wget in download mode and
sha256sum or shasum always. Runs on POSIX sh.
USAGE
}

valid_version() {
    # valid_version <tag>: POSIX ERE check via grep (sh has no [[ =~ ]]).
    printf '%s\n' "$1" | grep -Eq "$VERSION_PATTERN" || return 1
    # Reject leading-zero numeric pre-release identifiers, which the
    # ERE above cannot express without lookahead (SemVer 2.0 rule 9).
    case "$1" in
        *-*) prerelease="${1#*-}" ;;
        *) return 0 ;;
    esac
    while [ -n "$prerelease" ]; do
        case "$prerelease" in
            *.*) identifier="${prerelease%%.*}"; prerelease="${prerelease#*.}" ;;
            *) identifier="$prerelease"; prerelease='' ;;
        esac
        case "$identifier" in
            *[!0-9]*) ;;
            *)
                case "$identifier" in
                    0|[1-9]|[1-9][0-9]*) ;;
                    *) return 1 ;;
                esac
                ;;
        esac
    done
    return 0
}

is_own_release_binary() {
    # is_own_release_binary <path>: whether an existing file is a release
    # binary of this repository, detected through the 'Hermes Rust
    # <version>' banner its --version prints. The probe only runs on a
    # regular, executable, non-symlink path, with standard input closed
    # and a timeout when the platform provides one.
    [ -f "$1" ] || return 1
    [ ! -L "$1" ] || return 1
    [ -x "$1" ] || return 1
    if command -v timeout >/dev/null 2>&1; then
        timeout 10 "$1" --version </dev/null 2>/dev/null \
            | head -n 1 | grep -Eq "$OWN_VERSION_PATTERN"
    else
        "$1" --version </dev/null 2>/dev/null \
            | head -n 1 | grep -Eq "$OWN_VERSION_PATTERN"
    fi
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

release_list_first_tag() {
    # release_list_first_tag <releases.json>: the first valid release tag
    # in document order. GitHub lists releases newest first, including
    # pre-releases, so the first valid tag is the newest release.
    tr ',' '\n' < "$1" \
        | sed -n 's/^.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' \
        > "${WORK_DIR}/tags.txt"
    while IFS= read -r tag; do
        if valid_version "$tag"; then
            printf '%s\n' "$tag"
            return 0
        fi
    done < "${WORK_DIR}/tags.txt"
    return 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            [ "$#" -ge 2 ] || die '--version requires a value'
            VERSION="$2"
            shift 2
            ;;
        --prerelease)
            PRERELEASE='true'
            shift
            ;;
        --install-dir|--dest)
            [ "$#" -ge 2 ] || die "$1 requires a value"
            INSTALL_DIR="$2"
            shift 2
            ;;
        --force)
            FORCE='true'
            shift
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
    if [ -n "$SHARE_TEMP" ]; then
        rm -rf "$SHARE_TEMP"
    fi
    if [ -n "$WORK_DIR" ]; then
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT

# --- Resolve the release version --------------------------------------------

if [ -n "$VERSION" ]; then
    if [ "$PRERELEASE" = 'true' ]; then
        note '--prerelease ignored: an explicit --version was given'
    fi
    valid_version "$VERSION" \
        || die "invalid --version '${VERSION}': expected a vX.Y.Z release tag with an optional SemVer pre-release (e.g. v0.1.0-rc1 or v0.1.0-rc.1)"
elif [ -n "$OFFLINE_DIR" ]; then
    if [ "$PRERELEASE" = 'true' ]; then
        die '--prerelease only affects latest-release resolution, which requires network access; pass an explicit --version instead'
    fi
    die '--offline-dir requires --version (the latest release cannot be resolved without network access)'
else
    if [ "$PRERELEASE" = 'true' ]; then
        note "resolving the latest release including pre-releases from ${RELEASES_LIST_API_URL}"
        fetch "$RELEASES_LIST_API_URL" "${WORK_DIR}/releases.json" \
            || die "failed to query ${RELEASES_LIST_API_URL}"
        VERSION="$(release_list_first_tag "${WORK_DIR}/releases.json")" \
            || die "could not resolve a valid vX.Y.Z release tag from ${RELEASES_LIST_API_URL}"
    else
        note "resolving the latest release from ${LATEST_API_URL}"
        fetch "$LATEST_API_URL" "${WORK_DIR}/latest.json" \
            || die "failed to query ${LATEST_API_URL}"
        VERSION="$(sed -n 's/^.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' "${WORK_DIR}/latest.json" | head -n 1)"
        valid_version "$VERSION" \
            || die "could not resolve a valid vX.Y.Z release tag from ${LATEST_API_URL}"
    fi
    note "resolved latest release ${VERSION}"
fi

# --- Detect the platform ----------------------------------------------------

case "$(uname -s)/$(uname -m)" in
    Linux/x86_64)               TARGET='x86_64-unknown-linux-gnu' ;;
    Linux/aarch64|Linux/arm64)  TARGET='aarch64-unknown-linux-gnu' ;;
    Darwin/aarch64|Darwin/arm64) TARGET='aarch64-apple-darwin' ;;
    Darwin/*)
        die "unsupported macOS platform $(uname -m): no Intel macOS (x86_64-apple-darwin) release is published; build from source instead with 'cargo install --locked --git https://github.com/${REPO}.git hermes' (see README.md)"
        ;;
    *)
        die "unsupported platform $(uname -s)/$(uname -m); supported targets: x86_64-unknown-linux-gnu, aarch64-unknown-linux-gnu, aarch64-apple-darwin; build from source instead with 'cargo install --locked --git https://github.com/${REPO}.git hermes'"
        ;;
esac

# --- Stage all release files into the private temporary directory -----------

ARCHIVE="hermes-${VERSION#v}-${TARGET}.tar.gz"
SUMS_FILE="SHA256SUMS-${TARGET}"
SBOM_FILE="sbom-${TARGET}.cdx.json"
VERSION_ESCAPED="$(printf '%s' "$VERSION" | sed 's/[.]/[.]/g')"
IDENTITY_REGEXP="${IDENTITY_PREFIX}${VERSION_ESCAPED}\$"

stage_release_file() {
    # stage_release_file <name>: download or copy one release file.
    if [ -n "$OFFLINE_DIR" ]; then
        [ -f "${OFFLINE_DIR}/$1" ] \
            || die "missing '$1' in --offline-dir '${OFFLINE_DIR}'"
        cp "${OFFLINE_DIR}/$1" "${WORK_DIR}/$1"
    else
        note "downloading ${VERSION}/$1"
        fetch "${RELEASES_URL}/${VERSION}/$1" "${WORK_DIR}/$1" \
            || die "failed to download '$1' from ${RELEASES_URL}/${VERSION}/"
    fi
}

if [ -n "$OFFLINE_DIR" ] && [ ! -d "$OFFLINE_DIR" ]; then
    die "--offline-dir '${OFFLINE_DIR}' is not a directory"
fi

stage_release_file "$ARCHIVE"
stage_release_file "$SUMS_FILE"
stage_release_file "$SBOM_FILE"
if [ "$SKIP_SIGNATURE_VERIFY" != 'true' ]; then
    stage_release_file "${SUMS_FILE}.bundle"
    stage_release_file "${ARCHIVE}.bundle"
fi

# --- Check 1: SHA-256 checksums against the target's SHA256SUMS --------------

# The per-target SHA256SUMS file lists exactly the release archive and the
# staged SBOM; both files are staged above, so both rows are verified.
: > "${WORK_DIR}/SHA256SUMS.staged"
for staged_name in "$ARCHIVE" "$SBOM_FILE"; do
    sum_line="$(awk -v want="$staged_name" 'NF == 2 && $1 ~ /^[0-9a-fA-F]{64}$/ && ($2 == want || $2 == "*" want) { print $1 "  " want; exit }' "${WORK_DIR}/${SUMS_FILE}")"
    [ -n "$sum_line" ] || die "${SUMS_FILE} does not list '${staged_name}' with a canonical SHA-256 checksum"
    printf '%s\n' "$sum_line" >> "${WORK_DIR}/SHA256SUMS.staged"
done

note "verifying the SHA-256 checksums of ${ARCHIVE} and ${SBOM_FILE}"
if command -v sha256sum >/dev/null 2>&1; then
    if ! (cd "$WORK_DIR" && sha256sum -c SHA256SUMS.staged); then
        die "SHA-256 checksum mismatch for '${ARCHIVE}' or '${SBOM_FILE}'"
    fi
elif command -v shasum >/dev/null 2>&1; then
    if ! (cd "$WORK_DIR" && shasum -a 256 -c SHA256SUMS.staged); then
        die "SHA-256 checksum mismatch for '${ARCHIVE}' or '${SBOM_FILE}'"
    fi
else
    die 'neither sha256sum nor shasum is available'
fi

# --- Check 2: Sigstore keyless signatures on checksums and the archive ------

verify_blob() {
    # verify_blob <name>: keyless cosign verification of one release file.
    note "verifying the Sigstore keyless signature of $1"
    if ! cosign verify-blob \
            --bundle "${WORK_DIR}/$1.bundle" \
            --certificate-oidc-issuer "$OIDC_ISSUER" \
            --certificate-identity-regexp "$IDENTITY_REGEXP" \
            "${WORK_DIR}/$1"; then
        die "cosign signature verification failed for '$1'"
    fi
}

if [ "$SKIP_SIGNATURE_VERIFY" = 'true' ]; then
    note 'signature verification SKIPPED via --unsafe-skip-signature-verify (the SHA-256 checksum was still enforced)'
else
    command -v cosign >/dev/null 2>&1 \
        || die 'cosign not found; install it from https://github.com/sigstore/cosign/releases or pass --unsafe-skip-signature-verify (the SHA-256 checksum is still enforced)'
    verify_blob "$SUMS_FILE"
    verify_blob "$ARCHIVE"
fi

# --- Extract and install ----------------------------------------------------

tar -tzf "${WORK_DIR}/${ARCHIVE}" > "${WORK_DIR}/members.txt" \
    || die "could not list archive '${ARCHIVE}'"
while IFS= read -r member; do
    case "$member" in
        ''|/*|*..*)
            die "archive '${ARCHIVE}' contains an unsafe member path"
            ;;
        hermes|LICENSE|NOTICE|README.md|THIRD_PARTY_LICENSES.txt|UPSTREAM_ATTRIBUTION.md)
            ;;
        share/hermes/*)
            ;;
        *)
            die "archive '${ARCHIVE}' contains a member outside the release allowlist"
            ;;
    esac
done < "${WORK_DIR}/members.txt"

tar -tvzf "${WORK_DIR}/${ARCHIVE}" > "${WORK_DIR}/metadata.txt" \
    || die "could not inspect archive '${ARCHIVE}'"
if ! awk '
    substr($0, 1, 1) != "-" { exit 1 }
    /[[:space:]]hermes$/ { hermes_members++ }
    END { if (hermes_members != 1) exit 1 }
' "${WORK_DIR}/metadata.txt"; then
    die "archive '${ARCHIVE}' must contain only regular files and exactly one 'hermes' binary"
fi

EXTRACT_DIR="${WORK_DIR}/extract"
mkdir "$EXTRACT_DIR"
if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    tar -xzf "${WORK_DIR}/${ARCHIVE}" -C "$EXTRACT_DIR" --no-same-owner
else
    tar -xzf "${WORK_DIR}/${ARCHIVE}" -C "$EXTRACT_DIR"
fi
[ -f "${EXTRACT_DIR}/hermes" ] && [ ! -L "${EXTRACT_DIR}/hermes" ] \
    || die "archive '${ARCHIVE}' does not contain a regular, non-symlink 'hermes' binary"

mkdir -p "$INSTALL_DIR"

# --- Guard the existing install slots ---------------------------------------

if [ -e "${INSTALL_DIR}/hermes" ] || [ -L "${INSTALL_DIR}/hermes" ]; then
    [ ! -L "${INSTALL_DIR}/hermes" ] || die "refusing to install through symlink '${INSTALL_DIR}/hermes'"
    [ ! -d "${INSTALL_DIR}/hermes" ] || die "refusing to replace directory '${INSTALL_DIR}/hermes'"
    if is_own_release_binary "${INSTALL_DIR}/hermes"; then
        note "replacing the existing hermes release binary in '${INSTALL_DIR}'"
    elif [ "$FORCE" = 'true' ]; then
        note "--force given: overwriting the existing foreign 'hermes' in '${INSTALL_DIR}'"
    else
        die "refusing to overwrite the existing foreign 'hermes' in '${INSTALL_DIR}'; pass --force to replace it or --install-dir to install elsewhere"
    fi
fi

# Validate every destination before staging or replacing anything. The
# share/hermes tree is rejected when it is a symlink (which could
# redirect the write outside the install directory) or any non-directory
# entry, just like the binary slot.
BUNDLE_ASSETS='false'
if [ -d "${EXTRACT_DIR}/share/hermes" ]; then
    BUNDLE_ASSETS='true'
    if [ -L "${INSTALL_DIR}/share" ]; then
        die "refusing to install through symlink '${INSTALL_DIR}/share'"
    fi
    if [ -e "${INSTALL_DIR}/share" ] && [ ! -d "${INSTALL_DIR}/share" ]; then
        die "refusing to replace non-directory '${INSTALL_DIR}/share'"
    fi
    if [ -L "${INSTALL_DIR}/share/hermes" ]; then
        die "refusing to install through symlink '${INSTALL_DIR}/share/hermes'"
    fi
    if [ -e "${INSTALL_DIR}/share/hermes" ] && [ ! -d "${INSTALL_DIR}/share/hermes" ]; then
        die "refusing to replace non-directory '${INSTALL_DIR}/share/hermes'"
    fi
fi

# --- Stage the new binary and bundled assets before touching either slot -----

INSTALL_TEMP="$(mktemp "${INSTALL_DIR}/.hermes.install.XXXXXX")" \
    || die "could not create a private installation file in '${INSTALL_DIR}'"
if ! install -m 0755 "${EXTRACT_DIR}/hermes" "$INSTALL_TEMP"; then
    die 'could not stage the hermes binary'
fi

if [ "$BUNDLE_ASSETS" = 'true' ]; then
    mkdir -p "${INSTALL_DIR}/share"
    SHARE_TEMP="$(mktemp -d "${INSTALL_DIR}/share/.hermes-share.XXXXXX")" \
        || die "could not create a private asset staging directory in '${INSTALL_DIR}/share'"
    if ! cp -R "${EXTRACT_DIR}/share/hermes" "${SHARE_TEMP}/hermes"; then
        die 'could not stage the bundled share/hermes assets'
    fi
fi

# --- Atomically install the bundled share/hermes assets ---------------------

rollback_share() {
    # Restore the previous share/hermes tree after a failed swap. The
    # backup lives inside SHARE_TEMP on the same filesystem as its
    # destination, so the restore is a single atomic rename.
    if [ -n "$SHARE_BACKUP" ] && [ -e "$SHARE_BACKUP" ]; then
        rm -rf "${INSTALL_DIR}/share/hermes"
        mv "$SHARE_BACKUP" "${INSTALL_DIR}/share/hermes" \
            || note "warning: could not restore the previous share/hermes assets from '$SHARE_BACKUP'"
    else
        rm -rf "${INSTALL_DIR}/share/hermes"
    fi
}

if [ "$BUNDLE_ASSETS" = 'true' ]; then
    [ ! -L "${INSTALL_DIR}/hermes" ] || die "refusing to install through symlink '${INSTALL_DIR}/hermes'"
    [ ! -d "${INSTALL_DIR}/hermes" ] || die "refusing to replace directory '${INSTALL_DIR}/hermes'"
    if [ -d "${INSTALL_DIR}/share/hermes" ]; then
        note "replacing the existing share/hermes asset tree in '${INSTALL_DIR}'"
        SHARE_BACKUP="${SHARE_TEMP}/prev"
        if ! mv "${INSTALL_DIR}/share/hermes" "$SHARE_BACKUP"; then
            die "could not move the existing share/hermes assets aside in '${INSTALL_DIR}'"
        fi
    fi
    if ! mv "${SHARE_TEMP}/hermes" "${INSTALL_DIR}/share/hermes"; then
        rollback_share
        die 'could not install the bundled share/hermes assets'
    fi
    note "installed bundled assets to ${INSTALL_DIR}/share/hermes"
fi

# --- Atomically replace the binary, rolling back assets on failure ----------

if ! mv -f "$INSTALL_TEMP" "${INSTALL_DIR}/hermes"; then
    if [ "$BUNDLE_ASSETS" = 'true' ]; then
        rollback_share
    fi
    die 'could not install the hermes binary'
fi
INSTALL_TEMP=''
note "installed hermes ${VERSION} (${TARGET}) to ${INSTALL_DIR}/hermes"

# Both slots now hold the new release; dropping SHARE_TEMP also removes
# the previous asset tree kept at SHARE_BACKUP.
if [ -n "$SHARE_TEMP" ]; then
    rm -rf "$SHARE_TEMP"
    SHARE_TEMP=''
    SHARE_BACKUP=''
fi

note "verify with: ${INSTALL_DIR}/hermes --version"
