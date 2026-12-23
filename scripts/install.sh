#!/bin/sh
#
# install.sh - fail-closed installer for madronis/mad-hermes GitHub Releases.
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
# checksums. An existing `hermes` at the install path (for example a
# Python shim) is never executed and never silently replaced: the
# installer inspects the path only, refuses without --force, and
# overwrites with --force.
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
# Release tags are strict SemVer 2.0: vMAJOR.MINOR.PATCH with an
# optional pre-release of one or more dot-separated identifiers
# (v0.1.0-alpha, v0.1.0-rc1, v0.1.0-rc.1). Leading zeros are rejected in
# the core numbers and in numeric pre-release identifiers (v01.2.3,
# v0.1.0-01, v0.1.0-rc.01), as are empty identifiers (v0.1.0-rc..1),
# embedded newlines, and invalid characters, mirroring the updater's
# SemVer grammar. Build metadata is never part of a release tag.
readonly VERSION_PATTERN='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-((0|[1-9][0-9]*)|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)(\.((0|[1-9][0-9]*)|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*))*)?$'
# A literal newline, used to reject multi-line arguments before the
# line-oriented grep match in valid_version.
readonly NL='
'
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
MV_T='false'
MV_H='false'
PY3_RENAME='false'
PERL_RENAME='false'

die() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 1
}

note() {
    printf 'install.sh: %s\n' "$*" >&2
}

usage() {
    cat <<'USAGE'
install.sh - fail-closed installer for madronis/mad-hermes releases.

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
  --force                replace an existing 'hermes' in the
                         install directory instead of failing
  --offline-dir <dir>    read the release files from <dir> instead of
                         downloading them; requires --version
  --unsafe-skip-signature-verify
                         skip cosign signature verification; the SHA-256
                         checksum is still enforced
  -h, --help             show this help and exit

The installer fails closed (non-zero exit) if cosign is missing, any
check fails, or the install directory already holds a 'hermes' binary
without --force. An existing binary is never executed. Requires curl or
wget in download mode and sha256sum or shasum always. Runs on POSIX sh.
USAGE
}

valid_version() {
    # valid_version <tag>: POSIX ERE check via grep (sh has no [[ =~ ]]).
    # An embedded newline is rejected before the grep: grep matches line
    # by line, so a newline would let text after it smuggle a match
    # through the anchored pattern (for example 'v1.2.3<newline>ignored').
    case "$1" in
        *"$NL"*) return 1 ;;
    esac
    printf '%s\n' "$1" | grep -Eq "$VERSION_PATTERN" || return 1
}

json_release_tag() {
    # json_release_tag <file> <latest|list>: strictly parse one GitHub
    # Releases API response and print the one release tag it must carry,
    # or nothing at all.
    #
    # The document is parsed by a strict RFC 8259 recursive-descent JSON
    # parser (parse_value, parse_object, parse_array, parse_string,
    # parse_number, parse_literal) over the whole file as one character
    # stream: it enforces exact colons and commas, no trailing commas, no
    # bare or stray tokens, the RFC 8259 number and literal grammar, valid
    # string escapes (\uXXXX needs four hex digits), no raw control
    # characters inside strings, a single root value, and whitespace only
    # after it. Any syntax error fails closed: exit status 1 and no
    # output at all. Escapes are kept verbatim, so a "tag_name" key or
    # value written with escapes is never mistaken for the plain
    # "tag_name" key and can never satisfy the strict SemVer grammar
    # downstream (fail closed).
    #
    # Extraction is bound to exactly one place in the document, so a
    # missing or malformed newest entry can never downgrade resolution to
    # an older release:
    #   - latest: the root must be a JSON object and only its top-level
    #     "tag_name" member is extracted; a missing, non-string, or
    #     conflicting duplicate "tag_name" yields no output.
    #   - list: the root must be a JSON array and only element 0 (the
    #     newest release, which GitHub lists first) is considered; it
    #     must be a JSON object whose top-level "tag_name" is a string.
    #     Element 1 and beyond are never inspected for a tag, while the
    #     whole document is still validated through EOF, so malformed
    #     trailing elements fail closed too.
    awk -v mode="$2" '
        function is_ws(ch) {
            return ch == " " || ch == "\t" || ch == "\n" || ch == "\r"
        }
        function is_digit(ch) {
            return ch != "" && index("0123456789", ch) > 0
        }
        function is_hex(ch) {
            return ch != "" && index("0123456789ABCDEFabcdef", ch) > 0
        }
        function is_escape(ch) {
            return ch != "" && index("\"\\/bfnrt", ch) > 0
        }
        function peek() {
            return pos <= len ? substr(buf, pos, 1) : ""
        }
        function skip_ws() {
            while (pos <= len && is_ws(substr(buf, pos, 1))) {
                pos++
            }
        }
        function parse_error() {
            # Any syntax failure marks the whole document malformed; the
            # flag aborts every recursive entry as well, so no malformed
            # document ever reaches the output path.
            parse_failed = 1
            return 0
        }
        function parse_value(ctx,    c) {
            if (parse_failed) {
                return 0
            }
            c = peek()
            if (c == "{") {
                return parse_object(ctx)
            }
            if (c == "[") {
                return parse_array(ctx)
            }
            if (c == "\"") {
                return parse_string()
            }
            if (c == "t") {
                return parse_literal("true")
            }
            if (c == "f") {
                return parse_literal("false")
            }
            if (c == "n") {
                return parse_literal("null")
            }
            if (c == "-" || is_digit(c)) {
                return parse_number()
            }
            return parse_error()
        }
        function parse_literal(word,    k) {
            for (k = 1; k <= length(word); k++) {
                if (peek() != substr(word, k, 1)) {
                    return parse_error()
                }
                pos++
            }
            vtype = "literal"
            return 1
        }
        function parse_number() {
            if (peek() == "-") {
                pos++
            }
            if (peek() == "0") {
                pos++
                if (is_digit(peek())) {
                    return parse_error()
                }
            } else if (is_digit(peek())) {
                while (is_digit(peek())) {
                    pos++
                }
            } else {
                return parse_error()
            }
            if (peek() == ".") {
                pos++
                if (!is_digit(peek())) {
                    return parse_error()
                }
                while (is_digit(peek())) {
                    pos++
                }
            }
            if (peek() == "e" || peek() == "E") {
                pos++
                if (peek() == "+" || peek() == "-") {
                    pos++
                }
                if (!is_digit(peek())) {
                    return parse_error()
                }
                while (is_digit(peek())) {
                    pos++
                }
            }
            vtype = "number"
            return 1
        }
        function parse_string(    ch, hx, k, str) {
            if (peek() != "\"") {
                return parse_error()
            }
            pos++
            str = ""
            while (pos <= len) {
                ch = substr(buf, pos, 1)
                if (ch == "\"") {
                    pos++
                    vstr = str
                    vtype = "string"
                    return 1
                }
                if (ch == "\\") {
                    pos++
                    ch = substr(buf, pos, 1)
                    if (ch == "u") {
                        pos++
                        hx = "\\u"
                        for (k = 0; k < 4; k++) {
                            if (!is_hex(substr(buf, pos, 1))) {
                                return parse_error()
                            }
                            hx = hx substr(buf, pos, 1)
                            pos++
                        }
                        str = str hx
                    } else if (is_escape(ch)) {
                        str = str "\\" ch
                        pos++
                    } else {
                        return parse_error()
                    }
                } else if (ch ~ /[[:cntrl:]]/) {
                    return parse_error()
                } else {
                    str = str ch
                    pos++
                }
            }
            return parse_error()
        }
        function parse_object(ctx,    key, vty, vst, tag, have_tag, tag_conflict) {
            if (parse_failed) {
                return 0
            }
            pos++
            skip_ws()
            if (peek() == "}") {
                pos++
                vtype = "object"
                return 1
            }
            while (1) {
                skip_ws()
                if (peek() != "\"") {
                    return parse_error()
                }
                if (!parse_string()) {
                    return 0
                }
                key = vstr
                skip_ws()
                if (peek() != ":") {
                    return parse_error()
                }
                pos++
                skip_ws()
                if (!parse_value(0)) {
                    return 0
                }
                vty = vtype
                vst = vstr
                if (ctx == 1 && key == "tag_name") {
                    if (vty == "string") {
                        if (have_tag && tag != vst) {
                            tag_conflict = 1
                        }
                        have_tag = 1
                        tag = vst
                    } else {
                        tag_conflict = 1
                    }
                }
                skip_ws()
                if (peek() == ",") {
                    pos++
                    continue
                }
                if (peek() == "}") {
                    pos++
                    break
                }
                return parse_error()
            }
            if (ctx == 1 && have_tag && !tag_conflict) {
                g_tag = tag
                g_have_tag = 1
            }
            vtype = "object"
            return 1
        }
        function parse_array(ctx,    root_list, elem_ctx, first) {
            if (parse_failed) {
                return 0
            }
            root_list = (ctx == 2)
            pos++
            skip_ws()
            if (peek() == "]") {
                pos++
                vtype = "array"
                return 1
            }
            first = 1
            while (1) {
                skip_ws()
                elem_ctx = (root_list && first) ? 1 : 0
                if (!parse_value(elem_ctx)) {
                    return 0
                }
                first = 0
                skip_ws()
                if (peek() == ",") {
                    pos++
                    continue
                }
                if (peek() == "]") {
                    pos++
                    break
                }
                return parse_error()
            }
            vtype = "array"
            return 1
        }
        {
            # Parse the whole document as one character stream: a newline
            # is re-appended after every record, so record boundaries
            # behave exactly like raw newlines in the document (valid
            # whitespace between tokens, a syntax error inside a string).
            buf = buf $0 "\n"
        }
        END {
            len = length(buf)
            pos = 1
            if (len == 0) {
                exit 1
            }
            skip_ws()
            if (pos > len) {
                exit 1
            }
            if (mode == "list" && peek() == "[") {
                if (!parse_array(2)) {
                    exit 1
                }
            } else if (!parse_value(mode == "latest" ? 1 : 0)) {
                exit 1
            }
            skip_ws()
            if (parse_failed || pos <= len) {
                exit 1
            }
            if (g_have_tag) {
                print g_tag
            }
            exit 0
        }
    ' "$1"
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
    # release_list_first_tag <releases.json>: the tag_name of element 0,
    # the newest release in the list. GitHub lists releases newest first,
    # including pre-releases, so element 0's tag is the newest release.
    # json_release_tag binds the extraction to element 0 alone: when the
    # newest entry is missing, is not an object, or carries a missing,
    # non-string, or conflicting "tag_name", resolution fails closed
    # instead of silently downgrading to an older release, and text
    # inside "body" strings can never inject a tag. The whole list is
    # still validated as strict JSON through EOF. The tag must also be
    # valid SemVer: an invalid newest tag fails closed.
    if ! json_release_tag "$1" list > "${WORK_DIR}/tags.txt"; then
        die "could not parse the releases response from ${RELEASES_LIST_API_URL} (malformed or truncated JSON)"
    fi
    tag="$(head -n 1 "${WORK_DIR}/tags.txt")" || return 1
    [ -n "$tag" ] || return 1
    valid_version "$tag" || return 1
    printf '%s\n' "$tag"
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

# Probe once which atomic, non-nesting rename primitives are available.
# Every swap below needs a primitive that performs a plain rename(2):
# it never follows a symlink planted at the destination and never moves
# a source into one.
#   - `mv -T` (GNU coreutils) pins the destination to a plain rename;
#   - python3 os.replace/os.rename and perl rename are direct rename(2)
#     calls, probed only when mv -T is unavailable;
#   - `mv -h` (FreeBSD, macOS) refuses to follow a symlink-to-directory
#     at the destination; it is probed last for file renames because,
#     unlike rename(2), it would still move a source into a plain
#     directory planted between the pre-check and the swap.
# Plain `mv src dst` is never used onto a checked destination: it nests
# the source inside a directory or symlink-to-directory planted there.
MV_T='false'
MV_H='false'
PY3_RENAME='false'
PERL_RENAME='false'
probe_src="${WORK_DIR}/.rename-probe"
probe_dst="${WORK_DIR}/.rename-probe-dst"
if : > "$probe_src" 2>/dev/null \
    && mv -T "$probe_src" "$probe_dst" 2>/dev/null \
    && [ -f "$probe_dst" ]; then
    MV_T='true'
fi
rm -f "$probe_src" "$probe_dst"
if [ "$MV_T" = 'false' ]; then
    if command -v python3 >/dev/null 2>&1 \
        && : > "$probe_src" 2>/dev/null \
        && python3 -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "$probe_src" "$probe_dst" 2>/dev/null \
        && [ -f "$probe_dst" ]; then
        PY3_RENAME='true'
    fi
    rm -f "$probe_src" "$probe_dst"
    if [ "$PY3_RENAME" = 'false' ] \
        && command -v perl >/dev/null 2>&1 \
        && : > "$probe_src" 2>/dev/null \
        && perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$probe_src" "$probe_dst" 2>/dev/null \
        && [ -f "$probe_dst" ]; then
        PERL_RENAME='true'
    fi
    rm -f "$probe_src" "$probe_dst"
    if [ "$PY3_RENAME" = 'false' ] && [ "$PERL_RENAME" = 'false' ] \
        && : > "$probe_src" 2>/dev/null \
        && mv -h "$probe_src" "$probe_dst" 2>/dev/null \
        && [ -f "$probe_dst" ]; then
        MV_H='true'
    fi
    rm -f "$probe_src" "$probe_dst"
fi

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
        if ! json_release_tag "${WORK_DIR}/latest.json" latest > "${WORK_DIR}/tags.txt"; then
            die "could not parse the releases response from ${LATEST_API_URL} (malformed or truncated JSON)"
        fi
        VERSION="$(head -n 1 "${WORK_DIR}/tags.txt")"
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

# --- Guard the install directory ---------------------------------------------
#
# The install directory itself is rejected when it is a symlink, which
# could redirect every write below (the staged binary, the asset staging
# directory, the share/ tree) outside the chosen location. It is checked
# again after creation to narrow the window of a concurrent swap.
if [ -L "$INSTALL_DIR" ]; then
    die "refusing to install through symlink '${INSTALL_DIR}'"
fi
mkdir -p "$INSTALL_DIR" || die "could not create install directory '${INSTALL_DIR}'"
[ ! -L "$INSTALL_DIR" ] || die "refusing to install through symlink '${INSTALL_DIR}'"
[ -d "$INSTALL_DIR" ] || die "install directory '${INSTALL_DIR}' is not a directory"

# --- Guard the existing install slots ---------------------------------------
#
# An existing binary is never executed: an untrusted or hostile file at
# the install path must not get control during an install. Presence is
# established through existence, path, and symlink inspection only.
# --force skips any probing and overwrites; without it the install
# refuses.

if [ -e "${INSTALL_DIR}/hermes" ] || [ -L "${INSTALL_DIR}/hermes" ]; then
    [ ! -L "${INSTALL_DIR}/hermes" ] || die "refusing to install through symlink '${INSTALL_DIR}/hermes'"
    [ ! -d "${INSTALL_DIR}/hermes" ] || die "refusing to replace directory '${INSTALL_DIR}/hermes'"
    if [ "$FORCE" = 'true' ]; then
        note "--force given: overwriting the existing 'hermes' in '${INSTALL_DIR}'"
    else
        die "refusing to overwrite the existing 'hermes' in '${INSTALL_DIR}'; pass --force to replace it or --install-dir to install elsewhere"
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

INSTALL_TEMP="$(mktemp "${INSTALL_DIR}/.hermes-bin.XXXXXX")" \
    || die "could not create a private installation file in '${INSTALL_DIR}'"
if ! install -m 0755 "${EXTRACT_DIR}/hermes" "$INSTALL_TEMP"; then
    die 'could not stage the hermes binary'
fi

if [ "$BUNDLE_ASSETS" = 'true' ]; then
    [ ! -L "${INSTALL_DIR}/share" ] \
        || die "refusing to install through symlink '${INSTALL_DIR}/share'"
    if [ ! -d "${INSTALL_DIR}/share" ]; then
        mkdir "${INSTALL_DIR}/share" \
            || die "could not create '${INSTALL_DIR}/share'"
    fi
    # Stage the extracted asset tree in a private directory directly under
    # the install directory: on the same filesystem as the destination (so
    # the swap below is a rename) and outside the share/ tree a concurrent
    # writer could tamper with.
    SHARE_TEMP="$(mktemp -d "${INSTALL_DIR}/.hermes-install.XXXXXX")" \
        || die "could not create a private asset staging directory in '${INSTALL_DIR}'"
    chmod 700 "$SHARE_TEMP"
    if ! cp -R "${EXTRACT_DIR}/share/hermes" "${SHARE_TEMP}/hermes"; then
        die 'could not stage the bundled share/hermes assets'
    fi
fi

# --- Atomically install the bundled share/hermes assets ---------------------
#
# Every swap below renames with a primitive that cannot nest and cannot
# follow a symlink planted at the destination: `mv -T` pins the
# destination to a plain rename, and python3 os.rename / perl rename are
# direct rename(2) calls. rename(2) never follows a symlink at the final
# path component and never moves a source directory inside an existing
# destination directory: a non-empty directory planted at the destination
# makes the rename fail (and the caller roll back) instead of merging or
# nesting. Plain `mv src dst` is never used onto a checked destination:
# without a no-target-directory flag it nests the source inside a
# directory or symlink-to-directory planted there. When no atomic
# non-nesting primitive exists at all, the swap fails closed rather than
# falling back to plain mv.
#
# The parent-directory checks above (INSTALL_DIR, share/, and the
# pre-swap symlink removals) enforce single-user prefix safety: they
# cannot defend against another principal concurrently mutating parent
# path components at the kernel level, which is outside POSIX shell
# scope. Every leaf swap, in contrast, is a single atomic rename(2) that
# neither nests nor follows a symlink at its final component.

rename_file_onto() {
    # rename_file_onto <source> <destination>: rename a regular file onto
    # <destination>, refusing a directory or symlink planted there.
    [ ! -d "$2" ] || return 1
    [ ! -L "$2" ] || return 1
    if [ "$MV_T" = 'true' ]; then
        mv -T -f "$1" "$2"
    elif [ "$PY3_RENAME" = 'true' ]; then
        python3 -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "$1" "$2"
    elif [ "$PERL_RENAME" = 'true' ]; then
        perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$1" "$2"
    elif [ "$MV_H" = 'true' ]; then
        mv -h -f "$1" "$2"
    else
        return 1
    fi
}

rename_dir_onto() {
    # rename_dir_onto <source> <destination>: rename a directory onto an
    # absent or empty <destination> without nesting the source inside it
    # and without following a symlink planted there. Unlike mv -h, the
    # primitives here also refuse (never nest into) a plain directory
    # planted at the destination between the checks and the swap.
    [ ! -L "$2" ] || return 1
    if [ "$MV_T" = 'true' ]; then
        mv -T "$1" "$2"
    elif [ "$PY3_RENAME" = 'true' ]; then
        python3 -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$1" "$2"
    elif [ "$PERL_RENAME" = 'true' ]; then
        perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$1" "$2"
    else
        return 1
    fi
}

rollback_share() {
    # Restore the previous share/hermes tree after a failed swap. The
    # backup lives inside SHARE_TEMP on the same filesystem as its
    # destination, so the restore is a single atomic rename. A symlink
    # planted at the destination is removed link-only first. If the
    # destination cannot be restored, the previous tree is preserved via
    # rename_dir_onto under an unpredictable 0700 rescue directory
    # created with mktemp -d (never a predictable name another session
    # could pre-plant) instead of being lost with the staging directory.
    if [ -L "${INSTALL_DIR}/share/hermes" ]; then
        rm "${INSTALL_DIR}/share/hermes"
    fi
    if [ -n "$SHARE_BACKUP" ] && [ -e "$SHARE_BACKUP" ]; then
        if rename_dir_onto "$SHARE_BACKUP" "${INSTALL_DIR}/share/hermes"; then
            return 0
        fi
        rescue=''
        if rescue="$(mktemp -d "${INSTALL_DIR}/.hermes-rescue.XXXXXX" 2>/dev/null)"; then
            chmod 700 "$rescue"
            if rename_dir_onto "$SHARE_BACKUP" "${rescue}/hermes"; then
                note "warning: previous share/hermes assets preserved at '${rescue}/hermes'"
                return 0
            fi
            rm -rf "$rescue"
        fi
        note "warning: could not restore the previous share/hermes assets from '$SHARE_BACKUP'"
    fi
}

install_share_tree() {
    # install_share_tree: rename the staged tree onto
    # ${INSTALL_DIR}/share/hermes (see rename_dir_onto).
    rename_dir_onto "${SHARE_TEMP}/hermes" "${INSTALL_DIR}/share/hermes"
}

if [ "$BUNDLE_ASSETS" = 'true' ]; then
    [ ! -L "${INSTALL_DIR}/hermes" ] || die "refusing to install through symlink '${INSTALL_DIR}/hermes'"
    [ ! -d "${INSTALL_DIR}/hermes" ] || die "refusing to replace directory '${INSTALL_DIR}/hermes'"
    [ ! -L "${INSTALL_DIR}/share" ] || die "refusing to install through symlink '${INSTALL_DIR}/share'"
    [ ! -L "${INSTALL_DIR}/share/hermes" ] || die "refusing to install through symlink '${INSTALL_DIR}/share/hermes'"
    if [ -d "${INSTALL_DIR}/share/hermes" ]; then
        note "replacing the existing share/hermes asset tree in '${INSTALL_DIR}'"
        SHARE_BACKUP="${SHARE_TEMP}/prev"
        if ! rename_dir_onto "${INSTALL_DIR}/share/hermes" "$SHARE_BACKUP"; then
            die "could not move the existing share/hermes assets aside in '${INSTALL_DIR}'"
        fi
    fi
    if [ -L "${INSTALL_DIR}/share/hermes" ]; then
        rm "${INSTALL_DIR}/share/hermes"
    fi
    if ! install_share_tree; then
        rollback_share
        die 'could not install the bundled share/hermes assets'
    fi
    if [ ! -d "${INSTALL_DIR}/share/hermes" ] \
        || [ -L "${INSTALL_DIR}/share/hermes" ]; then
        rollback_share
        die 'the bundled share/hermes assets did not land as a directory'
    fi
    note "installed bundled assets to ${INSTALL_DIR}/share/hermes"
fi

# --- Atomically replace the binary, rolling back assets on failure ----------

place_binary() {
    # place_binary: rename the staged binary onto ${INSTALL_DIR}/hermes
    # (see rename_file_onto; -f keeps an existing write-protected binary
    # from prompting on a terminal).
    rename_file_onto "$INSTALL_TEMP" "${INSTALL_DIR}/hermes"
}

if [ -L "${INSTALL_DIR}/hermes" ]; then
    rm "${INSTALL_DIR}/hermes"
fi
if ! place_binary; then
    if [ "$BUNDLE_ASSETS" = 'true' ]; then
        rollback_share
    fi
    die 'could not install the hermes binary'
fi
INSTALL_TEMP=''
if [ ! -f "${INSTALL_DIR}/hermes" ] || [ -L "${INSTALL_DIR}/hermes" ] \
    || [ ! -x "${INSTALL_DIR}/hermes" ]; then
    if [ "$BUNDLE_ASSETS" = 'true' ]; then
        rollback_share
    fi
    die 'the hermes binary did not land as a regular executable file'
fi
note "installed hermes ${VERSION} (${TARGET}) to ${INSTALL_DIR}/hermes"

# Both slots now hold the new release; dropping SHARE_TEMP also removes
# the previous asset tree kept at SHARE_BACKUP.
if [ -n "$SHARE_TEMP" ]; then
    rm -rf "$SHARE_TEMP"
    SHARE_TEMP=''
    SHARE_BACKUP=''
fi

note "verify with: ${INSTALL_DIR}/hermes --version"
