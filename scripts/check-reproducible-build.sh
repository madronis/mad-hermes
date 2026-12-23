#!/usr/bin/env bash
#
# check-reproducible-build.sh - fail-closed release reproducibility gate.
#
# Real mode rebuilds the release binary twice from the same checkout with two
# disjoint, empty CARGO_TARGET_DIRs, packages each build into a deterministic
# archive, and compares the SHA-256 of both binaries and both archives. Any
# byte difference fails the gate. SOURCE_DATE_EPOCH is passed to both builds
# and embedded in the archive member metadata; when it is not set, it is
# derived from the checkout's HEAD commit.
#
# When --auditable (or HERMES_REPRO_AUDITABLE=1) is requested, both builds
# run through `cargo auditable build` so each binary carries the locked
# dependency tree as embedded audit metadata. The gate fails closed when the
# cargo-auditable subcommand is not on PATH, and every built binary must
# carry the .dep-v0 section name that cargo-auditable links in, so a build
# that silently lost its audit metadata cannot pass as reproducible. When the
# target format's section inspector is on PATH, the .dep-v0 section must also
# appear in the section header table: readelf for ELF, otool for Mach-O, and
# objdump for PE. The inspector is selected from the target triple, never from
# PATH order, so a PE image is never handed the ELF-only readelf that Git Bash
# ships on windows-latest.
#
# The archive layout mirrors the release inputs that are always present:
# hermes (mode 0755), LICENSE, NOTICE, README.md, and
# UPSTREAM_ATTRIBUTION.md (mode 0644), plus THIRD_PARTY_LICENSES.txt when a
# release build has generated it. Archive members are sorted, stored in ustar
# format with numeric 0/0 ownership and a fixed SOURCE_DATE_EPOCH mtime, and
# compressed with `gzip -n`, so only real build bytes can move the digest.
#
# Every intermediate file lives in a fresh private (0700) run directory that
# mktemp creates inside --work-dir or TMPDIR, so no predictable path in a
# shared directory is ever opened for writing. A symlinked --work-dir is
# refused. HUP, INT, and TERM remove the run directory and exit with
# 128 + the signal number, never 0.
#
# --self-test is offline: it never invokes the real cargo, git, or the
# network. It proves the hash helper, epoch validation, deterministic
# archive creation, disjoint-directory guard, mismatch failure paths,
# private run-directory creation, symlinked work-directory refusal, the
# exit and signal statuses, the --auditable dispatch and fail-closed
# behavior, and the ELF, Mach-O, and PE section-inspector branches, using
# fixture files, stub executables the test itself writes, and the
# checked-in release documents. A canary cargo on PATH records any
# accidental cargo invocation.
#
# Requirements for real mode: bash, cargo, git (only when SOURCE_DATE_EPOCH
# is unset), GNU tar, gzip, cmp, awk, sed, find, sort, and sha256sum or
# shasum, plus grep and the cargo-auditable subcommand for --auditable
# builds. The script fails closed when a tool is missing or a path contains
# whitespace that RUSTFLAGS cannot represent safely.
#
# Usage:
#   scripts/check-reproducible-build.sh [--work-dir DIR] [--target TRIPLE] [--keep] [--auditable]
#   scripts/check-reproducible-build.sh --self-test
#   scripts/check-reproducible-build.sh -h | --help

set -euo pipefail
export LC_ALL=C
export TZ=UTC

PROGRAM="check-reproducible-build.sh"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
    cat <<USAGE
usage: scripts/${PROGRAM} [--work-dir DIR] [--target TRIPLE] [--keep] [--auditable]
       scripts/${PROGRAM} --self-test
       scripts/${PROGRAM} -h | --help

  Real mode rebuilds the release binary twice with disjoint
  CARGO_TARGET_DIRs, packages a deterministic archive from each build,
  and compares the SHA-256 of both binaries and both archives. A byte
  mismatch fails the gate. SOURCE_DATE_EPOCH defaults to the HEAD commit
  timestamp when it is not already exported.

  --work-dir DIR  create the private run directory inside DIR instead of
                  TMPDIR (DIR may be shared but must not be a symlink)
  --target TRIPLE build for TRIPLE instead of the host target
  --keep          keep the private run directory on exit
  --auditable     build through cargo auditable build and require every
                  built binary to carry the embedded .dep-v0 audit
                  metadata section; also enabled by HERMES_REPRO_AUDITABLE=1
  --self-test     run offline tests; never invokes cargo or git

  Real mode needs cargo, GNU tar, gzip, cmp, and sha256sum or shasum;
  --auditable also needs grep and the cargo-auditable subcommand.
USAGE
}

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

require_tool() {
    command -v "$1" >/dev/null 2>&1 || die "required tool not found: $1"
}

# Fail closed when audit metadata embedding is requested but the
# cargo-auditable subcommand is not on PATH: no build may run without the
# tool it asked for, and none may silently drop the embedded dependency
# list. Cargo resolves external subcommands the same way, so a subcommand
# missing from PATH cannot build at all.
require_cargo_auditable() {
    if [ "${auditable:-0}" -ne 1 ]; then
        return 0
    fi
    require_tool grep
    command -v cargo-auditable >/dev/null 2>&1 \
        || die "cargo-auditable is not on PATH; --auditable builds require the pinned cargo-auditable from .github/workflows/release.yml"
}

# Accept the SOURCE_DATE_EPOCH integer form used by reproducible-builds.org:
# a non-negative decimal without signs, whitespace, or leading zeroes.
is_source_date_epoch() {
    [[ "${1:-}" =~ ^(0|[1-9][0-9]{0,11})$ ]]
}

# Print the lowercase SHA-256 digest of a regular file, or return non-zero.
sha256_file() {
    local file="${1:-}"
    local output digest
    [ -f "$file" ] && [ ! -L "$file" ] || return 1
    if command -v sha256sum >/dev/null 2>&1; then
        output="$(sha256sum "$file" 2>/dev/null)" || return 1
    elif command -v shasum >/dev/null 2>&1; then
        output="$(shasum -a 256 "$file" 2>/dev/null)" || return 1
    else
        return 1
    fi
    digest="${output%% *}"
    [ "${#digest}" -eq 64 ] || return 1
    case "$digest" in
        *[!0-9a-f]*) return 1 ;;
    esac
    printf '%s\n' "$digest"
}

# Check that a release binary carries the cargo-auditable audit metadata.
# The .dep-v0 section name survives linking on ELF, Mach-O, and PE and is
# present in the binary bytes only when cargo-auditable embedded the
# dependency list, so a build that skipped it fails this check.
audit_metadata_present() {
    local binary="${1:-}"
    [ -n "$binary" ] || return 1
    [ -f "$binary" ] && [ ! -L "$binary" ] || return 1
    grep -a -q -F -- '.dep-v0' "$binary"
}

# Print the section inspector native to a target triple, or to the host when
# the triple is empty.  The format decides the inspector, never PATH order:
# Git Bash on windows-latest ships an ELF-only readelf that rejects PE images.
audit_inspector() {
    local target="${1:-}"
    if [ -z "$target" ]; then
        case "$(uname -s 2>/dev/null)" in
            Linux) printf '%s\n' readelf ;;
            Darwin) printf '%s\n' otool ;;
            MINGW* | MSYS* | CYGWIN*) printf '%s\n' objdump ;;
            *) : ;;
        esac
        return 0
    fi
    case "$target" in
        *-linux-* | *-android-*) printf '%s\n' readelf ;;
        *-apple-darwin) printf '%s\n' otool ;;
        *-msvc | *-windows-*) printf '%s\n' objdump ;;
        *) : ;;
    esac
}

# Check the target format's section header table for the .dep-v0 audit
# section.  A missing inspector is not a failure: the byte-level
# audit_metadata_present check still applies.  An inspector that is present
# but cannot list the section fails closed.  Capturing the listing avoids a
# `grep -q` pipe that `pipefail` could report as a spurious inspector error.
audit_section_present() {
    local binary="${1:-}"
    local target="${2:-}"
    local inspector output
    [ -n "$binary" ] || return 1
    [ -f "$binary" ] && [ ! -L "$binary" ] || return 1
    inspector="$(audit_inspector "$target")"
    [ -n "$inspector" ] || return 0
    command -v "$inspector" >/dev/null 2>&1 || return 0
    case "$inspector" in
        readelf)
            output="$(readelf -W -S "$binary" 2>/dev/null)" || return 1
            case "$output" in
                *'.dep-v0'*) return 0 ;;
                *) return 1 ;;
            esac
            ;;
        otool)
            output="$(otool -l "$binary" 2>/dev/null)" || return 1
            case "$output" in
                *'.dep-v0'* | *'__dep-v0'*) return 0 ;;
                *) return 1 ;;
            esac
            ;;
        objdump)
            output="$(objdump -h "$binary" 2>/dev/null)" || return 1
            case "$output" in
                *'.dep-v0'*) return 0 ;;
                *) return 1 ;;
            esac
            ;;
        *) return 1 ;;
    esac
}

# Read the workspace package version without invoking cargo.
workspace_version() {
    local manifest="$REPO_ROOT/Cargo.toml"
    [ -f "$manifest" ] || return 1
    awk '
        /^\[workspace\.package\]/ { section = 1; next }
        /^\[/ { section = 0 }
        section && /^[[:space:]]*version[[:space:]]*=/ {
            line = $0
            sub(/^[^=]*=[[:space:]]*"/, "", line)
            sub(/".*$/, "", line)
            print line
            exit
        }
    ' "$manifest"
}

# Reject two builds that would share a CARGO_TARGET_DIR.
build_dirs_are_disjoint() {
    [ -n "${1:-}" ] && [ -n "${2:-}" ] && [ "$1" != "$2" ]
}

# Create a fresh, empty, private (0700) directory inside parent and print its
# path. A symlinked or non-directory parent is refused, so nothing is ever
# written through a link that another process can retarget.
make_private_dir() {
    local parent="${1:-}"
    local dir
    [ -n "$parent" ] || return 1
    while [ "$parent" != "/" ] && [ "${parent%/}" != "$parent" ]; do
        parent="${parent%/}"
    done
    case "$parent" in
        /*) ;;
        *) parent="$PWD/$parent" ;;
    esac
    [ ! -L "$parent" ] && [ -d "$parent" ] || return 1
    dir="$(umask 077 && mktemp -d "${parent%/}/repro-XXXXXX")" || return 1
    if [ -d "$dir" ] && [ ! -L "$dir" ] && [ -O "$dir" ] \
        && chmod 0700 "$dir" \
        && [ -n "$(find "$dir" -maxdepth 0 -type d -perm 0700 -print 2>/dev/null)" ] \
        && [ -z "$(find "$dir" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
        printf '%s\n' "$dir"
        return 0
    fi
    rm -rf -- "$dir"
    return 1
}

# Remove the private run directory unless --keep was given. The traps are
# cleared first, so cleanup runs once.
cleanup() {
    trap - EXIT HUP INT TERM
    [ -n "${run_dir:-}" ] || return 0
    if [ "${keep:-0}" -eq 1 ]; then
        printf '%s: kept run directory: %s\n' "$PROGRAM" "$run_dir" >&2
    else
        rm -rf -- "$run_dir"
    fi
}

# EXIT keeps the status that ended the script and turns a failed cleanup of a
# successful run into a failure. A signal always exits with 128 + its number,
# even when the command before it succeeded.
on_exit() {
    local status=$?
    if ! cleanup && [ "$status" -eq 0 ]; then
        status=1
    fi
    exit "$status"
}

on_signal() {
    cleanup || :
    exit "$1"
}

install_cleanup_traps() {
    trap on_exit EXIT
    trap 'on_signal 129' HUP
    trap 'on_signal 130' INT
    trap 'on_signal 143' TERM
}

# Create an empty target directory or accept an existing empty one. A clean
# build must never reuse cached artifacts from another build.
prepare_target_dir() {
    local dir="$1"
    if [ -e "$dir" ]; then
        [ -d "$dir" ] && [ ! -L "$dir" ] || return 1
        if [ -n "$(find "$dir" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
            return 1
        fi
    else
        mkdir -p "$dir" || return 1
    fi
}

# Build the release binary once into target_dir. Both builds receive the same
# compiler path remapping so only the source tree and inputs can affect bytes.
build_release() {
    local label="$1"
    local target_dir="$2"
    local epoch="$3"
    local target="$4"
    local remap
    local -a cargo_args=()

    if [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
        printf '%s: error: CARGO_ENCODED_RUSTFLAGS is set; unset it so the reproducibility remap flags apply\n' "$PROGRAM" >&2
        return 1
    fi
    # The auditable subcommand wraps cargo: it embeds the dependency list in
    # a .dep-v0 section and then runs the identical build.
    if [ "${auditable:-0}" -eq 1 ]; then
        cargo_args+=(auditable)
    fi
    cargo_args+=(build --release --locked --bin hermes)
    [ -n "$target" ] && cargo_args+=(--target "$target")
    remap="--remap-path-prefix=${REPO_ROOT}=/hermes/source"
    remap="$remap --remap-path-prefix=${target_dir}=/hermes/target"

    printf '==> %s: CARGO_TARGET_DIR=%s\n' "$label" "$target_dir"
    (
        cd "$REPO_ROOT" || exit 1
        export CARGO_TARGET_DIR="$target_dir"
        export CARGO_INCREMENTAL=0
        export SOURCE_DATE_EPOCH="$epoch"
        export RUSTFLAGS="${remap}${RUSTFLAGS:+ $RUSTFLAGS}"
        cargo "${cargo_args[@]}"
    )
}

# Print the release binary path for a target directory and optional triple.
release_binary() {
    local target_dir="$1"
    local target="$2"
    local binary
    if [ -n "$target" ]; then
        binary="$target_dir/$target/release/hermes"
    else
        binary="$target_dir/release/hermes"
    fi
    if [ ! -f "$binary" ] && [ -f "$binary.exe" ]; then
        binary="$binary.exe"
    fi
    [ -f "$binary" ] && [ ! -L "$binary" ] || return 1
    printf '%s\n' "$binary"
}

# Stage the always-present release inputs under one archive top-level
# directory with fixed modes.
stage_release() {
    local binary="$1"
    local stage_root="$2"
    local top_name="$3"
    local top="$stage_root/$top_name"
    local doc source

    [ -f "$binary" ] && [ ! -L "$binary" ] || return 1
    [ -n "$stage_root" ] && [ -n "$top_name" ] || return 1
    rm -rf "$stage_root" || return 1
    mkdir -p "$top" || return 1

    cp "$binary" "$top/hermes" || return 1
    chmod 0755 "$top/hermes" || return 1

    for doc in LICENSE NOTICE README.md UPSTREAM_ATTRIBUTION.md; do
        source="$REPO_ROOT/$doc"
        [ -f "$source" ] && [ ! -L "$source" ] || {
            printf '%s: error: missing release document: %s\n' "$PROGRAM" "$source" >&2
            return 1
        }
        cp "$source" "$top/$doc" || return 1
        chmod 0644 "$top/$doc" || return 1
    done

    source="$REPO_ROOT/THIRD_PARTY_LICENSES.txt"
    if [ -e "$source" ] || [ -L "$source" ]; then
        [ -f "$source" ] && [ ! -L "$source" ] || return 1
        cp "$source" "$top/THIRD_PARTY_LICENSES.txt" || return 1
        chmod 0644 "$top/THIRD_PARTY_LICENSES.txt" || return 1
    fi

    chmod 0755 "$stage_root" "$top" || return 1
}

# Create a byte-reproducible tar.gz from a staged directory. The file list is
# sorted, member metadata is fixed, and gzip stores no name or timestamp. The
# file list and the partial archive are exclusive mktemp files, and an
# existing archive path is never replaced.
archive_stage() {
    local stage="$1"
    local archive="$2"
    local epoch="$3"
    local list tmp

    [ -d "$stage" ] && [ ! -L "$stage" ] || return 1
    [ ! -e "$archive" ] && [ ! -L "$archive" ] || return 1
    mkdir -p "$(dirname "$archive")" || return 1
    list="$(mktemp "$archive.files.XXXXXX")" || return 1
    tmp="$(mktemp "$archive.tmp.XXXXXX")" || {
        rm -f -- "$list"
        return 1
    }

    if ! (cd "$stage" && find . -mindepth 1 -print | sed 's|^\./||' | sort >"$list") \
        || [ ! -s "$list" ] \
        || ! (cd "$stage" && tar \
            --format=ustar \
            --mtime="@${epoch}" \
            --owner=0 \
            --group=0 \
            --numeric-owner \
            --no-recursion \
            -cf - -T "$list") | gzip -n -9 >"$tmp"; then
        rm -f -- "$list" "$tmp"
        return 1
    fi
    rm -f -- "$list"
    mv -- "$tmp" "$archive" || {
        rm -f -- "$tmp"
        return 1
    }
}

# Compare the SHA-256 of both binaries and both archives, and confirm the
# bytes are equal a second way. Every difference fails closed.
compare_builds() {
    local binary_a="$1"
    local binary_b="$2"
    local archive_a="$3"
    local archive_b="$4"
    local hash_a hash_b

    hash_a="$(sha256_file "$binary_a")" || return 1
    hash_b="$(sha256_file "$binary_b")" || return 1
    printf 'binary A  %s  %s\n' "$hash_a" "$binary_a"
    printf 'binary B  %s  %s\n' "$hash_b" "$binary_b"
    if [ "$hash_a" != "$hash_b" ]; then
        printf '%s: error: release binaries are not byte-identical\n' "$PROGRAM" >&2
        return 1
    fi
    cmp -s "$binary_a" "$binary_b" || {
        printf '%s: error: release binaries differ under cmp\n' "$PROGRAM" >&2
        return 1
    }

    tar -tzf "$archive_a" >/dev/null || return 1
    tar -tzf "$archive_b" >/dev/null || return 1
    hash_a="$(sha256_file "$archive_a")" || return 1
    hash_b="$(sha256_file "$archive_b")" || return 1
    printf 'archive A %s  %s\n' "$hash_a" "$archive_a"
    printf 'archive B %s  %s\n' "$hash_b" "$archive_b"
    if [ "$hash_a" != "$hash_b" ]; then
        printf '%s: error: release archives are not byte-identical\n' "$PROGRAM" >&2
        return 1
    fi
    cmp -s "$archive_a" "$archive_b" || {
        printf '%s: error: release archives differ under cmp\n' "$PROGRAM" >&2
        return 1
    }
    printf '%s: reproducible: both clean builds produced identical artifacts\n' "$PROGRAM"
}

# ---------------------------------------------------------------------------
# Hermetic, offline self-test.
# ---------------------------------------------------------------------------
self_test() {
    local work
    work="$(mktemp -d "${TMPDIR:-/tmp}/hermes-repro-self-test.XXXXXX")"
    run_dir="$work"
    keep=0
    install_cleanup_traps

    local passed=0 failed=0
    local hash_a hash_b
    pass_case() {
        passed=$((passed + 1))
        printf 'PASS  %s\n' "$1"
    }
    fail_case() {
        failed=$((failed + 1))
        printf 'FAIL  %s\n' "$1" >&2
    }

    # Any accidental cargo invocation must be observable and fatal.
    mkdir -p "$work/fake-bin"
    cat >"$work/fake-bin/cargo" <<'FAKE_CARGO'
#!/usr/bin/env bash
printf 'self-test: cargo must not run\n' >&2
: >"${REPRO_CARGO_MARKER:?}"
exit 99
FAKE_CARGO
    chmod 0755 "$work/fake-bin/cargo"
    export REPRO_CARGO_MARKER="$work/cargo-was-invoked"
    export PATH="$work/fake-bin:$PATH"

    printf 'hermes\n' >"$work/known"
    local digest
    if digest="$(sha256_file "$work/known")" \
        && [ "$digest" = "d53ba9ce30ffd743f4f905a61ddcf2c4fe0e5c72a2cc57638657fdd4171d1f6f" ]; then
        pass_case 'sha256_file matches the known digest'
    else
        fail_case 'sha256_file matches the known digest'
    fi

    if sha256_file "$work/absent" >/dev/null 2>&1; then
        fail_case 'sha256_file rejects a missing file'
    else
        pass_case 'sha256_file rejects a missing file'
    fi

    local epoch
    for epoch in 0 1 1700000000 999999999999; do
        if is_source_date_epoch "$epoch"; then
            pass_case "epoch accepts '$epoch'"
        else
            fail_case "epoch accepts '$epoch'"
        fi
    done
    for epoch in '' '-1' ' 1' '1 ' '01' '00' 'abc' '1700000000000'; do
        if is_source_date_epoch "$epoch"; then
            fail_case "epoch rejects '$epoch'"
        else
            pass_case "epoch rejects '$epoch'"
        fi
    done

    if build_dirs_are_disjoint "$work/a/target" "$work/b/target"; then
        pass_case 'disjoint target directories are accepted'
    else
        fail_case 'disjoint target directories are accepted'
    fi
    if build_dirs_are_disjoint "$work/a/target" "$work/a/target"; then
        fail_case 'shared target directories are rejected'
    else
        pass_case 'shared target directories are rejected'
    fi
    if prepare_target_dir "$work/clean-target" && prepare_target_dir "$work/clean-target"; then
        pass_case 'empty target directories pass the clean-build check'
    else
        fail_case 'empty target directories pass the clean-build check'
    fi
    mkdir -p "$work/dirty-target"
    printf 'stale\n' >"$work/dirty-target/artifact"
    if prepare_target_dir "$work/dirty-target"; then
        fail_case 'non-empty target directories are rejected'
    else
        pass_case 'non-empty target directories are rejected'
    fi

    local version
    if version="$(workspace_version)" && [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+ ]]; then
        pass_case "workspace_version returns '$version'"
    else
        fail_case 'workspace_version returns a semantic version'
    fi

    fixture_stage() {
        local stage="$1"
        local payload="$2"
        local doc
        mkdir -p "$stage/hermes-0.1.0"
        printf '%s\n' "$payload" >"$stage/hermes-0.1.0/hermes"
        chmod 0755 "$stage/hermes-0.1.0/hermes"
        for doc in LICENSE NOTICE README.md UPSTREAM_ATTRIBUTION.md; do
            printf 'fixture %s\n' "$doc" >"$stage/hermes-0.1.0/$doc"
            chmod 0644 "$stage/hermes-0.1.0/$doc"
        done
        chmod 0755 "$stage" "$stage/hermes-0.1.0"
    }

    local stage_a="$work/stage-a"
    local stage_b="$work/stage-b"
    fixture_stage "$stage_a" 'hermes fixture binary'
    fixture_stage "$stage_b" 'hermes fixture binary'

    if archive_stage "$stage_a" "$work/a1.tar.gz" 1700000000 \
        && archive_stage "$stage_a" "$work/a2.tar.gz" 1700000000; then
        if hash_a="$(sha256_file "$work/a1.tar.gz")" \
            && hash_b="$(sha256_file "$work/a2.tar.gz")" \
            && [ "$hash_a" = "$hash_b" ]; then
            pass_case 'the same stage produces the same archive digest'
        else
            fail_case 'the same stage produces the same archive digest'
        fi
    else
        fail_case 'the same stage produces the same archive digest'
    fi

    if archive_stage "$stage_b" "$work/b.tar.gz" 1700000000; then
        if hash_a="$(sha256_file "$work/a1.tar.gz")" \
            && hash_b="$(sha256_file "$work/b.tar.gz")" \
            && [ "$hash_a" = "$hash_b" ]; then
            pass_case 'identical stages in different directories match'
        else
            fail_case 'identical stages in different directories match'
        fi
    else
        fail_case 'identical stages in different directories match'
    fi

    if archive_stage "$stage_a" "$work/a-epoch.tar.gz" 1700000001; then
        if hash_a="$(sha256_file "$work/a1.tar.gz")" \
            && hash_b="$(sha256_file "$work/a-epoch.tar.gz")" \
            && [ "$hash_a" != "$hash_b" ]; then
            pass_case 'SOURCE_DATE_EPOCH changes the archive digest'
        else
            fail_case 'SOURCE_DATE_EPOCH changes the archive digest'
        fi
    else
        fail_case 'SOURCE_DATE_EPOCH changes the archive digest'
    fi

    if tar -tzf "$work/a1.tar.gz" >/dev/null 2>&1; then
        pass_case 'the generated archive is a readable tar.gz'
    else
        fail_case 'the generated archive is a readable tar.gz'
    fi

    local binary_a="$stage_a/hermes-0.1.0/hermes"
    local binary_b="$stage_b/hermes-0.1.0/hermes"
    if compare_builds "$binary_a" "$binary_b" "$work/a1.tar.gz" "$work/b.tar.gz" >/dev/null; then
        pass_case 'compare_builds accepts identical binaries and archives'
    else
        fail_case 'compare_builds accepts identical binaries and archives'
    fi

    printf 'tampered build\n' >"$stage_b/hermes-0.1.0/hermes"
    chmod 0755 "$stage_b/hermes-0.1.0/hermes"
    if archive_stage "$stage_b" "$work/tampered.tar.gz" 1700000000; then
        if compare_builds \
            "$binary_a" \
            "$stage_b/hermes-0.1.0/hermes" \
            "$work/a1.tar.gz" \
            "$work/tampered.tar.gz" >/dev/null 2>&1; then
            fail_case 'compare_builds rejects a changed binary'
        else
            pass_case 'compare_builds rejects a changed binary'
        fi
        if compare_builds \
            "$binary_a" \
            "$binary_a" \
            "$work/a1.tar.gz" \
            "$work/tampered.tar.gz" >/dev/null 2>&1; then
            fail_case 'compare_builds rejects a changed archive'
        else
            pass_case 'compare_builds rejects a changed archive'
        fi
    else
        fail_case 'compare_builds rejects a changed binary'
        fail_case 'compare_builds rejects a changed archive'
    fi

    if compare_builds \
        "$binary_a" \
        "$binary_a" \
        "$work/a1.tar.gz" \
        "$work/absent.tar.gz" >/dev/null 2>&1; then
        fail_case 'compare_builds rejects a missing archive'
    else
        pass_case 'compare_builds rejects a missing archive'
    fi

    if stage_release "$binary_a" "$work/staged" "hermes-self-test" >/dev/null 2>&1 \
        && [ -f "$work/staged/hermes-self-test/hermes" ] \
        && [ -f "$work/staged/hermes-self-test/LICENSE" ] \
        && [ -f "$work/staged/hermes-self-test/NOTICE" ] \
        && [ -f "$work/staged/hermes-self-test/README.md" ] \
        && [ -f "$work/staged/hermes-self-test/UPSTREAM_ATTRIBUTION.md" ]; then
        pass_case 'stage_release copies the binary and release documents'
    else
        fail_case 'stage_release copies the binary and release documents'
    fi

    if [ -z "$(find "$work" -name '*.files.*' -print -quit)" ] \
        && [ -z "$(find "$work" -name '*.tar.gz.tmp.*' -print -quit)" ]; then
        pass_case 'archive_stage leaves no intermediate files behind'
    else
        fail_case 'archive_stage leaves no intermediate files behind'
    fi

    mkdir -p "$work/victim"
    printf 'victim\n' >"$work/victim/target"
    ln -s "$work/victim/target" "$work/planted.tar.gz"
    if archive_stage "$stage_a" "$work/planted.tar.gz" 1700000000 >/dev/null 2>&1; then
        fail_case 'archive_stage refuses an existing archive path or symlink'
    elif [ -L "$work/planted.tar.gz" ] \
        && [ "$(cat "$work/victim/target")" = 'victim' ] \
        && [ -z "$(find "$work" -maxdepth 1 -name 'planted.tar.gz.*' -print -quit)" ]; then
        pass_case 'archive_stage refuses an existing archive path or symlink'
    else
        fail_case 'archive_stage refuses an existing archive path or symlink'
    fi

    # A shared work directory: a planted symlink at a predictable name must
    # never be written through, and every run gets its own directory.
    local private_a private_b
    mkdir -p "$work/shared"
    ln -s "$work/victim/target" "$work/shared/stage-a.files"
    if private_a="$(make_private_dir "$work/shared")" \
        && private_b="$(make_private_dir "$work/shared/")" \
        && [ "$private_a" != "$private_b" ] \
        && [ "${private_a%/*}" = "$work/shared" ] \
        && [ "${private_b%/*}" = "$work/shared" ] \
        && [ -d "$private_a" ] && [ ! -L "$private_a" ] && [ -O "$private_a" ] \
        && [ -n "$(find "$private_a" -maxdepth 0 -type d -perm 0700 -print)" ] \
        && [ -n "$(find "$private_b" -maxdepth 0 -type d -perm 0700 -print)" ] \
        && [ -z "$(find "$private_a" -mindepth 1 -print -quit)" ] \
        && [ "$(cat "$work/victim/target")" = 'victim' ]; then
        pass_case 'a shared work directory gets a fresh, empty, private 0700 run directory'
    else
        fail_case 'a shared work directory gets a fresh, empty, private 0700 run directory'
    fi

    mkdir -p "$work/real-parent"
    ln -s "$work/real-parent" "$work/link-parent"
    if make_private_dir "$work/link-parent" >/dev/null 2>&1 \
        || make_private_dir "$work/link-parent/" >/dev/null 2>&1 \
        || [ -n "$(find "$work/real-parent" -mindepth 1 -print -quit)" ]; then
        fail_case 'make_private_dir refuses a symlinked parent'
    else
        pass_case 'make_private_dir refuses a symlinked parent'
    fi

    printf 'not a directory\n' >"$work/plain-file"
    if make_private_dir "$work/plain-file" >/dev/null 2>&1 \
        || make_private_dir "$work/absent-parent" >/dev/null 2>&1 \
        || make_private_dir '' >/dev/null 2>&1; then
        fail_case 'make_private_dir refuses a file, a missing, or an empty parent'
    else
        pass_case 'make_private_dir refuses a file, a missing, or an empty parent'
    fi

    # The command line refuses a symlinked --work-dir before any build step;
    # the fake cargo on PATH records an invocation if the guard is bypassed.
    local status output
    status=0
    output="$(bash "$SCRIPT_DIR/$PROGRAM" --work-dir "$work/link-parent" 2>&1)" || status=$?
    if [ "$status" -eq 1 ] \
        && [[ "$output" == *'must not be a symlink'* ]] \
        && [ -z "$(find "$work/real-parent" -mindepth 1 -print -quit)" ]; then
        pass_case '--work-dir refuses a symlink'
    else
        fail_case '--work-dir refuses a symlink'
    fi
    status=0
    output="$(bash "$SCRIPT_DIR/$PROGRAM" --work-dir="$work/link-parent/" 2>&1)" || status=$?
    if [ "$status" -eq 1 ] \
        && [[ "$output" == *'must not be a symlink'* ]] \
        && [ -z "$(find "$work/real-parent" -mindepth 1 -print -quit)" ]; then
        pass_case '--work-dir refuses a symlink given with a trailing slash'
    else
        fail_case '--work-dir refuses a symlink given with a trailing slash'
    fi
    status=0
    output="$(bash "$SCRIPT_DIR/$PROGRAM" --work-dir "$work/plain-file" 2>&1)" || status=$?
    if [ "$status" -eq 1 ] && [[ "$output" == *'is not a directory'* ]]; then
        pass_case '--work-dir refuses a regular file'
    else
        fail_case '--work-dir refuses a regular file'
    fi

    # Audit-metadata presence: fixture files carry or lack the .dep-v0
    # section name the way real linked binaries do.
    printf 'fixture binary carrying .dep-v0 payload\n' >"$work/audited-binary"
    printf 'fixture binary without audit metadata\n' >"$work/plain-binary"
    if audit_metadata_present "$work/audited-binary"; then
        pass_case 'audit_metadata_present accepts a binary carrying the .dep-v0 section name'
    else
        fail_case 'audit_metadata_present accepts a binary carrying the .dep-v0 section name'
    fi
    if audit_metadata_present "$work/plain-binary"; then
        fail_case 'audit_metadata_present rejects a binary without the .dep-v0 section name'
    else
        pass_case 'audit_metadata_present rejects a binary without the .dep-v0 section name'
    fi
    if audit_metadata_present "$work/absent"; then
        fail_case 'audit_metadata_present rejects a missing binary'
    else
        pass_case 'audit_metadata_present rejects a missing binary'
    fi
    ln -s "$work/audited-binary" "$work/audited-link"
    if audit_metadata_present "$work/audited-link"; then
        fail_case 'audit_metadata_present rejects a symlinked binary'
    else
        pass_case 'audit_metadata_present rejects a symlinked binary'
    fi

    # Target-aware section inspection: each stub logs its invocation, so the
    # PE case also proves the ELF-only readelf is never called on a PE image.
    mkdir -p "$work/inspect-bin"
    cat >"$work/inspect-bin/readelf" <<'FAKE_READELF'
#!/bin/sh
printf 'readelf\n' >>"${REPRO_INSPECT_MARKER:?}"
case "${REPRO_READELF_OUTPUT:-}" in
    section) printf 'Section Headers:\n  [ 5] .dep-v0 PROGBITS\n' ;;
    missing) printf 'Section Headers:\n  [ 5] .text PROGBITS\n' ;;
esac
exit "${REPRO_READELF_STATUS:-0}"
FAKE_READELF
    cat >"$work/inspect-bin/otool" <<'FAKE_OTOOL'
#!/bin/sh
printf 'otool\n' >>"${REPRO_INSPECT_MARKER:?}"
case "${REPRO_OTOOL_OUTPUT:-}" in
    literal) printf 'Section\n  sectname .dep-v0\n' ;;
    normalized) printf 'Section\n  sectname __dep-v0\n' ;;
    missing) printf 'Section\n  sectname __text\n' ;;
esac
exit "${REPRO_OTOOL_STATUS:-0}"
FAKE_OTOOL
    cat >"$work/inspect-bin/objdump" <<'FAKE_OBJDUMP'
#!/bin/sh
printf 'objdump\n' >>"${REPRO_INSPECT_MARKER:?}"
case "${REPRO_OBJDUMP_OUTPUT:-}" in
    section) printf 'Sections:\nIdx Name\n  0 .dep-v0\n' ;;
    missing) printf 'Sections:\nIdx Name\n  0 .text\n' ;;
esac
exit "${REPRO_OBJDUMP_STATUS:-0}"
FAKE_OBJDUMP
    chmod 0755 "$work/inspect-bin/readelf" "$work/inspect-bin/otool" "$work/inspect-bin/objdump"

    inspect_case() {
        local label="$1"
        local target="$2"
        local expected_status="$3"
        local expected_tool="$4"
        local output_kind="$5"
        local marker="$work/inspect-calls"
        local status=0 called
        : >"$marker"
        (
            export PATH="$work/inspect-bin"
            export REPRO_INSPECT_MARKER="$marker"
            case "$output_kind" in
                otool-literal)
                    export REPRO_OTOOL_OUTPUT=literal
                    ;;
                otool-normalized)
                    export REPRO_OTOOL_OUTPUT=normalized
                    ;;
                missing)
                    export REPRO_READELF_OUTPUT=missing
                    export REPRO_OTOOL_OUTPUT=missing
                    export REPRO_OBJDUMP_OUTPUT=missing
                    ;;
                inspector-error)
                    export REPRO_READELF_OUTPUT=section
                    export REPRO_READELF_STATUS=7
                    ;;
                *)
                    export REPRO_READELF_OUTPUT=section
                    export REPRO_OTOOL_OUTPUT=literal
                    export REPRO_OBJDUMP_OUTPUT=section
                    ;;
            esac
            audit_section_present "$work/audited-binary" "$target"
        ) || status=$?
        called="$(cat "$marker" 2>/dev/null)"
        if [ "$status" -eq "$expected_status" ] && [ "$called" = "$expected_tool" ]; then
            pass_case "$label"
        else
            fail_case "$label (status ${status}, inspectors: ${called:-none})"
        fi
    }

    inspect_case 'ELF audit section is verified with readelf' \
        'x86_64-unknown-linux-gnu' 0 readelf default
    inspect_case 'Mach-O audit section is verified with otool' \
        'aarch64-apple-darwin' 0 otool otool-literal
    inspect_case 'Mach-O linker-normalized audit section is verified with otool' \
        'aarch64-apple-darwin' 0 otool otool-normalized
    inspect_case 'PE audit section is verified with objdump, never readelf' \
        'x86_64-pc-windows-msvc' 0 objdump default
    inspect_case 'a PE image without the audit section fails closed' \
        'x86_64-pc-windows-msvc' 1 objdump missing
    inspect_case 'a failing format inspector fails closed' \
        'x86_64-unknown-linux-gnu' 1 readelf inspector-error
    inspect_case 'an unknown target format skips the section inspector' \
        'wasm32-unknown-unknown' 0 '' default
    if audit_section_present "$work/audited-link" "x86_64-pc-windows-msvc"; then
        fail_case 'audit_section_present rejects a symlinked binary'
    else
        pass_case 'audit_section_present rejects a symlinked binary'
    fi

    # --auditable dispatch: a recording cargo stub is prepended to PATH only
    # inside these subshells, so the deliberate dispatches never reach the
    # canary cargo, and the stub's non-zero exit stands in for a failed
    # build.
    mkdir -p "$work/aud-bin"
    cat >"$work/aud-bin/cargo" <<'FAKE_AUD_CARGO'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"${REPRO_AUD_CARGO_ARGS:?}"
exit 7
FAKE_AUD_CARGO
    chmod 0755 "$work/aud-bin/cargo"
    export REPRO_AUD_CARGO_ARGS="$work/aud-cargo-args"

    rm -f -- "$work/aud-cargo-args"
    status=0
    (
        export PATH="$work/aud-bin:${PATH}"
        unset CARGO_ENCODED_RUSTFLAGS
        auditable=1
        build_release 'stub build' "$work/stub-target" 1700000000 ''
    ) >/dev/null 2>&1 || status=$?
    if [ "$status" -ne 0 ] \
        && [ "$(cat "$work/aud-cargo-args" 2>/dev/null)" = 'auditable build --release --locked --bin hermes' ]; then
        pass_case 'build_release dispatches cargo auditable build when audit metadata is requested'
    else
        fail_case 'build_release dispatches cargo auditable build when audit metadata is requested'
    fi
    rm -f -- "$work/aud-cargo-args"
    status=0
    (
        export PATH="$work/aud-bin:${PATH}"
        unset CARGO_ENCODED_RUSTFLAGS
        auditable=0
        build_release 'plain build' "$work/stub-target" 1700000000 ''
    ) >/dev/null 2>&1 || status=$?
    if [ "$status" -ne 0 ] \
        && [ "$(cat "$work/aud-cargo-args" 2>/dev/null)" = 'build --release --locked --bin hermes' ]; then
        pass_case 'build_release dispatches a plain cargo build without --auditable'
    else
        fail_case 'build_release dispatches a plain cargo build without --auditable'
    fi

    # --auditable fail-closed behavior, through the whole command line.
    # gate-bin is an exclusive PATH for the sub-invocations, so they launch
    # the interpreter by its absolute $BASH pathname instead of a PATH
    # lookup. gate-bin provides a minimal working dirname (the only command
    # executed before the gate) and no-op stubs whose sole purpose is being
    # found by require_tool, while cargo-auditable is guaranteed absent,
    # so no tool installed on the host can satisfy the gate. The canary
    # cargo is never on that PATH, and nothing reaches a build before the
    # gate fails.
    mkdir -p "$work/gate-bin"
    cat >"$work/gate-bin/dirname" <<'GATE_DIRNAME'
#!/bin/sh
# Minimal dirname for the absolute script paths the sub-invocations pass.
printf '%s\n' "${1%/*}"
GATE_DIRNAME
    chmod 0755 "$work/gate-bin/dirname"
    for tool in cargo tar gzip cmp find sort sed awk mktemp grep; do
        printf '#!/bin/sh\nexit 0\n' >"$work/gate-bin/$tool"
        chmod 0755 "$work/gate-bin/$tool"
    done
    mkdir -p "$work/aud-work"
    status=0
    output="$(PATH="$work/gate-bin" "$BASH" "$SCRIPT_DIR/$PROGRAM" --auditable --work-dir "$work/aud-work" 2>&1)" || status=$?
    if [ "$status" -eq 1 ] \
        && [[ "$output" == *'cargo-auditable'* ]] \
        && [ ! -e "$REPRO_CARGO_MARKER" ]; then
        pass_case '--auditable fails closed when cargo-auditable is missing'
    else
        fail_case '--auditable fails closed when cargo-auditable is missing'
    fi
    status=0
    output="$(PATH="$work/gate-bin" HERMES_REPRO_AUDITABLE=1 "$BASH" "$SCRIPT_DIR/$PROGRAM" --work-dir "$work/aud-work" 2>&1)" || status=$?
    if [ "$status" -eq 1 ] \
        && [[ "$output" == *'cargo-auditable'* ]] \
        && [ ! -e "$REPRO_CARGO_MARKER" ]; then
        pass_case 'HERMES_REPRO_AUDITABLE=1 fails closed when cargo-auditable is missing'
    else
        fail_case 'HERMES_REPRO_AUDITABLE=1 fails closed when cargo-auditable is missing'
    fi
    status=0
    output="$(PATH="$work/gate-bin" HERMES_REPRO_AUDITABLE=maybe "$BASH" "$SCRIPT_DIR/$PROGRAM" --work-dir "$work/aud-work" 2>&1)" || status=$?
    if [ "$status" -eq 1 ] && [[ "$output" == *'HERMES_REPRO_AUDITABLE'* ]]; then
        pass_case 'HERMES_REPRO_AUDITABLE rejects values other than 0 and 1'
    else
        fail_case 'HERMES_REPRO_AUDITABLE rejects values other than 0 and 1'
    fi

    # Exit and signal statuses, each in a subshell with its own run directory.
    local trap_dir
    trap_dir="$work/trap-exit-0"
    mkdir -p "$trap_dir"
    status=0
    (
        run_dir="$trap_dir"
        keep=0
        install_cleanup_traps
        true
    ) >/dev/null 2>&1 || status=$?
    if [ "$status" -eq 0 ] && [ ! -e "$trap_dir" ]; then
        pass_case 'a successful run exits 0 and removes the run directory'
    else
        fail_case 'a successful run exits 0 and removes the run directory'
    fi

    trap_dir="$work/trap-exit-3"
    mkdir -p "$trap_dir"
    status=0
    (
        run_dir="$trap_dir"
        keep=0
        install_cleanup_traps
        exit 3
    ) >/dev/null 2>&1 || status=$?
    if [ "$status" -eq 3 ] && [ ! -e "$trap_dir" ]; then
        pass_case 'a failing run keeps its exit status and removes the run directory'
    else
        fail_case 'a failing run keeps its exit status and removes the run directory'
    fi

    trap_dir="$work/trap-keep"
    mkdir -p "$trap_dir"
    status=0
    (
        run_dir="$trap_dir"
        keep=1
        install_cleanup_traps
        true
    ) >/dev/null 2>&1 || status=$?
    if [ "$status" -eq 0 ] && [ -d "$trap_dir" ]; then
        pass_case '--keep keeps the run directory'
    else
        fail_case '--keep keeps the run directory'
    fi

    local signal_case signal expected
    for signal_case in HUP:129 INT:130 TERM:143; do
        signal="${signal_case%%:*}"
        expected="${signal_case#*:}"
        trap_dir="$work/trap-$signal"
        mkdir -p "$trap_dir"
        status=0
        (
            run_dir="$trap_dir"
            keep=0
            install_cleanup_traps
            true
            sh -c 'kill -s "$1" "$PPID"' sh "$signal"
            true
        ) >/dev/null 2>&1 || status=$?
        if [ "$status" -eq "$expected" ] && [ ! -e "$trap_dir" ]; then
            pass_case "SIG$signal after a successful command exits $expected and cleans up"
        else
            fail_case "SIG$signal after a successful command exits $expected and cleans up (got $status)"
        fi
    done

    if [ -e "$REPRO_CARGO_MARKER" ]; then
        fail_case 'self-test never invokes cargo'
    else
        pass_case 'self-test never invokes cargo'
    fi

    cleanup
    if [ "$failed" -gt 0 ]; then
        printf '%s: self-test: %d of %d case(s) failed\n' \
            "$PROGRAM" "$failed" "$((passed + failed))" >&2
        return 1
    fi
    printf '%s: self-test: %d of %d case(s) passed\n' \
        "$PROGRAM" "$passed" "$((passed + failed))"
}

# ---------------------------------------------------------------------------
# Argument parsing.
# ---------------------------------------------------------------------------
case "${1:-}" in
    --self-test)
        if [ "$#" -ne 1 ]; then
            printf '%s: error: --self-test takes no arguments\n' "$PROGRAM" >&2
            exit 2
        fi
        self_test
        exit $?
        ;;
    -h | --help)
        usage
        exit 0
        ;;
esac

work_dir=""
run_dir=""
keep=0
target=""
auditable=0
# HERMES_REPRO_AUDITABLE=1 enables the same audit-metadata embedding as
# --auditable; any other non-empty value is rejected so a typo cannot
# silently downgrade the gate to plain builds.
case "${HERMES_REPRO_AUDITABLE:-0}" in
    0) ;;
    1) auditable=1 ;;
    *)
        die "HERMES_REPRO_AUDITABLE must be 0 or 1 (got '${HERMES_REPRO_AUDITABLE}')"
        ;;
esac

while [ "$#" -gt 0 ]; do
    case "$1" in
        --work-dir)
            [ "$#" -ge 2 ] || die "--work-dir requires a path"
            [ -n "$2" ] || die "--work-dir requires a non-empty path"
            work_dir="$2"
            shift
            ;;
        --work-dir=*)
            work_dir="${1#*=}"
            [ -n "$work_dir" ] || die "--work-dir requires a non-empty path"
            ;;
        --target)
            [ "$#" -ge 2 ] || die "--target requires a triple"
            target="$2"
            shift
            ;;
        --target=*)
            target="${1#*=}"
            ;;
        --keep)
            keep=1
            ;;
        --auditable)
            auditable=1
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            printf '%s: error: unknown argument: %s\n' "$PROGRAM" "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

case "$target" in
    *[[:space:]]*) die "target triple must not contain whitespace" ;;
    *[!A-Za-z0-9._-]*) die "target triple contains unsupported characters: $target" ;;
esac
case "$REPO_ROOT" in
    *[[:space:]]*) die "repository path must not contain whitespace" ;;
esac

require_tool cargo
require_tool tar
require_tool gzip
require_tool cmp
require_tool find
require_tool sort
require_tool sed
require_tool awk
require_tool mktemp

# Audit-metadata embedding is opt-in and fails closed before anything is
# built or any run directory is created; the release workflow always
# passes --auditable after installing the pinned cargo-auditable.
require_cargo_auditable

if [ -n "$work_dir" ]; then
    case "$work_dir" in
        /*) ;;
        *) work_dir="$PWD/$work_dir" ;;
    esac
    case "$work_dir" in
        *[[:space:]]*) die "work directory path must not contain whitespace: $work_dir" ;;
    esac
    while [ "$work_dir" != "/" ] && [ "${work_dir%/}" != "$work_dir" ]; do
        work_dir="${work_dir%/}"
    done
    [ ! -L "$work_dir" ] || die "work directory must not be a symlink: $work_dir"
    if [ ! -e "$work_dir" ]; then
        mkdir -p -- "$work_dir" || die "cannot create work directory: $work_dir"
    fi
    [ -d "$work_dir" ] && [ ! -L "$work_dir" ] || die "work directory is not a directory: $work_dir"
    run_parent="$work_dir"
else
    case "${TMPDIR:-/tmp}" in
        *[[:space:]]*) die "TMPDIR must not contain whitespace" ;;
    esac
    run_parent="${TMPDIR:-/tmp}"
fi

run_dir=""
install_cleanup_traps
run_dir="$(make_private_dir "$run_parent")" \
    || die "cannot create a private 0700 run directory in $run_parent"
printf '%s: run directory %s\n' "$PROGRAM" "$run_dir"

target_a="$run_dir/build-a/target"
target_b="$run_dir/build-b/target"
build_dirs_are_disjoint "$target_a" "$target_b" \
    || die "the two builds must use disjoint CARGO_TARGET_DIRs"
prepare_target_dir "$target_a" || die "build A target directory is not clean: $target_a"
prepare_target_dir "$target_b" || die "build B target directory is not clean: $target_b"

if [ -n "${SOURCE_DATE_EPOCH:-}" ]; then
    epoch="$SOURCE_DATE_EPOCH"
else
    require_tool git
    epoch="$(git -C "$REPO_ROOT" log -1 --format=%ct 2>/dev/null)" \
        || die "cannot derive SOURCE_DATE_EPOCH; set it explicitly or run inside a git checkout"
fi
is_source_date_epoch "$epoch" \
    || die "SOURCE_DATE_EPOCH must be a non-negative decimal integer without leading zeroes (got '$epoch')"
export SOURCE_DATE_EPOCH="$epoch"

version="$(workspace_version)" || die "cannot read the workspace version from Cargo.toml"
[ -n "$version" ] || die "workspace version is empty"
case "$version" in
    *[!0-9A-Za-z._+-]*) die "workspace version contains unsupported characters: $version" ;;
esac
top_name="hermes-${version}-${target:-native}"

revision="unknown"
if command -v git >/dev/null 2>&1; then
    revision="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null)" || revision="unknown"
fi

printf '%s: source revision %s\n' "$PROGRAM" "$revision"
printf '%s: SOURCE_DATE_EPOCH=%s\n' "$PROGRAM" "$epoch"
printf '%s: target=%s\n' "$PROGRAM" "${target:-host}"
if [ "$auditable" -eq 1 ]; then
    printf '%s: embedding cargo-auditable audit metadata\n' "$PROGRAM"
fi

build_release "build A" "$target_a" "$epoch" "$target" \
    || die "clean release build A failed"
build_release "build B" "$target_b" "$epoch" "$target" \
    || die "clean release build B failed"

binary_a="$(release_binary "$target_a" "$target")" \
    || die "build A did not produce a release binary"
binary_b="$(release_binary "$target_b" "$target")" \
    || die "build B did not produce a release binary"

# Both clean builds must have embedded the dependency list; cargo-auditable
# only warns when it cannot, so the binaries are checked instead of
# trusting the build's exit status.
if [ "$auditable" -eq 1 ]; then
    audit_metadata_present "$binary_a" \
        || die "build A binary does not carry the cargo-auditable .dep-v0 audit metadata section"
    audit_metadata_present "$binary_b" \
        || die "build B binary does not carry the cargo-auditable .dep-v0 audit metadata section"
    audit_section_present "$binary_a" "$target" \
        || die "build A binary's section headers do not list the .dep-v0 audit metadata section"
    audit_section_present "$binary_b" "$target" \
        || die "build B binary's section headers do not list the .dep-v0 audit metadata section"
fi

stage_a="$run_dir/stage-a"
stage_b="$run_dir/stage-b"
archive_a="$run_dir/dist/$top_name.tar.gz"
archive_b="$run_dir/dist-b/$top_name.tar.gz"

stage_release "$binary_a" "$stage_a" "$top_name" \
    || die "cannot stage build A"
stage_release "$binary_b" "$stage_b" "$top_name" \
    || die "cannot stage build B"
archive_stage "$stage_a" "$archive_a" "$epoch" \
    || die "cannot archive build A"
archive_stage "$stage_b" "$archive_b" "$epoch" \
    || die "cannot archive build B"

compare_builds "$binary_a" "$binary_b" "$archive_a" "$archive_b" \
    || die "release builds are not reproducible"

printf '%s: archive: %s\n' "$PROGRAM" "$archive_a"
