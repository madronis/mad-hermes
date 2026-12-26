#!/usr/bin/env bash
#
# gen-stats.sh - regenerate docs/generated/stats.json,
# docs/assets/comparison-histogram.svg, and the
# <!-- stats:begin:KEY -->...<!-- stats:end:KEY --> blocks in tracked
# Markdown files from the repository's recorded ground truth.
#
# Sources (each fails closed; the script itself never accesses the
# network and reads no clock - the only date it emits is the utc_date
# recorded in SYNC_STATE.toml):
#
#   upstream_repo, upstream_sha, upstream_sha_short, upstream_utc_date
#       SYNC_STATE.toml, cross-checked field by field against the
#       SYNC_STATE marker file.
#   crate_count
#       "cargo metadata --no-deps --locked --offline --format-version 1"
#       (workspace package count). In HERMES_STATS_OFFLINE=1 mode (or
#       without a Rust toolchain), the [workspace] members of Cargo.toml
#       plus its root package.
#   tests_listed, tests_ignored, tests_source
#       Live (default): "cargo test --workspace --locked --offline
#       -- --list" and "cargo test --workspace --locked --offline
#       -- --list --ignored" (CARGO_TARGET_DIR is honored when set;
#       CARGO_NET_OFFLINE=true is exported so Cargo can never reach the
#       network), and tests_source is "cargo". In HERMES_STATS_OFFLINE=1
#       mode no cargo command runs and test counts are never re-derived
#       from prose: the recorded tests block of docs/generated/stats.json
#       is preserved verbatim (jq-validated, so --check compares recorded
#       numbers against themselves instead of masking or manufacturing
#       test-count drift), marked tests_source "recorded" unless the
#       recorded block already carries its own "cargo" marker.
#   parity_verified, parity_ported, parity_diverged, parity_todo,
#   parity_not_applicable, parity_total, parity_denominator, parity_pct
#       The PARITY.md status table, cross-checked against its
#       "Status counts" header line. parity_pct = round(100 * verified /
#       (total - not_applicable), 1) with the exact integers exposed as
#       numerator (parity_verified) and denominator (parity_denominator).
#   golden_families, golden_cases
#       The top-level tests/parity/*.json fixtures, validated with jq: each
#       file must be a JSON object, and a top-level "cases" member, when
#       present, must be a non-empty array whose length is contributed.
#       Structured contract fixtures that omit "cases" contribute 0
#       (tests/parity/README.md documents the two exceptions).
#   rust_toolchain   rust-toolchain.toml channel.
#   rust_msrv        Cargo.toml [workspace.package] rust-version.
#   python_skills_count, python_runtime_core_count
#       Tracked .py files (git ls-files): under skills/ or optional-skills/
#       versus everywhere outside those two skill trees. The runtime core
#       is expected to stay at 0; the gate that enforces it is
#       scripts/check-no-python.sh, this script only reports the count.
#   upstream_* and benchmark fields
#       docs/generated/upstream-baseline.json, schema-validated with jq and
#       pinned to the same upstream commit as SYNC_STATE.toml.
#   rust_tracked_*, rust_code_lines, forbid_unsafe_*
#       Live tracked blobs, excluding only STATS_JSON and HISTOGRAM_SVG so
#       generated files cannot feed back into subsequent measurements. Text
#       lines count physical lines in content without NUL bytes; source lines
#       use the same explicit language-extension set as the baseline updater.
#   security_tests_count
#       Matching test names in the live cargo listing; the recorded value is
#       preserved in HERMES_STATS_OFFLINE=1 mode, like tests_listed.
#
# Determinism: LC_ALL=C everywhere, fixed key order, sorted listings, no
# wall-clock reads, no network access of its own.
#
# Usage:
#   scripts/gen-stats.sh            regenerate stats.json and marked docs
#   scripts/gen-stats.sh --check    generate into a temporary directory and
#                                   exit non-zero with a unified diff when
#                                   the committed files are out of date
#
# Environment:
#   CARGO_TARGET_DIR        forwarded to cargo untouched when set
#   HERMES_STATS_OFFLINE=1  never invoke cargo: derive every count from
#                           the tree plus the recorded tests block of
#                           docs/generated/stats.json, even when a Rust
#                           toolchain is present (useful in environments
#                           without a toolchain or where cargo must not
#                           run)
#
# Requires jq for fail-closed JSON validation and python3 (stdlib only) for
# fast, deterministic tree accounting and SVG serialization.

set -euo pipefail
export LC_ALL=C

PROGRAM="gen-stats.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATS_JSON="docs/generated/stats.json"
BASELINE_JSON="docs/generated/upstream-baseline.json"
HISTOGRAM_SVG="docs/assets/comparison-histogram.svg"

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<USAGE
usage: scripts/${PROGRAM} [--check]

  (no flag)  regenerate ${STATS_JSON}, ${HISTOGRAM_SVG}, and every
             <!-- stats:begin:KEY -->...<!-- stats:end:KEY --> block in
             tracked Markdown files
  --check    generate into a temporary directory and exit non-zero with a
             unified diff when the committed files are out of date
USAGE
    exit 2
}

MODE="write"
case "${1:-}" in
    "") MODE="write" ;;
    --check) MODE="check" ;;
    -h|--help) usage ;;
    *) printf '%s: unknown argument: %s\n' "$PROGRAM" "${1}" >&2; usage ;;
esac

cd "$REPO_ROOT" || die "cannot enter the repository root"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    || die "not inside a git worktree"
command -v jq >/dev/null 2>&1 \
    || die "jq is required to validate JSON inputs and fixtures"
command -v python3 >/dev/null 2>&1 \
    || die "python3 is required for deterministic tree accounting and SVG rendering"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gen-stats.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
STAGE="$WORK/stage"

# --- Validators ------------------------------------------------------------

require_digits() {
    case "$2" in
        ''|*[!0-9]*) die "$1 must be a non-negative integer (got '$2')" ;;
    esac
}

require_decimal1() {
    case "$2" in
        [0-9]*.[0-9]) ;;
        *) die "$1 must be a decimal with one fraction digit (got '$2')" ;;
    esac
}

require_json_string() {
    # Values rendered into stats.json double-quoted strings: a restrictive
    # charset makes escaping unnecessary and rejects accidental garbage.
    case "$2" in
        ''|*[!A-Za-z0-9._:/+-]*) die "$1 is not a plain JSON-safe string (got '$2')" ;;
    esac
}

require_word_count() { # label value expected_words
    local count
    count="$(printf '%s\n' "$2" | wc -w)"
    [ "$count" -eq "$3" ] || die "$1 must contain exactly $3 value(s) (got $count)"
}

toml_string() { # file key
    local file="$1" key="$2" matches value
    matches="$(grep -c "^${key} = \"" "$file" || true)"
    [ "$matches" -eq 1 ] \
        || die "$file must contain exactly one '${key} = \"...\"' line (found $matches)"
    value="$(sed -n "s/^${key} = \"\\([^\"]*\\)\"\$/\\1/p" "$file")"
    [ -n "$value" ] || die "$file has an empty value for '$key'"
    printf '%s\n' "$value"
}

single_sed_match() { # label file sed-script
    local label="$1" file="$2" script="$3" value lines
    value="$(sed -n "$script" "$file")"
    lines="$(printf '%s\n' "$value" | grep -c '.' || true)"
    [ "$lines" -eq 1 ] || die "$label: expected exactly one match in $file (found $lines)"
    printf '%s\n' "$value"
}

# --- Upstream snapshot: SYNC_STATE.toml, verified against SYNC_STATE -------

upstream_repo="$(toml_string SYNC_STATE.toml upstream_repo)"
upstream_sha="$(toml_string SYNC_STATE.toml commit_sha)"
upstream_utc_date="$(toml_string SYNC_STATE.toml utc_date)"
base_branch="$(toml_string SYNC_STATE.toml base_branch)"

[[ "$upstream_repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] \
    || die "upstream_repo must be owner/repo (got '$upstream_repo')"
[[ "$upstream_sha" =~ ^[0-9a-f]{40}$ ]] \
    || die "commit_sha must be 40 lowercase hex characters (got '$upstream_sha')"
[[ "$upstream_utc_date" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] \
    || die "utc_date must be formatted YYYY-MM-DDThh:mm:ssZ (got '$upstream_utc_date')"
case "$base_branch" in
    ''|*[!A-Za-z0-9._/-]*) die "base_branch is not a plain branch name (got '$base_branch')" ;;
esac
upstream_sha_short="${upstream_sha:0:12}"

# SYNC_STATE marker: "<name> <owner/repo> <40-hex sha> base=<owner/repo>:<branch>"
if [ ! -f SYNC_STATE ]; then
    die "SYNC_STATE is missing; it must stay beside SYNC_STATE.toml"
fi
[ "$(wc -l < SYNC_STATE)" -eq 1 ] || die "SYNC_STATE must be a single line"
sync_fields=()
read -r -a sync_fields < SYNC_STATE || die "SYNC_STATE is empty"
[ "${#sync_fields[@]}" -eq 4 ] \
    || die "SYNC_STATE must have 4 fields: name, repo, sha, base=repo:branch"
sync_repo="${sync_fields[1]}"
sync_sha="${sync_fields[2]}"
sync_base="${sync_fields[3]}"
case "$sync_base" in
    base=*) ;;
    *) die "SYNC_STATE field 4 must start with base= (got '$sync_base')" ;;
esac
sync_base="${sync_base#base=}"
case "$sync_base" in
    *:*) ;;
    *) die "SYNC_STATE base= value must be repo:branch (got '$sync_base')" ;;
esac
[ "$sync_repo" = "$upstream_repo" ] \
    || die "SYNC_STATE repo '$sync_repo' disagrees with SYNC_STATE.toml upstream_repo '$upstream_repo'"
[ "$sync_sha" = "$upstream_sha" ] \
    || die "SYNC_STATE sha '$sync_sha' disagrees with SYNC_STATE.toml commit_sha"
[ "${sync_base%%:*}" = "$upstream_repo" ] \
    || die "SYNC_STATE base repo '${sync_base%%:*}' disagrees with SYNC_STATE.toml upstream_repo"
[ "${sync_base##*:}" = "$base_branch" ] \
    || die "SYNC_STATE base branch '${sync_base##*:}' disagrees with SYNC_STATE.toml base_branch '$base_branch'"

# --- Verified upstream baseline ----------------------------------------------

[ -f "$BASELINE_JSON" ] || die "$BASELINE_JSON is missing"
jq -e '
    def nonnegative_integer:
        type == "number" and . >= 0 and floor == .;
    def positive_number:
        type == "number" and . > 0;
    def forty_hex:
        type == "string" and test("^[0-9a-f]{40}$");
    keys_unsorted == [
        "schema_version", "upstream_repo", "upstream_sha",
        "upstream_tracked_lines", "upstream_code_lines",
        "upstream_tracked_files", "upstream_tracked_bytes",
        "upstream_runtime_py_files", "upstream_forbid_unsafe_crates",
        "security_hardening_commits", "supply_chain_gates", "benchmark"
    ]
    and .schema_version == 1
    and (.upstream_repo | type == "string" and length > 0)
    and (.upstream_sha | forty_hex)
    and ([
        .upstream_tracked_lines, .upstream_code_lines,
        .upstream_tracked_files, .upstream_tracked_bytes,
        .upstream_runtime_py_files, .upstream_forbid_unsafe_crates,
        .security_hardening_commits, .supply_chain_gates
    ] | all(nonnegative_integer))
    and (.benchmark | keys_unsorted == [
        "measured_commit", "upstream_measured_sha", "os", "arch", "cpu_count",
        "runs", "warmup", "rust_binary_bytes", "rust_startup_median_ms",
        "rust_startup_min_ms", "rust_startup_max_ms", "rust_peak_rss_kib",
        "upstream_startup_median_ms", "upstream_startup_min_ms",
        "upstream_startup_max_ms", "upstream_peak_rss_kib",
        "rust_redact_100_median_ms", "upstream_redact_100_median_ms"
    ])
    and (.benchmark.measured_commit | forty_hex)
    and (.benchmark.upstream_measured_sha | forty_hex)
    and (.benchmark.os | type == "string" and length > 0)
    and (.benchmark.arch | type == "string" and length > 0)
    and ([
        .benchmark.cpu_count, .benchmark.runs, .benchmark.warmup,
        .benchmark.rust_binary_bytes, .benchmark.rust_peak_rss_kib,
        .benchmark.upstream_peak_rss_kib
    ] | all(nonnegative_integer))
    and .benchmark.cpu_count > 0 and .benchmark.runs > 0
    and ([
        .benchmark.rust_startup_median_ms, .benchmark.rust_startup_min_ms,
        .benchmark.rust_startup_max_ms,
        .benchmark.upstream_startup_median_ms,
        .benchmark.upstream_startup_min_ms, .benchmark.upstream_startup_max_ms,
        .benchmark.rust_redact_100_median_ms,
        .benchmark.upstream_redact_100_median_ms
    ] | all(positive_number))
    and .benchmark.rust_startup_min_ms <= .benchmark.rust_startup_median_ms
    and .benchmark.rust_startup_median_ms <= .benchmark.rust_startup_max_ms
    and .benchmark.upstream_startup_min_ms <= .benchmark.upstream_startup_median_ms
    and .benchmark.upstream_startup_median_ms <= .benchmark.upstream_startup_max_ms
' "$BASELINE_JSON" >/dev/null \
    || die "$BASELINE_JSON does not match the verified baseline schema"

baseline_sha="$(jq -er '.upstream_sha' "$BASELINE_JSON")"
baseline_repo="$(jq -er '.upstream_repo' "$BASELINE_JSON")"
[ "$baseline_sha" = "$upstream_sha" ] \
    || die "$BASELINE_JSON upstream_sha '$baseline_sha' disagrees with SYNC_STATE.toml '$upstream_sha'"
[ "$baseline_repo" = "$upstream_repo" ] \
    || die "$BASELINE_JSON upstream_repo disagrees with SYNC_STATE.toml"

for field in upstream_tracked_lines upstream_code_lines upstream_tracked_files \
    upstream_tracked_bytes upstream_runtime_py_files upstream_forbid_unsafe_crates \
    security_hardening_commits supply_chain_gates; do
    value="$(jq -er --arg key "$field" '.[$key] | numbers' "$BASELINE_JSON")"
    require_digits "baseline $field" "$value"
    printf -v "$field" '%s' "$value"
done
[ "$upstream_tracked_lines" -gt 0 ] && [ "$upstream_code_lines" -gt 0 ] \
    && [ "$upstream_tracked_files" -gt 0 ] && [ "$upstream_tracked_bytes" -gt 0 ] \
    && [ "$upstream_runtime_py_files" -gt 0 ] \
    || die "upstream line, file, byte, and runtime-Python denominators must be positive"
[ "$upstream_code_lines" -le "$upstream_tracked_lines" ] \
    || die "upstream_code_lines exceeds upstream_tracked_lines"

for field in measured_commit upstream_measured_sha os arch cpu_count runs warmup \
    rust_binary_bytes rust_startup_median_ms rust_startup_min_ms rust_startup_max_ms \
    rust_peak_rss_kib upstream_startup_median_ms upstream_startup_min_ms \
    upstream_startup_max_ms upstream_peak_rss_kib rust_redact_100_median_ms \
    upstream_redact_100_median_ms; do
    value="$(jq -er --arg key "$field" '.benchmark[$key]' "$BASELINE_JSON")"
    printf -v "$field" '%s' "$value"
done
for field in cpu_count runs warmup rust_binary_bytes rust_peak_rss_kib upstream_peak_rss_kib; do
    require_digits "benchmark $field" "${!field}"
done
require_json_string benchmark_measured_commit "$measured_commit"
require_json_string benchmark_upstream_sha "$upstream_measured_sha"
require_json_string benchmark_os "$os"
require_json_string benchmark_arch "$arch"
benchmark_measured_commit_short="${measured_commit:0:12}"
benchmark_upstream_sha_short="${upstream_measured_sha:0:12}"
[ "$rust_binary_bytes" -gt 0 ] && [ "$rust_peak_rss_kib" -gt 0 ] \
    && [ "$upstream_peak_rss_kib" -gt 0 ] \
    || die "benchmark binary size and RSS values must be positive"

# --- Toolchain --------------------------------------------------------------

rust_toolchain="$(single_sed_match "rust-toolchain.toml channel" rust-toolchain.toml \
    's/^channel = "\([^"]*\)"$/\1/p')"
rust_msrv="$(single_sed_match "Cargo.toml rust-version" Cargo.toml \
    's/^rust-version = "\([^"]*\)"$/\1/p')"
require_json_string rust_toolchain "$rust_toolchain"
require_json_string rust_msrv "$rust_msrv"

# --- Crate count and test counts --------------------------------------------

HAVE_CARGO=0
if [ "${HERMES_STATS_OFFLINE:-0}" != "1" ] && command -v cargo >/dev/null 2>&1; then
    HAVE_CARGO=1
fi

if [ "$HAVE_CARGO" -eq 1 ]; then
    export CARGO_NET_OFFLINE=true
    crate_count="$(cargo metadata --no-deps --locked --offline --format-version 1 \
        | grep -o '"manifest_path":' | wc -l | tr -d ' ')"
    require_digits crate_count "$crate_count"
    [ "$crate_count" -gt 0 ] || die "cargo metadata reported no workspace packages"

    cargo test --workspace --locked --offline -- --list >"$WORK/tests-list.txt"
    tests_listed="$(grep -c ': test$' "$WORK/tests-list.txt" || true)"
    [ "$tests_listed" -gt 0 ] || die "cargo test --list listed no tests"
    cargo test --workspace --locked --offline -- --list --ignored >"$WORK/tests-ignored.txt"
    tests_ignored="$(grep -c ': test$' "$WORK/tests-ignored.txt" || true)"
    tests_source="cargo"
    security_tests_count="$(grep -ciE 'hermes_security|security|ssrf|redact|approv|symlink|travers|inject|confin|sandbox|auth|csrf|hmac|token|secret|forbid|poison|escape|tamper|policy|guard|pairing|rate_limit' "$WORK/tests-list.txt" || true)"
else
    # [workspace] members entries plus the root [package], when present.
    member_count="$(awk '
        /^\[workspace\]$/ { in_workspace = 1; next }
        /^\[/ { in_workspace = 0 }
        in_workspace && /^members = \[/ { in_members = 1; next }
        in_members && /^\]/ { in_members = 0 }
        in_members && /"/ { count++ }
        END { print count + 0 }
    ' Cargo.toml)"
    root_packages="$(grep -c '^\[package\]$' Cargo.toml || true)"
    crate_count=$((member_count + root_packages))
    [ "$crate_count" -gt 0 ] || die "could not count workspace crates in Cargo.toml"

    # No cargo invocation is permitted in this mode, and test counts are
    # never re-derived from prose: the recorded tests block of the
    # committed stats.json is the only offline source. It is preserved
    # verbatim, so --check compares the recorded numbers against
    # themselves rather than silently reading stale prose back out of
    # PARITY.md, and it is marked tests_source "recorded" unless it
    # already records "cargo" (a block a live run produced keeps that
    # provenance marker).
    [ -f "$STATS_JSON" ] \
        || die "HERMES_STATS_OFFLINE=1 requires the recorded tests block in $STATS_JSON, which is missing"
    tests_listed="$(jq -er '.tests_listed | numbers' "$STATS_JSON")" \
        || die "$STATS_JSON must record tests_listed as a number"
    tests_ignored="$(jq -er '.tests_ignored | numbers' "$STATS_JSON")" \
        || die "$STATS_JSON must record tests_ignored as a number"
    security_tests_count="$(jq -er '.security_tests_count | numbers' "$STATS_JSON")" \
        || die "$STATS_JSON must record security_tests_count as a number"
    recorded_tests_source="$(jq -r '.tests_source // ""' "$STATS_JSON")"
    case "$recorded_tests_source" in
        '') tests_source="recorded" ;;
        cargo|recorded) tests_source="$recorded_tests_source" ;;
        *) die "$STATS_JSON records an unknown tests_source '$recorded_tests_source' (expected cargo or recorded)" ;;
    esac
    require_digits "recorded tests_listed" "$tests_listed"
    require_digits "recorded tests_ignored" "$tests_ignored"
    [ "$tests_listed" -gt 0 ] \
        || die "the recorded tests_listed in $STATS_JSON must be positive"
    require_digits "recorded security_tests_count" "$security_tests_count"
fi
require_digits tests_listed "$tests_listed"
require_digits tests_ignored "$tests_ignored"
require_digits security_tests_count "$security_tests_count"
[ "$tests_ignored" -le "$tests_listed" ] \
    || die "ignored tests ($tests_ignored) exceed listed tests ($tests_listed)"
[ "$security_tests_count" -le "$tests_listed" ] \
    || die "security tests ($security_tests_count) exceed listed tests ($tests_listed)"

# --- Parity matrix ------------------------------------------------------------

# Mirrors the parser in tests/parity_provenance.rs: the 4-column table
# after its header row, up to the "## Script-derived upstream inventory"
# heading. Unknown or malformed rows are fatal.
parity_table="$(awk '
    BEGIN { in_table = 0; rows = 0; v = 0; p = 0; d = 0; t = 0; na = 0; bad = 0 }
    /^## Script-derived upstream inventory$/ { in_table = 0 }
    in_table && /^\|/ && !/^\|---/ {
        line = $0
        sub(/^\|/, "", line)
        sub(/\|[ \t]*$/, "", line)
        n = split(line, cells, "|")
        if (n < 4) {
            printf "PARITY.md status table has a malformed row: %s\n", $0 > "/dev/stderr"
            bad = 1
            exit 1
        }
        status = cells[3]
        sub(/^[ \t]+/, "", status)
        sub(/[ \t]+$/, "", status)
        rows++
        if (status == "verified") v++
        else if (status == "ported") p++
        else if (status == "diverged") d++
        else if (status == "todo") t++
        else if (status == "not applicable" || status == "n/a") na++
        else {
            printf "PARITY.md status table has an unknown status: %s\n", status > "/dev/stderr"
            bad = 1
            exit 1
        }
    }
    /^\| Upstream feature \| Rust location \| Status \| Test \/ evidence \|$/ { in_table = 1 }
    END {
        if (bad) exit 1
        if (rows == 0) {
            printf "PARITY.md status table has no rows\n" > "/dev/stderr"
            exit 1
        }
        printf "%d %d %d %d %d %d\n", rows, v, p, d, t, na
    }
' PARITY.md)" || die "failed to parse the PARITY.md status table"

require_word_count "PARITY.md status table" "$parity_table" 6
read -r parity_total parity_verified parity_ported parity_diverged parity_todo parity_not_applicable <<EOF
$parity_table
EOF
for field in parity_total parity_verified parity_ported parity_diverged parity_todo parity_not_applicable; do
    require_digits "$field" "${!field}"
done

# The program quotes PARITY.md's literal backticks; single quotes are
# intentional.
# shellcheck disable=SC2016
parity_header="$(sed -n \
    's/^- \*\*Status counts (\([0-9][0-9]*\) rows):\*\* \([0-9][0-9]*\) `verified`, \([0-9][0-9]*\) `ported`, \([0-9][0-9]*\) `diverged`, \([0-9][0-9]*\) `todo`\.$/\1 \2 \3 \4 \5/p' \
    PARITY.md)"
[ -n "$parity_header" ] || die "PARITY.md is missing its status-counts header line"
require_word_count "PARITY.md status-counts header" "$parity_header" 5
read -r header_rows header_verified header_ported header_diverged header_todo <<EOF
$parity_header
EOF
for field in header_rows header_verified header_ported header_diverged header_todo; do
    require_digits "header $field" "${!field}"
done
[ "$header_rows" -eq "$parity_total" ] \
    || die "PARITY.md status-counts header ($header_rows rows) disagrees with its table ($parity_total rows)"
[ "$header_verified" -eq "$parity_verified" ] \
    || die "PARITY.md status-counts header verified ($header_verified) disagrees with its table ($parity_verified)"
[ "$header_ported" -eq "$parity_ported" ] \
    || die "PARITY.md status-counts header ported ($header_ported) disagrees with its table ($parity_ported)"
[ "$header_diverged" -eq "$parity_diverged" ] \
    || die "PARITY.md status-counts header diverged ($header_diverged) disagrees with its table ($parity_diverged)"
[ "$header_todo" -eq "$parity_todo" ] \
    || die "PARITY.md status-counts header todo ($header_todo) disagrees with its table ($parity_todo)"
[ "$parity_total" -eq $((parity_verified + parity_ported + parity_diverged + parity_todo + parity_not_applicable)) ] \
    || die "PARITY.md row total ($parity_total) does not equal the sum of its statuses"

parity_denominator=$((parity_total - parity_not_applicable))
[ "$parity_denominator" -gt 0 ] \
    || die "parity denominator (total - not applicable) must be positive (got $parity_denominator)"
parity_pct="$(awk -v v="$parity_verified" -v d="$parity_denominator" \
    'BEGIN { printf "%.1f", 100 * v / d }')"
require_decimal1 parity_pct "$parity_pct"

# --- Golden parity fixtures ---------------------------------------------------

# Top-level tests/parity/*.json, matching the fixture walk of
# tests/parity_provenance.rs. Strict jq validation fails closed on
# malformed JSON, non-object documents, and a non-array or empty "cases"
# member. Two structured contract fixtures documented in
# tests/parity/README.md intentionally omit "cases" and contribute 0,
# matching count_fixture_cases in tests/parity_provenance.rs.
golden_families=0
golden_cases=0
for fixture in tests/parity/*.json; do
    [ -f "$fixture" ] || continue
    jq -e '
        type == "object"
        and ((has("cases") | not)
             or ((.cases | type) == "array" and (.cases | length) > 0))
    ' "$fixture" >/dev/null \
        || die "$fixture must be a JSON object whose \"cases\" member, when present, is a non-empty array"
    fixture_cases="$(jq -r 'if has("cases") then (.cases | length) else 0 end' "$fixture")"
    require_digits "$fixture cases" "$fixture_cases"
    golden_cases=$((golden_cases + fixture_cases))
    golden_families=$((golden_families + 1))
done
[ "$golden_families" -gt 0 ] || die "no JSON fixtures found under tests/parity"

# --- Python scope (reported; enforced by scripts/check-no-python.sh) ----------

python_skills_count=0
python_runtime_core_count=0
git ls-files -z -- '*.py' >"$WORK/python-files.z" \
    || die "failed to enumerate tracked Python files"
while IFS= read -r -d '' py_path; do
    case "$py_path" in
        skills/*|optional-skills/*) python_skills_count=$((python_skills_count + 1)) ;;
        *) python_runtime_core_count=$((python_runtime_core_count + 1)) ;;
    esac
done <"$WORK/python-files.z"

# --- Live Rust tree accounting -------------------------------------------------

tree_metrics="$(python3 - "$STATS_JSON" "$HISTOGRAM_SVG" <<'PY_TREE'
import os
import subprocess
import sys

stats_path = os.fsencode(sys.argv[1])
histogram_path = os.fsencode(sys.argv[2])
excluded = {stats_path, histogram_path}
source_suffixes = {
    "bash", "c", "cc", "cjs", "cpp", "cs", "css", "cxx", "fish", "go",
    "h", "hpp", "html", "java", "js", "json", "jsonl", "jsx", "kt",
    "kts", "lua", "m", "mjs", "mm", "php", "pl", "pm", "py", "r", "rb",
    "rs", "scala", "scss", "sh", "sql", "svelte", "swift", "toml", "ts",
    "tsx", "vue", "yaml", "yml", "zsh",
}
listing = subprocess.run(
    ["git", "ls-files", "-z", "--stage"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    check=False,
)
if listing.returncode != 0:
    raise SystemExit("gen-stats.sh: error: git ls-files --stage failed")

files = lines = code_lines = total_bytes = forbid_crates = forbid_files = 0
seen = set()
for record in listing.stdout.split(b"\0"):
    if not record:
        continue
    try:
        metadata, path = record.split(b"\t", 1)
        mode, object_sha, stage = metadata.split(b" ")
    except ValueError:
        raise SystemExit("gen-stats.sh: error: malformed git ls-files record")
    if mode == b"160000":
        continue
    if mode not in {b"100644", b"100755", b"120000"} or stage != b"0":
        raise SystemExit("gen-stats.sh: error: unsupported or unmerged index entry")
    if path in excluded:
        continue
    if path in seen:
        raise SystemExit("gen-stats.sh: error: duplicate tracked path")
    seen.add(path)
    filename = os.fsdecode(path)
    try:
        if mode == b"120000":
            data = os.fsencode(os.readlink(filename))
        else:
            with open(filename, "rb") as handle:
                data = handle.read()
    except OSError as error:
        raise SystemExit(f"gen-stats.sh: error: cannot read tracked file: {error}")
    files += 1
    total_bytes += len(data)
    file_lines = 0 if b"\0" in data or not data else (
        data.count(b"\n") + (0 if data.endswith(b"\n") else 1)
    )
    lines += file_lines
    suffix = path.rsplit(b".", 1)[-1].decode("ascii", "ignore").lower() if b"." in path else ""
    if suffix in source_suffixes:
        code_lines += file_lines
    is_forbid = b"#![forbid(unsafe_code)]" in data
    if (path.startswith(b"crates/") or path.startswith(b"src/")) and is_forbid:
        forbid_files += 1
    crate_name = path.split(b"/")
    if (
        (len(crate_name) == 4 and crate_name[0] == b"crates"
         and crate_name[2:] == [b"src", b"lib.rs"])
        or path == b"src/main.rs"
    ) and is_forbid:
        forbid_crates += 1
print(files, lines, total_bytes, code_lines, forbid_crates, forbid_files)
PY_TREE
)" || die "failed to compute live tracked-tree metrics"
read -r rust_tracked_files rust_tracked_lines rust_tracked_bytes rust_code_lines \
    forbid_unsafe_crates forbid_unsafe_files <<EOF
$tree_metrics
EOF
for field in rust_tracked_files rust_tracked_lines rust_tracked_bytes \
    rust_code_lines forbid_unsafe_crates forbid_unsafe_files; do
    require_digits "$field" "${!field}"
done
[ "$rust_tracked_files" -gt 0 ] && [ "$rust_tracked_lines" -gt 0 ] \
    && [ "$rust_tracked_bytes" -gt 0 ] \
    || die "live Rust tree accounting produced empty totals"
[ "$rust_code_lines" -le "$rust_tracked_lines" ] \
    || die "rust_code_lines exceeds rust_tracked_lines"

# --- Exact deterministic comparison metrics ------------------------------------

comparison_metrics="$(awk \
    -v upstream_lines="$upstream_tracked_lines" \
    -v rust_lines="$rust_tracked_lines" \
    -v upstream_code="$upstream_code_lines" \
    -v rust_code="$rust_code_lines" \
    -v upstream_files="$upstream_tracked_files" \
    -v rust_files="$rust_tracked_files" \
    -v upstream_startup="$upstream_startup_median_ms" \
    -v rust_startup="$rust_startup_median_ms" \
    -v upstream_redact="$upstream_redact_100_median_ms" \
    -v rust_redact="$rust_redact_100_median_ms" \
    -v upstream_rss="$upstream_peak_rss_kib" \
    -v rust_rss="$rust_peak_rss_kib" \
    -v upstream_bytes="$upstream_tracked_bytes" \
    -v rust_bytes="$rust_tracked_bytes" \
    -v upstream_py="$upstream_runtime_py_files" \
    -v rust_py="$python_runtime_core_count" \
    'BEGIN {
        net_lines = upstream_lines - rust_lines
        net_code = upstream_code - rust_code
        net_files = upstream_files - rust_files
        printf "%d %.1f %d %.1f %d %.1f %.1f %.1f %.1f %.1f %d %.1f\n",
            net_lines, 100 * net_lines / upstream_lines,
            net_code, 100 * net_code / upstream_code,
            net_files, 100 * net_files / upstream_files,
            upstream_startup / rust_startup,
            upstream_redact / rust_redact,
            100 * (upstream_rss - rust_rss) / upstream_rss,
            100 * (upstream_bytes - rust_bytes) / upstream_bytes,
            upstream_py - rust_py, 100 * (upstream_py - rust_py) / upstream_py
    }')"
read -r net_lines_removed lines_reduction_pct net_code_lines_removed \
    code_lines_reduction_pct files_removed files_reduction_pct startup_speedup_x \
    redact_speedup_x rss_reduction_pct repo_size_reduction_pct \
    runtime_py_files_removed runtime_py_reduction_pct <<EOF
$comparison_metrics
EOF
for field in net_lines_removed net_code_lines_removed files_removed runtime_py_files_removed; do
    [[ "${!field}" =~ ^-?[0-9]+$ ]] || die "$field is not an integer"
done
for field in lines_reduction_pct code_lines_reduction_pct files_reduction_pct \
    startup_speedup_x redact_speedup_x rss_reduction_pct repo_size_reduction_pct \
    runtime_py_reduction_pct; do
    [[ "${!field}" =~ ^-?[0-9]+\.[0-9]$ ]] || die "$field must have one decimal place"
done

human_int() {
    awk -v n="$1" 'BEGIN {
        sign = (n < 0) ? "-" : ""
        value = sprintf("%.0f", n < 0 ? -n : n)
        grouped = ""
        while (length(value) > 3) {
            grouped = "," substr(value, length(value) - 2) grouped
            value = substr(value, 1, length(value) - 3)
        }
        printf "%s%s%s", sign, value, grouped
    }'
}
human_compact() {
    awk -v n="$1" 'BEGIN {
        sign = (n < 0) ? "-" : ""
        value = n < 0 ? -n : n
        if (value >= 1000000) printf "%s%.2fM", sign, value / 1000000
        else if (value >= 1000) printf "%s%.1fK", sign, value / 1000
        else printf "%s%.0f", sign, value
    }'
}
human_mib() { awk -v n="$1" 'BEGIN { printf "%.1f MiB", n / 1048576 }'; }
human_ms() { awk -v n="$1" 'BEGIN { printf "%.2f ms", n }'; }

upstream_tracked_lines_human="$(human_compact "$upstream_tracked_lines")"
rust_tracked_lines_human="$(human_compact "$rust_tracked_lines")"
net_lines_removed_human="$(human_compact "$net_lines_removed")"
upstream_code_lines_human="$(human_compact "$upstream_code_lines")"
rust_code_lines_human="$(human_compact "$rust_code_lines")"
net_code_lines_removed_human="$(human_compact "$net_code_lines_removed")"
upstream_tracked_files_human="$(human_int "$upstream_tracked_files")"
rust_tracked_files_human="$(human_int "$rust_tracked_files")"
files_removed_human="$(human_int "$files_removed")"
upstream_runtime_py_files_human="$(human_int "$upstream_runtime_py_files")"
upstream_tracked_bytes_human="$(human_mib "$upstream_tracked_bytes")"
rust_tracked_bytes_human="$(human_mib "$rust_tracked_bytes")"
rust_startup_median_ms_human="$(human_ms "$rust_startup_median_ms")"
upstream_startup_median_ms_human="$(human_ms "$upstream_startup_median_ms")"
rust_redact_100_median_ms_human="$(human_ms "$rust_redact_100_median_ms")"
upstream_redact_100_median_ms_human="$(human_ms "$upstream_redact_100_median_ms")"
rust_peak_rss_kib_human="$(human_mib "$((rust_peak_rss_kib * 1024))")"
upstream_peak_rss_kib_human="$(human_mib "$((upstream_peak_rss_kib * 1024))")"
crate_count_human="$(human_int "$crate_count")"
forbid_unsafe_crates_human="$(human_int "$forbid_unsafe_crates")"
security_hardening_commits_human="$(human_int "$security_hardening_commits")"
security_tests_count_human="$(human_int "$security_tests_count")"
tests_listed_human="$(human_int "$tests_listed")"
golden_cases_human="$(human_int "$golden_cases")"
supply_chain_gate_names="audit · deny · vet · gitleaks · CodeQL · Scorecard · zizmor · fuzz"

# --- Render -------------------------------------------------------------------

require_json_string upstream_repo "$upstream_repo"
require_json_string upstream_utc_date "$upstream_utc_date"
require_json_string tests_source "$tests_source"

mkdir -p "$STAGE/docs/generated" "$STAGE/docs/assets"
{
    printf '{\n'
    printf '  "upstream_repo": "%s",\n' "$upstream_repo"
    printf '  "upstream_sha": "%s",\n' "$upstream_sha"
    printf '  "upstream_sha_short": "%s",\n' "$upstream_sha_short"
    printf '  "upstream_utc_date": "%s",\n' "$upstream_utc_date"
    printf '  "crate_count": %s,\n' "$crate_count"
    printf '  "tests_listed": %s,\n' "$tests_listed"
    printf '  "tests_ignored": %s,\n' "$tests_ignored"
    printf '  "tests_source": "%s",\n' "$tests_source"
    printf '  "security_tests_count": %s,\n' "$security_tests_count"
    printf '  "parity_verified": %s,\n' "$parity_verified"
    printf '  "parity_ported": %s,\n' "$parity_ported"
    printf '  "parity_diverged": %s,\n' "$parity_diverged"
    printf '  "parity_todo": %s,\n' "$parity_todo"
    printf '  "parity_not_applicable": %s,\n' "$parity_not_applicable"
    printf '  "parity_total": %s,\n' "$parity_total"
    printf '  "parity_denominator": %s,\n' "$parity_denominator"
    printf '  "parity_pct": %s,\n' "$parity_pct"
    printf '  "golden_families": %s,\n' "$golden_families"
    printf '  "golden_cases": %s,\n' "$golden_cases"
    printf '  "rust_toolchain": "%s",\n' "$rust_toolchain"
    printf '  "rust_msrv": "%s",\n' "$rust_msrv"
    printf '  "python_skills_count": %s,\n' "$python_skills_count"
    printf '  "python_runtime_core_count": %s,\n' "$python_runtime_core_count"
    printf '  "rust_tracked_files": %s,\n' "$rust_tracked_files"
    printf '  "rust_tracked_lines": %s,\n' "$rust_tracked_lines"
    printf '  "rust_tracked_bytes": %s,\n' "$rust_tracked_bytes"
    printf '  "rust_code_lines": %s,\n' "$rust_code_lines"
    printf '  "forbid_unsafe_crates": %s,\n' "$forbid_unsafe_crates"
    printf '  "forbid_unsafe_files": %s,\n' "$forbid_unsafe_files"
    printf '  "upstream_tracked_lines": %s,\n' "$upstream_tracked_lines"
    printf '  "upstream_code_lines": %s,\n' "$upstream_code_lines"
    printf '  "upstream_tracked_files": %s,\n' "$upstream_tracked_files"
    printf '  "upstream_tracked_bytes": %s,\n' "$upstream_tracked_bytes"
    printf '  "upstream_runtime_py_files": %s,\n' "$upstream_runtime_py_files"
    printf '  "upstream_forbid_unsafe_crates": %s,\n' "$upstream_forbid_unsafe_crates"
    printf '  "security_hardening_commits": %s,\n' "$security_hardening_commits"
    printf '  "supply_chain_gates": %s,\n' "$supply_chain_gates"
    printf '  "net_lines_removed": %s,\n' "$net_lines_removed"
    printf '  "lines_reduction_pct": %s,\n' "$lines_reduction_pct"
    printf '  "net_code_lines_removed": %s,\n' "$net_code_lines_removed"
    printf '  "code_lines_reduction_pct": %s,\n' "$code_lines_reduction_pct"
    printf '  "files_removed": %s,\n' "$files_removed"
    printf '  "files_reduction_pct": %s,\n' "$files_reduction_pct"
    printf '  "startup_speedup_x": %s,\n' "$startup_speedup_x"
    printf '  "redact_speedup_x": %s,\n' "$redact_speedup_x"
    printf '  "rss_reduction_pct": %s,\n' "$rss_reduction_pct"
    printf '  "repo_size_reduction_pct": %s,\n' "$repo_size_reduction_pct"
    printf '  "runtime_py_files_removed": %s,\n' "$runtime_py_files_removed"
    printf '  "runtime_py_reduction_pct": %s,\n' "$runtime_py_reduction_pct"
    printf '  "benchmark": {\n'
    printf '    "measured_commit": "%s",\n' "$measured_commit"
    printf '    "upstream_measured_sha": "%s",\n' "$upstream_measured_sha"
    printf '    "os": "%s",\n' "$os"
    printf '    "arch": "%s",\n' "$arch"
    printf '    "cpu_count": %s,\n' "$cpu_count"
    printf '    "runs": %s,\n' "$runs"
    printf '    "warmup": %s,\n' "$warmup"
    printf '    "rust_binary_bytes": %s,\n' "$rust_binary_bytes"
    printf '    "rust_startup_median_ms": %s,\n' "$rust_startup_median_ms"
    printf '    "rust_startup_min_ms": %s,\n' "$rust_startup_min_ms"
    printf '    "rust_startup_max_ms": %s,\n' "$rust_startup_max_ms"
    printf '    "rust_peak_rss_kib": %s,\n' "$rust_peak_rss_kib"
    printf '    "upstream_startup_median_ms": %s,\n' "$upstream_startup_median_ms"
    printf '    "upstream_startup_min_ms": %s,\n' "$upstream_startup_min_ms"
    printf '    "upstream_startup_max_ms": %s,\n' "$upstream_startup_max_ms"
    printf '    "upstream_peak_rss_kib": %s,\n' "$upstream_peak_rss_kib"
    printf '    "rust_redact_100_median_ms": %s,\n' "$rust_redact_100_median_ms"
    printf '    "upstream_redact_100_median_ms": %s\n' "$upstream_redact_100_median_ms"
    printf '  }\n'
    printf '}\n'
} >"$STAGE/$STATS_JSON"

# Marker values (tab-separated) for the Markdown injection pass and SVG renderer.
{
    printf 'upstream_repo\t%s\n' "$upstream_repo"
    printf 'upstream_sha\t%s\n' "$upstream_sha"
    printf 'upstream_sha_short\t%s\n' "$upstream_sha_short"
    printf 'upstream_utc_date\t%s\n' "$upstream_utc_date"
    printf 'crate_count\t%s\n' "$crate_count"
    printf 'tests_listed\t%s\n' "$tests_listed"
    printf 'tests_ignored\t%s\n' "$tests_ignored"
    printf 'tests_source\t%s\n' "$tests_source"
    printf 'parity_verified\t%s\n' "$parity_verified"
    printf 'parity_ported\t%s\n' "$parity_ported"
    printf 'parity_diverged\t%s\n' "$parity_diverged"
    printf 'parity_todo\t%s\n' "$parity_todo"
    printf 'parity_not_applicable\t%s\n' "$parity_not_applicable"
    printf 'parity_total\t%s\n' "$parity_total"
    printf 'parity_denominator\t%s\n' "$parity_denominator"
    printf 'parity_pct\t%s\n' "$parity_pct"
    printf 'golden_families\t%s\n' "$golden_families"
    printf 'golden_cases\t%s\n' "$golden_cases"
    printf 'rust_toolchain\t%s\n' "$rust_toolchain"
    printf 'rust_msrv\t%s\n' "$rust_msrv"
    printf 'python_skills_count\t%s\n' "$python_skills_count"
    printf 'python_runtime_core_count\t%s\n' "$python_runtime_core_count"
    for field in rust_tracked_files rust_tracked_lines rust_tracked_bytes rust_code_lines \
        forbid_unsafe_crates forbid_unsafe_files security_tests_count \
        upstream_tracked_lines upstream_code_lines upstream_tracked_files \
        upstream_tracked_bytes upstream_runtime_py_files upstream_forbid_unsafe_crates \
        security_hardening_commits supply_chain_gates net_lines_removed \
        lines_reduction_pct net_code_lines_removed code_lines_reduction_pct \
        files_removed files_reduction_pct startup_speedup_x redact_speedup_x \
        rss_reduction_pct repo_size_reduction_pct runtime_py_files_removed \
        runtime_py_reduction_pct; do
        printf '%s\t%s\n' "$field" "${!field}"
    done
    for field in measured_commit upstream_measured_sha os arch cpu_count runs warmup \
        rust_binary_bytes rust_startup_median_ms rust_startup_min_ms rust_startup_max_ms \
        rust_peak_rss_kib upstream_startup_median_ms upstream_startup_min_ms \
        upstream_startup_max_ms upstream_peak_rss_kib rust_redact_100_median_ms \
        upstream_redact_100_median_ms; do
        printf '%s\t%s\n' "$field" "${!field}"
    done
    printf 'benchmark_measured_commit_short\t%s\n' "$benchmark_measured_commit_short"
    printf 'benchmark_upstream_sha_short\t%s\n' "$benchmark_upstream_sha_short"
    for field in upstream_tracked_lines_human rust_tracked_lines_human \
        net_lines_removed_human upstream_code_lines_human rust_code_lines_human \
        net_code_lines_removed_human upstream_tracked_files_human rust_tracked_files_human \
        files_removed_human upstream_runtime_py_files_human upstream_tracked_bytes_human \
        rust_tracked_bytes_human rust_startup_median_ms_human upstream_startup_median_ms_human \
        rust_redact_100_median_ms_human upstream_redact_100_median_ms_human \
        rust_peak_rss_kib_human upstream_peak_rss_kib_human crate_count_human \
        forbid_unsafe_crates_human security_hardening_commits_human security_tests_count_human \
        tests_listed_human golden_cases_human; do
        printf '%s\t%s\n' "$field" "${!field}"
    done
    printf 'supply_chain_gate_names\t%s\n' "$supply_chain_gate_names"
} >"$WORK/stats-values.tsv"

# --- Verified upstream comparison histogram ------------------------------------

python3 - "$WORK/stats-values.tsv" "$STAGE/$HISTOGRAM_SVG" <<'PY_SVG'
import html
import sys

values = {}
with open(sys.argv[1], encoding="utf-8") as handle:
    for lineno, line in enumerate(handle, 1):
        key, separator, value = line.rstrip("\n").partition("\t")
        if not separator or not key or key in values:
            raise SystemExit(f"gen-stats.sh: error: malformed stats values at line {lineno}")
        values[key] = value

required = {
    "upstream_repo", "upstream_sha_short", "benchmark_measured_commit_short",
    "benchmark_upstream_sha_short", "os", "arch", "runs", "warmup", "upstream_tracked_lines",
    "rust_tracked_lines", "net_lines_removed", "lines_reduction_pct",
    "upstream_code_lines", "rust_code_lines", "net_code_lines_removed",
    "code_lines_reduction_pct", "upstream_tracked_files", "rust_tracked_files",
    "files_removed", "files_reduction_pct", "upstream_runtime_py_files",
    "python_runtime_core_count", "runtime_py_files_removed",
    "upstream_startup_median_ms", "rust_startup_median_ms", "startup_speedup_x",
    "upstream_redact_100_median_ms", "rust_redact_100_median_ms", "redact_speedup_x",
    "upstream_peak_rss_kib", "rust_peak_rss_kib", "rss_reduction_pct",
    "upstream_tracked_bytes", "rust_tracked_bytes", "repo_size_reduction_pct",
    "upstream_forbid_unsafe_crates", "forbid_unsafe_crates", "crate_count",
    "security_hardening_commits", "security_tests_count", "tests_listed",
    "golden_cases", "supply_chain_gates", "supply_chain_gate_names",
}
missing = required - values.keys()
if missing:
    raise SystemExit(f"gen-stats.sh: error: missing histogram values: {sorted(missing)}")


def esc(value):
    return html.escape(str(value), quote=True)


def integer(key):
    return int(values[key])


def number(key):
    return float(values[key])


def compact(value):
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{sign}{value / 1_000:.1f}K"
    return f"{sign}{value:.0f}"


def commas(value):
    return f"{value:,}"


def mib_from_bytes(value):
    return f"{value / 1048576:.1f} MiB"


def mib_from_kib(value):
    return f"{value / 1024:.1f} MiB"


def signed_pct(value):
    return f"{-number(value):.1f}%"


def raw(value):
    return "n/m" if value is None else str(value)


def metric_data(data_metric, unit, direction, label, upstream_value, upstream_label,
                rust_value, rust_label, pill, caption, rust_scale=None, upstream_data=None):
    upstream_display = "n/m (not measured)" if upstream_value is None else upstream_label
    aria = (
        f"{label}. Mad Hermes (Rust): {rust_label}. Upstream: {upstream_display}. "
        f"Verified delta: {pill}. {caption}."
    )
    return {
        "data_metric": data_metric,
        "unit": unit,
        "direction": direction,
        "label": label,
        "upstream_value": upstream_value,
        "upstream_label": upstream_label,
        "upstream_data": upstream_data,
        "rust_value": rust_value,
        "rust_label": rust_label,
        "pill": pill,
        "caption": caption,
        "rust_scale": rust_scale,
        "aria": aria,
    }


def kpi_data(data_metric, unit, direction, mad, upstream, headline, label, evidence,
             rust_scale=None):
    return {
        "data_metric": data_metric,
        "unit": unit,
        "direction": direction,
        "mad": mad,
        "upstream": upstream,
        "headline": headline,
        "label": label,
        "evidence": evidence,
        "rust_scale": rust_scale,
        "aria": f"{label}: {headline}. {evidence}.",
    }


upstream_py = integer("upstream_runtime_py_files")
rust_py = integer("python_runtime_core_count")
py_reduction = 100 * (upstream_py - rust_py) / upstream_py
safe_pct = 100 * integer("forbid_unsafe_crates") / integer("crate_count")
upstream_forbid = integer("upstream_forbid_unsafe_crates")
rust_ms = number("rust_startup_median_ms")
upstream_ms = number("upstream_startup_median_ms")
rust_red = number("rust_redact_100_median_ms")
upstream_red = number("upstream_redact_100_median_ms")
rust_rss = integer("rust_peak_rss_kib")
upstream_rss = integer("upstream_peak_rss_kib")
rust_code = integer("rust_code_lines")
upstream_code = integer("upstream_code_lines")
forbid = integer("forbid_unsafe_crates")
crates = integer("crate_count")
sec_commits = integer("security_hardening_commits")
gates = integer("supply_chain_gates")

startup_pill = f"{number('startup_speedup_x'):.1f}× faster"
redact_pill = f"{number('redact_speedup_x'):.1f}× faster"
rss_pill = f"{signed_pct('rss_reduction_pct')} RAM"
code_pill = signed_pct("code_lines_reduction_pct")
safe_pill = f"{safe_pct:.0f}% safe Rust"

kpis = [
    kpi_data("kpi-cold-cli-startup", "ms", "lower-better", rust_ms, upstream_ms,
             startup_pill, "Cold CLI startup", f"{rust_ms:.2f} ms vs {upstream_ms:.2f} ms"),
    kpi_data("kpi-secret-redaction-100", "ms", "lower-better", rust_red, upstream_red,
             redact_pill, "Secret redaction (100)", f"{rust_red:.2f} ms vs {upstream_red:.2f} ms"),
    kpi_data("kpi-peak-process-rss", "kib", "lower-better", rust_rss, upstream_rss,
             rss_pill, "Peak process RSS",
             f"{mib_from_kib(rust_rss)} vs {mib_from_kib(upstream_rss)}"),
    kpi_data("kpi-source-code-lines", "lines", "lower-better", rust_code, upstream_code,
             code_pill + " LOC", f"Source code · {commas(rust_py)} .py",
             f"{compact(rust_code)} vs {compact(upstream_code)} lines"),
    kpi_data("kpi-forbid-unsafe-code", "crates", "higher-better", forbid, upstream_forbid,
             f"{forbid}/{crates} safe", "Zero unsafe Rust",
             f"+{sec_commits} fixes · {gates} CI gates", rust_scale=forbid),
]

codebase = [
    metric_data("tracked-text-lines", "lines", "lower-better", "Tracked text lines",
                integer("upstream_tracked_lines"), compact(integer("upstream_tracked_lines")),
                integer("rust_tracked_lines"), compact(integer("rust_tracked_lines")),
                signed_pct("lines_reduction_pct"),
                f"{compact(-integer('net_lines_removed'))} lines removed"),
    metric_data("source-code-lines", "lines", "lower-better", "Source code lines",
                upstream_code, compact(upstream_code), rust_code, compact(rust_code), code_pill,
                f"{compact(-integer('net_code_lines_removed'))} lines removed"),
    metric_data("tracked-files", "files", "lower-better", "Tracked files",
                integer("upstream_tracked_files"), commas(integer("upstream_tracked_files")),
                integer("rust_tracked_files"), commas(integer("rust_tracked_files")),
                signed_pct("files_reduction_pct"),
                f"-{commas(integer('files_removed'))} files removed"),
    metric_data("runtime-py-files", "files", "lower-better", "Runtime .py files",
                upstream_py, commas(upstream_py), rust_py, commas(rust_py), f"{-py_reduction:.0f}%",
                f"{commas(integer('runtime_py_files_removed'))} runtime Python files eliminated"),
]
execution = [
    metric_data("cold-cli-startup", "ms", "lower-better", "Cold CLI startup (--version)",
                upstream_ms, f"{upstream_ms:.2f} ms", rust_ms, f"{rust_ms:.2f} ms", startup_pill,
                f"Same-host median, {values['runs']} runs"),
    metric_data("secret-redaction-100", "ms", "lower-better", "Secret redaction (100)",
                upstream_red, f"{upstream_red:.2f} ms", rust_red, f"{rust_red:.2f} ms", redact_pill,
                "Direct function latency median"),
    metric_data("peak-process-rss", "kib", "lower-better", "Peak process RSS",
                upstream_rss, mib_from_kib(upstream_rss), rust_rss, mib_from_kib(rust_rss), rss_pill,
                "Per-child isolated wait4 max RSS"),
    metric_data("tracked-source-size", "bytes", "lower-better", "Tracked source size",
                integer("upstream_tracked_bytes"), mib_from_bytes(integer("upstream_tracked_bytes")),
                integer("rust_tracked_bytes"), mib_from_bytes(integer("rust_tracked_bytes")),
                signed_pct("repo_size_reduction_pct"),
                f"-{mib_from_bytes(integer('upstream_tracked_bytes') - integer('rust_tracked_bytes'))} repository footprint"),
]
security = [
    metric_data("forbid-unsafe-code", "crates", "higher-better", "#![forbid(unsafe_code)]",
                upstream_forbid, commas(upstream_forbid), forbid, f"{forbid} / {crates}", safe_pill,
                f"All {commas(crates)} workspace crates"),
    metric_data("hardening-commits-added", "commits", "higher-better", "Hardening commits added",
                0, "0 baseline", sec_commits, commas(sec_commits), f"+{sec_commits} fixes",
                "Added on top of upstream baseline", upstream_data="baseline"),
    metric_data("security-automated-tests", "tests", "higher-better", "Security automated tests",
                None, "n/m", integer("security_tests_count"),
                f"{commas(integer('security_tests_count'))} / {commas(integer('tests_listed'))}",
                f"{commas(integer('golden_cases'))} golden",
                f"{commas(integer('security_tests_count'))} security / {commas(integer('tests_listed'))} total Rust tests",
                rust_scale=integer("tests_listed")),
    metric_data("ci-security-gates", "gates", "higher-better", "CI security gates",
                None, "n/m", gates, str(gates), f"{gates} gates",
                "Fail-closed supply-chain & static checks"),
]

out = []
add = out.append
# 1px highlight strokes outline each bar and its legend swatch against the
# bar track (#1A243D). They are presentation only: no gradient stop, bar
# width, or data attribute changes.
rust_stroke = ' stroke="#C084FC" stroke-opacity="0.75" stroke-width="1"'
upstream_stroke = ' stroke="#60A5FA" stroke-opacity="0.8" stroke-width="1"'
add('<?xml version="1.0" encoding="UTF-8"?>')
add('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-labelledby="title desc">')
add('  <title id="title">Mad Hermes (Rust) vs. Upstream Hermes Agent - Verified Comparison</title>')
description = (
    f"Verified comparison of Mad Hermes (Madronis Rust) against {esc(values['upstream_repo'])}. "
    f"Tree metrics compare HEAD against pinned upstream {esc(values['upstream_repo'])}@{esc(values['upstream_sha_short'])}. "
    f"Same-host execution measurements compare release binary {esc(values['benchmark_measured_commit_short'])} "
    f"against upstream {esc(values['benchmark_upstream_sha_short'])} "
    f"({esc(values['os'])} {esc(values['arch'])}, {values['runs']} runs / {values['warmup']} warmups). "
    f"Codebase lightening (lower is better): tracked text lines {compact(integer('rust_tracked_lines'))} vs {compact(integer('upstream_tracked_lines'))} "
    f"({signed_pct('lines_reduction_pct')}); source code lines {compact(rust_code)} vs {compact(upstream_code)} ({code_pill}); "
    f"tracked files {commas(integer('rust_tracked_files'))} vs {commas(integer('upstream_tracked_files'))} ({signed_pct('files_reduction_pct')}); "
    f"runtime .py files {commas(rust_py)} vs {commas(upstream_py)} ({-py_reduction:.0f}%). "
    f"Execution speed and footprint (lower is better): cold CLI startup {rust_ms:.2f} ms vs {upstream_ms:.2f} ms "
    f"({number('startup_speedup_x'):.1f}x faster); 100-string secret redaction {rust_red:.2f} ms vs {upstream_red:.2f} ms "
    f"({number('redact_speedup_x'):.1f}x faster); peak process RSS {mib_from_kib(rust_rss)} vs {mib_from_kib(upstream_rss)} "
    f"({signed_pct('rss_reduction_pct')}); tracked source size {mib_from_bytes(integer('rust_tracked_bytes'))} vs "
    f"{mib_from_bytes(integer('upstream_tracked_bytes'))} ({signed_pct('repo_size_reduction_pct')}). "
    f"Security hardening and verification (higher is better): forbid(unsafe_code) crates {forbid}/{crates} vs {upstream_forbid} "
    f"({safe_pct:.0f}% safe Rust); security-hardening commits +{sec_commits} vs 0 baseline; security-focused tests "
    f"{commas(integer('security_tests_count'))}/{commas(integer('tests_listed'))} with {commas(integer('golden_cases'))} golden cases "
    f"(upstream n/m); fail-closed CI security gates {gates} ({esc(values['supply_chain_gate_names'])}, upstream n/m). "
    "n/m means not measured and is never inferred as zero."
)
add(f'  <desc id="desc">{description}</desc>')
add('  <defs>')
add('    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#090D1A"/><stop offset="52%" stop-color="#0F172A"/><stop offset="100%" stop-color="#13162D"/></linearGradient>')
add('    <linearGradient id="accentLine" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#5B21B6"/><stop offset="50%" stop-color="#A855F7"/><stop offset="100%" stop-color="#34D399"/></linearGradient>')
add('    <linearGradient id="kpiGrad" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#161E38"/><stop offset="100%" stop-color="#10172C"/></linearGradient>')
add('    <linearGradient id="panelGrad" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#121A30"/><stop offset="100%" stop-color="#0D1426"/></linearGradient>')
add('    <linearGradient id="rustBar" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#5B21B6"/><stop offset="52%" stop-color="#7C3AED"/><stop offset="100%" stop-color="#A855F7"/></linearGradient>')
add('    <linearGradient id="upBar" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#0000C2"/><stop offset="52%" stop-color="#0000F2"/><stop offset="100%" stop-color="#1428FF"/></linearGradient>')
add('  </defs>')
add('  <style>text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif} .title{fill:#F8FAFC;font-size:22px;font-weight:700} .subtitle{fill:#94A3B8;font-size:11.5px} .badge{fill:#6EE7B7;font-size:10.5px;font-weight:700} .legend-rust{fill:#E9D5FF;font-size:11.5px;font-weight:700} .legend-up{fill:#93C5FD;font-size:11.5px;font-weight:600} .legend-win{fill:#6EE7B7;font-size:11.5px} .legend-note{fill:#94A3B8;font-size:10.5px} .kpi-headline{font-size:19px;font-weight:700} .kpi-label{fill:#F1F5F9;font-size:11px;font-weight:700} .kpi-evidence{fill:#94A3B8;font-size:10px} .panel-title{fill:#F8FAFC;font-size:14px;font-weight:700} .direction{fill:#CBD5E1;font-size:9.5px;font-weight:700} .metric-label{fill:#F1F5F9;font-size:11.5px;font-weight:700} .pill{fill:#6EE7B7;font-size:10px;font-weight:700} .rust-label{fill:#DDD6FE;font-size:10px;font-weight:700} .upstream-label{fill:#93C5FD;font-size:10px} .rust-value{fill:#F5F3FF;font-size:11px;font-weight:700} .rust-zero{fill:#6EE7B7} .upstream-value{fill:#BFDBFE;font-size:10.5px} .unknown-value{fill:#94A3B8;font-size:10.5px;font-style:italic} .caption{fill:#94A3B8;font-size:9.5px} .footer{fill:#94A3B8;font-size:10px}</style>')
add('  <rect x="0.5" y="0.5" width="1199" height="759" rx="20" fill="url(#bgGrad)" stroke="#2A3654"/>')
add('  <rect x="24" y="1" width="1152" height="3" rx="1.5" fill="url(#accentLine)" fill-opacity="0.9"/>')
add('  <text class="title" x="28" y="42">Mad Hermes (Rust) vs. Upstream Hermes Agent</text>')
subtitle = (
    f"Tree metrics vs {esc(values['upstream_repo'])}@{esc(values['upstream_sha_short'])} · "
    f"Execution capture {esc(values['benchmark_measured_commit_short'])} vs {esc(values['benchmark_upstream_sha_short'])} "
    f"({esc(values['os'])} {esc(values['arch'])}, {values['runs']} runs)"
)
add(f'  <text class="subtitle" x="28" y="64">{subtitle}</text>')
add('  <rect x="882" y="24" width="290" height="28" rx="14" fill="#064E3B" fill-opacity="0.55" stroke="#10B981" stroke-opacity="0.7"/>')
add(f"  <text class=\"badge\" x=\"1027\" y=\"42\" text-anchor=\"middle\">Capture {esc(values['benchmark_measured_commit_short'])} vs {esc(values['benchmark_upstream_sha_short'])}</text>")
add(f'  <rect x="28" y="80" width="18" height="8" rx="4" fill="url(#rustBar)"{rust_stroke}/>')
add('  <text class="legend-rust" x="52" y="88">Mad Hermes (Madronis Rust)</text>')
add(f'  <rect x="252" y="80" width="18" height="8" rx="4" fill="url(#upBar)"{upstream_stroke}/>')
add('  <text class="legend-up" x="276" y="88">Upstream (NousResearch Python)</text>')
add('  <rect x="500" y="79" width="18" height="10" rx="5" fill="#064E3B" fill-opacity="0.75" stroke="#10B981" stroke-opacity="0.85"/>')
add('  <text class="legend-win" x="524" y="88">Verified Mad Hermes gain</text>')
add('  <text class="legend-note" x="1172" y="88" text-anchor="end">Per-row linear scales · n/m = not measured</text>')


def kpi_strip():
    label = "Verified executive summary. " + " ".join(item["aria"] for item in kpis)
    add(f'  <g id="kpi-strip" data-kind="kpi-strip" role="region" data-metric="executive-summary" data-direction="mixed" data-mad-hermes="{esc(";".join(raw(item["mad"]) for item in kpis))}" data-upstream="{esc(";".join(raw(item["upstream"]) for item in kpis))}" data-delta="{esc(";".join(item["headline"] for item in kpis))}" aria-label="{esc(label)}">')
    for index, item in enumerate(kpis):
        kx = 28 + index * 231
        ky = 104
        accent = "#34D399" if index < 4 else "#A855F7"
        headline_color = "#6EE7B7" if index < 4 else "#DDD6FE"
        scale_attribute = ""
        if item["rust_scale"] is not None:
            scale_attribute = f' data-rust-scale="{raw(item["rust_scale"])}"'
        add(f'    <g id="{item["data_metric"]}" data-kind="kpi" role="group" data-metric="{item["data_metric"]}" data-unit="{item["unit"]}" data-direction="{item["direction"]}" data-mad-hermes="{esc(raw(item["mad"]))}" data-upstream="{esc(raw(item["upstream"]))}" data-delta="{esc(item["headline"])}"{scale_attribute} aria-label="{esc(item["aria"])}">')
        add(f'      <rect x="{kx}" y="{ky}" width="220" height="76" rx="14" fill="url(#kpiGrad)" stroke="#263350"/>')
        add(f'      <rect x="{kx + 12}" y="{ky + 14}" width="4" height="48" rx="2" fill="{accent}"/>')
        add(f'      <text class="kpi-headline" x="{kx + 26}" y="{ky + 34}" fill="{headline_color}">{esc(item["headline"])}</text>')
        add(f'      <text class="kpi-label" x="{kx + 26}" y="{ky + 52}">{esc(item["label"])}</text>')
        add(f'      <text class="kpi-evidence" x="{kx + 26}" y="{ky + 67}">{esc(item["evidence"])}</text>')
        add('    </g>')
    add('  </g>')


def track(track_x, y, unknown=False):
    if unknown:
        add(f'      <rect class="bar-track" x="{track_x}" y="{y}" width="212" height="14" rx="7" fill="#141C31" stroke="#334155" stroke-dasharray="4 3"/>')
    else:
        add(f'      <rect class="bar-track" x="{track_x}" y="{y}" width="212" height="14" rx="7" fill="#1A243D"/>')
    for fraction in (0.25, 0.5, 0.75):
        tick_x = track_x + 212 * fraction
        add(f'      <line x1="{tick_x:g}" y1="{y + 1}" x2="{tick_x:g}" y2="{y + 13}" stroke="#253354" stroke-width="1"/>')


def metric(x, base, item):
    scale_attribute = ""
    if item["rust_scale"] is not None:
        scale_attribute = f' data-rust-scale="{raw(item["rust_scale"])}"'
    upstream_data = item["upstream_data"]
    if upstream_data is None:
        upstream_data = raw(item["upstream_value"])
    add(f'    <g id="metric-{item["data_metric"]}" data-kind="metric" role="group" data-metric="{item["data_metric"]}" data-unit="{item["unit"]}" data-direction="{item["direction"]}" data-mad-hermes="{esc(raw(item["rust_value"]))}" data-upstream="{esc(upstream_data)}" data-delta="{esc(item["pill"])}"{scale_attribute} aria-label="{esc(item["aria"])}">')
    pill_width = max(66, int(len(item["pill"]) * 6.4) + 18)
    pill_x = x + 356 - pill_width
    add(f'      <text class="metric-label" x="{x + 16}" y="{base + 14}">{esc(item["label"])}</text>')
    add(f'      <rect class="advantage-pill" x="{pill_x}" y="{base}" width="{pill_width}" height="20" rx="10" fill="#064E3B" fill-opacity="0.75" stroke="#10B981" stroke-opacity="0.85"/>')
    add(f'      <text class="pill" x="{pill_x + pill_width / 2:g}" y="{base + 14}" text-anchor="middle">{esc(item["pill"])}</text>')
    candidates = [value for value in (item["upstream_value"], item["rust_value"]) if value is not None]
    maximum = max(candidates + [item["rust_scale"] or 0, 1])
    track_x = x + 54
    value_x = x + 356
    rust_width = 212 * item["rust_value"] / maximum
    add(f'      <text class="rust-label" x="{x + 16}" y="{base + 42}">Rust</text>')
    track(track_x, base + 31)
    if item["rust_value"] > 0:
        add(f'      <rect class="rust-bar" data-value="{raw(item["rust_value"])}" x="{track_x}" y="{base + 31}" width="{rust_width:.3f}" height="14" rx="7" fill="url(#rustBar)"{rust_stroke}/>')
    else:
        add(f'      <circle cx="{track_x + 7}" cy="{base + 38}" r="4.5" fill="#34D399"/>')
    zero_class = " rust-zero" if item["rust_value"] == 0 and item["direction"] == "lower-better" else ""
    add(f'      <text class="rust-value{zero_class}" x="{value_x}" y="{base + 42}" text-anchor="end">{esc(item["rust_label"])}</text>')
    add(f'      <text class="upstream-label" x="{x + 16}" y="{base + 64}">Upst</text>')
    if item["upstream_value"] is not None:
        upstream_width = 212 * item["upstream_value"] / maximum
        track(track_x, base + 53)
        # A zero-width bar takes no stroke: stroked, it would render as a
        # 1px vertical line instead of leaving the track empty.
        upstream_outline = upstream_stroke if item["upstream_value"] > 0 else ""
        add(f'      <rect class="upstream-bar" data-value="{raw(item["upstream_value"])}" x="{track_x}" y="{base + 53}" width="{upstream_width:.3f}" height="14" rx="7" fill="url(#upBar)"{upstream_outline}/>')
        add(f'      <text class="upstream-value" x="{value_x}" y="{base + 64}" text-anchor="end">{esc(item["upstream_label"])}</text>')
    else:
        track(track_x, base + 53, unknown=True)
        add(f'      <text class="unknown-value" x="{value_x}" y="{base + 64}" text-anchor="end">n/m</text>')
    add(f'      <text class="caption" x="{x + 16}" y="{base + 84}">{esc(item["caption"])}</text>')
    add('    </g>')


def panel(x, title, rule, data_metric, direction, rows):
    label = f"{title}. {rule}. " + " ".join(item["aria"] for item in rows)
    upstream_values = ";".join(
        item["upstream_data"] if item["upstream_data"] is not None else raw(item["upstream_value"])
        for item in rows
    )
    add(f'  <g id="panel-{data_metric}" data-kind="panel" role="region" data-metric="{data_metric}" data-direction="{direction}" data-mad-hermes="{esc(";".join(raw(item["rust_value"]) for item in rows))}" data-upstream="{esc(upstream_values)}" data-delta="{esc(";".join(item["pill"] for item in rows))}" aria-label="{esc(label)}">')
    add(f'    <rect x="{x}" y="198" width="372" height="520" rx="16" fill="url(#panelGrad)" stroke="#263350"/>')
    add(f'    <text class="panel-title" x="{x + 16}" y="226">{esc(title)}</text>')
    direction_width = max(96, int(len(rule) * 5.5) + 20)
    add(f'    <rect x="{x + 356 - direction_width}" y="211" width="{direction_width}" height="20" rx="10" fill="#1E293B" stroke="#3B4D70"/>')
    add(f'    <text class="direction" x="{x + 356 - direction_width / 2:g}" y="225" text-anchor="middle">{esc(rule)}</text>')
    add(f'    <line x1="{x + 16}" y1="244" x2="{x + 356}" y2="244" stroke="#1E293B"/>')
    for index, (base, item) in enumerate(zip((256, 370, 484, 598), rows)):
        if index:
            add(f'    <line x1="{x + 16}" y1="{base - 6}" x2="{x + 356}" y2="{base - 6}" stroke="#1E293B" stroke-opacity="0.7"/>')
        metric(x, base, item)
    add('  </g>')


kpi_strip()
panel(28, "Codebase Lightening", "Lower is leaner", "codebase-lightening", "lower-better", codebase)
panel(414, "Execution Speed & Footprint", "Lower is faster", "execution-speed-footprint", "lower-better", execution)
panel(800, "Security & Verification", "Higher is stronger", "security-verification", "higher-better", security)
add(f"  <text class=\"footer\" x=\"28\" y=\"744\">n/m = not measured · CI: {esc(values['supply_chain_gate_names'])}</text>")
add('  <text class="footer" x="1172" y="744" text-anchor="end">Per-row linear scales · Methodology &amp; raw data: docs/BENCHMARKS.md</text>')
add('</svg>')
with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as handle:
    handle.write("\n".join(out) + "\n")
PY_SVG

# --- Tracked Markdown files carrying stats markers ----------------------------

marked_docs=()
git ls-files -z -- '*.md' >"$WORK/markdown-files.z" \
    || die "failed to enumerate tracked Markdown files"
while IFS= read -r -d '' doc_path; do
    if grep -q -F '<!-- stats:begin:' "$doc_path"; then
        marked_docs+=("$doc_path")
    fi
done <"$WORK/markdown-files.z"

for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
    staged_doc="$STAGE/$doc_path"
    mkdir -p "$(dirname "$staged_doc")"
    # The injector rebuilds each line with its newline, so it must know
    # whether the original file ended with one to stay byte-exact.
    keep_nl=0
    [ -n "$(tail -c 1 "$doc_path")" ] || keep_nl=1
    awk -v keep_nl="$keep_nl" '
        BEGIN { FS = "\t" }
        NR == FNR { vals[$1] = $2; next }
        { if (FNR > 1) content = content prev "\n"; prev = $0 }
        END {
            if (FNR > 0) content = content prev "\n"
            if (FNR > 0 && !keep_nl) sub(/\n$/, "", content)
            out = ""
            rest = content
            while (1) {
                b = index(rest, "<!-- stats:begin:")
                if (b == 0) { out = out rest; break }
                out = out substr(rest, 1, b - 1)
                after = substr(rest, b + 17)
                ke = index(after, " -->")
                key = (ke > 0) ? substr(after, 1, ke - 1) : ""
                emark = "<!-- stats:end:" key " -->"
                em = index(rest, emark)
                if (ke == 0 || em == 0 || !(key in vals)) {
                    printf "malformed or unknown stats marker: %s\n", substr(rest, b, 50) > "/dev/stderr"
                    bad = 1
                    break
                }
                out = out "<!-- stats:begin:" key " -->" vals[key] emark
                rest = substr(rest, em + length(emark))
            }
            printf "%s", out
            if (bad) exit 1
        }
    ' "$WORK/stats-values.tsv" "$doc_path" >"$staged_doc" \
        || die "failed to inject stats markers in $doc_path"
done

# --- Write or check -------------------------------------------------------------

if [ "$MODE" = "write" ]; then
    if [ ! -f "$STATS_JSON" ] || ! cmp -s "$STATS_JSON" "$STAGE/$STATS_JSON"; then
        mkdir -p "$(dirname "$STATS_JSON")"
        cat "$STAGE/$STATS_JSON" >"$STATS_JSON"
        printf 'updated: %s\n' "$STATS_JSON"
    else
        printf 'up to date: %s\n' "$STATS_JSON"
    fi
    if [ ! -f "$HISTOGRAM_SVG" ] || ! cmp -s "$HISTOGRAM_SVG" "$STAGE/$HISTOGRAM_SVG"; then
        mkdir -p "$(dirname "$HISTOGRAM_SVG")"
        cat "$STAGE/$HISTOGRAM_SVG" >"$HISTOGRAM_SVG"
        printf 'updated: %s\n' "$HISTOGRAM_SVG"
    else
        printf 'up to date: %s\n' "$HISTOGRAM_SVG"
    fi
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        if ! cmp -s "$doc_path" "$STAGE/$doc_path"; then
            cat "$STAGE/$doc_path" >"$doc_path"
            printf 'updated: %s\n' "$doc_path"
        else
            printf 'up to date: %s\n' "$doc_path"
        fi
    done
    printf 'stats: crates=%s tests_listed=%s tests_ignored=%s tests_source=%s parity=%s/%s=%s%% golden=%s/%s python_skills=%s python_core=%s security_tests=%s tracked_files=%s rs_ms=%s py_ms=%s speedup=%sx\n' \
        "$crate_count" "$tests_listed" "$tests_ignored" "$tests_source" \
        "$parity_verified" "$parity_denominator" "$parity_pct" \
        "$golden_families" "$golden_cases" \
        "$python_skills_count" "$python_runtime_core_count" "$security_tests_count" \
        "$rust_tracked_files" "$rust_startup_median_ms" "$upstream_startup_median_ms" \
        "$startup_speedup_x"
else
    # --check: compare committed generated files and marked documents.
    drift=0
    if [ ! -f "$STATS_JSON" ]; then
        printf '%s: %s is missing\n' "$PROGRAM" "$STATS_JSON" >&2
        diff -u --label "$STATS_JSON" --label "$STATS_JSON (regenerated)" \
            /dev/null "$STAGE/$STATS_JSON" || true
        drift=1
    elif ! cmp -s "$STATS_JSON" "$STAGE/$STATS_JSON"; then
        diff -u --label "$STATS_JSON" --label "$STATS_JSON (regenerated)" \
            "$STATS_JSON" "$STAGE/$STATS_JSON" || true
        drift=1
    fi
    if [ ! -f "$HISTOGRAM_SVG" ]; then
        printf '%s: %s is missing\n' "$PROGRAM" "$HISTOGRAM_SVG" >&2
        diff -u --label "$HISTOGRAM_SVG" --label "$HISTOGRAM_SVG (regenerated)" \
            /dev/null "$STAGE/$HISTOGRAM_SVG" || true
        drift=1
    elif ! cmp -s "$HISTOGRAM_SVG" "$STAGE/$HISTOGRAM_SVG"; then
        diff -u --label "$HISTOGRAM_SVG" --label "$HISTOGRAM_SVG (regenerated)" \
            "$HISTOGRAM_SVG" "$STAGE/$HISTOGRAM_SVG" || true
        drift=1
    fi
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        if ! cmp -s "$doc_path" "$STAGE/$doc_path"; then
            diff -u --label "$doc_path" --label "$doc_path (regenerated)" \
                "$doc_path" "$STAGE/$doc_path" || true
            drift=1
        fi
    done
    if [ "$drift" -eq 1 ]; then
        die "$STATS_JSON, $HISTOGRAM_SVG, or a marked Markdown block is out of date; run scripts/gen-stats.sh"
    fi
    printf 'up to date: %s, %s (%d marked Markdown file(s) checked)\n' \
        "$STATS_JSON" "$HISTOGRAM_SVG" "${#marked_docs[@]}"
fi
