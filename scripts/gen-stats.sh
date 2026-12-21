#!/usr/bin/env bash
#
# gen-stats.sh — regenerate docs/generated/stats.json and the
# <!-- stats:begin:KEY -->...<!-- stats:end:KEY --> blocks in tracked
# Markdown files from the repository's recorded ground truth.
#
# Sources (each fails closed; the script itself never accesses the
# network and reads no clock — the only date it emits is the utc_date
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
#       versus everywhere outside the skills trees and the release build
#       helpers listed in scripts/check-no-python.sh. The runtime core is
#       expected to stay at 0; the gate that enforces it is
#       scripts/check-no-python.sh, this script only reports the count.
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
# Requires jq for fail-closed validation of the golden parity fixtures.

set -euo pipefail
export LC_ALL=C

PROGRAM="gen-stats.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATS_JSON="docs/generated/stats.json"

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<USAGE
usage: scripts/${PROGRAM} [--check]

  (no flag)  regenerate ${STATS_JSON} and every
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
    || die "jq is required to validate the golden parity fixtures"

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
fi
require_digits tests_listed "$tests_listed"
require_digits tests_ignored "$tests_ignored"
[ "$tests_ignored" -le "$tests_listed" ] \
    || die "ignored tests ($tests_ignored) exceed listed tests ($tests_listed)"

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
        # Release build helpers invoked by .github/workflows/release.yml;
        # keep in sync with scripts/check-no-python.sh.
        scripts/generate_cyclonedx_sbom.py|scripts/package_archive.py) : ;;
        *) python_runtime_core_count=$((python_runtime_core_count + 1)) ;;
    esac
done <"$WORK/python-files.z"

# --- Render -------------------------------------------------------------------

require_json_string upstream_repo "$upstream_repo"
require_json_string upstream_utc_date "$upstream_utc_date"
require_json_string tests_source "$tests_source"

mkdir -p "$STAGE/docs/generated"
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
    printf '  "python_runtime_core_count": %s\n' "$python_runtime_core_count"
    printf '}\n'
} >"$STAGE/$STATS_JSON"

# Marker values (tab-separated) for the Markdown injection pass.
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
} >"$WORK/stats-values.tsv"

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
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        if ! cmp -s "$doc_path" "$STAGE/$doc_path"; then
            cat "$STAGE/$doc_path" >"$doc_path"
            printf 'updated: %s\n' "$doc_path"
        else
            printf 'up to date: %s\n' "$doc_path"
        fi
    done
    printf 'stats: crates=%s tests_listed=%s tests_ignored=%s tests_source=%s parity=%s/%s=%s%% golden=%s/%s python_skills=%s python_core=%s toolchain=%s msrv=%s\n' \
        "$crate_count" "$tests_listed" "$tests_ignored" "$tests_source" \
        "$parity_verified" "$parity_denominator" "$parity_pct" \
        "$golden_families" "$golden_cases" \
        "$python_skills_count" "$python_runtime_core_count" \
        "$rust_toolchain" "$rust_msrv"
else
    # --check: compare the committed files against the regenerated copies.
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
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        if ! cmp -s "$doc_path" "$STAGE/$doc_path"; then
            diff -u --label "$doc_path" --label "$doc_path (regenerated)" \
                "$doc_path" "$STAGE/$doc_path" || true
            drift=1
        fi
    done
    if [ "$drift" -eq 1 ]; then
        die "$STATS_JSON or a marked Markdown block is out of date; run scripts/gen-stats.sh"
    fi
    printf 'up to date: %s (%d marked Markdown file(s) checked)\n' \
        "$STATS_JSON" "${#marked_docs[@]}"
fi
