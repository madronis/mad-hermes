#!/usr/bin/env bash
#
# update-upstream-changelog.sh - regenerate UPSTREAM_CHANGELOG.md from git
# history and SYNC_STATE.
#
# Emits a markdown table mapping every upstream pull request referenced by
# a commit on this branch (plus the SYNC_STATE baseline commit) to the
# branch commit that ported or accounted for it:
#
#   | Upstream PR / Commit | Rust Port Commit | Summary |
#
# Determinism: the same repository state always produces byte-identical
# output (LC_ALL=C, no timestamps, no network access). Upstream pull
# request references are resolved only against commits reachable from the
# SYNC_STATE merge-base, so references that do not correspond to an
# upstream pull request are ignored.
#
# Usage:
#   scripts/update-upstream-changelog.sh            print to stdout
#   scripts/update-upstream-changelog.sh --write    update UPSTREAM_CHANGELOG.md
#   scripts/update-upstream-changelog.sh --check    exit 1 on drift

set -euo pipefail
export LC_ALL=C

PROGRAM="update-upstream-changelog.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHANGELOG="${REPO_ROOT}/UPSTREAM_CHANGELOG.md"
MODE="print"

usage() {
    cat >&2 <<USAGE
usage: ${PROGRAM} [--write|--check]

  (no flag)  print the regenerated changelog to stdout
  --write    regenerate ${CHANGELOG}
  --check    exit non-zero if ${CHANGELOG} is out of date
USAGE
    exit 2
}

case "${1:-}" in
    "") MODE="print" ;;
    --write) MODE="write" ;;
    --check) MODE="check" ;;
    -h|--help) usage ;;
    *) echo "${PROGRAM}: unknown argument: ${1}" >&2; usage ;;
esac

TAB="$(printf '\t')"

# --- Parse SYNC_STATE: "<name> <owner/repo> <40-hex merge-base> ..." ------

UPSTREAM_REPO="$(awk -v FS=' ' '$1 == "hermes" && $2 ~ /\// { print $2; exit }' "${REPO_ROOT}/SYNC_STATE" || true)"
BASE_COMMIT="$(awk -v FS=' ' '$1 == "hermes" { print $3; exit }' "${REPO_ROOT}/SYNC_STATE" || true)"
if [ -z "$UPSTREAM_REPO" ] || ! [[ "$BASE_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "${PROGRAM}: SYNC_STATE does not record a 40-hex upstream merge-base" >&2
    exit 1
fi
BASE_SHORT="${BASE_COMMIT:0:12}"
BASE_PREFIX="${BASE_COMMIT:0:10}"
# Leading path segment of the upstream repository reference. Rendered
# subjects replace it with a neutral prefix, so the upstream
# organization name never appears in the generated changelog.
UPSTREAM_ORG="${UPSTREAM_REPO%%/*}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/upstream-changelog.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

# --- Pass 1: index upstream commits by pull-request number ----------------
# Matches squash-merge subjects ("... (#172747)") and merge commits
# ("Merge pull request #172218 from ..."). The newest commit wins per PR.

git -C "$REPO_ROOT" log --format='%H %s' "$BASE_COMMIT" | awk '
    {
        sha = substr($0, 1, 40)
        subject = substr($0, 42)
        pr = ""
        if (subject ~ /^Merge pull request #[0-9]+ from /) {
            split(subject, parts, " ")
            token = parts[4]
            sub(/^#/, "", token)
            if (token ~ /^[0-9]+$/) pr = token
        } else if (match(subject, /\(#[0-9]+\)$/)) {
            inner = substr(subject, RSTART + 2, RLENGTH - 3)
            if (inner ~ /^[0-9]+$/) pr = inner
        }
        if (pr != "" && !(pr in seen)) {
            seen[pr] = 1
            print pr "\t" sha "\t" subject
        }
    }
' > "$WORK/upstream-index.tsv"

# --- Pass 2: collect PR references from branch commits --------------------
# meta:      <seq> <sha> <subject>              (one line per branch commit)
# pairs:     <seq> <sha> <pr>                   (one line per commit+PR)
# base-hits: <seq> <sha> <subject>              (commits naming the baseline)

git -C "$REPO_ROOT" log --format='@@COMMIT@@%H%n%B' HEAD --not "$BASE_COMMIT" | \
    awk -v base_prefix="$BASE_PREFIX" \
        -v metafile="$WORK/meta.tsv" \
        -v pairsfile="$WORK/port-pairs.tsv" \
        -v basefile="$WORK/base-hits.tsv" '
        function flush() {
            if (sha == "") return
            print seq "\t" sha "\t" subject > metafile
            for (i = 1; i <= count; i++)
                print seq "\t" sha "\t" prs[i] > pairsfile
            if (mentions_base)
                print seq "\t" sha "\t" subject > basefile
            seq++
            count = 0
            mentions_base = 0
            sha = ""
        }
        /^@@COMMIT@@/ {
            flush()
            sha = substr($0, 11)
            if (length(sha) != 40 || sha !~ /^[0-9a-f]+$/) {
                printf "malformed commit marker\n" > "/dev/stderr"
                exit 1
            }
            started = 0
            next
        }
        {
            if (sha == "") next
            line = $0
            if (!started && line != "") {
                subject = line
                started = 1
            }
            if (index(line, base_prefix) > 0)
                mentions_base = 1
            tail = line
            while (match(tail, /#[0-9]+/)) {
                token = substr(tail, RSTART + 1, RLENGTH - 1)
                before = (RSTART > 1) ? substr(tail, RSTART - 1, 1) : " "
                after = substr(tail, RSTART + RLENGTH, 1)
                prefix = substr(tail, 1, RSTART - 1)
                sub(/[[:space:]]+$/, "", prefix)
                # Skip numbers that name something other than a pull
                # request (CodeQL alerts, CVE/GHSA ids, issue numbers).
                qualifier = (prefix ~ /[\/().,;:]$/) ? substr(prefix, 1, length(prefix) - 1) : prefix
                lowered = tolower(qualifier)
                if (before !~ /[0-9A-Za-z_]/ && after !~ /[0-9A-Za-z_]/ \
                    && lowered !~ /(codeql|cve|ghsa|issues?)$/) {
                    known = 0
                    for (i = 1; i <= count; i++)
                        if (prs[i] == token) known = 1
                    if (!known) prs[++count] = token
                }
                tail = substr(tail, RSTART + RLENGTH)
            }
        }
        BEGIN { seq = 1; count = 0; mentions_base = 0 }
        END { flush() }
    '

# --- Resolve references against the upstream index ------------------------

awk -F'\t' '
    NR == FNR { upstream[$1] = $2 "\t" $3; next }
    {
        if (!($3 in upstream)) next
        split(upstream[$3], up, "\t")
        print $1 "\t" $2 "\t" $3 "\t" up[1] "\t" up[2]
    }
' "$WORK/upstream-index.tsv" "$WORK/port-pairs.tsv" | \
    sort -t"$TAB" -k1,1n -k3,3n > "$WORK/resolved.tsv"

# --- Locate the branch commit that merged the baseline --------------------
# Sync merge subjects abbreviate the upstream commit, so match on the
# 10-character prefix of the merge-base.

BASELINE_PORT=""
BASELINE_SUBJECT=""
while IFS="$TAB" read -r _seq _sha subject; do
    case "$subject" in
        "chore(sync): merge upstream ${BASE_PREFIX}"*)
            BASELINE_PORT="$_sha"
            BASELINE_SUBJECT="$subject"
            break
            ;;
    esac
done < "$WORK/base-hits.tsv"
if [ -z "$BASELINE_PORT" ] && [ -s "$WORK/base-hits.tsv" ]; then
    # Fall back to the earliest branch commit referencing the baseline.
    BASELINE_PORT="$(tail -n 1 "$WORK/base-hits.tsv" | cut -f2)"
    BASELINE_SUBJECT="$(tail -n 1 "$WORK/base-hits.tsv" | cut -f3)"
fi

# --- Render ----------------------------------------------------------------

render() {
    cat <<HEADER
# Upstream changelog

Upstream pull requests and the pinned baseline, mapped to the commits on
this branch that ported or accounted for them. Rows are ordered newest
port first; the upstream side is limited to commits reachable from the
\`SYNC_STATE\` merge-base.

- Upstream: the upstream Hermes repository
- Baseline merge-base (\`SYNC_STATE\`): \`${BASE_COMMIT}\`
- Regenerate with \`scripts/update-upstream-changelog.sh --write\`
  (or use \`--check\` to fail on drift).

| Upstream PR / Commit | Rust Port Commit | Summary |
|---|---|---|
HEADER
    if [ -n "$BASELINE_PORT" ]; then
        printf '| `%s` (baseline per `SYNC_STATE`) | `%s` | %s |\n' \
            "$BASE_SHORT" "${BASELINE_PORT:0:12}" \
            "$(printf '%s' "$BASELINE_SUBJECT" | tr '\n' ' ' | sed -e 's/|/\\|/g' -e "s|${UPSTREAM_ORG}/|upstream/|g")"
    fi
    awk -F'\t' -v org_prefix="${UPSTREAM_ORG}/" '
        NR == FNR { subject[$2] = $3; next }
        {
            port = $2; pr = $3; upsha = $4; upsubject = $5
            portsubject = (port in subject) ? subject[port] : ""
            gsub(/\|/, "\\|", upsubject)
            gsub(/\|/, "\\|", portsubject)
            gsub(org_prefix, "upstream/", upsubject)
            gsub(org_prefix, "upstream/", portsubject)
            printf "| `#%s` `%s` %s | `%s` | %s |\n", pr, substr(upsha, 1, 12), upsubject, substr(port, 1, 12), portsubject
        }
    ' "$WORK/meta.tsv" "$WORK/resolved.tsv"
}

case "$MODE" in
    print)
        render
        ;;
    write)
        render > "$WORK/UPSTREAM_CHANGELOG.md"
        if [ -f "$CHANGELOG" ] && cmp -s "$CHANGELOG" "$WORK/UPSTREAM_CHANGELOG.md"; then
            echo "${PROGRAM}: ${CHANGELOG} is already up to date"
        else
            mv "$WORK/UPSTREAM_CHANGELOG.md" "$CHANGELOG"
            echo "${PROGRAM}: rewrote ${CHANGELOG}"
        fi
        ;;
    check)
        render > "$WORK/UPSTREAM_CHANGELOG.md"
        if [ ! -f "$CHANGELOG" ]; then
            echo "${PROGRAM}: ${CHANGELOG} does not exist; run --write" >&2
            exit 1
        fi
        if ! cmp -s "$CHANGELOG" "$WORK/UPSTREAM_CHANGELOG.md"; then
            echo "${PROGRAM}: ${CHANGELOG} is out of date; run --write" >&2
            exit 1
        fi
        echo "${PROGRAM}: ${CHANGELOG} is up to date"
        ;;
esac
