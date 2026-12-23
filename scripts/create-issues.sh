#!/usr/bin/env bash
# create-issues.sh - seed the GitHub tracker from docs/issues-draft/*.md.
#
# Draft format (one Markdown file per issue):
#
#   ---
#   title: Plain-text issue title on one line
#   labels:
#     - label-one
#     - label-two
#   ---
#
#   Issue body in Markdown starting on the next line. Avoid a bare `---`
#   horizontal rule in the body: the first two `---` lines delimit the
#   frontmatter.
#
# The default mode is --dry-run: drafts are validated and printed, and
# nothing is sent anywhere. Issues are created only with an explicit
# --apply, which additionally requires --repo <owner/repo>, the gh CLI,
# and an authenticated gh session. Labels are validated against
# .github/labels.yml in both modes.
#
# On --apply the script first lists existing issue titles
# (gh issue list --state all --limit 1000 --json title) and skips any draft
# whose title already exists, so repeated runs create zero duplicates.
#
# Usage:
#   scripts/create-issues.sh [--dry-run]
#   scripts/create-issues.sh --apply --repo <owner/repo>
#
# Options:
#   --dry-run           validate and print drafts (default)
#   --apply             create the issues with gh
#   --repo <owner/repo> target repository slug; required with --apply;
#                       rejected while it still contains a TODO(owner)
#                       placeholder
#   -h, --help          show this help and exit

set -euo pipefail

LC_ALL=C
export LC_ALL

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRAFT_DIR="$REPO_ROOT/docs/issues-draft"
LABELS_FILE="$REPO_ROOT/.github/labels.yml"

MODE="dry-run"
REPO=""

usage() {
    cat <<'USAGE'
create-issues.sh - seed the GitHub tracker from docs/issues-draft/*.md.

Usage:
  scripts/create-issues.sh [--dry-run]
  scripts/create-issues.sh --apply --repo <owner/repo>

Options:
  --dry-run           validate and print drafts without creating anything
                      (default)
  --apply             create the issues with the gh CLI
  --repo <owner/repo> target repository slug; required with --apply
  -h, --help          show this help and exit
USAGE
}

die() {
    printf 'create-issues.sh: %s\n' "$*" >&2
    exit 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)
            MODE="dry-run"
            ;;
        --apply)
            MODE="apply"
            ;;
        --repo)
            [ "$#" -ge 2 ] || die "--repo requires a value"
            REPO="$2"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'create-issues.sh: unknown argument: %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

[ -d "$DRAFT_DIR" ] || die "draft directory not found: docs/issues-draft"
[ -f "$LABELS_FILE" ] || die "label taxonomy not found: .github/labels.yml"

if [ -n "$REPO" ]; then
    REPO_LOWER="${REPO,,}"
    case "$REPO_LOWER" in
        *'todo(owner)'*)
            die "--repo still contains a TODO(owner) placeholder: ${REPO}"
            ;;
    esac
    if [[ ! "$REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
        die "--repo must look like <owner>/<repo>, got: ${REPO}"
    fi
fi

if [ "$MODE" = "apply" ]; then
    [ -n "$REPO" ] || die "--apply requires --repo <owner/repo>"
    command -v gh >/dev/null 2>&1 || die "--apply requires the gh CLI on PATH"
    gh auth status >/dev/null 2>&1 || die "gh is not authenticated; run 'gh auth login' first"
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

KNOWN_LABELS="$WORK/known-labels.txt"
EXISTING_TITLES="$WORK/existing-titles.txt"
FRONTMATTER="$WORK/frontmatter.txt"
BODY="$WORK/body.md"
LABELS="$WORK/labels.txt"

sed -n 's/^- name: "\(.*\)"$/\1/p' "$LABELS_FILE" >"$KNOWN_LABELS"
[ -s "$KNOWN_LABELS" ] || die "could not parse any labels from .github/labels.yml"

if [ "$MODE" = "apply" ]; then
    gh issue list --repo "$REPO" --state all --limit 1000 --json title --jq '.[].title' \
        >"$EXISTING_TITLES" || die "could not list existing issues for ${REPO}"
else
    : >"$EXISTING_TITLES"
fi

shopt -s nullglob
drafts=()
for file in "$DRAFT_DIR"/*.md; do
    drafts+=("$file")
done
shopt -u nullglob
[ "${#drafts[@]}" -gt 0 ] || die "no draft issue files found in docs/issues-draft"

created=0
skipped=0

for draft in "${drafts[@]}"; do
    rel="${draft#"$REPO_ROOT"/}"

    [ "$(head -n 1 "$draft")" = "---" ] || die "$rel: first line must be the frontmatter delimiter '---'"
    delimiters="$(grep -c '^---$' "$draft" || true)"
    [ "$delimiters" -ge 2 ] || die "$rel: frontmatter is not closed by a second '---' line"

    awk '/^---$/ { n++; next } n == 1 { print }' "$draft" >"$FRONTMATTER"
    awk 'BEGIN { n = 0 } n < 2 && /^---$/ { n++; next } n >= 2 { print }' "$draft" >"$BODY"

    title="$(sed -n 's/^title:[[:space:]]*//p' "$FRONTMATTER" | head -n 1)"
    title="${title#\"}"
    title="${title%\"}"
    [ -n "$title" ] || die "$rel: frontmatter has no non-empty 'title:' line"

    : >"$LABELS"
    in_labels=0
    while IFS= read -r fm_line; do
        if [ "$in_labels" -eq 0 ] && [[ "$fm_line" == labels:* ]]; then
            in_labels=1
            continue
        fi
        if [ "$in_labels" -eq 1 ]; then
            if [[ "$fm_line" =~ ^[[:space:]]*-[[:space:]]*(.+)$ ]]; then
                label="${BASH_REMATCH[1]}"
                label="${label#\"}"
                label="${label%\"}"
                printf '%s\n' "$label" >>"$LABELS"
            else
                break
            fi
        fi
    done <"$FRONTMATTER"

    while IFS= read -r label; do
        [ -n "$label" ] || continue
        grep -Fxq "$label" "$KNOWN_LABELS" \
            || die "$rel: label '${label}' is not defined in .github/labels.yml"
    done <"$LABELS"

    if grep -Fxq "$title" "$EXISTING_TITLES"; then
        if [ "$MODE" = "apply" ]; then
            printf 'skip (already exists): %s\n' "$title"
            skipped=$((skipped + 1))
            continue
        fi
        die "$rel: duplicate draft title: ${title}"
    fi
    printf '%s\n' "$title" >>"$EXISTING_TITLES"

    label_summary="$(awk 'NR > 1 { printf ", " } { printf "%s", $0 }' "$LABELS")"
    [ -n "$label_summary" ] || label_summary="(none)"
    body_bytes="$(wc -c <"$BODY" | tr -d '[:space:]')"

    if [ "$MODE" = "dry-run" ]; then
        printf '[dry-run] would create: %s\n' "$title"
        printf '            labels: %s\n' "$label_summary"
        printf '            body:   %s bytes (%s)\n' "$body_bytes" "$rel"
        continue
    fi

    gh_args=(--repo "$REPO" --title "$title" --body-file "$BODY")
    while IFS= read -r label; do
        [ -n "$label" ] || continue
        gh_args+=(--label "$label")
    done <"$LABELS"

    url="$(gh issue create "${gh_args[@]}")" \
        || die "gh failed to create the issue '${title}'"
    printf 'created: %s\n        %s\n' "$title" "$url"
    created=$((created + 1))
done

if [ "$MODE" = "dry-run" ]; then
    printf '[dry-run] %d draft(s) validated; no issues were created (pass --apply to create)\n' \
        "${#drafts[@]}"
else
    printf 'done: %d created, %d skipped (already present)\n' "$created" "$skipped"
fi
