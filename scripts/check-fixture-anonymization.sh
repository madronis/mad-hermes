#!/usr/bin/env bash
# check-fixture-anonymization.sh - fail-closed hygiene gate for golden fixtures.
#
# Scans tests/parity/*.json (and tests/fixtures/ recursively when present)
# for content that must never appear in checked-in fixtures:
#
#   - personal-looking email addresses outside the RFC 2606 reserved
#     domains (example.com, example.invalid, example.org, example.net,
#     and their subdomains);
#   - private key blocks;
#   - realistic live-service credential shapes (API tokens and cloud key
#     ids); short synthetic placeholders such as "sk-sample" or
#     "ghp_sample" do not match the realistic shapes;
#   - public IP addresses outside the reserved, private, link-local, and
#     RFC 5737 documentation ranges (the 1.2.3.4 quad is treated as a
#     documentation example: it appears in the updater semver fixture as a
#     four-component version input, not as an address);
#   - local machine home or checkout paths: /home/, /Users/, and
#     /workspace/ at the start of a path. Fixture-local sandboxes such as
#     /sandbox/home/ are allowed because /home/ there is a nested segment,
#     not the machine's home directory.
#
# Any match fails the check with file:line:match details and exit code 1.

set -euo pipefail

LC_ALL=C
export LC_ALL

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'USAGE'
check-fixture-anonymization.sh - verify golden fixtures contain no
personal data, private keys, live credential shapes, public addresses, or
local machine paths.

Usage:
  scripts/check-fixture-anonymization.sh [-h]

Scans tests/parity/*.json and tests/fixtures/ (when present).
USAGE
}

die() {
    printf 'check-fixture-anonymization.sh: %s\n' "$*" >&2
    exit 1
}

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'check-fixture-anonymization.sh: unknown argument: %s\n\n' "$arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

FIXTURES=()
shopt -s nullglob
for file in "$REPO_ROOT/tests/parity"/*.json; do
    FIXTURES+=("$file")
done
shopt -u nullglob

if [ -d "$REPO_ROOT/tests/fixtures" ]; then
    find "$REPO_ROOT/tests/fixtures" -type f -name '*.json' -print0 >"$WORK/extra.txt"
    while IFS= read -r -d '' file; do
        FIXTURES+=("$file")
    done <"$WORK/extra.txt"
else
    printf 'note: tests/fixtures/ is not present; scanning tests/parity/ only\n'
fi

[ "${#FIXTURES[@]}" -gt 0 ] || die "no JSON fixtures found under tests/parity/"

VIOLATIONS="$WORK/violations.txt"
: >"$VIOLATIONS"

check_regex() {
    # check_regex <regex> - fail closed on an unparsable regular expression.
    local status
    printf 'x\n' | grep -Eo -- "$1" >/dev/null 2>&1 && status=0 || status=$?
    if [ "$status" -ge 2 ]; then
        die "invalid regular expression: $1"
    fi
}

collect() {
    # collect <output-file> <regex> [post-filter-regex]
    # Print "file:line:match" hits for the regex, minus post-filter matches.
    local out="$1" regex="$2" post="$3"
    : >"$WORK/raw-hits.txt"
    grep -HnoE -- "$regex" "${FIXTURES[@]}" >"$WORK/raw-hits.txt" 2>/dev/null || true
    if [ -n "$post" ]; then
        grep -vE -- "$post" "$WORK/raw-hits.txt" >"$out" 2>/dev/null || true
    else
        mv "$WORK/raw-hits.txt" "$out"
    fi
}

report_hits() {
    # report_hits <hits-file> <label>
    local file="$1" label="$2"
    while IFS= read -r hit; do
        [ -n "$hit" ] || continue
        printf '%s: %s\n' "$label" "$hit" >>"$VIOLATIONS"
    done <"$file"
}

is_safe_ip() {
    # is_safe_ip <dotted-quad> - succeed when the address is reserved,
    # private, link-local, documentation, or an explicit example quad.
    local ip="$1"
    local a b
    a="${ip%%.*}"
    b="${ip#*.}"
    b="${b%%.*}"
    case "$ip" in
        0.0.0.0|255.255.255.255|1.2.3.4)
            return 0
            ;;
        127.*|10.*|192.168.*|169.254.*)
            return 0
            ;;
        192.0.2.*|198.51.100.*|203.0.113.*)
            # RFC 5737 documentation blocks.
            return 0
            ;;
    esac
    case "$b" in
        ''|*[!0-9]*)
            return 1
            ;;
    esac
    if [ "$a" = "172" ] && [ "$b" -ge 16 ] && [ "$b" -le 31 ]; then
        return 0
    fi
    return 1
}

# --- Rule 1: personal-looking email addresses -------------------------------

EMAIL_RE='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
SAFE_EMAIL_RE='@([A-Za-z0-9-]+\.)*example\.(com|invalid|org|net)$'
check_regex "$EMAIL_RE"
check_regex "$SAFE_EMAIL_RE"
collect "$WORK/email-hits.txt" "$EMAIL_RE" "$SAFE_EMAIL_RE"
report_hits "$WORK/email-hits.txt" "personal-looking email outside RFC 2606 reserved domains"

# --- Rule 2: private key blocks ----------------------------------------------

KEY_RE='BEGIN[ A-Za-z0-9]*PRIVATE KEY'
check_regex "$KEY_RE"
collect "$WORK/key-hits.txt" "$KEY_RE" ""
report_hits "$WORK/key-hits.txt" "private key block"

# --- Rule 3: realistic live-service credential shapes ------------------------

TOKEN_RE='\bsk-[A-Za-z0-9_-]{20,}|\bghp_[A-Za-z0-9]{30,}|\bgho_[A-Za-z0-9]{30,}|\bxoxb-[A-Za-z0-9-]{15,}|\bxapp-[A-Za-z0-9-]{15,}|\bAIza[0-9A-Za-z_-]{30,}|\bAKIA[0-9A-Z]{16,}'
check_regex "$TOKEN_RE"
collect "$WORK/token-hits.txt" "$TOKEN_RE" ""
report_hits "$WORK/token-hits.txt" "realistic live-service credential shape"

# --- Rule 4: non-documentation public IP addresses ---------------------------

IP_RE='\b([0-9]{1,3}\.){3}[0-9]{1,3}\b'
check_regex "$IP_RE"
collect "$WORK/ip-hits.txt" "$IP_RE" ""
while IFS= read -r hit; do
    [ -n "$hit" ] || continue
    if ! is_safe_ip "${hit##*:}"; then
        printf '%s: %s\n' "non-documentation public IP address" "$hit" >>"$VIOLATIONS"
    fi
done <"$WORK/ip-hits.txt"

# --- Rule 5: local machine paths ---------------------------------------------
# A /home/, /Users/, or /workspace/ segment counts as a machine path only
# when it starts a path: the character before its slash must not be a path
# segment character, so /sandbox/home/ stays allowed while "/home/user",
# file:///home/user, and /Users/name are flagged.

awk '
    {
        line = $0
        while (match(line, /(home|Users|workspace)\//)) {
            prefix = substr(line, 1, RSTART - 1)
            if (substr(prefix, length(prefix), 1) == "/") {
                two_before = substr(prefix, length(prefix) - 1, 1)
                if (two_before !~ /[A-Za-z0-9_.~-]/) {
                    print FILENAME ":" FNR ":" substr(line, RSTART - 1, RLENGTH + 1)
                }
            }
            line = substr(line, RSTART + RLENGTH)
        }
    }
' "${FIXTURES[@]}" >"$WORK/path-hits.txt" || true
report_hits "$WORK/path-hits.txt" "local machine path"

# --- Verdict -----------------------------------------------------------------

if [ -s "$VIOLATIONS" ]; then
    printf 'fixture anonymization FAILED; %d violation(s):\n' \
        "$(wc -l <"$VIOLATIONS" | tr -d '[:space:]')" >&2
    cat "$VIOLATIONS" >&2
    exit 1
fi

printf 'OK: %d fixture file(s) checked; no personal emails, private keys, realistic credentials, non-documentation public IPs, or local machine paths found\n' \
    "${#FIXTURES[@]}"
