#!/usr/bin/env bash
#
# update-comparison-baseline.sh - refresh the recorded upstream tree metrics
# from a local Git commit, optionally replacing startup/RSS and matched
# 100-string redaction captures and optionally recounting the recorded
# security-hardening commit count. No network access or wall-clock reads.
#
# With no optional capture or recount arguments, every benchmark field and
# the two Rust-specific hardening fields are preserved exactly.
#
# Usage:
#   scripts/update-comparison-baseline.sh [UPSTREAM_REF]
#       [--bench-json PATH] [--benchmark-upstream-sha SHA]
#       [--redact-json PATH] [--warmup N]
#       [--recount-security-commits | --security-commits-ref REF]
#
# UPSTREAM_REF defaults to SYNC_STATE.toml commit_sha. The ref must already
# exist in this repository's object database; this script never fetches it.
#
# security_hardening_commits is preserved unless a recount is requested.
# A recount lists the non-merge commits of "BASE..HEAD" with
# "git rev-list --no-merges" and counts those whose commit subject matches
# SECURITY_SUBJECT below, case-insensitively. --recount-security-commits
# uses UPSTREAM_REF as BASE; --security-commits-ref uses the local commit
# REF as BASE. The result depends only on BASE and the local history
# reachable from HEAD.

set -euo pipefail
export LC_ALL=C

PROGRAM="update-comparison-baseline.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE="docs/generated/upstream-baseline.json"
UPSTREAM_REF=""
BENCH_JSON=""
REDACT_JSON=""
WARMUP=""
BENCHMARK_UPSTREAM_SHA=""
RECOUNT_SECURITY_COMMITS=0
SECURITY_COMMITS_REF=""

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    local status="${1:-2}"
    cat >&2 <<USAGE
usage: scripts/${PROGRAM} [UPSTREAM_REF] [--bench-json PATH]
                          [--benchmark-upstream-sha SHA]
                          [--redact-json PATH] [--warmup N]

  UPSTREAM_REF       local upstream commit (default: SYNC_STATE.toml commit_sha)
  --bench-json PATH  anonymized benchmarks/bench_hermes.sh --output-json result
                     with one comparison labelled upstream-python
  --benchmark-upstream-sha SHA
                     upstream commit measured by --bench-json (default: UPSTREAM_REF)
  --redact-json PATH JSON object with schema_version 1 and positive numeric keys
                     rust_redact_100_median_ms/upstream_redact_100_median_ms
  --warmup N         recorded warm-up count when replacing --bench-json data
                     (default: preserve the existing baseline value)
  --recount-security-commits
                     recount security_hardening_commits from the non-merge
                     commits in UPSTREAM_REF..HEAD whose subject matches
                     the documented security-hardening expression
  --security-commits-ref REF
                     recount security_hardening_commits the same way with
                     the local commit REF as the range base instead of
                     UPSTREAM_REF
USAGE
    exit "$status"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --bench-json)
            [ "$#" -ge 2 ] || die "--bench-json requires a path"
            BENCH_JSON="$2"
            shift 2
            ;;
        --benchmark-upstream-sha)
            [ "$#" -ge 2 ] || die "--benchmark-upstream-sha requires a SHA"
            BENCHMARK_UPSTREAM_SHA="$2"
            shift 2
            ;;
        --redact-json)
            [ "$#" -ge 2 ] || die "--redact-json requires a path"
            REDACT_JSON="$2"
            shift 2
            ;;
        --warmup)
            [ "$#" -ge 2 ] || die "--warmup requires a count"
            WARMUP="$2"
            shift 2
            ;;
        --recount-security-commits)
            [ "$RECOUNT_SECURITY_COMMITS" -eq 0 ] \
                || die "--recount-security-commits may be supplied only once"
            RECOUNT_SECURITY_COMMITS=1
            shift
            ;;
        --security-commits-ref)
            [ "$#" -ge 2 ] || die "--security-commits-ref requires a ref"
            [ -z "$SECURITY_COMMITS_REF" ] \
                || die "only one --security-commits-ref may be supplied"
            SECURITY_COMMITS_REF="$2"
            shift 2
            ;;
        -h|--help)
            usage 0
            ;;
        -*)
            die "unknown option: $1"
            ;;
        *)
            [ -z "$UPSTREAM_REF" ] || die "only one UPSTREAM_REF may be supplied"
            UPSTREAM_REF="$1"
            shift
            ;;
    esac
done

cd "$REPO_ROOT" || die "cannot enter the repository root"
command -v git >/dev/null 2>&1 || die "git is required"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
[ -f "$BASELINE" ] || die "$BASELINE is missing"
[ -f SYNC_STATE.toml ] || die "SYNC_STATE.toml is missing"
if [ -n "$BENCH_JSON" ]; then
    [ -f "$BENCH_JSON" ] || die "benchmark JSON not found: $BENCH_JSON"
fi
if [ -n "$REDACT_JSON" ]; then
    [ -f "$REDACT_JSON" ] || die "redaction JSON not found: $REDACT_JSON"
fi
if [ -n "$WARMUP" ]; then
    case "$WARMUP" in
        ''|*[!0-9]*) die "--warmup must be a non-negative integer" ;;
    esac
fi
if [ -n "$BENCHMARK_UPSTREAM_SHA" ]; then
    [ -n "$BENCH_JSON" ] || die "--benchmark-upstream-sha requires --bench-json"
    [[ "$BENCHMARK_UPSTREAM_SHA" =~ ^[0-9a-f]{40}$ ]] \
        || die "--benchmark-upstream-sha must be a lowercase 40-hex SHA"
fi
if [ "$RECOUNT_SECURITY_COMMITS" -eq 1 ] && [ -n "$SECURITY_COMMITS_REF" ]; then
    die "pass either --recount-security-commits or --security-commits-ref, not both"
fi

SYNC_REPO="$(sed -n 's/^upstream_repo = "\([^"]*\)"$/\1/p' SYNC_STATE.toml)"
SYNC_SHA="$(sed -n 's/^commit_sha = "\([^"]*\)"$/\1/p' SYNC_STATE.toml)"
[[ "$SYNC_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] \
    || die "SYNC_STATE.toml must contain one valid upstream_repo"
[[ "$SYNC_SHA" =~ ^[0-9a-f]{40}$ ]] \
    || die "SYNC_STATE.toml must contain one 40-hex commit_sha"
[ "$(printf '%s\n' "$SYNC_REPO" | wc -l)" -eq 1 ] \
    || die "SYNC_STATE.toml must contain exactly one upstream_repo"
[ "$(printf '%s\n' "$SYNC_SHA" | wc -l)" -eq 1 ] \
    || die "SYNC_STATE.toml must contain exactly one commit_sha"
if [ -z "$UPSTREAM_REF" ]; then
    UPSTREAM_REF="$SYNC_SHA"
fi

RESOLVED_SHA="$(git rev-parse --verify --end-of-options "${UPSTREAM_REF}^{commit}")" \
    || die "local upstream commit is unavailable: $UPSTREAM_REF"
[[ "$RESOLVED_SHA" =~ ^[0-9a-f]{40}$ ]] \
    || die "resolved upstream commit is not a 40-hex SHA"
# Either recount flag requests the recount; an explicit ref replaces
# UPSTREAM_REF as the range base.
SECURITY_BASE_SHA=""
if [ "$RECOUNT_SECURITY_COMMITS" -eq 1 ] || [ -n "$SECURITY_COMMITS_REF" ]; then
    if [ -z "$SECURITY_COMMITS_REF" ]; then
        SECURITY_BASE_SHA="$RESOLVED_SHA"
    else
        SECURITY_BASE_SHA="$(git rev-parse --verify --end-of-options "${SECURITY_COMMITS_REF}^{commit}")" \
            || die "local security-commits base is unavailable: $SECURITY_COMMITS_REF"
        [[ "$SECURITY_BASE_SHA" =~ ^[0-9a-f]{40}$ ]] \
            || die "resolved security-commits base is not a 40-hex SHA"
    fi
fi
if [ -n "$BENCH_JSON" ] && [ -z "$WARMUP" ]; then
    printf '%s: notice: preserving recorded warmup; pass --warmup if it changed\n' \
        "$PROGRAM" >&2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/comparison-baseline.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

python3 - "$RESOLVED_SHA" "$SYNC_REPO" "$BASELINE" "$BENCH_JSON" \
    "$REDACT_JSON" "$WARMUP" "$BENCHMARK_UPSTREAM_SHA" \
    "$SECURITY_BASE_SHA" "$WORK/upstream-baseline.json" <<'PY_BASELINE'
import json
import math
import re
import subprocess
import sys

(
    resolved_sha, sync_repo, baseline_path, bench_path, redact_path, warmup,
    benchmark_upstream_sha, security_base_sha, output_path,
) = sys.argv[1:]

# Substring match against a commit subject, case-insensitively. The same
# expression is documented in docs/BENCHMARKS.md; change both together.
SECURITY_SUBJECT = re.compile(
    r"security|harden|ssrf|redact|forbid|symlink|travers|sandbox|inject|csrf|hmac"
    r"|auth|fail-closed|confin|secret|audit|bypass|escape|spoof|smuggl|tamper"
    r"|poison|privilege|allowlist|blocklist|csp|xss|toctou|replay|nonce"
    r"|constant-time|zeroiz|untrusted|owner|pin|guard",
    re.IGNORECASE,
)


def fail(message):
    raise SystemExit(f"update-comparison-baseline.sh: error: {message}")


def load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        fail(f"cannot read valid JSON from {path}: {error}")


def is_int(value):
    return type(value) is int


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def line_count(data):
    if not data or b"\0" in data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def git_bytes(*args, stdin=None):
    completed = subprocess.run(
        ["git", *args], input=stdin,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip().splitlines()
        suffix = f": {detail[0]}" if detail else ""
        fail(f"git {' '.join(args)} failed{suffix}")
    return completed.stdout


baseline = load_json(baseline_path)
if not isinstance(baseline, dict) or baseline.get("upstream_repo") != sync_repo:
    fail(f"{baseline_path} is not an object for {sync_repo}")

listing = git_bytes("ls-tree", "-r", "-z", "--long", resolved_sha)
entries = []
seen = set()
for record in listing.split(b"\0"):
    if not record:
        continue
    try:
        metadata, path = record.split(b"\t", 1)
        mode, object_type, object_sha, size = metadata.split()
    except ValueError:
        fail("git ls-tree returned a malformed record")
    if object_type != b"blob":
        continue
    if path in seen:
        fail("git ls-tree returned a duplicate path")
    seen.add(path)
    if not re.fullmatch(rb"[0-9a-f]{40}", object_sha) or not size.isdigit():
        fail("git ls-tree returned a malformed blob identity or size")
    entries.append((object_sha.decode("ascii"), int(size), path))
if not entries:
    fail("the upstream commit contains no blobs")

source_suffixes = {
    "bash", "c", "cc", "cjs", "cpp", "cs", "css", "cxx", "fish", "go",
    "h", "hpp", "html", "java", "js", "json", "jsonl", "jsx", "kt",
    "kts", "lua", "m", "mjs", "mm", "php", "pl", "pm", "py", "r", "rb",
    "rs", "scala", "scss", "sh", "sql", "svelte", "swift", "toml", "ts",
    "tsx", "vue", "yaml", "yml", "zsh",
}
tracked_lines = code_lines = tracked_bytes = runtime_py_files = forbid_crates = 0
reader = subprocess.Popen(
    ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
)
try:
    for object_sha, expected_size, path in entries:
        reader.stdin.write(object_sha.encode("ascii") + b"\n")
        reader.stdin.flush()
        header = reader.stdout.readline().rstrip(b"\n").split(b" ")
        if len(header) != 3 or header[1] != b"blob":
            fail("git cat-file returned a malformed response")
        if header[0].decode("ascii", "strict") != object_sha or not header[2].isdigit():
            fail("git cat-file returned an unexpected blob")
        size = int(header[2])
        if size != expected_size:
            fail("blob size changed while reading the pinned upstream tree")
        data = reader.stdout.read(size)
        terminator = reader.stdout.read(1)
        if len(data) != size or terminator != b"\n":
            fail("truncated git cat-file response")
        tracked_bytes += size
        lines = line_count(data)
        tracked_lines += lines
        suffix = path.rsplit(b".", 1)[-1].decode("ascii", "ignore").lower() if b"." in path else ""
        if suffix in source_suffixes:
            code_lines += lines
        if suffix == "py":
            runtime_py_files += 1
        if (
            re.fullmatch(rb"crates/[^/]+/src/lib\.rs", path) or path == b"src/main.rs"
        ) and b"#![forbid(unsafe_code)]" in data:
            forbid_crates += 1
finally:
    if reader.stdin:
        reader.stdin.close()
    if reader.stdout:
        reader.stdout.close()
    status = reader.wait()
if status != 0:
    fail(f"git cat-file exited with status {status}")

baseline.update(
    upstream_sha=resolved_sha,
    upstream_tracked_lines=tracked_lines,
    upstream_code_lines=code_lines,
    upstream_tracked_files=len(entries),
    upstream_tracked_bytes=tracked_bytes,
    upstream_runtime_py_files=runtime_py_files,
    upstream_forbid_unsafe_crates=forbid_crates,
)

if security_base_sha:
    # The documented formula: list the non-merge commits of BASE..HEAD with
    # "git rev-list --no-merges", then match each listed subject. Subjects
    # are read back for exactly the listed commits, in one batch, without
    # walking history a second time. A subject is always a single line.
    listed = git_bytes("rev-list", "--no-merges", f"{security_base_sha}..HEAD")
    commits = listed.split()
    if any(re.fullmatch(rb"[0-9a-f]{40}", commit) is None for commit in commits):
        fail("git rev-list returned a malformed commit identity")
    subjects = []
    if commits:
        subjects = git_bytes(
            "log", "--no-walk=unsorted", "--no-color", "--format=%s", "--stdin",
            stdin=listed,
        ).split(b"\n")
        if subjects[-1] == b"":
            subjects.pop()
        if len(subjects) != len(commits):
            fail("git log returned fewer or more subjects than git rev-list listed commits")
    baseline["security_hardening_commits"] = sum(
        1 for subject in subjects
        if SECURITY_SUBJECT.search(subject.decode("utf-8", "replace"))
    )
    print(
        f"update-comparison-baseline.sh: notice: security_hardening_commits="
        f"{baseline['security_hardening_commits']} of {len(commits)} non-merge commits in "
        f"{security_base_sha}..HEAD match the security-hardening subject expression",
        file=sys.stderr,
    )

benchmark = baseline.get("benchmark")
if not isinstance(benchmark, dict):
    fail("the existing baseline has no benchmark object to preserve")
else:
    benchmark = dict(benchmark)

if bench_path:
    document = load_json(bench_path)
    if not isinstance(document, dict) or set(document) != {
        "schema_version", "environment", "primary", "comparisons"
    } or not is_int(document.get("schema_version")) or document.get("schema_version") != 1:
        fail("benchmark JSON must be an anonymized schema_version 1 capture")
    environment = document.get("environment")
    primary = document.get("primary")
    comparisons = document.get("comparisons")
    if (
        not isinstance(environment, dict)
        or set(environment) != {"os", "arch", "cpu_count", "git_sha"}
        or not isinstance(primary, list)
        or len(primary) != 1
        or not isinstance(primary[0], dict)
    ):
        fail("benchmark JSON has an invalid anonymous environment or primary target")
    if not isinstance(comparisons, list):
        fail("benchmark JSON comparisons must be an array")
    upstream = [item for item in comparisons if isinstance(item, dict) and item.get("label") == "upstream-python"]
    if len(upstream) != 1:
        fail("benchmark JSON must contain exactly one upstream-python comparison")
    rust = primary[0]
    upstream = upstream[0]
    result_keys = {
        "label", "version", "runs", "startup_median_ms", "startup_min_ms",
        "startup_max_ms", "peak_rss_kib",
    }
    if set(rust) != result_keys | {"binary_bytes"} or set(upstream) != result_keys:
        fail("benchmark JSON target fields do not match the anonymized schema")
    if rust.get("label") != "hermes" or rust.get("runs") != upstream.get("runs"):
        fail("benchmark JSON target labels or run counts are inconsistent")
    commit = environment.get("git_sha")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        fail("benchmark JSON must record a 40-hex environment.git_sha")
    for key in ("os", "arch"):
        if not isinstance(environment.get(key), str) or not environment[key]:
            fail(f"benchmark JSON environment.{key} must be a non-empty string")
    if not is_int(environment.get("cpu_count")) or environment["cpu_count"] < 1:
        fail("benchmark JSON environment.cpu_count must be positive")
    for target in (rust, upstream):
        for key in result_keys - {"label", "version"}:
            if not is_int(target[key]) and key == "runs":
                fail(f"benchmark JSON {key} must be an integer")
            if key != "runs" and key != "peak_rss_kib" and not is_number(target[key]):
                fail(f"benchmark JSON {key} must be positive")
        if not is_int(target["peak_rss_kib"]) or target["peak_rss_kib"] < 1:
            fail("benchmark JSON peak_rss_kib must be a positive integer")
    if not is_int(rust["binary_bytes"]) or rust["binary_bytes"] < 1:
        fail("benchmark JSON rust binary size must be a positive integer")
    if warmup:
        benchmark["warmup"] = int(warmup)
    if not is_int(benchmark.get("warmup")) or benchmark["warmup"] < 0:
        fail("the existing warmup must be non-negative or --warmup must be supplied")
    benchmark.update(
        measured_commit=commit,
        upstream_measured_sha=benchmark_upstream_sha or resolved_sha,
        os=environment["os"],
        arch=environment["arch"],
        cpu_count=environment["cpu_count"],
        runs=rust["runs"],
        rust_binary_bytes=rust["binary_bytes"],
        rust_startup_median_ms=rust["startup_median_ms"],
        rust_startup_min_ms=rust["startup_min_ms"],
        rust_startup_max_ms=rust["startup_max_ms"],
        rust_peak_rss_kib=rust["peak_rss_kib"],
        upstream_startup_median_ms=upstream["startup_median_ms"],
        upstream_startup_min_ms=upstream["startup_min_ms"],
        upstream_startup_max_ms=upstream["startup_max_ms"],
        upstream_peak_rss_kib=upstream["peak_rss_kib"],
    )
elif warmup:
    fail("--warmup requires --bench-json")

if redact_path:
    document = load_json(redact_path)
    required = {
        "schema_version", "rust_redact_100_median_ms",
        "upstream_redact_100_median_ms",
    }
    if not isinstance(document, dict) or set(document) != required:
        fail("redaction JSON must contain exactly its schema and two median fields")
    if document["schema_version"] != 1 or any(
        not is_number(document[key]) for key in required - {"schema_version"}
    ):
        fail("redaction JSON schema or median values are invalid")
    benchmark.update(
        rust_redact_100_median_ms=document["rust_redact_100_median_ms"],
        upstream_redact_100_median_ms=document["upstream_redact_100_median_ms"],
    )
baseline["benchmark"] = benchmark

expected_root = {
    "schema_version", "upstream_repo", "upstream_sha", "upstream_tracked_lines",
    "upstream_code_lines", "upstream_tracked_files", "upstream_tracked_bytes",
    "upstream_runtime_py_files", "upstream_forbid_unsafe_crates",
    "security_hardening_commits", "supply_chain_gates", "benchmark",
}
expected_benchmark = {
    "measured_commit", "upstream_measured_sha", "os", "arch", "cpu_count",
    "runs", "warmup", "rust_binary_bytes", "rust_startup_median_ms",
    "rust_startup_min_ms", "rust_startup_max_ms", "rust_peak_rss_kib",
    "upstream_startup_median_ms", "upstream_startup_min_ms",
    "upstream_startup_max_ms", "upstream_peak_rss_kib",
    "rust_redact_100_median_ms", "upstream_redact_100_median_ms",
}
if set(baseline) != expected_root or set(benchmark) != expected_benchmark:
    fail("the resulting baseline schema is incomplete or contains unknown fields")
if not is_int(baseline["schema_version"]) or baseline["schema_version"] != 1:
    fail("the resulting baseline schema_version must be the integer 1")
if baseline["upstream_sha"] != resolved_sha:
    fail("the resulting baseline identity is invalid")
for key in expected_root - {"schema_version", "upstream_repo", "upstream_sha", "benchmark"}:
    if not is_int(baseline[key]) or baseline[key] < 0:
        fail(f"the resulting {key} must be a non-negative integer")
for key in (
    "upstream_tracked_lines", "upstream_code_lines", "upstream_tracked_files",
    "upstream_tracked_bytes", "upstream_runtime_py_files",
):
    if baseline[key] < 1:
        fail(f"the resulting {key} must be positive")
if baseline["upstream_code_lines"] > baseline["upstream_tracked_lines"]:
    fail("upstream code lines cannot exceed tracked text lines")
for key in ("cpu_count", "runs", "warmup", "rust_binary_bytes", "rust_peak_rss_kib", "upstream_peak_rss_kib"):
    if not is_int(benchmark[key]) or benchmark[key] < 0:
        fail(f"the resulting benchmark.{key} must be a non-negative integer")
for key in ("cpu_count", "runs", "rust_binary_bytes", "rust_peak_rss_kib", "upstream_peak_rss_kib"):
    if benchmark[key] < 1:
        fail(f"the resulting benchmark.{key} must be positive")
for key in expected_benchmark - {
    "measured_commit", "upstream_measured_sha", "os", "arch", "cpu_count", "runs", "warmup",
    "rust_binary_bytes", "rust_peak_rss_kib", "upstream_peak_rss_kib",
}:
    if not is_number(benchmark[key]):
        fail(f"the resulting benchmark.{key} must be positive")
for key in ("os", "arch"):
    if not isinstance(benchmark[key], str) or not re.fullmatch(r"[A-Za-z0-9._:/+-]+", benchmark[key]):
        fail(f"the resulting benchmark.{key} must be a plain anonymous string")
for key in ("measured_commit", "upstream_measured_sha"):
    if not isinstance(benchmark[key], str) or not re.fullmatch(r"[0-9a-f]{40}", benchmark[key]):
        fail(f"the resulting benchmark.{key} is invalid")
for prefix in ("rust", "upstream"):
    if not (
        benchmark[f"{prefix}_startup_min_ms"]
        <= benchmark[f"{prefix}_startup_median_ms"]
        <= benchmark[f"{prefix}_startup_max_ms"]
    ):
        fail(f"the resulting {prefix} startup min/median/max ordering is invalid")

ordered_root = [
    "schema_version", "upstream_repo", "upstream_sha", "upstream_tracked_lines",
    "upstream_code_lines", "upstream_tracked_files", "upstream_tracked_bytes",
    "upstream_runtime_py_files", "upstream_forbid_unsafe_crates",
    "security_hardening_commits", "supply_chain_gates", "benchmark",
]
ordered_benchmark = [
    "measured_commit", "upstream_measured_sha", "os", "arch", "cpu_count",
    "runs", "warmup", "rust_binary_bytes", "rust_startup_median_ms",
    "rust_startup_min_ms", "rust_startup_max_ms", "rust_peak_rss_kib",
    "upstream_startup_median_ms", "upstream_startup_min_ms",
    "upstream_startup_max_ms", "upstream_peak_rss_kib",
    "rust_redact_100_median_ms", "upstream_redact_100_median_ms",
]
output = {key: baseline[key] for key in ordered_root}
output["benchmark"] = {key: benchmark[key] for key in ordered_benchmark}
with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
    json.dump(output, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
PY_BASELINE

cat "$WORK/upstream-baseline.json" >"$BASELINE"
printf 'updated: %s (upstream %s)\n' "$BASELINE" "$RESOLVED_SHA"
