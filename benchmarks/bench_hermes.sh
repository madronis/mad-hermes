#!/usr/bin/env bash
#
# bench_hermes.sh — reproducible local measurements for a hermes release binary.
#
# Measures, on the host running the script:
#   - binary size (bytes)
#   - cold startup time: wall time of `hermes --version`, median/min/max
#     over N measured runs after a warm-up run (process-cold, not
#     page-cache-cold)
#   - peak RSS: maximum resident set size across the measured runs
#
# Optional add-ons:
#   --with-tests   run `cargo test --workspace --locked` and report the
#                  workspace test pass rate
#   --pin-age       report the age of the upstream pin recorded in
#                  SYNC_STATE, relative to the measured commit
#
# Usage:
#   benchmarks/bench_hermes.sh --binary <path-to-hermes> [--runs N] [--warmup N]
#                              [--with-tests] [--pin-age] [--json]
#
# Requires python3 (timing and RSS use stdlib perf_counter and
# getrusage for portability across Linux and macOS).

set -euo pipefail

PROGRAM="bench_hermes.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BINARY=""
RUNS=10
WARMUP=1
WITH_TESTS=0
PIN_AGE=0
JSON=0

usage() {
    cat >&2 <<USAGE
usage: ${PROGRAM} --binary <path> [--runs N] [--warmup N] [--with-tests] [--pin-age] [--json]
  --binary PATH    hermes release binary to measure (required)
  --runs N         measured --version runs (default 10)
  --warmup N       unmeasured warm-up runs (default 1)
  --with-tests     additionally run cargo test --workspace --locked
  --pin-age        additionally report the upstream pin age from SYNC_STATE
  --json           print a single-line JSON summary in addition to the report
USAGE
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --binary) BINARY="${2:?}"; shift 2 ;;
        --runs) RUNS="${2:?}"; shift 2 ;;
        --warmup) WARMUP="${2:?}"; shift 2 ;;
        --with-tests) WITH_TESTS=1; shift ;;
        --pin-age) PIN_AGE=1; shift ;;
        --json) JSON=1; shift ;;
        -h|--help) usage ;;
        *) echo "${PROGRAM}: unknown argument: $1" >&2; usage ;;
    esac
done

[ -n "$BINARY" ] || usage
[ -f "$BINARY" ] || { echo "${PROGRAM}: no such file: ${BINARY}" >&2; exit 1; }
case "$RUNS" in ''|*[!0-9]*) echo "${PROGRAM}: --runs must be a positive integer" >&2; exit 2 ;; esac
case "$WARMUP" in ''|*[!0-9]*) echo "${PROGRAM}: --warmup must be a non-negative integer" >&2; exit 2 ;; esac
[ "$RUNS" -ge 1 ] || { echo "${PROGRAM}: --runs must be >= 1" >&2; exit 2; }

command -v python3 >/dev/null 2>&1 || {
    echo "${PROGRAM}: python3 is required (timing and RSS measurement)" >&2
    exit 2
}

measure() {
    python3 - "$BINARY" "$RUNS" "$WARMUP" <<'PY_MEASURE'
import json
import resource
import statistics
import subprocess
import sys
import time

binary, runs, warmup = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

version = subprocess.run(
    [binary, "--version"], capture_output=True, text=True, check=True
).stdout.strip().splitlines()[0]

samples = []
for iteration in range(warmup + runs):
    started = time.perf_counter()
    completed = subprocess.run(
        [binary, "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if iteration >= warmup:
        samples.append(elapsed_ms)

# ru_maxrss is KiB on Linux and bytes on macOS.
peak_rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
if sys.platform == "darwin":
    peak_rss_kib = peak_rss_kib / 1024.0

result = {
    "version": version,
    "binary_bytes": 0,
    "runs": len(samples),
    "startup_median_ms": round(statistics.median(samples), 3),
    "startup_min_ms": round(min(samples), 3),
    "startup_max_ms": round(max(samples), 3),
    "peak_rss_kib": int(round(peak_rss_kib)),
}
print(json.dumps(result))
PY_MEASURE
}

TEST_RATE="n/a"
run_tests() {
    command -v cargo >/dev/null 2>&1 || {
        echo "${PROGRAM}: --with-tests requires cargo on PATH" >&2
        exit 2
    }
    TEST_RATE="$( (
        cd "$REPO_ROOT" && cargo test --workspace --locked 2>&1
    ) | python3 -c '
import re
import sys

passed = failed = ignored = 0
for line in sys.stdin:
    match = re.match(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", line)
    if match:
        passed += int(match.group(1))
        failed += int(match.group(2))
        ignored += int(match.group(3))
if passed + failed == 0:
    print("n/a")
else:
    print(f"{passed} passed; {failed} failed; {ignored} ignored; "
          f"pass rate {passed / (passed + failed) * 100:.2f}%")
')"
}

PIN_AGE_REPORT="n/a"
compute_pin_age() {
    PIN_AGE_REPORT="$(python3 - "$REPO_ROOT" <<'PY_PIN'
import datetime
import re
import subprocess
import sys

root = sys.argv[1]
state = None
try:
    with open(f"{root}/SYNC_STATE", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 3 and re.fullmatch(r"[0-9a-f]{40}", fields[2]):
                state = fields[2]
                break
except OSError:
    pass
if state is None:
    print("n/a")
    raise SystemExit

def commit_date(revision):
    out = subprocess.run(
        ["git", "-C", root, "show", "-s", "--format=%cI", revision],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return datetime.datetime.fromisoformat(out)

base = commit_date(state)
head = commit_date("HEAD")
print(f"{state[:12]} pinned {base.date().isoformat()}; "
      f"HEAD {head.date().isoformat()}; {(head - base).days} days behind")
PY_PIN
)" || { echo "${PROGRAM}: --pin-age requires a git checkout with SYNC_STATE" >&2; exit 2; }
}

MEASUREMENT="$(measure)"
SIZE_BYTES="$(stat -c %s "$BINARY" 2>/dev/null || stat -f %z "$BINARY")"
if [ "$WITH_TESTS" -eq 1 ]; then run_tests; fi
if [ "$PIN_AGE" -eq 1 ]; then compute_pin_age; fi

VERSION_LINE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["version"])' "$MEASUREMENT")"
MEDIAN_MS="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["startup_median_ms"])' "$MEASUREMENT")"
MIN_MS="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["startup_min_ms"])' "$MEASUREMENT")"
MAX_MS="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["startup_max_ms"])' "$MEASUREMENT")"
PEAK_KIB="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["peak_rss_kib"])' "$MEASUREMENT")"

{
    echo "binary:            $BINARY"
    echo "version:           $VERSION_LINE"
    echo "binary size:       ${SIZE_BYTES} bytes"
    echo "cold startup:      median ${MEDIAN_MS} ms (min ${MIN_MS} ms, max ${MAX_MS} ms, $RUNS runs)"
    echo "peak RSS:          ${PEAK_KIB} KiB"
    echo "test pass rate:    $TEST_RATE"
    echo "upstream pin age:  $PIN_AGE_REPORT"
}

if [ "$JSON" -eq 1 ]; then
    python3 -c '
import json, sys
print(json.dumps({
    "binary": sys.argv[1],
    "version": sys.argv[2],
    "binary_bytes": int(sys.argv[3]),
    "startup_median_ms": float(sys.argv[4]),
    "startup_min_ms": float(sys.argv[5]),
    "startup_max_ms": float(sys.argv[6]),
    "peak_rss_kib": int(sys.argv[7]),
}))' "$BINARY" "$VERSION_LINE" "$SIZE_BYTES" "$MEDIAN_MS" "$MIN_MS" "$MAX_MS" "$PEAK_KIB"
fi
