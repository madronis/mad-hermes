#!/usr/bin/env bash
#
# bench_hermes.sh - reproducible local measurements for a hermes release binary.
#
# Measures, on the host running the script:
#   - binary size (bytes)
#   - cold startup time: wall time of `hermes --version`, median/min/max
#     over N measured runs after N warm-up runs (process-cold, not
#     page-cache-cold)
#   - peak RSS: maximum resident set size across the measured runs, measured
#     per child with os.wait4 on POSIX so each target gets its own isolated
#     ru_maxrss (Linux KiB; macOS bytes converted to KiB)
#   - optional comparison targets via --compare LABEL=COMMAND, measured with
#     the same runs, warm-up, process-cold timing, and per-child RSS method
#
# Optional add-ons:
#   --with-tests          run `cargo test --workspace --locked` and report the
#                         workspace test pass rate
#   --pin-age             report the age of the upstream pin recorded in
#                         SYNC_STATE.toml (parsed with stdlib tomllib,
#                         comment-safe) or fall back to SYNC_STATE, relative to
#                         the measured commit
#   --output-json PATH    write pretty-printed, deterministic, anonymized JSON
#   --self-test           run fast offline self-tests in a temporary directory
#
# Usage:
#   benchmarks/bench_hermes.sh --binary <path-to-hermes> [--runs N] [--warmup N]
#                              [--compare LABEL=COMMAND ...] [--with-tests]
#                              [--pin-age] [--json] [--output-json PATH]
#   benchmarks/bench_hermes.sh --self-test
#
# Requires python3 (stdlib time.perf_counter, shlex, and os.wait4 on POSIX;
# Python 3.11+ provides tomllib for SYNC_STATE.toml).

set -euo pipefail

PROGRAM="bench_hermes.sh"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"

BINARY=""
RUNS=10
WARMUP=1
WITH_TESTS=0
PIN_AGE=0
JSON=0
OUTPUT_JSON=""
SELF_TEST=0
COMPARE_SPECS=()

usage() {
    local code="${1:-2}"
    local fd=2
    if [ "$code" -eq 0 ]; then
        fd=1
    fi
    cat >&"$fd" <<USAGE
usage: ${PROGRAM} --binary <path> [--runs N] [--warmup N]
                  [--compare LABEL=COMMAND ...] [--with-tests] [--pin-age]
                  [--json] [--output-json PATH]
       ${PROGRAM} --self-test
  --binary PATH        hermes release binary to measure (required)
  --runs N             measured runs per target (default 10)
  --warmup N           unmeasured warm-up runs per target (default 1)
  --compare LABEL=COMMAND
                       additional target measured on the same host (repeatable,
                       up to 8 entries). COMMAND is split with Python
                       shlex.split and run without a shell (shell=False);
                       include the startup flag (for example:
                       OTHER="path --version"). LABEL must match
                       [A-Za-z0-9._-]+; COMMAND must not be empty.
  --with-tests         additionally run cargo test --workspace --locked
  --pin-age            additionally report the upstream pin age from
                       SYNC_STATE.toml (tomllib) or SYNC_STATE
  --json               print a single-line JSON summary in addition to the report
  --output-json PATH   write pretty-printed anonymized JSON results to PATH
  --self-test          run fast offline self-tests
  -h, --help           show this help and exit
USAGE
    exit "$code"
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --binary)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --binary requires a path" >&2; usage 2; }
                BINARY="$2"
                shift 2
                ;;
            --runs)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --runs requires a value" >&2; usage 2; }
                RUNS="$2"
                shift 2
                ;;
            --warmup)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --warmup requires a value" >&2; usage 2; }
                WARMUP="$2"
                shift 2
                ;;
            --compare)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --compare requires LABEL=COMMAND" >&2; usage 2; }
                COMPARE_SPECS+=("$2")
                shift 2
                ;;
            --with-tests)
                WITH_TESTS=1
                shift
                ;;
            --pin-age)
                PIN_AGE=1
                shift
                ;;
            --json)
                JSON=1
                shift
                ;;
            --output-json)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --output-json requires a path" >&2; usage 2; }
                OUTPUT_JSON="$2"
                shift 2
                ;;
            --self-test)
                SELF_TEST=1
                shift
                ;;
            -h|--help)
                usage 0
                ;;
            *)
                echo "${PROGRAM}: unknown argument: $1" >&2
                usage 2
                ;;
        esac
    done
}

measure_all() {
    python3 - "$BINARY" "$RUNS" "$WARMUP" "$REPO_ROOT" ${COMPARE_SPECS[@]+"${COMPARE_SPECS[@]}"} <<'PY_MEASURE'
import json
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import time

PROGRAM = "bench_hermes.sh"
LABEL_RE = re.compile(r"[A-Za-z0-9._-]+")
MAX_COMPARISONS = 8


def fail(message, code):
    print(f"{PROGRAM}: {message}", file=sys.stderr)
    raise SystemExit(code)


def parse_compare_specs(specs):
    if len(specs) > MAX_COMPARISONS:
        fail(f"at most {MAX_COMPARISONS} --compare entries are allowed", 2)
    targets = []
    seen = set()
    for spec in specs:
        if "=" not in spec:
            fail(f"--compare must be LABEL=COMMAND: {spec!r}", 2)
        label, command = spec.split("=", 1)
        if not label:
            fail("--compare label must not be empty", 2)
        if not LABEL_RE.fullmatch(label):
            fail(f"--compare label must match [A-Za-z0-9._-]+: {label!r}", 2)
        if label in seen:
            fail(f"duplicate --compare label: {label!r}", 2)
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            fail(f"--compare command for {label!r} cannot be parsed: {exc}", 2)
        if not argv or not argv[0]:
            fail(f"--compare command for {label!r} must not be empty", 2)
        seen.add(label)
        targets.append((label, argv))
    return targets


def exit_code_from_status(status):
    if hasattr(os, "waitstatus_to_exitcode"):
        return os.waitstatus_to_exitcode(status)
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return -os.WTERMSIG(status)
    return 1


def rss_to_kib(raw_maxrss):
    # ru_maxrss is KiB on Linux and bytes on macOS.
    if sys.platform == "darwin":
        return raw_maxrss / 1024.0
    return float(raw_maxrss)


def run_version_probe(argv, label):
    try:
        completed = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            shell=False,
        )
    except OSError as exc:
        fail(f"cannot execute {label} ({argv[0]!r}): {exc}", 1)
    if completed.returncode != 0:
        stderr_lines = completed.stderr.strip().splitlines()
        detail = f": {stderr_lines[0]}" if stderr_lines else ""
        fail(f"{label} exited with status {completed.returncode}{detail}", 1)
    stdout_lines = completed.stdout.strip().splitlines()
    return stdout_lines[0] if stdout_lines else "n/a"


def measure_once(argv):
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
    except OSError as exc:
        fail(f"cannot execute {argv[0]!r}: {exc}", 1)

    if hasattr(os, "wait4"):
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        except OSError as exc:
            try:
                proc.kill()
                proc.wait()
            except OSError:
                pass
            fail(f"wait4 failed for {argv[0]!r}: {exc}", 1)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        exit_code = exit_code_from_status(status)
        proc.returncode = exit_code
        if exit_code != 0:
            fail(f"child {argv[0]!r} exited with status {exit_code}", 1)
        rss_kib = rss_to_kib(usage.ru_maxrss)
    else:
        try:
            exit_code = proc.wait()
        except OSError as exc:
            fail(f"cannot wait for {argv[0]!r}: {exc}", 1)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if exit_code != 0:
            fail(f"child {argv[0]!r} exited with status {exit_code}", 1)
        import resource
        rss_kib = rss_to_kib(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    return elapsed_ms, rss_kib


def measure_target(label, argv, runs, warmup, binary_path=None):
    version = run_version_probe(argv, label)
    samples = []
    peak_rss_kib = 0.0
    for iteration in range(warmup + runs):
        elapsed_ms, rss_kib = measure_once(argv)
        if iteration >= warmup:
            samples.append(elapsed_ms)
            if rss_kib > peak_rss_kib:
                peak_rss_kib = rss_kib

    record = {
        "label": label,
        "version": version,
        "runs": len(samples),
        "startup_median_ms": round(statistics.median(samples), 3),
        "startup_min_ms": round(min(samples), 3),
        "startup_max_ms": round(max(samples), 3),
        "peak_rss_kib": int(round(peak_rss_kib)),
    }
    if binary_path is not None:
        try:
            record["binary_bytes"] = os.path.getsize(binary_path)
        except OSError as exc:
            fail(f"cannot stat binary {binary_path!r}: {exc}", 1)
    return record


def collect_environment(repo_root):
    environment = {
        "os": platform.system() or "unknown",
        "arch": platform.machine() or "unknown",
        "cpu_count": os.cpu_count() or 0,
    }
    try:
        completed = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            shell=False,
        )
    except OSError:
        completed = None
    if completed is not None and completed.returncode == 0:
        git_sha = completed.stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40,64}", git_sha):
            environment["git_sha"] = git_sha
    return environment


def main():
    binary = sys.argv[1]
    try:
        runs = int(sys.argv[2])
        warmup = int(sys.argv[3])
    except ValueError:
        fail("--runs and --warmup must be integers", 2)
    repo_root = sys.argv[4]
    compare_specs = sys.argv[5:]

    if runs < 1:
        fail("--runs must be >= 1", 2)
    if warmup < 0:
        fail("--warmup must be >= 0", 2)
    targets = parse_compare_specs(compare_specs)

    primary = [
        measure_target(
            "hermes",
            [binary, "--version"],
            runs,
            warmup,
            binary_path=binary,
        )
    ]
    comparisons = [
        measure_target(label, argv, runs, warmup)
        for label, argv in targets
    ]

    document = {
        "schema_version": 1,
        "environment": collect_environment(repo_root),
        "primary": primary,
        "comparisons": comparisons,
    }
    print(json.dumps(document, separators=(",", ":")))


if __name__ == "__main__":
    main()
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
import os
import re
import subprocess
import sys

try:
    import tomllib
except ImportError:
    tomllib = None

root = sys.argv[1]
HEX40 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{40}(?![0-9a-fA-F])")


def extract_sha(value):
    if not isinstance(value, str):
        return None
    match = HEX40.search(value)
    return match.group(0).lower() if match else None


def walk_toml(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from walk_toml(value, path + (str(key),))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from walk_toml(value, path + (str(index),))
    else:
        sha = extract_sha(node)
        if sha:
            yield ".".join(path), sha


def rank_toml_path(path):
    lowered = path.lower()
    if "merge" in lowered and "base" in lowered:
        return 0
    if any(token in lowered for token in ("merge_base", "merge-base", "mergebase")):
        return 0
    if any(token in lowered for token in ("commit", "sha", "pin", "revision", "base")):
        return 1
    return 2


def read_toml_state():
    if tomllib is None:
        return None
    path = os.path.join(root, "SYNC_STATE.toml")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as handle:
            document = tomllib.load(handle)
    except (OSError, ValueError):
        return None
    candidates = []
    try:
        for order, (key_path, sha) in enumerate(walk_toml(document)):
            candidates.append((rank_toml_path(key_path), order, sha))
    except RecursionError:
        return None
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def read_plain_state():
    path = os.path.join(root, "SYNC_STATE")
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                fields = line.split("#", 1)[0].split()
                if len(fields) >= 3:
                    sha = extract_sha(fields[2])
                    if sha:
                        return sha
                for field in fields:
                    if "=" not in field:
                        sha = extract_sha(field)
                        if sha:
                            return sha
    except (OSError, UnicodeDecodeError):
        return None
    return None


state = read_toml_state() or read_plain_state()
if state is None:
    print("n/a")
    raise SystemExit(0)


def commit_date(revision):
    try:
        completed = subprocess.run(
            ["git", "-C", root, "show", "-s", "--format=%cI", revision],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            shell=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    raw = completed.stdout.strip()
    if not raw:
        return None
    try:
        return datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None


base = commit_date(state)
if base is None:
    print(f"n/a (upstream commit {state[:12]} not available locally)")
    raise SystemExit(0)
head = commit_date("HEAD")
if head is None:
    print("n/a (HEAD commit unavailable)")
    raise SystemExit(0)
try:
    days = (head - base).days
except TypeError:
    days = (head.replace(tzinfo=None) - base.replace(tzinfo=None)).days
print(f"{state[:12]} pinned {base.date().isoformat()}; "
      f"HEAD {head.date().isoformat()}; {days} days behind")
PY_PIN
)" || {
        echo "${PROGRAM}: --pin-age requires python3 and git" >&2
        exit 2
    }
}

write_output_json() {
    local path="$1"
    local measurement="$2"
    python3 - "$path" "$measurement" <<'PY_OUTPUT'
import json
import sys

path = sys.argv[1]
try:
    document = json.loads(sys.argv[2])
except ValueError as exc:
    print(f"bench_hermes.sh: internal JSON error: {exc}", file=sys.stderr)
    raise SystemExit(1)
text = json.dumps(document, indent=2, sort_keys=True) + "\n"
try:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
except OSError as exc:
    print(f"bench_hermes.sh: cannot write --output-json {path}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY_OUTPUT
}

print_report() {
    local binary="$1"
    local measurement="$2"
    local test_rate="$3"
    local pin_age="$4"
    local json_flag="$5"
    python3 - "$binary" "$measurement" "$test_rate" "$pin_age" "$json_flag" <<'PY_REPORT'
import json
import sys

binary, raw, test_rate, pin_age, json_flag = sys.argv[1:6]
document = json.loads(raw)
primary = document["primary"][0]

print(f"binary:            {binary}")
print(f"version:           {primary['version']}")
print(f"binary size:       {primary['binary_bytes']} bytes")
print(
    f"cold startup:      median {primary['startup_median_ms']} ms "
    f"(min {primary['startup_min_ms']} ms, max {primary['startup_max_ms']} ms, "
    f"{primary['runs']} runs)"
)
print(f"peak RSS:          {primary['peak_rss_kib']} KiB")

comparisons = document.get("comparisons", [])
if comparisons:
    print("comparisons:")
    for item in comparisons:
        print(
            f"  {item['label']}: version {item['version']}; "
            f"cold startup median {item['startup_median_ms']} ms "
            f"(min {item['startup_min_ms']} ms, max {item['startup_max_ms']} ms, "
            f"{item['runs']} runs); peak RSS {item['peak_rss_kib']} KiB"
        )

print(f"test pass rate:    {test_rate}")
print(f"upstream pin age:  {pin_age}")

if json_flag == "1":
    summary = {
        "binary": binary,
        "version": primary["version"],
        "binary_bytes": int(primary["binary_bytes"]),
        "startup_median_ms": float(primary["startup_median_ms"]),
        "startup_min_ms": float(primary["startup_min_ms"]),
        "startup_max_ms": float(primary["startup_max_ms"]),
        "peak_rss_kib": int(primary["peak_rss_kib"]),
    }
    print(json.dumps(summary))
PY_REPORT
}

SELF_TEST_TMP=""

cleanup_self_test() {
    if [ -n "${SELF_TEST_TMP:-}" ] && [ -d "$SELF_TEST_TMP" ]; then
        rm -rf "$SELF_TEST_TMP"
    fi
}

self_test() {
    SELF_TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/bench-hermes.XXXXXX")"
    trap cleanup_self_test EXIT

    local tmp="$SELF_TEST_TMP"
    local failures=0
    local ran=0

    cat > "$tmp/primary-stub" <<'STUB'
#!/usr/bin/env python3
import sys

if "--version" not in sys.argv[1:]:
    print("primary-stub: --version required", file=sys.stderr)
    raise SystemExit(2)
print("hermes-stub 1.0.0")
STUB

    cat > "$tmp/big-stub" <<'STUB'
#!/usr/bin/env python3
import sys

if "--version" not in sys.argv[1:]:
    print("big-stub: --version required", file=sys.stderr)
    raise SystemExit(2)
size = 64 * 1024 * 1024
buffer = bytearray(size)
for offset in range(0, size, 4096):
    buffer[offset] = 1
print("big-stub 2.0.0")
STUB

    cat > "$tmp/small-stub" <<'STUB'
#!/usr/bin/env python3
import sys

if "--version" not in sys.argv[1:]:
    print("small-stub: --version required", file=sys.stderr)
    raise SystemExit(2)
print("small-stub 3.0.0")
STUB

    chmod 0755 "$tmp/primary-stub" "$tmp/big-stub" "$tmp/small-stub"

    local help_rc=0
    set +e
    bash "$SCRIPT_PATH" --help >"$tmp/help.out" 2>"$tmp/help.err"
    help_rc=$?
    set -e
    ran=$((ran + 1))
    if [ "$help_rc" -eq 0 ] \
        && grep -q -- '--compare LABEL=COMMAND' "$tmp/help.out" \
        && grep -q -- '--output-json PATH' "$tmp/help.out" \
        && grep -q -- '--self-test' "$tmp/help.out"; then
        printf 'self-test PASS (--help documents new flags and exits 0)\n'
    else
        printf 'self-test FAIL (--help): exit %s\n' "$help_rc" >&2
        failures=$((failures + 1))
    fi

    expect_usage_error() {
        local name="$1"
        shift
        local rc=0
        set +e
        bash "$SCRIPT_PATH" "$@" >"$tmp/case.out" 2>"$tmp/case.err"
        rc=$?
        set -e
        ran=$((ran + 1))
        if [ "$rc" -ne 2 ]; then
            printf 'self-test FAIL (%s): expected exit 2, got %s\n' "$name" "$rc" >&2
            failures=$((failures + 1))
        elif grep -q 'Traceback (most recent call last)' "$tmp/case.err"; then
            printf 'self-test FAIL (%s): unexpected traceback\n' "$name" >&2
            failures=$((failures + 1))
        else
            printf 'self-test PASS (%s)\n' "$name"
        fi
    }

    expect_usage_error "invalid --runs 0" \
        --binary "$tmp/primary-stub" --runs 0
    expect_usage_error "invalid --runs non-integer" \
        --binary "$tmp/primary-stub" --runs nope
    expect_usage_error "invalid --warmup negative" \
        --binary "$tmp/primary-stub" --warmup -1
    expect_usage_error "invalid --warmup non-integer" \
        --binary "$tmp/primary-stub" --warmup nope
    expect_usage_error "invalid --compare missing =" \
        --binary "$tmp/primary-stub" --runs 1 --warmup 0 --compare noequals
    expect_usage_error "invalid --compare empty label" \
        --binary "$tmp/primary-stub" --runs 1 --warmup 0 --compare "=echo"
    expect_usage_error "invalid --compare empty command" \
        --binary "$tmp/primary-stub" --runs 1 --warmup 0 --compare "bad="
    expect_usage_error "invalid --compare label charset" \
        --binary "$tmp/primary-stub" --runs 1 --warmup 0 --compare "bad/label=echo hi"
    expect_usage_error "invalid --compare unmatched quote" \
        --binary "$tmp/primary-stub" --runs 1 --warmup 0 --compare 'bad="unterminated'
    expect_usage_error "invalid --compare count > 8" \
        --binary "$tmp/primary-stub" --runs 1 --warmup 0 \
        --compare "a=echo" --compare "b=echo" --compare "c=echo" --compare "d=echo" \
        --compare "e=echo" --compare "f=echo" --compare "g=echo" --compare "h=echo" \
        --compare "i=echo"

    local combined_rc=0
    set +e
    bash "$SCRIPT_PATH" \
        --binary "$tmp/primary-stub" \
        --compare "big=$tmp/big-stub --version" \
        --compare "small=$tmp/small-stub --version" \
        --runs 2 --warmup 1 --json \
        --output-json "$tmp/results.json" \
        >"$tmp/combined.out" 2>"$tmp/combined.err"
    combined_rc=$?
    set -e
    ran=$((ran + 1))
    if [ "$combined_rc" -ne 0 ]; then
        printf 'self-test FAIL (valid stub run): exit %s\n' "$combined_rc" >&2
        sed 's/^/  /' "$tmp/combined.err" >&2 || true
        failures=$((failures + 1))
    else
        printf 'self-test PASS (valid stub --binary + --compare + --json + --output-json)\n'
    fi

    if [ "$combined_rc" -eq 0 ]; then
        local verify_rc=0
        set +e
        python3 - \
            "$tmp" \
            "$tmp/results.json" \
            "$tmp/combined.out" \
            "$tmp/primary-stub" \
            "$tmp/big-stub" \
            "$tmp/small-stub" <<'PY_VERIFY'
import getpass
import json
import os
import re
import socket
import sys

tmp, result_path, out_path, primary_stub, big_stub, small_stub = sys.argv[1:7]


def fail(message):
    print(f"self-test FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


try:
    with open(result_path, encoding="utf-8") as handle:
        raw = handle.read()
    doc = json.loads(raw)
except (OSError, ValueError) as exc:
    fail(f"cannot read --output-json: {exc}")

if not isinstance(doc, dict):
    fail("--output-json top level is not an object")
expected_top = {"schema_version", "environment", "primary", "comparisons"}
if set(doc) != expected_top:
    fail(f"--output-json top-level keys mismatch: {sorted(doc)}")
if doc["schema_version"] != 1 or isinstance(doc["schema_version"], bool):
    fail(f"schema_version must be 1, got {doc['schema_version']!r}")

env = doc["environment"]
if not isinstance(env, dict):
    fail("environment must be an object")
allowed_env = {"os", "arch", "cpu_count", "git_sha"}
if set(env) - allowed_env:
    fail(f"environment has disallowed keys: {sorted(set(env) - allowed_env)}")
if not {"os", "arch", "cpu_count"} <= set(env):
    fail(f"environment missing required keys: {sorted({'os', 'arch', 'cpu_count'} - set(env))}")
for key in ("os", "arch"):
    if not isinstance(env[key], str) or not env[key]:
        fail(f"environment.{key} must be a non-empty string")
if not isinstance(env["cpu_count"], int) or isinstance(env["cpu_count"], bool) or env["cpu_count"] < 0:
    fail("environment.cpu_count must be a non-negative integer")
if "git_sha" in env and (
    not isinstance(env["git_sha"], str)
    or not re.fullmatch(r"[0-9a-f]{40,64}", env["git_sha"])
):
    fail("environment.git_sha must be a 40-64 hex commit id when present")

primary = doc["primary"]
if not isinstance(primary, list) or len(primary) != 1:
    fail("primary must be a one-element array")
comparisons = doc["comparisons"]
if not isinstance(comparisons, list) or len(comparisons) != 2:
    fail("comparisons must be a two-element array")
if [item.get("label") if isinstance(item, dict) else None for item in comparisons] != ["big", "small"]:
    fail("comparisons must preserve --compare label order (big, small)")


def check_record(record, label, version, include_size=False):
    if not isinstance(record, dict):
        fail(f"record for {label} is not an object")
    required = {
        "label",
        "version",
        "runs",
        "startup_median_ms",
        "startup_min_ms",
        "startup_max_ms",
        "peak_rss_kib",
    }
    if include_size:
        required.add("binary_bytes")
    if set(record) != required:
        fail(f"record for {label} has unexpected keys: {sorted(set(record) ^ required)}")
    if record["label"] != label:
        fail(f"unexpected label {record['label']!r}")
    if record["version"] != version:
        fail(f"unexpected version for {label}: {record['version']!r}")
    if record["runs"] != 2:
        fail(f"expected runs=2 for {label}, got {record['runs']!r}")
    for field in ("startup_median_ms", "startup_min_ms", "startup_max_ms"):
        value = record[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            fail(f"{label}.{field} must be a positive number")
    if not (
        record["startup_min_ms"]
        <= record["startup_median_ms"]
        <= record["startup_max_ms"]
    ):
        fail(f"{label} startup statistics are out of order")
    if (
        not isinstance(record["peak_rss_kib"], int)
        or isinstance(record["peak_rss_kib"], bool)
        or record["peak_rss_kib"] <= 0
    ):
        fail(f"{label}.peak_rss_kib must be a positive integer")
    if include_size:
        if (
            not isinstance(record["binary_bytes"], int)
            or isinstance(record["binary_bytes"], bool)
            or record["binary_bytes"] != os.path.getsize(primary_stub)
        ):
            fail("primary binary_bytes does not match the stub file size")


check_record(primary[0], "hermes", "hermes-stub 1.0.0", include_size=True)
check_record(comparisons[0], "big", "big-stub 2.0.0")
check_record(comparisons[1], "small", "small-stub 3.0.0")
print("self-test PASS (output JSON schema)")

primary_rss = primary[0]["peak_rss_kib"]
big_rss = comparisons[0]["peak_rss_kib"]
small_rss = comparisons[1]["peak_rss_kib"]
if big_rss - small_rss < 32768:
    fail(f"comparison RSS isolation failed: big={big_rss} KiB, small={small_rss} KiB")
if big_rss - primary_rss < 32768:
    fail(f"primary RSS isolation failed: big={big_rss} KiB, primary={primary_rss} KiB")
print("self-test PASS (independent per-child RSS via wait4)")

sensitive = [tmp, os.path.realpath(tmp), primary_stub, big_stub, small_stub]
hostname = socket.gethostname()
if isinstance(hostname, str) and len(hostname) >= 4:
    sensitive.append(hostname)
for getter in (
    lambda: getpass.getuser(),
    lambda: os.environ.get("USER", ""),
    lambda: os.environ.get("LOGNAME", ""),
):
    try:
        value = getter()
    except Exception:
        value = ""
    if isinstance(value, str) and len(value) >= 4:
        sensitive.append(value)


def walk_strings(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_strings(child)
    elif isinstance(value, str):
        yield value


for item in sensitive:
    if item and item in raw:
        fail(f"--output-json leaks hostname, username, or path: {item!r}")
for text in walk_strings(doc):
    if text.startswith("/"):
        fail(f"--output-json contains an absolute path: {text!r}")
    for item in sensitive:
        if item and item in text:
            fail(f"--output-json field leaks hostname, username, or path: {item!r}")
print("self-test PASS (zero hostname, username, or path leakage in --output-json)")

try:
    with open(out_path, encoding="utf-8") as handle:
        stdout_text = handle.read()
except OSError as exc:
    fail(f"cannot read combined stdout: {exc}")
json_lines = [
    line for line in stdout_text.splitlines()
    if line.startswith("{") and line.endswith("}")
]
if not json_lines:
    fail("--json did not emit a single-line JSON summary")
try:
    summary = json.loads(json_lines[-1])
except ValueError as exc:
    fail(f"--json summary is not valid JSON: {exc}")
legacy_keys = {
    "binary",
    "version",
    "binary_bytes",
    "startup_median_ms",
    "startup_min_ms",
    "startup_max_ms",
    "peak_rss_kib",
}
if set(summary) != legacy_keys:
    fail(f"--json summary keys changed: {sorted(summary)}")
if summary["version"] != primary[0]["version"]:
    fail("--json summary version disagrees with primary record")
if summary["binary_bytes"] != primary[0]["binary_bytes"]:
    fail("--json summary binary_bytes disagrees with primary record")
if summary["peak_rss_kib"] != primary[0]["peak_rss_kib"]:
    fail("--json summary peak_rss_kib disagrees with primary record")
if "  big: version big-stub 2.0.0" not in stdout_text:
    fail("comparison report line for 'big' is missing")
if "  small: version small-stub 3.0.0" not in stdout_text:
    fail("comparison report line for 'small' is missing")
print("self-test PASS (legacy --json summary and comparison report lines)")
PY_VERIFY
        verify_rc=$?
        set -e
        if [ "$verify_rc" -eq 0 ]; then
            ran=$((ran + 4))
        else
            ran=$((ran + 1))
            failures=$((failures + 1))
        fi
    fi

    if command -v git >/dev/null 2>&1; then
        local pinrepo="$tmp/pinrepo"
        mkdir -p "$pinrepo/benchmarks"
        cp "$SCRIPT_PATH" "$pinrepo/benchmarks/bench_hermes.sh"
        git init -q "$pinrepo" 2>/dev/null

        printf 'old\n' > "$pinrepo/seed.txt"
        git -C "$pinrepo" add seed.txt
        GIT_AUTHOR_DATE="2026-01-01T00:00:00Z" \
        GIT_COMMITTER_DATE="2026-01-01T00:00:00Z" \
        git -C "$pinrepo" \
            -c user.name="Bench" \
            -c user.email="bench@example.invalid" \
            -c commit.gpgsign=false \
            commit -q -m "old"
        local base_sha
        base_sha="$(git -C "$pinrepo" rev-parse HEAD)"

        printf 'new\n' > "$pinrepo/seed.txt"
        git -C "$pinrepo" add seed.txt
        GIT_AUTHOR_DATE="2026-01-11T00:00:00Z" \
        GIT_COMMITTER_DATE="2026-01-11T00:00:00Z" \
        git -C "$pinrepo" \
            -c user.name="Bench" \
            -c user.email="bench@example.invalid" \
            -c commit.gpgsign=false \
            commit -q -m "new"

        run_pin_case() {
            local name="$1"
            local expected_substring="$2"
            local rc=0
            set +e
            bash "$pinrepo/benchmarks/bench_hermes.sh" \
                --binary "$tmp/primary-stub" --runs 1 --warmup 0 --pin-age \
                >"$tmp/pin.out" 2>"$tmp/pin.err"
            rc=$?
            set -e
            ran=$((ran + 1))
            if [ "$rc" -ne 0 ]; then
                printf 'self-test FAIL (%s): exit %s\n' "$name" "$rc" >&2
                failures=$((failures + 1))
            elif grep -q 'Traceback (most recent call last)' "$tmp/pin.err"; then
                printf 'self-test FAIL (%s): unexpected traceback\n' "$name" >&2
                failures=$((failures + 1))
            elif ! grep -Fq -- "$expected_substring" "$tmp/pin.out"; then
                printf 'self-test FAIL (%s): missing %s in output\n' "$name" "$expected_substring" >&2
                failures=$((failures + 1))
            else
                printf 'self-test PASS (%s)\n' "$name"
            fi
        }

        local expected_pin
        expected_pin="${base_sha:0:12} pinned 2026-01-01; HEAD 2026-01-11; 10 days behind"

        cat > "$pinrepo/SYNC_STATE.toml" <<TOML
# Upstream pin configuration; comments are handled by tomllib.
[upstream]
repository = "example/upstream"
merge_base = "$base_sha"
TOML
        run_pin_case "pin age from SYNC_STATE.toml with comments" "$expected_pin"

        rm -f "$pinrepo/SYNC_STATE.toml"
        printf 'hermes example/upstream %s base=example/upstream:main\n' "$base_sha" > "$pinrepo/SYNC_STATE"
        run_pin_case "pin age fallback to SYNC_STATE" "$expected_pin"

        rm -f "$pinrepo/SYNC_STATE"
        cat > "$pinrepo/SYNC_STATE.toml" <<'TOML'
[upstream]
merge_base = "0000000000000000000000000000000000000000"
TOML
        run_pin_case "pin age handles unfetched upstream commit" \
            "upstream pin age:  n/a (upstream commit 000000000000 not available locally)"

        rm -f "$pinrepo/SYNC_STATE.toml"
        run_pin_case "pin age handles missing state files" "upstream pin age:  n/a"
    fi

    if [ "$failures" -ne 0 ]; then
        echo "${PROGRAM}: self-test: ${failures} unexpected result(s)" >&2
        exit 1
    fi
    echo "${PROGRAM}: self-test: all ${ran} cases behaved as expected"
}

main() {
    parse_args "$@"

    if [ "$SELF_TEST" -eq 1 ]; then
        self_test
        return 0
    fi

    [ -n "$BINARY" ] || usage 2
    [ -f "$BINARY" ] || { echo "${PROGRAM}: no such file: ${BINARY}" >&2; exit 1; }

    case "$RUNS" in
        ''|*[!0-9]*) echo "${PROGRAM}: --runs must be a positive integer" >&2; exit 2 ;;
    esac
    case "$WARMUP" in
        ''|*[!0-9]*) echo "${PROGRAM}: --warmup must be a non-negative integer" >&2; exit 2 ;;
    esac
    [ "$RUNS" -ge 1 ] || { echo "${PROGRAM}: --runs must be >= 1" >&2; exit 2; }
    if [ "${#COMPARE_SPECS[@]}" -gt 8 ]; then
        echo "${PROGRAM}: at most 8 --compare entries are allowed" >&2
        exit 2
    fi

    command -v python3 >/dev/null 2>&1 || {
        echo "${PROGRAM}: python3 is required (timing and RSS measurement)" >&2
        exit 2
    }

    local measurement
    measurement="$(measure_all)"

    if [ "$WITH_TESTS" -eq 1 ]; then run_tests; fi
    if [ "$PIN_AGE" -eq 1 ]; then compute_pin_age; fi
    if [ -n "$OUTPUT_JSON" ]; then write_output_json "$OUTPUT_JSON" "$measurement"; fi

    print_report "$BINARY" "$measurement" "$TEST_RATE" "$PIN_AGE_REPORT" "$JSON"
}

main "$@"
