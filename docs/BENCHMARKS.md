# Benchmarks

This document defines how local, hardware-matched measurements of the `hermes`
release binary and optional comparison targets are taken, reproduced, and
recorded. It documents `benchmarks/bench_hermes.sh`, the release binary SBOM
guarantee check in `benchmarks/verify_sbom_guarantees.sh`, and the workspace
test count workflow.

Only values captured on the host and commit being reported are valid
measurements. Where a host capture has not yet been taken, the recorded value
must remain `pending local measurement` — never an estimate, a value copied
from another machine, or a number quoted from third-party documentation.

## What is measured

| Metric | Definition | Produced by |
|---|---|---|
| Release binary size (bytes) | Exact byte size of the release binary built with the pinned compiler (`rust-toolchain.toml`, `cargo build --release --locked --bin hermes`). | `benchmarks/bench_hermes.sh --binary <path>` (`primary[0].binary_bytes`) |
| Process-cold startup latency (ms) | Wall time from just before spawning `hermes --version` to reaping the child, measured with `time.perf_counter` around one fresh child process per sample. Reported as median, minimum, and maximum over `--runs` measured runs after `--warmup` unmeasured runs. This is process-cold, not page-cache-cold: each sample is a new process, while the OS page cache may hold the binary after warm-up. | `benchmarks/bench_hermes.sh --binary <path> --runs N --warmup N` |
| Per-child peak RSS (KiB) | Maximum resident set size across that target's measured runs, collected from the per-child `rusage` returned by `os.wait4` on POSIX. Each primary and `--compare` target gets its own isolated `ru_maxrss`; the cumulative `RUSAGE_CHILDREN` high-water mark is not used on POSIX. Linux reports `ru_maxrss` in KiB; macOS reports bytes, which the script converts to KiB by dividing by 1024. Warm-up runs are excluded. | `benchmarks/bench_hermes.sh --binary <path>` (`peak_rss_kib`) |
| Comparison target startup and RSS | The exact same process-cold startup median/min/max and per-child `os.wait4` peak RSS method applied to each `--compare LABEL=COMMAND` target, using the same `--runs` and `--warmup` in the same invocation. | `benchmarks/bench_hermes.sh --compare ...` (`comparisons[]`) |
| SBOM guarantees | Fail-closed check of the shipped Rust release binary's resolved runtime dependency SBOM for zero banned telemetry SDK components (exact-name policy denylist), zero Python runtime dependencies, and zero Node.js runtime dependencies. Scope is the runtime SBOM of the shipped binary; source-repository helper scripts are outside those runtime claims. | `benchmarks/verify_sbom_guarantees.sh <sbom.cdx.json>` |
| Workspace test count and pass rate | Workspace test and suite counts reported by `scripts/gen-stats.sh` (when executable, `scripts/ci-local.sh` invokes `scripts/gen-stats.sh --check`). `--with-tests` additionally runs `cargo test --workspace --locked` and reports passed, failed, ignored, and the pass rate over `passed + failed`. | `scripts/gen-stats.sh`; `benchmarks/bench_hermes.sh --with-tests` |
| Upstream pin age (days) | Days between the upstream merge-base commit date recorded in `SYNC_STATE.toml` (parsed with Python stdlib `tomllib`, comments ignored) and the measured `HEAD` commit date. If `SYNC_STATE.toml` is absent or unreadable, the script falls back to the plain `SYNC_STATE` file. An unfetched or unavailable upstream commit is reported as `n/a` without failing the measurement run. | `benchmarks/bench_hermes.sh --pin-age` |

## Fairness rules

- **Hardware-matched same-host execution.** Measure the primary binary and all
  comparison targets on the same host, OS, and CPU count, in the same session,
  with the system otherwise idle. All `--compare` targets in one invocation are
  measured back-to-back by the same script using identical process handling.
- **Identical `--runs` and `--warmup`.** Every target in an invocation uses the
  same measured run count and warm-up count. When comparing across separate
  invocations, keep `--runs`, `--warmup`, and host conditions identical; do not
  compare a high-run median on one machine with a low-run median on another.
- **Same probe and process lifecycle.** Each target is probed once for its
  version line, then warmed up and measured with one fresh child process per
  sample. Measured samples discard stdout and stderr. For primary `--binary`,
  the probe and measured command is `<binary> --version`; for `--compare`, the
  supplied command is executed verbatim.
- **No synthetic or borrowed numbers.** Never copy timings, memory figures, or
  sizes from third-party READMEs, blog posts, marketing pages, issue comments,
  or other machines. Never estimate or interpolate a missing value. Every
  recorded number must be reproducible from a captured command output on the
  reported commit and environment.
- **Explicit separation of measured vs unmeasured rows.** Rows or cells that
  have not been captured on the target host remain labeled
  `pending local measurement`. Do not replace an unmeasured cell with `0`, a
  range, or a guess. Change a row's status to measured only after capturing
  every cell from actual command output.
- **Raw values, no derived claims.** Report the measured values as captured.
  Do not add speedup multiples, "faster than" claims, or superlatives that are
  not direct outputs of the measurement commands.
- **Comparison command semantics.** `--compare LABEL=COMMAND` is split with
  Python `shlex.split` and executed with `shell=False`; no shell is invoked,
  so pipes, redirection, globbing, variable expansion, and command chaining
  are not interpreted. `LABEL` must match `[A-Za-z0-9._-]+` and be unique
  within the invocation, `COMMAND` must produce a non-empty argument vector,
  and at most eight comparison entries are accepted. Pass the complete
  command including its version/startup flag,
  for example `--compare baseline="target/baseline/release/hermes --version"`.
- **Anonymized records.** `--output-json` records only `os`, `arch`,
  `cpu_count`, and optional `git_sha` for the environment. It never stores
  hostnames, usernames, absolute filesystem paths, comparison command strings,
  or timestamps.

## Prerequisites

- Linux or macOS host with Bash and Python 3 (Python 3.11+ provides stdlib
  `tomllib` for `SYNC_STATE.toml`; `--pin-age` still falls back to `SYNC_STATE`
  when `tomllib` is unavailable).
- The release binary built with the pinned Rust compiler from
  `rust-toolchain.toml`:
  `cargo build --release --locked --bin hermes`.
- `git` for `--pin-age` and for recording the optional `git_sha` environment
  field.
- `cargo` on `PATH` only when using `--with-tests`.
- An otherwise idle host: do not run builds, tests, or other heavy workloads
  concurrently with a measurement session.

## Reproduction

All commands run from the repository root on Linux or macOS.

### Build and measure the release binary

```bash
# Build the release binary with the pinned compiler and committed lockfile.
cargo build --release --locked --bin hermes

# Quick local measurement.
./benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --runs 10 --warmup 1

# Full measurement run with tests, upstream pin age, legacy single-line JSON
# summary, and the anonymized structured JSON artifact.
./benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --runs 10 --warmup 1 \
  --with-tests --pin-age --json \
  --output-json "${TMPDIR:-/tmp}/hermes-bench.json"
```

The script prints the text report for the primary target, a `comparisons:`
section when `--compare` is supplied, `test pass rate:`, and
`upstream pin age:`. With `--json` it also prints one single-line JSON summary
of the primary target after the text report.

### Side-by-side comparison with another local binary

Build or place the other binary on the same host and pass its full command
line, including `--version`:

```bash
./benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --compare baseline="target/baseline/release/hermes --version" \
  --runs 10 --warmup 1 \
  --output-json "${TMPDIR:-/tmp}/hermes-vs-baseline.json"
```

### Side-by-side comparison with the Python reference implementation

The Python reference implementation is
[`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent).
Use the CLI entry point and interpreter from your local checkout of that
project, as documented by that checkout, plus its version/startup flag:

```bash
# Set this to the upstream checkout's documented version invocation.
PYTHON_REFERENCE="python3 -m <upstream_module> --version"

./benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --compare python-reference="$PYTHON_REFERENCE" \
  --runs 10 --warmup 1 \
  --output-json "${TMPDIR:-/tmp}/hermes-vs-python.json"
```

Both targets are measured with the same process-cold method on the same host.
For the Python reference, interpreter startup is part of the measured process
wall time; record the result as measured alongside the exact command used and
do not transform it into a derived claim.

### SBOM guarantee verification

Generate the CycloneDX SBOM for the host target, then verify it fail-closed:

```bash
TARGET="$(rustc -vV | awk '/^host:/ { print $2 }')"
cargo metadata --format-version 1 --locked --filter-platform "$TARGET" \
  > "${TMPDIR:-/tmp}/hermes-metadata.json"

./scripts/generate_cyclonedx_sbom.py \
  --target "$TARGET" \
  --metadata "${TMPDIR:-/tmp}/hermes-metadata.json" \
  --output "${TMPDIR:-/tmp}/hermes.cdx.json"

./benchmarks/verify_sbom_guarantees.sh --self-test
./benchmarks/verify_sbom_guarantees.sh "${TMPDIR:-/tmp}/hermes.cdx.json"
```

The verifier checks the shipped binary's resolved runtime dependency SBOM for
zero banned telemetry SDK components (exact-name denylist), zero `pypi`
packages or Python runtime components, and zero `npm` packages or Node.js
runtime components. It fails closed on missing files, invalid JSON, unsupported
`specVersion`, missing metadata, empty components, purl-less or mismatched
components, and malformed nested entries.

### Workspace test count and pass rate

```bash
# Tracked workspace test/suite counts (run from the repository root).
./scripts/gen-stats.sh

# Release-run pass rate from the full workspace test suite.
./benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --with-tests
```

If a checkout does not yet contain `scripts/gen-stats.sh`, record the same
suite/pass counts from `cargo test --workspace --locked` output and note the
fallback in the measurement notes.

### Script self-test

```bash
./benchmarks/bench_hermes.sh --help
./benchmarks/bench_hermes.sh --self-test
```

`--self-test` runs fast offline checks in a temporary directory: `--help`,
invalid `--runs`, `--warmup`, and `--compare` inputs, a valid stub
`--binary` + `--compare` + `--json` + `--output-json` run, JSON schema shape,
independent per-child RSS isolation between a small and a memory-heavy stub,
absence of hostname/username/path leakage in `--output-json`, legacy `--json`
summary agreement, and `--pin-age` parsing from `SYNC_STATE.toml` with comments,
fallback to `SYNC_STATE`, an unfetched upstream commit, and missing state files.

## Output formats

### Text report and legacy `--json` summary

The text report prints `binary`, `version`, `binary size`, `cold startup`,
`peak RSS`, `test pass rate`, and `upstream pin age`, plus an indented
`comparisons:` block when `--compare` is used.

For backwards compatibility, `--json` prints one single-line JSON object for
the primary target with the keys `binary`, `version`, `binary_bytes`,
`startup_median_ms`, `startup_min_ms`, `startup_max_ms`, and `peak_rss_kib`.
For shareable, anonymized, multi-target records, use `--output-json PATH`
instead.

### `--output-json` document

`--output-json PATH` writes UTF-8 JSON with two-space indentation, sorted object
keys, and a trailing newline. The document has exactly four top-level keys:

- `schema_version`: integer `1`.
- `environment`: object containing only `os`, `arch`, `cpu_count`, and
  optional `git_sha`. `os` is `platform.system()`, `arch` is
  `platform.machine()`, `cpu_count` is `os.cpu_count()`, and `git_sha` is the
  40–64 character lowercase hex `git rev-parse HEAD` when available. No
  hostname, username, absolute filesystem path, or timestamp is written.
- `primary`: one-element array describing the `--binary` target. Each record
  has `label` (`"hermes"`), `version`, `binary_bytes`, `runs`,
  `startup_median_ms`, `startup_min_ms`, `startup_max_ms`, and `peak_rss_kib`.
- `comparisons`: array with zero to eight records in `--compare` order. Each
  record has `label`, `version`, `runs`, `startup_median_ms`,
  `startup_min_ms`, `startup_max_ms`, and `peak_rss_kib`. Commands are not
  stored.

All `startup_*_ms` values are rounded to three decimals; `runs` is the number
of measured runs (warm-up excluded); `peak_rss_kib` is the maximum per-child
`ru_maxrss` across the measured runs, normalized to KiB.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "bench_hermes --output-json document",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "environment", "primary", "comparisons"],
  "properties": {
    "schema_version": {
      "type": "integer",
      "const": 1
    },
    "environment": {
      "type": "object",
      "additionalProperties": false,
      "required": ["os", "arch", "cpu_count"],
      "properties": {
        "os": {
          "type": "string",
          "minLength": 1
        },
        "arch": {
          "type": "string",
          "minLength": 1
        },
        "cpu_count": {
          "type": "integer",
          "minimum": 0
        },
        "git_sha": {
          "type": "string",
          "pattern": "^[0-9a-f]{40,64}$"
        }
      }
    },
    "primary": {
      "type": "array",
      "minItems": 1,
      "maxItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "label",
          "version",
          "binary_bytes",
          "runs",
          "startup_median_ms",
          "startup_min_ms",
          "startup_max_ms",
          "peak_rss_kib"
        ],
        "properties": {
          "label": {
            "const": "hermes"
          },
          "version": {
            "type": "string"
          },
          "binary_bytes": {
            "type": "integer",
            "minimum": 0
          },
          "runs": {
            "type": "integer",
            "minimum": 1
          },
          "startup_median_ms": {
            "type": "number",
            "minimum": 0
          },
          "startup_min_ms": {
            "type": "number",
            "minimum": 0
          },
          "startup_max_ms": {
            "type": "number",
            "minimum": 0
          },
          "peak_rss_kib": {
            "type": "integer",
            "minimum": 0
          }
        }
      }
    },
    "comparisons": {
      "type": "array",
      "maxItems": 8,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "label",
          "version",
          "runs",
          "startup_median_ms",
          "startup_min_ms",
          "startup_max_ms",
          "peak_rss_kib"
        ],
        "properties": {
          "label": {
            "type": "string",
            "pattern": "^[A-Za-z0-9._-]+$"
          },
          "version": {
            "type": "string"
          },
          "runs": {
            "type": "integer",
            "minimum": 1
          },
          "startup_median_ms": {
            "type": "number",
            "minimum": 0
          },
          "startup_min_ms": {
            "type": "number",
            "minimum": 0
          },
          "startup_max_ms": {
            "type": "number",
            "minimum": 0
          },
          "peak_rss_kib": {
            "type": "integer",
            "minimum": 0
          }
        }
      }
    }
  }
}
```

## Local Reference Measurement

The Rust release binary row below records a real local capture built with
`cargo build --release --locked --bin hermes` and stripped with `strip`,
measured on commit `3d19ced4139` using `benchmarks/bench_hermes.sh --runs 25 --warmup 3 --pin-age --output-json`.
The Python reference row remains explicitly **unmeasured** (`pending local measurement`)
until captured on the same host with `--compare`; third-party figures are never
copied or estimated.

| Implementation | Commit / tag | Status | Environment (`os`, `arch`, `cpu_count`) | Binary size (bytes) | Cold startup median / min / max (ms) | Peak RSS (KiB) | Runs / warmup | Workspace test count / pass rate | Upstream pin age (days) |
|---|---|---|---|---|---|---|---|---|---|
| Rust release binary (`hermes`) | `3d19ced4139` | `measured` | `Linux`, `x86_64`, `24` | `30314384` | `3.642` / `3.446` / `4.214` | `15444` | `25` / `3` | `3637 passed; 0 failed; 1 ignored (100.00%)` | `0` (`6d7a800b0cf3`) |
| Python reference (`NousResearch/hermes-agent`) | `pending local measurement` | `unmeasured` | `pending local measurement` | `pending local measurement` | `pending local measurement` | `pending local measurement` | `pending local measurement` | `pending local measurement` | `pending local measurement` |

SBOM guarantees (Rust release binary at `3d19ced4139`): **PASS** — `366`
components (`cargo:366`), zero banned telemetry SDKs (denylist-checked), and
zero Python or Node.js runtime dependencies via
`benchmarks/verify_sbom_guarantees.sh`.

### Capture checklist

1. Check out the exact commit or release tag under test and build the release
   binary with the pinned compiler.
2. Run `benchmarks/bench_hermes.sh` with the same `--runs` and `--warmup` for
   the primary binary and every `--compare` target, writing `--output-json`.
3. Fill commit/tag and environment cells from the captured commit and
   `--output-json` (`os`, `arch`, `cpu_count`, `git_sha`). Never record a
   hostname, username, or absolute filesystem path.
4. Record binary size, cold startup median/min/max, peak RSS, and run counts
   directly from the captured JSON; record the command and upstream pin age
   from the text report.
5. Run `benchmarks/verify_sbom_guarantees.sh` on the release SBOM and record
   its pass result and component count.
6. Record the workspace test count from `scripts/gen-stats.sh` (or the
   documented fallback) and the pass rate from `--with-tests`.
7. Change the row's status from `unmeasured` to `measured` only when every
   replacement value comes from that host capture; leave any still-missing
   cell as `pending local measurement`.
