# Benchmarks

This document is the single authoritative benchmark reference for this
repository. It defines how local, hardware-matched measurements of the `hermes`
release binary and comparison targets are taken, reproduced, and recorded, and
provides the table template results are recorded in. The reference comparison
is between the Rust workspace at a release tag and the upstream implementation
at the merge-base pinned by `SYNC_STATE` (or `SYNC_STATE.toml` when present)
for that release. It documents `benchmarks/bench_hermes.sh`, the release binary
SBOM guarantee check in `benchmarks/verify_sbom_guarantees.sh`, and the
workspace test count workflow.

Only values captured on the host and commit being reported are valid
measurements. Where a host capture has not yet been taken, the recorded value
must remain `pending local measurement` - never an estimate, a value copied
from another machine, or a number quoted from third-party documentation.

The measured implementation is the shipped Rust release binary. Its resolved
runtime dependency SBOM is additionally checked at release time for zero banned
telemetry SDKs (against the `TELEMETRY_PACKAGES` policy denylist in
`xtask/src/sbom.rs`, wrapped by `benchmarks/verify_sbom_guarantees.sh`) and
zero Python or Node.js runtime dependencies; build- and skill-helper scripts
that exist only in the source repository are outside those supply-chain
claims.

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
- **Measured values and auditable derivations only.** Report measured values as
  captured. Speedup multiples and reduction percentages are permitted only when
  `scripts/gen-stats.sh` derives them deterministically from adjacent recorded
  values in `docs/generated/upstream-baseline.json` and the live tracked tree,
  using the formulas below; never estimate, interpolate, or add superlatives.
- **Commit and environment attribution.** Every published number names the
  commit it was taken at and the environment it was taken on. Any number in a
  results table must be reproducible by following the commands in this
  document, in order, on a matching environment.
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

## Environment recording

Record the environment alongside every measurement:

```bash
uname -srm
nproc
rustup show active-toolchain
rustc --version
```

For the upstream side, record the upstream project's own documented build
prerequisites and versions in the same place. The `--output-json` artifact
records the anonymized subset (`os`, `arch`, `cpu_count`, optional `git_sha`);
the commands above capture the full host and toolchain context for the
measurement notes.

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

For a direct binary-size check of the same build:

```bash
stat -c %s target/release/hermes        # Linux
stat -f %z target/release/hermes        # macOS
```

The release archive and its byte size are produced by
`cargo run --manifest-path xtask/Cargo.toml --locked -- package` during the release workflow. For the upstream
row, apply the same binary-size measurement to the entry-point artifact
upstream documents for distribution.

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
do not transform it into a derived claim. For the upstream row of a results
table, apply the same process-cold procedure to upstream's entry-point
invocation of equivalent cost (a version or help flag), at the pinned commit.

### SBOM guarantee verification

Generate the CycloneDX SBOM for the host target, then verify it fail-closed:

```bash
TARGET="$(rustc -vV | awk '/^host:/ { print $2 }')"
cargo metadata --format-version 1 --locked --filter-platform "$TARGET" \
  > "${TMPDIR:-/tmp}/hermes-metadata.json"

cargo run --manifest-path xtask/Cargo.toml --locked -- sbom \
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

### Upstream pin age

Days between the upstream merge-base commit date recorded in `SYNC_STATE`
(or `SYNC_STATE.toml` when present) and the commit being measured:

```bash
# for a release binary plus the repo it was built from:
bash benchmarks/bench_hermes.sh --binary <path-to-hermes> --pin-age

# git-only equivalent:
base="$(awk '$1 == "hermes" { print $3; exit }' SYNC_STATE)"
git show -s --format='%cI' "$base"   # pinned upstream commit date
git show -s --format='%cI' HEAD      # measured commit date
```

For the upstream row of a results table, the value is `0` by construction
(upstream is measured at its own tip).

### Workspace test count and pass rate

```bash
# Tracked workspace test/suite counts (run from the repository root).
./scripts/gen-stats.sh

# Direct workspace test run.
cargo test --workspace --locked

# Release-run pass rate from the full workspace test suite.
./benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --with-tests
```

Report the fraction of the workspace test suite that passes as
`passed; failed; ignored` and the rate over `passed + failed`. If a checkout
does not yet contain `scripts/gen-stats.sh`, record the same suite/pass counts
from `cargo test --workspace --locked` output and note the fallback in the
measurement notes. For the upstream row, run the upstream project's own test
suite at the pinned commit, following its documentation, and report the same
shape.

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

## Results table template

Copy this table for each measurement session; fill cells with measured values
or leave `-` where a metric was not taken. Do not edit definitions to fit
results. Record the measurement date and the environment from the
`Environment recording` commands alongside the copied table. In the baseline
table below, unmeasured cells are labeled `pending local measurement` instead
of `-`.

| Implementation | Commit / tag | Status | Environment (`os`, `arch`, `cpu_count`) | Binary size (bytes) | Cold startup median / min / max (ms) | Peak RSS (KiB) | Runs / warmup | Workspace test count / pass rate | Upstream pin age (days) |
|---|---|---|---|---|---|---|---|---|---|
| Rust port (`hermes`) | `<tag or commit>` | `unmeasured` | `-` | `-` | `-` | `-` | `-` | `-` | `-` |
| Upstream at pin | `<merge-base>` | `unmeasured` | `-` | `-` | `-` | `-` | `-` | `-` | `0` |

## Single-host Linux `x86_64` comparison at `<!-- stats:begin:benchmark_measured_commit_short -->54b5ea7527be<!-- stats:end:benchmark_measured_commit_short -->`

This measured, hardware-matched comparison covers the Rust release binary at
`<!-- stats:begin:measured_commit -->54b5ea7527bed56410827fe38658eaedfe9b57bf<!-- stats:end:measured_commit -->` and
`NousResearch/hermes-agent` at `<!-- stats:begin:upstream_measured_sha -->c7b0f5bd2c06178706a360ee02aff4529cac7555<!-- stats:end:upstream_measured_sha -->`.
Both startup targets ran on <!-- stats:begin:os -->Linux<!-- stats:end:os --> `<!-- stats:begin:arch -->x86_64<!-- stats:end:arch -->` with `<!-- stats:begin:cpu_count -->24<!-- stats:end:cpu_count -->` CPUs in one invocation,
with <!-- stats:begin:runs -->25<!-- stats:end:runs --> measured runs after <!-- stats:begin:warmup -->3<!-- stats:end:warmup --> warm-ups. The capture records no hostname,
username, absolute path, command string, or timestamp. Every value in this
section is injected by `scripts/gen-stats.sh` from
[`generated/upstream-baseline.json`](generated/upstream-baseline.json).

```bash
./benchmarks/bench_hermes.sh \
  --binary <release-binary> \
  --runs 25 --warmup 3 \
  --compare upstream-python=<upstream-version-command> \
  --output-json "${TMPDIR:-/tmp}/hermes-vs-upstream.json"
```

The comparison used the pinned upstream checkout's documented version
invocation, `shlex.split`, `shell=False`, identical process handling, and
per-child `os.wait4` RSS accounting. Binary size applies only to the Rust
release binary; the interpreted upstream entry point has no equivalent cell.

| Implementation | Commit | Status | Environment (`os`, `arch`, `cpu_count`) | Binary size (bytes) | Cold startup median / min / max (ms) | Peak RSS (KiB) | Runs / warmup |
|---|---|---|---|---:|---:|---:|---:|
| Rust release binary (`hermes --version`) | `<!-- stats:begin:measured_commit -->54b5ea7527bed56410827fe38658eaedfe9b57bf<!-- stats:end:measured_commit -->` | `measured` | `<!-- stats:begin:os -->Linux<!-- stats:end:os -->`, `<!-- stats:begin:arch -->x86_64<!-- stats:end:arch -->`, `<!-- stats:begin:cpu_count -->24<!-- stats:end:cpu_count -->` | `<!-- stats:begin:rust_binary_bytes -->49269768<!-- stats:end:rust_binary_bytes -->` | `<!-- stats:begin:rust_startup_median_ms -->3.953<!-- stats:end:rust_startup_median_ms -->` / `<!-- stats:begin:rust_startup_min_ms -->3.608<!-- stats:end:rust_startup_min_ms -->` / `<!-- stats:begin:rust_startup_max_ms -->4.594<!-- stats:end:rust_startup_max_ms -->` | `<!-- stats:begin:rust_peak_rss_kib -->15408<!-- stats:end:rust_peak_rss_kib -->` | `<!-- stats:begin:runs -->25<!-- stats:end:runs -->` / `<!-- stats:begin:warmup -->3<!-- stats:end:warmup -->` |
| Upstream reference (`NousResearch/hermes-agent`) | `<!-- stats:begin:upstream_measured_sha -->c7b0f5bd2c06178706a360ee02aff4529cac7555<!-- stats:end:upstream_measured_sha -->` | `measured` | `<!-- stats:begin:os -->Linux<!-- stats:end:os -->`, `<!-- stats:begin:arch -->x86_64<!-- stats:end:arch -->`, `<!-- stats:begin:cpu_count -->24<!-- stats:end:cpu_count -->` | Not applicable | `<!-- stats:begin:upstream_startup_median_ms -->109.524<!-- stats:end:upstream_startup_median_ms -->` / `<!-- stats:begin:upstream_startup_min_ms -->106.894<!-- stats:end:upstream_startup_min_ms -->` / `<!-- stats:begin:upstream_startup_max_ms -->113.344<!-- stats:end:upstream_startup_max_ms -->` | `<!-- stats:begin:upstream_peak_rss_kib -->27800<!-- stats:end:upstream_peak_rss_kib -->` | `<!-- stats:begin:runs -->25<!-- stats:end:runs -->` / `<!-- stats:begin:warmup -->3<!-- stats:end:warmup -->` |

This is a commit-pinned capture, not a published-release-tag claim.
Release-artifact measurements and published artifacts remain `UNVERIFIED`
until independently captured and verified at a published tag.

### Capture constraint at the current upstream pin

The measured comparison above is commit-pinned to Rust release binary
`<!-- stats:begin:benchmark_measured_commit_short -->54b5ea7527be<!-- stats:end:benchmark_measured_commit_short -->`
versus upstream
`<!-- stats:begin:benchmark_upstream_sha_short -->c7b0f5bd2c06<!-- stats:end:benchmark_upstream_sha_short -->`.
[`generated/upstream-baseline.json`](generated/upstream-baseline.json) records
the measured upstream commit (`benchmark.upstream_measured_sha`) separately
from the pinned upstream commit (`upstream_sha`). Whenever the two differ, the
current upstream pin
`<!-- stats:begin:upstream_sha_short -->584faaea58ac<!-- stats:end:upstream_sha_short -->`
has not been captured on the measuring host, and no benchmark numbers are
inferred or fabricated for it. A capture at the current pin is recorded by
following [Refreshing the upstream baseline and captures](#refreshing-the-upstream-baseline-and-captures).

### Matched 100-string redaction capture

The same session compared 100 identical strings, in identical order, through
`Redactor::redact_text` and the pinned upstream
`agent.redact.redact_sensitive_text`, with <!-- stats:begin:runs -->25<!-- stats:end:runs --> measured runs after <!-- stats:begin:warmup -->3<!-- stats:end:warmup --> warm-ups
for each. These direct function-latency medians exclude CLI process startup.

| Implementation | Function | Inputs | Median (ms) | Runs / warmup |
|---|---|---:|---:|---:|
| Rust port | `Redactor::redact_text` | Same 100 strings | `<!-- stats:begin:rust_redact_100_median_ms -->0.1993<!-- stats:end:rust_redact_100_median_ms -->` | `<!-- stats:begin:runs -->25<!-- stats:end:runs -->` / `<!-- stats:begin:warmup -->3<!-- stats:end:warmup -->` |
| Pinned upstream | `agent.redact.redact_sensitive_text` | Same 100 strings | `<!-- stats:begin:upstream_redact_100_median_ms -->4.5382<!-- stats:end:upstream_redact_100_median_ms -->` | `<!-- stats:begin:runs -->25<!-- stats:end:runs -->` / `<!-- stats:begin:warmup -->3<!-- stats:end:warmup -->` |

Raw anonymous measurements live in
[`generated/upstream-baseline.json`](generated/upstream-baseline.json). Derived
speedups are calculations from these medians, not additional measurements.
Unmeasured upstream security-test and CI-gate counts are not inferred as zero.

### Repository comparison contract

`scripts/gen-stats.sh` computes tree metrics identically in live and
`HERMES_STATS_OFFLINE=1` modes without network access or wall-clock reads. It
validates `docs/generated/upstream-baseline.json` with `jq` and refuses a
repository or SHA that disagrees with `SYNC_STATE.toml`.

- `rust_tracked_files` and `rust_tracked_bytes` cover tracked regular-file and
  symbolic-link blobs, excluding only `docs/generated/stats.json` and
  `docs/assets/comparison-histogram.svg`. This prevents self-referential drift.
  Submodule directory entries are not blobs.
- `rust_tracked_lines` counts physical lines in non-empty content without NUL
  bytes; binary blobs contribute files and bytes but no text lines.
- `rust_code_lines` applies the same source-extension allowlist and physical
  line rule as the baseline updater. Blank and comment lines are not stripped.
- `upstream_runtime_py_files` counts every tracked upstream `.py` blob. The
  Rust comparison is `python_runtime_core_count`: tracked `.py` files outside
  `skills/` and `optional-skills/`.
- `forbid_unsafe_crates` checks `crates/*/src/lib.rs` and `src/main.rs` for the
  exact attribute; `forbid_unsafe_files` checks all files under `crates/` and
  `src/`.
- Live cargo mode counts security-focused names in the test listing with the
  checked-in case-insensitive expression in `scripts/gen-stats.sh`. Offline
  mode preserves the jq-validated recorded count like other test-list totals.

All ratios are rounded once to one decimal place. Removed counts use
`upstream - rust`; reduction percentages use
`100 * (upstream - rust) / upstream`. Startup and redaction speedups use
`upstream_median / rust_median`.

| Derived field | Formula |
|---|---|
| `net_lines_removed`, `lines_reduction_pct` | `upstream_tracked_lines - rust_tracked_lines`; `100 * net_lines_removed / upstream_tracked_lines` |
| `net_code_lines_removed`, `code_lines_reduction_pct` | `upstream_code_lines - rust_code_lines`; `100 * net_code_lines_removed / upstream_code_lines` |
| `files_removed`, `files_reduction_pct` | `upstream_tracked_files - rust_tracked_files`; `100 * files_removed / upstream_tracked_files` |
| `runtime_py_files_removed`, `runtime_py_reduction_pct` | `upstream_runtime_py_files - python_runtime_core_count`; `100 * runtime_py_files_removed / upstream_runtime_py_files` |
| `startup_speedup_x` | `upstream_startup_median_ms / rust_startup_median_ms` |
| `redact_speedup_x` | `upstream_redact_100_median_ms / rust_redact_100_median_ms` |
| `rss_reduction_pct` | `100 * (upstream_peak_rss_kib - rust_peak_rss_kib) / upstream_peak_rss_kib` |
| `repo_size_reduction_pct` | `100 * (upstream_tracked_bytes - rust_tracked_bytes) / upstream_tracked_bytes` |

### Security-hardening commit count

`security_hardening_commits` counts the non-merge commits of this Rust port
that are reachable from `HEAD` and not from the recorded upstream snapshot. The
baseline updater preserves the committed count unless a recount is requested,
so a plain refresh never changes it. A recount at the current pin is:

```bash
./scripts/update-comparison-baseline.sh --recount-security-commits
```

The recount lists the range with `git rev-list --no-merges
<upstream_sha>..HEAD`, where `<upstream_sha>` is the resolved first positional
argument (defaulting to the `commit_sha` of `SYNC_STATE.toml`), and counts the
listed commits whose subject contains any term of this case-insensitive
expression:

```
security|harden|ssrf|redact|forbid|symlink|travers|sandbox|inject|csrf|hmac|auth|fail-closed|confin|secret|audit|bypass|escape|spoof|smuggl|tamper|poison|privilege|allowlist|blocklist|csp|xss|toctou|replay|nonce|constant-time|zeroiz|untrusted|owner|pin|guard
```

`--security-commits-ref REF` recounts from another local commit instead; pass
either flag, not both. The count is a deterministic function of the range base
and of the local history reachable from `HEAD`: it reads no clock and no
network. It is a subject-keyword heuristic rather than a review of commit
contents, and it is the count at the `HEAD` of the recount, so re-run it after
history changes and commit the regenerated baseline with that change.
`scripts/gen-stats.sh` copies the recorded count and never re-derives it.
Against the current pin the recorded count is
<!-- stats:begin:security_hardening_commits -->425<!-- stats:end:security_hardening_commits -->.

### Comparison histogram palette

[`assets/comparison-histogram.svg`](assets/comparison-histogram.svg) is
rendered by `scripts/gen-stats.sh` from a fixed palette, so the file is
byte-reproducible:

| Element | Colors | Source |
|---|---|---|
| Mad Hermes bars (`rustBar`) | `#5B21B6`, `#7C3AED`, `#A855F7` | Mad Hermes deep purple |
| Mad Hermes bar highlight stroke | `#C084FC` at opacity `0.75` | Light purple 1px outline on the Mad Hermes bars and their legend swatch |
| Mad Hermes bar label and value | `#DDD6FE`, `#F5F3FF` | Light purple text on dark panels |
| Upstream bars (`upBar`) | `#0000C2`, `#0000F2`, `#1428FF` | Upstream brand cobalt blue: the `<meta name="theme-color">` value `#0000F2` and the primary accents observed at the upstream project website on `2026-12-26` |
| Upstream legend and bar label | `#93C5FD` | Light cobalt text on dark panels |
| Upstream bar value | `#BFDBFE` | Light cobalt text on dark panels |
| Upstream bar highlight stroke | `#60A5FA` at opacity `0.8` | Light cobalt 1px outline on the upstream bars and their legend swatch |
| Top accent line (`accentLine`) | `#5B21B6`, `#A855F7`, `#34D399` | Mad Hermes purple through to the verified-gain green |

Each bar gradient runs left to right through its three colors in the listed
order. Measured by WCAG relative luminance, the four text colors each measure
at least `9.58:1` against the panel gradient stops and at least `9.87:1`
against the page background stops, above the `7:1` threshold for normal text.
The bar fills themselves are brand colors: against the bar track `#1A243D` the
upstream bar measures `1.30:1` to `2.04:1` and the Mad Hermes bar `1.71:1` to
`3.89:1`, so every bar is paired with its printed value.

Each bar with a nonzero width and each of the two bar legend swatches also
carries a 1px highlight stroke in its series color at the listed opacity. The
stroke outlines the fill against the track and is presentation only: it alters
no gradient stop, no bar width, and no `data-*` attribute.

### Refreshing the upstream baseline and captures

After a sync makes the new upstream commit available locally and updates
`SYNC_STATE.toml`, run:

```bash
./scripts/update-comparison-baseline.sh
./scripts/gen-stats.sh
./scripts/gen-stats.sh --check
```

The updater defaults to the `SYNC_STATE.toml` commit SHA and accepts an
explicit local ref as its first argument. It never fetches. It measures blobs
with `git ls-tree` and `git cat-file`, refreshing upstream tree metrics while
preserving existing benchmark fields, the security-hardening commit count, and
the supply-chain gate count when capture options are absent. To recount the
security-hardening commit count for the refreshed pin, add
`--recount-security-commits` as shown under
[Security-hardening commit count](#security-hardening-commit-count).

To replace the startup/RSS capture, provide anonymized `bench_hermes.sh` output
whose comparison is labelled `upstream-python`. Pass `--warmup` if that count
changed:

```bash
./scripts/update-comparison-baseline.sh \
  --bench-json "${TMPDIR:-/tmp}/hermes-vs-upstream.json" \
  --warmup 3
```

For new redaction medians, add `--redact-json PATH` with exactly this anonymous
schema (these values are the current recorded capture):

```json
{
  "schema_version": 1,
  "rust_redact_100_median_ms": 0.1993,
  "upstream_redact_100_median_ms": 4.5382
}
```

Capture options can be combined. The updater validates the complete result
before replacing the baseline. The generator then updates raw JSON, marker
values, the README table, and the histogram. `--check` compares the SVG
byte-for-byte as well as JSON and marked Markdown.

### Capture checklist

1. Check out the exact Rust and upstream commits and prepare their documented
   release-binary and version invocations.
2. Run `benchmarks/bench_hermes.sh` with identical runs and warm-ups for the
   primary and `upstream-python` targets, writing `--output-json`.
3. Confirm that the anonymous environment contains only `os`, `arch`,
   `cpu_count`, and `git_sha`. Never record a hostname, username, or absolute
   filesystem path.
4. Use binary size, startup median/min/max, RSS, and run counts directly from
   the captured JSON; never substitute older or cross-host values.
5. Capture both redaction functions with identical ordered inputs and matching
   runs and warm-ups, then write the anonymous redaction JSON above.
6. Refresh the baseline with the appropriate capture arguments and run
   `scripts/gen-stats.sh` followed by `scripts/gen-stats.sh --check`.
7. Keep unrelated unmeasured claims unmeasured; never infer zero upstream
   security tests or CI gates from the comparison chart.
