# Benchmarks

This document defines how measurements of this repository's release are
taken and reported, and provides the table template results are
recorded in. The reference comparison is between the Rust workspace at
a release tag and the upstream implementation at the merge-base pinned
by `SYNC_STATE` for that release.

The measured implementation is the shipped Rust release binary. Its
resolved runtime dependency SBOM is additionally checked at release
time for zero banned telemetry SDKs (against the policy denylist in
`benchmarks/verify_sbom_guarantees.sh`) and zero Python or Node.js
runtime dependencies; build- and skill-helper scripts that exist only
in the source repository are outside those supply-chain claims.

Rules:

- Report measured values only — no derived claims, no superlatives.
- Every published number names the commit it was taken at and the
  environment it was taken on.
- Any number in the table must be reproducible by following the
  commands in this document, in order, on a matching environment.

## Environment recording

Record the environment alongside every measurement:

```bash
uname -srm
nproc
rustup show active-toolchain
rustc --version
```

For the upstream side, record the upstream project's own documented
build prerequisites and versions in the same place.

## Metric definitions and reproduction

All commands are run from the repository root, on the host taking the
measurement, with the system otherwise idle.

### 1. Upstream pin age

Days between the upstream merge-base commit date recorded in
`SYNC_STATE` and the commit being measured.

```bash
# for a release binary plus the repo it was built from:
bash benchmarks/bench_hermes.sh --binary <path-to-hermes> --pin-age

# git-only equivalent:
base="$(awk '$1 == "hermes" { print $3; exit }' SYNC_STATE)"
git show -s --format='%cI' "$base"   # pinned upstream commit date
git show -s --format='%cI' HEAD      # measured commit date
```

For the upstream row of the table, the value is `0` by construction
(upstream is measured at its own tip).

### 2. Test pass rate

Fraction of the workspace test suite that passes, reported as
`passed; failed; ignored` and the rate over `passed + failed`.

```bash
cargo test --workspace --locked
# or, as part of a full measurement run:
bash benchmarks/bench_hermes.sh --binary <path-to-hermes> --with-tests
```

For the upstream row, run the upstream project's own test suite at the
pinned commit, following its documentation, and report the same shape.

### 3. Binary size

Size in bytes of the release binary as produced by the pinned toolchain:

```bash
cargo build --release --locked --bin hermes
stat -c %s target/release/hermes        # Linux
stat -f %z target/release/hermes        # macOS
```

The release archive and its byte size are produced by
`scripts/package_archive.py` during the release workflow. For the
upstream row, apply the same measurement to the entry-point artifact
upstream documents for distribution.

### 4. Cold startup time

Wall time from process start to process exit of `hermes --version`,
measured with `time.perf_counter` around a fresh child process per
sample, after one unmeasured warm-up run. This is process-cold, not
page-cache-cold: each sample is a new process, but the OS page cache
holds the binary after the warm-up. Report the median of the measured
runs (minimum and maximum alongside).

```bash
bash benchmarks/bench_hermes.sh --binary <path-to-hermes> --runs 10
```

For the upstream row, apply the same procedure to upstream's
entry-point invocation of equivalent cost (a version or help flag), at
the pinned commit.

### 5. Peak RSS

Maximum resident set size across the measured startup runs, from
`getrusage(RUSAGE_CHILDREN)` (`ru_maxrss`, normalized to KiB).

```bash
bash benchmarks/bench_hermes.sh --binary <path-to-hermes> --runs 10
```

## Full measurement run

```bash
cargo build --release --locked --bin hermes
bash benchmarks/bench_hermes.sh \
  --binary target/release/hermes \
  --runs 10 --with-tests --pin-age --json
```

The script prints every metric above and a single-line JSON summary
for machine-readable records.

## Results table

Copy this table for each measurement session; fill cells with measured
values or leave `—` where a metric was not taken. Do not edit
definitions to fit results.

| Implementation | Commit / tag | Upstream pin age (days) | Test pass rate | Binary size (bytes) | Cold startup, median (ms) | Peak RSS (KiB) |
|---|---|---|---|---|---|---|
| Rust port (`hermes`) | `<tag>` | — | — | — | — | — |
| Upstream at pin | `<merge-base>` | 0 | — | — | — | — |

Measured at: `<date>`, environment: `<uname -srm>`, `<nproc>` CPUs,
toolchain `<rustc --version>`.

## Recorded measurements

| Implementation | Commit / tag | Upstream pin age (days) | Test pass rate | Binary size (bytes) | Cold startup, median (ms) | Peak RSS (KiB) |
|---|---|---|---|---|---|---|
| Rust port (`hermes`) | `9306ff76d26` (merging `dcead035721`) | 0 | `3148 passed; 0 failed; 1 ignored (100.0%) across 78 suites` | `39311648` (`37.5 MiB`; archive `13531729` bytes / `12.9 MiB`) | `3.951` (min `3.458`, max `4.238`, 10 runs after 1 warm-up) | `14668` |
| Upstream at pin | `24acad4b6075` | 0 | — | — | — | — |

Upstream pin age 0 days: 24acad4b6075 committed 2026-12-20T22:31:16-08:00 (2026-12-21T06:31:16Z); 9306ff76d26 committed 2026-12-21T06:48:57Z; measured 2026-12-21.
Measured at: `2026-12-21`, environment: `Linux 6.12.118+deb13-cloud-amd64 x86_64`, `24` CPUs,
toolchain `rustc 1.100.1 (20ddd0171 2026-11-25)`.

SBOM and packaging verification: `scripts/generate_cyclonedx_sbom.py` emitted `325`
`cargo` components for `x86_64-unknown-linux-gnu`; `benchmarks/verify_sbom_guarantees.sh`
passed (`17/17` self-tests and live SBOM: `0` banned telemetry SDKs, `0` Python runtime
dependencies, `0` Node.js runtime dependencies); `scripts/package_archive.py` checksums
passed; `scripts/test_install.sh` passed `35/35` offline verification checks;
`cargo vet --locked` passed (`350` third-party crates locked).
