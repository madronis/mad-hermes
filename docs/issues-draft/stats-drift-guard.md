---
title: Add a workspace stats script to stop count drift
labels:
  - documentation
  - ci
---

## Summary

Several documents quote workspace measurements that have already drifted
from reality: `docs/BENCHMARKS.md` records a measurement from an older pinned
revision with different suite and SBOM component counts than the current
workspace, and while `tests/parity_provenance.rs` (`parity_counts_match_tree`)
already enforces the `PARITY.md` and `tests/parity/README.md` matrix/fixture
counts, other docs such as `docs/BENCHMARKS.md` and `README.md` lack an automated
drift gate when suite, crate, or dependency totals change.

## Tasks

- Add `scripts/gen-stats.sh` that derives, offline and deterministically:
  - workspace crate count and list (from `Cargo.toml` members plus the root
    binary),
  - golden fixture count and total case count (from `tests/parity/*.json`),
  - `PARITY.md` row totals per status,
  - locked dependency component count (from `Cargo.lock`),
  - static test-attribute counts per crate (for example counting
    `#[test]` and `#[tokio::test]` occurrences) as a cheap proxy for suite
    size.
- Write the numbers to a generated block in `docs/STATS.md` (or refresh
  `docs/BENCHMARKS.md` tables) with a "do not edit by hand" header, mirroring
  the pattern used by `scripts/gen-architecture.sh`.
- Add `--check` mode with a unified diff on drift, suitable for a CI gate.
- Refresh `docs/BENCHMARKS.md` with a current, honestly-described measurement
  pass so recorded numbers match derived ones going forward.

## Acceptance criteria

- Running the script twice in a row produces byte-identical output.
- `--check` fails with a diff when a committed number no longer matches the
  repository.
- Every derived number has a reproducible source (no hand-entered values).

## Test commands

```bash
scripts/gen-stats.sh
scripts/gen-stats.sh --check
cargo test --test parity_provenance --locked
```
