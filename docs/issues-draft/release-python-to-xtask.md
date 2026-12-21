---
title: Replace the release Python helpers with a Rust xtask
labels:
  - enhancement
  - ci
---

## Summary

The release pipeline depends on two Python helpers plus an inline
`python -c` one-liner: `scripts/generate_cyclonedx_sbom.py` (deterministic
CycloneDX 1.5 SBOM generation), `scripts/package_archive.py` (deterministic
archives and checksums), and a `tomllib` version read in
`.github/workflows/release.yml`. This makes Python a required toolchain on
every release runner even though the product itself is pure Rust. Porting
the helpers to a workspace `xtask` crate removes that dependency and keeps
the logic under the same clippy, vet, and review policy as the rest of the
codebase.

## Tasks

- Add an `xtask` crate (excluded from the published package set like every
  other member) exposing at least: `xtask sbom`, `xtask package`, and
  `xtask workspace-version`.
- Port `scripts/generate_cyclonedx_sbom.py` byte-for-byte: same CycloneDX
  1.5 output, stable key order, no timestamps, and the UUIDv5 serial derived
  from the lockfile digest. The SBOM policy gate
  (`benchmarks/verify_sbom_guarantees.sh`) must pass unchanged against the
  new output.
- Port `scripts/package_archive.py` byte-for-byte: identical archive
  members, modes, and fixed mtimes for `.tar.gz` and `.zip`, identical
  `SHA256SUMS-<target>` contents.
- Switch the release workflow steps to `cargo run --locked --bin xtask --`
  invocations and drop the `actions/setup-python` step.
- Regenerate `docs/ARCHITECTURE.md` with `scripts/gen-architecture.sh`
  after adding the workspace member.

## Acceptance criteria

- For a fixed repository state, the old Python helpers and the new xtask
  produce identical SBOM bytes and identical archive/checksum bytes
  (verify with `sha256sum` on both outputs before deleting the scripts).
- Release jobs no longer install or invoke Python.
- `scripts/test_install.sh` and the SBOM guarantee self-test pass against
  xtask-produced artifacts.

## Test commands

```bash
cargo run --locked --bin xtask -- sbom --target x86_64-unknown-linux-gnu --output sbom.cdx.json
bash benchmarks/verify_sbom_guarantees.sh sbom.cdx.json
cargo test --workspace --locked
```
