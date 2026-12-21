---
title: Ship an x86_64-apple-darwin release target
labels:
  - enhancement
  - ci
---

## Summary

The release matrix in `.github/workflows/release.yml` builds
`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
`aarch64-apple-darwin`, and `x86_64-pc-windows-msvc`, but not
`x86_64-apple-darwin`. The installer's platform detection in
`scripts/install.sh` accepts `Darwin/aarch64` and `Darwin/arm64` only, so
Intel Mac users have no supported installation path even though the codebase
carries no architecture-specific gating that would exclude them.

## Tasks

- Add `x86_64-apple-darwin` to the release matrix on an Intel-capable macOS
  runner image.
- Confirm archive naming (`hermes-<version>-x86_64-apple-darwin.tar.gz`),
  `SHA256SUMS-x86_64-apple-darwin`, and the per-target SBOM flow work
  unchanged (they are target-parameterized already).
- Extend the platform case in `scripts/install.sh` with
  `Darwin/x86_64` mapping to the new target.
- Extend `scripts/test_install.sh` platform-mapping coverage if it asserts
  the supported-target list.

## Acceptance criteria

- A dry-run release builds the target with the same tag binding, SBOM,
  signing, and attestation steps as the existing four.
- `scripts/install.sh` on `Darwin/x86_64` selects the new target and passes
  both verification layers.
- The installer's unsupported-platform error message lists the new target.

## Test commands

```bash
bash scripts/test_install.sh
cargo build --release --locked --bin hermes --target x86_64-apple-darwin
```
