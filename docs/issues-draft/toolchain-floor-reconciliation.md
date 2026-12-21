---
title: Reconcile documented toolchain floors
labels:
  - good first issue
  - documentation
---

## Summary

The documented and enforced minimum tool versions disagree across the
repository:

- Node.js: `README.md` and `CONTRIBUTING.md` say `22+`, while
  `web/package.json` declares `>=20.19.0` in its engines field, CI
  (`.github/workflows/rust-workspace.yml`) pins `26`, and the
  `web-builder` stage in `Containerfile` runs a `26.x` image.
- Rust: docs say `1.100+`, `rust-toolchain.toml` pins `1.100.1`, and the
  container build stage references a `1.100.0` image tag.
- Python: `CONTRIBUTING.md` and the SBOM helper require `3.11+`,
  `scripts/package_archive.py` still documents `3.8+`, and the release
  workflow installs `3.13`.

## Tasks

- Decide the true minimum for each toolchain (the floors the code actually
  requires, not the versions CI happens to pin) and record them in exactly
  one authoritative place per toolchain.
- Update `README.md`, `CONTRIBUTING.md`, `web/package.json` engines,
  `Containerfile`, and `scripts/package_archive.py` to agree with the
  decision; keep CI pins as-is unless they fall below the new floors.
- State explicitly in `CONTRIBUTING.md` which document is authoritative for
  each floor.

## Acceptance criteria

- `grep` for each toolchain name across `README.md`, `CONTRIBUTING.md`,
  `web/package.json`, `Containerfile`, and `scripts/*.py` shows no
  contradictory floor claims.
- The `web` job and container build continue to pass with the reconciled
  values.

## Test commands

```bash
grep -rn "22+\|>=20\|node-version\|1\.100\|3\.11\|3\.8" README.md CONTRIBUTING.md web/package.json Containerfile scripts/*.py .github/workflows/*.yml rust-toolchain.toml
make check-all
```
