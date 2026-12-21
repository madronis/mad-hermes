---
title: Harden release reproducibility with SOURCE_DATE_EPOCH and cargo-auditable
labels:
  - enhancement
  - ci
  - security
---

## Summary

Three supply-chain gaps remain in the release build path:

1. The "Build release binary" step in `.github/workflows/release.yml` runs a
   plain `cargo build --release --locked --bin hermes --target` with no
   `SOURCE_DATE_EPOCH`, so binary and archive digests embed build timestamps.
2. The binary is not built with `cargo-auditable`, so the shipped executable
   does not embed the crate list that produced it.
3. Release archives contain only the binary, `LICENSE`, and `README.md`
   (see the members list in `scripts/package_archive.py`); there is no
   `THIRD_PARTY_LICENSES` file, and the installer allowlist in
   `scripts/install.sh` (the `hermes|LICENSE|README.md` case) matches that.

## Tasks

- Export a fixed `SOURCE_DATE_EPOCH` (derived from the release tag commit)
  for the build, archive, and SBOM steps.
- Build with `cargo auditable build` (pinned tool version) so the binary
  embeds its dependency list; confirm the SBOM policy gate still passes.
- Generate `THIRD_PARTY_LICENSES` from the locked dependency graph (crate
  names, versions, licenses, and repository links from `Cargo.lock` /
  `cargo metadata`), stage it into the archive next to `LICENSE`, and add
  it to the installer member allowlist.
- Add a reproduce job that rebuilds the same tag from a clean checkout and
  compares digests for the archive and SBOM.

## Acceptance criteria

- Two builds of the same tag in the same environment produce identical
  `SHA256SUMS-<target>` entries.
- `THIRD_PARTY_LICENSES` lists every locked runtime dependency with its
  declared license, and the installer accepts it as a member.
- The fail-closed verify job in the release workflow validates all staged
  artifacts including the new file.

## Test commands

```bash
cargo auditable build --release --locked --bin hermes
python scripts/package_archive.py --binary target/release/hermes --sbom sbom.cdx.json --target x86_64-unknown-linux-gnu --version 0.1.0 --dist dist
bash benchmarks/verify_sbom_guarantees.sh sbom.cdx.json
```
