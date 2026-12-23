---
title: Verify the release SBOM signature in install.sh
labels:
  - security
  - enhancement
---

## Summary

The release workflow keyless-signs three artifacts per target - the archive,
`SHA256SUMS-<target>`, and `sbom-<target>.cdx.json` - with separate cosign
bundles (see the "Keyless-sign archive, SBOM, and checksums" step in
`.github/workflows/release.yml`). The installer in `scripts/install.sh`
downloads and verifies only the first two: its `REQUIRED_FILES` list stages
the archive, the checksums file, and their `.bundle` files, but never the
SBOM. The SBOM is also listed inside `SHA256SUMS-<target>` (written by
`scripts/package_archive.py`), so the installer can cross-check its digest
without extra trust roots.

## Tasks

- Extend `scripts/install.sh` to stage `sbom-<target>.cdx.json` and
  `sbom-<target>.cdx.json.bundle` alongside the existing files (download and
  offline modes both).
- Verify the SBOM digest against the matching line in `SHA256SUMS-<target>`
  using the existing `awk` checksum lookup.
- Run a third `cosign verify-blob` with the same
  `--certificate-oidc-issuer` and `--certificate-identity-regexp` pinning
  already used for the archive and checksums.
- Keep `--unsafe-skip-signature-verify` semantics: skipping signature
  verification must still enforce every checksum.
- Extend `scripts/test_install.sh` with offline fixtures covering: SBOM
  digest mismatch, missing SBOM bundle, and the happy path.

## Acceptance criteria

- A successful install verifies archive digest, archive signature, checksums
  signature, SBOM digest, and SBOM signature, in that order, before the
  binary is extracted.
- Tampering with any of the three artifacts (or the SBOM bundle) fails
  closed with a clear message.
- The offline test suite passes without network access.

## Test commands

```bash
bash scripts/test_install.sh
bash -n scripts/install.sh
```
