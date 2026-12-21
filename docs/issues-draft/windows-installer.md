---
title: Add a PowerShell installer for Windows
labels:
  - enhancement
  - ci
---

## Summary

The release workflow builds and publishes `x86_64-pc-windows-msvc` archives
(a `.zip` containing `hermes.exe`), but `scripts/install.sh` supports only
Linux and Apple Silicon: its platform detection case rejects
`MINGW*`/`CYGWIN*`/`MSYS*` styles entirely, and Windows users have no
fail-closed install path despite signed artifacts being available. The
shell installer's verification design (checksum then keyless cosign with
workflow-identity pinning) should be mirrored, not reinvented.

## Tasks

- Add `scripts/install.ps1` mirroring `scripts/install.sh`: resolve the
  release version (or accept a pinned one), detect the target, download the
  archive, `SHA256SUMS-x86_64-pc-windows-msvc`, and their `.bundle` files,
  verify the SHA-256 digest, run `cosign verify-blob` with the same
  `--certificate-oidc-issuer` and tag-anchored `--certificate-identity-regexp`
  pinning, validate archive members against the allowlist, and install
  `hermes.exe` to a destination directory.
- Support the same flags: version selection, destination directory,
  offline directory mode, and an explicit signature-skip switch that still
  enforces the checksum.
- Fail closed when `cosign` is unavailable unless the skip switch is passed.
- Add a CI smoke job (Windows runner) that runs the installer against a
  staged offline directory containing fixture artifacts and asserts the
  installed binary reports the expected version, plus negative cases for
  tampered digests.

## Acceptance criteria

- `scripts/install.ps1` refuses unsigned or mismatched artifacts with a
  clear error, exactly like the shell installer.
- The offline smoke job passes on the Windows runner without network
  access to the release storage.
- Both installers document the same supported-target matrix.

## Test commands

```bash
bash scripts/test_install.sh
pwsh -NoProfile -File scripts/install.ps1 -OfflineDir <staged-dir> -Version <tag>
```
