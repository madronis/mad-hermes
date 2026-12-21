---
title: Replace vet exemptions with audits for security-boundary crates
labels:
  - security
  - dependencies
---

## Summary

`cargo vet` currently passes with 350 `[[exemptions.<crate>]]` entries in
`supply-chain/config.toml` and an empty `supply-chain/audits.toml`. Every
dependency is therefore trusted by default, including the crates that sit
directly on security boundaries: `ring` (0.17.x), `rustls` and
`rustls-pki-types` (TLS), `rusqlite` (bundled SQLite and the session store),
`hmac`, `sha2`, `sha2`'s digest dependencies, `zeroize` (secret erasure), and
the `secrecy` wrapper. An exemption means "unreviewed"; an audit records
what was actually reviewed and to what criteria.

## Tasks

- For each security-boundary crate in the list above (start there; the long
  tail can stay exempted), review the version range in use against the
  `safe-to-deploy` criteria and record a real audit entry in
  `supply-chain/audits.toml` with the reviewed version, the criteria, a
  short evidence note, and the reviewer name or role.
- Remove the corresponding `[[exemptions.<crate>]]` block from
  `supply-chain/config.toml` as each audit lands, so audited and exempted
  sets never overlap.
- Where a trusted third party already publishes audits (for example the
  Mozilla or ISRG audit sets for TLS-related crates), import them through
  the vet imports mechanism instead of re-reviewing, and record the
  import in `supply-chain/imports.lock`.
- Document the audit methodology and the intended criteria for future
  auditors in `supply-chain/` (a short README).

## Acceptance criteria

- Every crate listed above is covered by an in-tree audit or a recorded
  import, with zero overlapping exemption entries.
- `cargo vet --locked` passes with the reduced exemption count.
- No audit entry asserts criteria without evidence notes.

## Test commands

```bash
cargo vet --locked
cargo vet --locked suggest
```
