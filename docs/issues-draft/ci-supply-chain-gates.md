---
title: Run advisory, license, and vet gates in CI
labels:
  - ci
  - security
  - dependencies
---

## Summary

The Rust CI job (`.github/workflows/rust-workspace.yml`) currently runs only
formatting, clippy, tests, and a release build. Four supply-chain checks that
already have repository configuration are not enforced anywhere:

- `cargo audit` — advisory database scan. The known baseline has one allowed
  unmaintained advisory (`RUSTSEC-2024-0449`, `unsafe-libyaml`), so the job
  should either tolerate unmaintained-severity warnings or ignore that single
  advisory ID with a comment.
- `cargo deny check` — license, duplicate-crate, and source bans configured in
  `deny.toml` (including the `openssl`/`openssl-sys` ban).
- `cargo vet --locked` — stored review criteria configured in
  `supply-chain/config.toml` and `supply-chain/audits.toml`.
- `benchmarks/verify_sbom_guarantees.sh --self-test` — the release SBOM policy
  gate's offline self-test.

`scripts/test_install.sh` is an offline, dependency-free test for the
installer and can join the same job.

## Tasks

- Add a `supply-chain` job to `.github/workflows/rust-workspace.yml` that
  installs the three cargo subcommands with pinned versions and runs the
  checks listed above, failing closed on any violation.
- Keep the job cache-aware (reuse the existing `actions/cache` pattern and
  key on `Cargo.lock`).
- Align `make clippy` in the `Makefile` with the CI invocation by adding
  `--locked`, so local runs enforce the same lockfile as CI.
- Document the new gates in `CONTRIBUTING.md` next to the existing local
  verification commands.

## Acceptance criteria

- Pushing a change that introduces an advisory, license violation, or vet
  failure fails the required-checks aggregate job.
- The new job adds no network dependency at test time beyond fetching the
  advisory database and toolchain components.
- `make clippy` and the CI clippy step are invocation-identical.

## Test commands

```bash
cargo audit
cargo deny check
cargo vet --locked
bash benchmarks/verify_sbom_guarantees.sh --self-test
bash scripts/test_install.sh
make check
```
