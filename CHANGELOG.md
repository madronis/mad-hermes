# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project follows the Semantic Versioning policy in
[`VERSIONING.md`](VERSIONING.md). Upstream synchronization history is tracked
separately in [`UPSTREAM_CHANGELOG.md`](UPSTREAM_CHANGELOG.md).

## [Unreleased]

The first public release is planned as `v0.1.0`. No `v0.1.0` tag or GitHub
release has been published; publication is pending owner sign-off in
[`docs/OWNER_ACTIONS.md`](docs/OWNER_ACTIONS.md).

### Added

- A 17-crate Edition 2024 Rust workspace built with the pinned Rust `1.100.1`
  toolchain: the `hermes` binary and 16 library crates, with every first-party
  crate enforcing `#![forbid(unsafe_code)]`.
- Zero Python runtime components. Python files remain only as bundled skill
  assets and are not part of the executable runtime.
- Native interfaces for the same runtime: the `hermes` CLI, a Ratatui TUI, and
  a React web dashboard served by the gateway.
- A 23-platform registry: 1 native bidirectional platform, 3 built-in gateway
  adapters, 5 core webhook routes, 14 native gateway loops, and 0 relay-only
  routes.
- Live workspace test counts in
  [`docs/generated/stats.json`](docs/generated/stats.json) and deterministic
  golden parity fixture families under [`tests/parity/`](tests/parity/).
  Counts are generated from the workspace and are not duplicated here, so they
  cannot drift.
- Renovate dependency-update configuration and SHA-pinned GitHub Actions CI.
- A release pipeline that produces deterministic CycloneDX SBOMs, keyless
  cosign signatures, checksums, and SLSA build-provenance attestations, then
  verifies them before publication.

### Security

- Fail-closed shell, path, SSRF, and sandbox security boundaries: command and
  code execution are approval-gated and environment-scrubbed; `PathPolicy`
  canonicalizes and confines file access; outbound requests reject loopback,
  private, link-local, and related targets with redirects disabled and DNS
  pinning; sandbox isolation fails closed when a required backend is
  unavailable.

### Changed

- Release identity is derived from `[workspace.package].version`, and the
  release workflow fails closed when a tag does not match the embedded version.
- Upstream synchronization is tracked separately in `UPSTREAM_CHANGELOG.md`;
  upstream numbering does not determine this project's release version.
