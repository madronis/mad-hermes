# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This is the initial unreleased state of the standalone project: an unofficial
Rust port of [Hermes Agent](https://github.com/NousResearch/hermes-agent). No
version tag has been published yet.

### Added

- A 17-crate Edition 2024 Rust workspace pinned to Rust `1.100.1`, with
  `#![forbid(unsafe_code)]` across every first-party crate.
- 5,315 listed tests across the workspace (1 ignored).
- 47 deterministic golden parity fixture families covering 1,979 cases, with
  provenance checks for the fixtures under `tests/parity/`.
- A gateway with 23 mounted platform webhook routes: 4 built-in, 5 core routed,
  and 14 relay routes.
- Supervised native gateway loops for DingTalk, Feishu, WeCom, SMS, Email, IRC,
  and SimpleX, mounted beside their relay routes when configured and failing
  startup closed on partial configuration.
- Pure-Rust `xtask` helpers for deterministic release archive packaging and
  CycloneDX 1.5 SBOM generation and verification.
- Renovate dependency-update configuration and hardened, SHA-pinned GitHub
  Actions CI workflows.
- A Rust runtime core with zero Python runtime components.
