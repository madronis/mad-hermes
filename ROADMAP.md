# Roadmap

This is the public roadmap for **Hermes - an unofficial Rust port of
Hermes Agent**. It records the current state truthfully, including what is
unfinished and what is blocked on decisions only the repository owner can
make. Items gated on owner decisions carry `TODO(owner):...` tokens,
enumerated in `docs/OWNER_ACTIONS.md`; they are placeholders, not plans
that maintainers may execute unilaterally.

## Current status (audited 2026-12-21)

- **Core workspace is up and green.** A pure-Rust, acyclic 17-crate
  workspace (the `hermes` binary plus 16 library crates, Edition 2024,
  toolchain pinned to Rust `1.100.1`) with `#![forbid(unsafe_code)]` in
  every crate, pedantic clippy with warnings denied, and the workspace
  test suite passing (3,611 tests across 87 suites at the audited baseline
  commit).
- **Parity is tracked, not claimed wholesale.** `PARITY.md` records 67
  capability rows: 59 verified, 2 ported, 3 diverged, and 3 still open.
  45 golden fixtures under `tests/parity/` carry 1,786 recorded cases with
  upstream provenance metadata, enforced by the `parity_provenance` test
  suite. The `skills/`, `optional-skills/`, and `locales/` trees are
  mirrored byte for byte from upstream.
- **The web dashboard is functional** (React 19, 55/55 tests green at the
  audited baseline) and is served by the gateway under a strict
  `Content-Security-Policy`.
- **No standalone port release has been published.** The release
  workflow already defines four build targets, deterministic CycloneDX
  1.5 SBOMs with a fail-closed policy gate, keyless Sigstore signatures,
  SLSA build-provenance attestations, a fail-closed verification job,
  and immutable release creation - but no standalone stable tag for
  this port exists yet, and the workspace version is still `0.1.0`.
  The versioned tags visible in this repository's history (such as
  `v0.21.6`, `v1.0.0`, and `v2026.9.24`) are inherited upstream mirror
  tags carried over from the mirrored history, not releases of this
  port; no standalone `v0.1.0` port release tag exists, and published
  release artifacts remain `UNVERIFIED` (see `docs/AUDIT.md`).
- **Governance, attribution, and community files are landing now.**

## Milestone 1 - Naming, contacts, and attribution (blocked on owner)

Adopt the final project name and repository slug, retire upstream contact
and metadata references, and record named maintainers.

- Owner decisions required: `TODO(owner):project-name`,
  `TODO(owner):repo-slug`, `TODO(owner):security-contact`,
  `TODO(owner):coc-contact`, `TODO(owner):maintainers`,
  `TODO(owner):oauth-cimd-url`.
- Then: rename package and archive metadata, update installer allowlists
  and hardcoded repository references, replace the external OAuth client
  metadata URLs inherited with the ported design, and activate
  `CODEOWNERS`.
- Attribution stays anchored in `NOTICE`, `UPSTREAM_ATTRIBUTION.md`, and
  `LICENSE` regardless of the chosen name.

## Milestone 2 - First signed public release (`v0.1.0`)

Ship a verifiable first release from the existing hand-rolled pipeline.

Already landed on `main`: `scripts/install.ps1` provides the Windows
`x86_64` PowerShell installer with SHA-256 and keyless `cosign`
verification, and the release workflow enforces fail-closed tag/version
binding plus a release preflight.

Remaining work:

- Add a fail-closed repository-identity guard to the release workflow
  before build and publish, keyed to `TODO(owner):repo-slug`.
- Add `SOURCE_DATE_EPOCH` for reproducible archives, build with
  `cargo-auditable`, and include a `THIRD_PARTY_LICENSES` inventory in
  release archives.
- Replace the two build-time Python release helper scripts
  (`scripts/generate_cyclonedx_sbom.py` and
  `scripts/package_archive.py`) with pure-Rust workspace tooling.
- Extend the verified installer to check the SBOM signature, and replace
  the shell-based release-tag parsing with structured JSON parsing.
- After a green dry-run on the renamed repository and owner approval
  (`TODO(owner):first-release-tag`), push the first stable tag. Releases
  are immutable; consumers verify them with `SECURITY.md`.

## Milestone 3 - Parity closure

Close the remaining capability gaps against upstream.

- Port or account for the three open `PARITY.md` rows (upstream's shared
  test-environment pooling, the macOS workflow tooling app bundle, and the
  Electron desktop portal application).
- Keep every synchronized upstream range accounted for in `UPSTREAM.md`,
  `UPSTREAM_CHANGELOG.md`, and `SYNC_STATE`, and keep fixture and parity
  counts from drifting with a stats script.

## Milestone 4 - Continuous assurance

Close the remaining continuous-assurance gaps in CI.

Already landed on `main`: `.github/workflows/rust-workspace.yml` enforces
`cargo audit`, `cargo deny check`, and `cargo vet --locked` in its
`supply-chain` job on pull requests and pushes to `main` (included in
`all-required-checks`); every workflow shares one `actions/checkout` SHA
pin; and `.github/workflows/upstream-drift.yml` produces a read-only
daily drift report against `SYNC_STATE`.

Remaining work:

- Add secret scanning and `zizmor` workflow-pin checks.
- Add CodeQL for the Rust workspace and the web dashboard, an OpenSSF
  Scorecard workflow, and parser fuzz targets for the config, MCP, SSRF,
  and CLI parsers.
- Keep upstream-drift issue escalation read-only and fail-closed until
  the owner grants `TODO(owner):upstream-drift-issues`.

## Milestone 5 - Multi-platform distribution

Match installers to the release matrix and reach package managers.

Already landed on `main`: `scripts/install.ps1` covers the Windows
`x86_64` release target with SHA-256 and keyless `cosign` verification.

Remaining work:

- Add the `x86_64-apple-darwin` target so installer platforms match the
  release matrix; consider musl targets if demand exists.
- Publish a Homebrew tap after owner approval
  (`TODO(owner):homebrew-tap`); publish to crates.io only if the owner
  deliberately changes `publish = false`
  (`TODO(owner):crates-io-token`); publish the hardened container image
  to a GHCR namespace only if approved (`TODO(owner):ghcr-namespace`);
  an npm package only if the dashboard becomes a public package
  (`TODO(owner):npm-scope`).
- After launch, extend packaging to `.deb`/`.rpm`, DMG/MSI/AppImage, and
  Windows arm64 if demand exists.

## Milestone 6 - Documentation and community

- An mdBook documentation site bound to `TODO(owner):public-domain`,
  `llms.txt`, and a machine-readable sync-state record.
- A release-notes template and refreshed benchmarks measured from the
  first public release.
- Complete the OpenSSF Best Practices questionnaire after owner approval
  (`TODO(owner):open-ssf-questionnaire`) and enable GitHub Pages
  (`TODO(owner):github-pages`).

## Non-goals

- **No MCP server mode.** This port is an MCP *client* over HTTP and
  stdio with SHA-256 descriptor pinning; it does not expose an MCP
  server, and no `server.json` will be published.
- **No Python runtime.** Upstream's Python implementation is not restored
  by merges; the mirrored skill trees are data.
- **No official upstream status.** This is an unofficial Rust port of
  Hermes Agent and never claims endorsement by the upstream authors.

Priorities and sequencing behind this roadmap are maintained in
`docs/LAUNCH_PLAN.md`; the audit of record is `docs/AUDIT.md`. Status
fields are updated when evidence changes, not when optimism does.
