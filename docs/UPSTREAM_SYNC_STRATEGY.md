# Upstream Sync Strategy

This document is the public maintainer guide for tracking the upstream
`NousResearch/hermes-agent` project safely, integrating changes through a clean `main`
trunk, and operating the standalone open-source release lifecycle. Every gate named
below is checked in the repository or in CI.

## 1. Read-only upstream tracking and security-first screening

- **Single upstream pin.** `SYNC_STATE.toml` records the tracked `upstream_repo`
  (`NousResearch/hermes-agent`), the exact 40-hex `commit_sha`, the `base_branch`
  (`main`), and the snapshot `utc_date`; the legacy one-line `SYNC_STATE` mirrors the
  same repository and commit. `scripts/gen-stats.sh` cross-checks both files field by
  field and fails closed when they disagree.
- **Read-only tracking.** Upstream `main` is never written to. A scheduled
  `.github/workflows/upstream-drift.yml` workflow clones upstream without tags, verifies
  that the pinned commit still exists, computes how far upstream `main` has advanced,
  and reports changed paths in the job summary. It is read-only: it never opens issues
  or mutates repository state, and issue escalation remains an owner-gated opt-in
  recorded in `docs/OWNER_ACTIONS.md`.
- **Disposition log.** Every reviewed upstream delta is recorded in `UPSTREAM.md`
  before or alongside the port. Each row states:
  - the exact commit range (`<start>..<end>`),
  - the commit and file counts, naming the changed trees,
  - upstream pull-request numbers or commit identifiers, and
  - the disposition: `ported` (implemented with tests in the Rust workspace), `N/A`
    (not applicable to the pure-Rust workspace, for example desktop UI trees or
    Python-only test harnesses), or `already safe` (the Rust implementation already
    enforces the behavior, citing the existing control and regression test),
  - plus a **Rust exposure note** naming any runtime crate, dependency, or security
    boundary affected by the delta.
- **Security-first screening.** Before any delta is ported, maintainers inspect the diff
  for security regressions, unsafe defaults, weakened validation, secret-handling
  changes, network or TLS changes, filesystem and process-boundary weakenings, and
  supply-chain hazards (new crates, version bumps, build scripts, or downloaded
  binaries). Upstream security fixes take priority over feature work and land with a
  fail-closed regression test that fails on the pre-fix behavior.
- **Pin refresh.** Upstream changes enter this repository only through reviewed merges
  of upstream `main`. Each reviewed merge updates `SYNC_STATE.toml`, `SYNC_STATE`,
  `UPSTREAM.md`, `UPSTREAM_CHANGELOG.md` (regenerated with
  `scripts/update-upstream-changelog.sh --write`), and `PARITY.md` in the same change
  set so the recorded pin, disposition log, and parity claims never drift apart.

## 2. Clean-`main` trunk integration cadence

- **Short-lived scoped branches.** Work on short-lived `type/topic` branches (for
  example `feat/gateway-relay-parity`) scoped to one crate or one concern. Split
  unrelated changes instead of mixing crates or generated files in one branch.
- **Fail-closed local and CI gates.** Before review and again on the promoted commit,
  every change must pass:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets --locked -- -D warnings` plus the `xtask`
    helper workspace with `--all-targets --locked -- -D warnings`
  - `cargo doc --workspace --no-deps --locked` with `RUSTDOCFLAGS="-D warnings"`
  - workspace tests (`cargo test --workspace --locked`) and `xtask` tests
    (`cargo test --manifest-path xtask/Cargo.toml --locked`)
  - `cargo audit` on the root workspace and on `xtask/Cargo.lock`
  - `cargo deny check` on the root workspace and on `xtask` against the same `deny.toml`
  - the set-based `cargo vet` ratchet: `cargo vet --locked` plus
    `scripts/check-vet-ratchet.sh`, which enforces the exact exemption set in
    `supply-chain/vet-exemption-baseline.txt` so exemptions cannot be silently added or
    reordered
  - `scripts/gen-stats.sh --check`
  - `scripts/gen-architecture.sh --check`
  - `scripts/gen-parity-pages.sh --check`
  - `scripts/check-no-python.sh`
  - `scripts/check-shell-syntax.sh`
  - `scripts/check-fixture-anonymization.sh`
  - `scripts/check-containerfile.sh`
  - `gitleaks` against `.gitleaks.toml`
  - `git diff --check`
- **Independent review.** Every change requires two-person or independent review, with
  zero unresolved findings at severity `MEDIUM` or higher before merge. Security-relevant
  changes must name the `SECURITY.md` boundary they affect and include a regression
  test.
- **Linear promotion.** Promote onto protected `main` by fast-forward or rebase so
  history stays linear and every commit matches a reviewed change set. Zero force-pushes
  to `main` or to release tags.
- **Zero unverified parity inflation.** Record each platform and gateway capability at
  its true tier: `gateway_relay` webhook ingress (bearer or Hermes HMAC authentication
  and parser dispatch), native vendor protocol handshake or streaming transport, or a
  real-binary end-to-end witness with a checked-in TCP or process test. Native vendor
  handshakes and streaming transports that are not implemented remain tracked follow-up
  work in `PARITY.md` rather than claimed native parity. Deterministic golden contracts
  under `tests/parity/` pin behavior, and `docs/parity/inventory_ledger.json` (validated
  by `tests/parity_ledger.rs`) refuses `verified_binary` claims without a concrete
  entrypoint, a live route where applicable, and listed test targets.

## 3. Standalone OSS industrialization lifecycle (Workstreams 0–7)

- **Workstream map.** Workstream 0 truth audit; 1 governance and community; 2 naming,
  attribution, and legal; 3 CI and security scanning; 4 release engineering and
  distribution; 5 supply-chain and reproducibility; 6 documentation and developer
  experience; 7 launch operations and continuity. `docs/LAUNCH_PLAN.md` tracks the
  prioritized checklist; `docs/OWNER_ACTIONS.md` registers every owner-only approval
  and is the single source of `TODO(owner):...` placeholders.
- **Single source of truth for generated numbers.** `docs/generated/stats.json`, the
  architecture summary, and the parity row pages are derived deterministically from
  checked-in state (`SYNC_STATE.toml`, `PARITY.md`, `tests/parity/*.json`, `Cargo.toml`,
  `Cargo.lock`, and `rust-toolchain.toml`). Their `--check` modes fail closed on drift.
  Maintainers regenerate generated files instead of hand-editing counts, and documents
  cite `docs/generated/stats.json` rather than copying volatile totals.
- **Non-shadowing binary coexistence.** The standalone port uses a distinct project name,
  binary identity, and default profile directory so an existing upstream installation is
  never shadowed in the executable search path. `HERMES_HOME` remains the explicit
  override, no unconditional upstream-named shim is installed, the `PRAGMA
  application_id` ownership guard refuses to migrate or rewrite a foreign SQLite
  database, and the dry-run-by-default importer never writes to an upstream profile.
- **Governance and attribution.** `GOVERNANCE.md`, `MAINTAINERS.md`,
  `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md`, `NOTICE`,
  `UPSTREAM_ATTRIBUTION.md`, and `LICENSE` describe the unofficial-port relationship and
  preserve upstream MIT attribution. Commits follow Conventional Commits with concise
  imperative subjects and clean author metadata; Developer Certificate of Origin (DCO)
  enforcement is tracked as a governance follow-up once enabled in `CONTRIBUTING.md` and
  CI.
- **CI-only keyless release engineering.** Releases are produced only by CI from an
  immutable `v*.*.*` tag bound to the workspace version. The pipeline builds the pinned
  targets, generates a deterministic per-target CycloneDX SBOM gated by the
  telemetry/Python/Node policy check, packages deterministic archives with `xtask`,
  writes `SHA256SUMS-<target>`, and keyless-signs archives, SBOMs, and checksums with
  Sigstore. A separate fail-closed verify job re-verifies every primary artifact with
  `cosign verify-blob`, checks checksums offline, verifies SLSA build-provenance
  attestations with `gh attestation verify`, and writes a release manifest. Hyphenated
  prerelease tags (for example `v0.1.0-rc.1`) are created with `--prerelease
  --latest=false` so they never move the "latest" release pointer. Publishing happens
  only after the draft release is read back and every asset matches the manifest by its
  numeric `RELEASE_ID`; the final step publishes that exact release ID. `workflow_dispatch`
  runs are dry-runs that build, package, and verify everything without signing,
  attesting, or writing to the transparency log, keeping dry-runs Rekor-zero. Publishing
  is blocked fail-closed until the release-critical `TODO(owner):...` items in
  `docs/OWNER_ACTIONS.md` are resolved, and inherited upstream tags (`v0.21.6`–`v1.0.8`)
  must be archived or clarified before the first port tag is pushed.
- **Contributor funnel and documentation.** Issue and pull-request templates route
  security reports to private disclosure; `CONTRIBUTING.md` defines the build,
  verification, and commit expectations; the mdBook site under `docs/site/` mirrors
  the canonical documentation; and the repository-root `llms.txt` provides a
  machine-readable repository map whose live tree totals come from
  `docs/generated/stats.json`.
- **Reproducible benchmarks.** `docs/BENCHMARKS.md` defines the methodology and reporting
  rules. `benchmarks/bench_hermes.sh` and the benchmark harness record reproducible
  single-host and multi-implementation measurements (binary size, cold startup, peak
  memory, and suite totals) pinned to the commit and upstream pin recorded in
  `SYNC_STATE.toml`.

## Related documents

- [`UPSTREAM.md`](../UPSTREAM.md) - upstream relationship and disposition log.
- [`SYNC_STATE.toml`](../SYNC_STATE.toml) - machine-readable upstream pin.
- [`PARITY.md`](../PARITY.md) - subsystem parity matrix and evidence.
- [`docs/parity/README.md`](parity/README.md) - parity tracking, statuses, fixtures, and
  the inventory ledger.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) - build, verification, and review workflow.
- [`SECURITY.md`](../SECURITY.md) - trust boundaries and disclosure policy.
- [`docs/LAUNCH_PLAN.md`](LAUNCH_PLAN.md) - Workstreams 0–7 launch checklist.
- [`docs/OWNER_ACTIONS.md`](OWNER_ACTIONS.md) - owner-only approvals and release hard
  stops.
- [`docs/BENCHMARKS.md`](BENCHMARKS.md) - benchmark methodology and recorded results.
