# Contributing to Hermes

Thank you for contributing. This document covers building the workspace,
running the full local verification set before opening a pull request, and
how issues are reported and triaged.

## Prerequisites

- Rust `1.100+` (Edition 2024). The exact toolchain is pinned by
  `rust-toolchain.toml`; any rustup-managed invocation in the repository
  root selects it automatically.
- Node.js `>= 20.19.0` for the optional React 19 Web Dashboard under
  `web/` (the `engines` floor declared in `web/package.json`; CI and the
  container build use Node.js 26).
- Python `3.11+` only for the optional benchmark and repository-check
  helper scripts under `benchmarks/` and `scripts/`. Release archive
  packaging and SBOM generation are pure-Rust `xtask` commands and do not
  require Python.

## Build

```bash
cargo build --workspace --locked            # everything
cargo build --release --locked --bin hermes # the release binary
```

`make release` wraps the release invocation; `make build` omits `--locked`.
The hardened three-stage container build is described in `README.md`.

## Verification before you open a pull request

`make check` runs formatting, linting, and the full test suite. The CI
workflow (`.github/workflows/rust-workspace.yml`) enforces these gates on
Linux and the test suite on macOS and Windows as well; running them locally
first keeps review cycles short.

```bash
make fmt          # cargo fmt --all
make fmt-check    # cargo fmt --all --check
make clippy       # cargo clippy --workspace --all-targets --locked -- -D warnings
make test         # cargo test --workspace --locked
```

CI also rejects rustdoc warnings such as broken links, and runs the
repository hygiene scripts:

```bash
make doc                                     # cargo doc with warnings denied
./scripts/ci-local.sh --skip-supply-chain    # every Rust and hygiene gate
```

Targeted suites while iterating:

```bash
cargo test -p hermes-security --locked          # one crate
cargo test --test parity_provenance --locked   # parity fixture provenance and hygiene
```

The `parity_provenance` suite validates the JSON fixtures under
`tests/parity/`: upstream provenance metadata, derivation descriptions,
and filesystem hygiene. Any change that adds or edits fixtures must keep
it green.

### Supply-chain checks

```bash
cargo install cargo-audit cargo-deny --locked
cargo audit
cargo deny check
```

`deny.toml` pins the license allowlist and bans known-problematic
crates; both tools must pass with the advisory database current.

### Automated dependency updates

All dependency-update pull requests are opened by the Mend Renovate
GitHub App, configured in `.github/renovate.json` (installation is an
owner action; see `docs/OWNER_ACTIONS.md`, Batch B). Routine minor and
patch updates arrive weekly in grouped batches behind a seven-day
release cooldown, major bumps stay ungrouped for manual review,
automatic lock-file maintenance is disabled fail-closed so transitive
refreshes cannot bypass the seven-day cooldown, and OSV/GHSA
vulnerability fixes open immediately, bypassing the cooldown. GitHub Dependabot alerts stay
enabled as defense-in-depth, but Dependabot opens no update pull
requests (`dependabot.yml` was removed so the bots never file
competing PRs).

When reviewing or following up on a Renovate pull request:

- Rust PRs update manifests and `Cargo.lock` together; a new crate
  version may still need a `cargo vet` follow-up (audit or exemption,
  `supply-chain/README.md`) before the `All required checks pass (v2)`
  supply-chain gate goes green.
- Workflow updates must keep every action pinned to a 40-character
  commit SHA with its version comment intact; reject a pin that drops
  either, or `zizmor` and Scorecard will fail.
- The pinned Rust toolchain (`rust-toolchain.toml`) and the
  `Containerfile` base images are tracked as their own review units.

### Release tooling

Release archive packaging and CycloneDX SBOM generation are implemented by
the pure-Rust `xtask` crate; neither requires Python. The shell checker
delegates to `xtask verify-sbom`, and the optional benchmark and
repository-check helper scripts are the only Python consumers.

```bash
cargo run --manifest-path xtask/Cargo.toml --locked -- package --help
cargo run --manifest-path xtask/Cargo.toml --locked -- sbom --help
bash benchmarks/verify_sbom_guarantees.sh --self-test   # delegates to xtask verify-sbom

cargo metadata --format-version 1 --locked --filter-platform x86_64-unknown-linux-gnu > /tmp/cargo-metadata.json
cargo run --manifest-path xtask/Cargo.toml --locked -- sbom --target x86_64-unknown-linux-gnu --metadata /tmp/cargo-metadata.json --output /tmp/sbom.cdx.json
bash benchmarks/verify_sbom_guarantees.sh /tmp/sbom.cdx.json
```

Releases additionally generate a per-target CycloneDX SBOM of the
resolved runtime dependency graph and refuse to publish if it contains
any banned telemetry SDK (checked against the policy denylist in the
checker) or any Python/Node.js runtime dependency. Both claims are
scoped to the resolved runtime dependency SBOM of the shipped Rust
release binary; build- and skill-helper scripts in the source
repository are outside them. The same check can be run locally
against any SBOM.

### Benchmarks

`benchmarks/bench_hermes.sh` measures binary size, cold startup, and
peak RSS for a built binary. Methodology and reporting rules live in
`docs/BENCHMARKS.md`; include its output when a change is expected to affect
them.

## Commit and pull request conventions

- Follow Conventional Commits: `type(scope): subject` - for example
  `fix(gateway): scope shared-chat approvals to exact chat`. Types:
  `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `ci`,
  `security`. Keep the subject in the imperative, 72 characters or
  fewer, no trailing period.
- One logical change per pull request, with the motivating behavior in
  the description and the evidence that the verification set passes.
- Do not commit secrets or credentials. Commit only the lockfiles this
  repository tracks and requires: the workspace `Cargo.lock` (plus the
  standalone `xtask/Cargo.lock` and `fuzz/Cargo.lock`, which CI audits
  separately) and the tracked `web/package-lock.json` required by CI's
  `npm ci`. Do not add any other generated lockfile.
- Security-sensitive changes must state which boundary in
  `SECURITY.md` they touch.

## Reporting issues

Open a GitHub issue with:

- the output of `hermes --version`,
- the platform and how the binary was obtained (release archive,
  self-built, container),
- the smallest reproduction that shows the problem, and
- relevant logs with secrets removed.

Vulnerabilities are **not** reported through public issues; follow the
coordinated disclosure process in `SECURITY.md`.

## Upstream relationship

This repository is a Rust port that tracks an upstream implementation.
`UPSTREAM.md` explains how history is shared, `SYNC_STATE` records the
pinned merge-base, and `UPSTREAM_CHANGELOG.md` maps upstream pull
requests to the commits that ported or accounted for them (regenerate it
with `scripts/update-upstream-changelog.sh --write`). Keep all three
consistent in any change that synchronizes with upstream.

See [`docs/UPSTREAM_SYNC_STRATEGY.md`](docs/UPSTREAM_SYNC_STRATEGY.md) for the
read-only upstream tracking and security-screening process, the clean-`main`
integration cadence and fail-closed gates, and the standalone OSS release
lifecycle (Workstreams 0–7).
