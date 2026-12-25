# OSS Readiness Audit (Workstream 0)

- **Date:** `2026-12-22`
- **Audited commit:** `main` at `5a35f5a1001cf5a67b3ba3e58a7cbd5bde787a50` (`2026-12-22T14:53:02Z`).
- **Method:** read-only inspection of the checkout and git refs with `git`, `rg`, `jq`, and line counts. No `cargo` command, build, test, or network request was run while authoring this document. Gate results are the recorded values in `docs/generated/stats.json` and `PARITY.md`; anything not re-executed here is labelled `RECORDED` or `UNVERIFIED`, never `PASS`.
- **Positioning contract:** this project is **an unofficial Rust port of Hermes Agent** and must never imply official upstream endorsement.
- **Scope guard:** Workstream 0 changes no code, runtime, `skills/`, `optional-skills/`, or `locales/` files.

## 1. Recorded snapshot at the audited commit

| Fact | Recorded value | Evidence |
|---|---|---|
| Audit baseline | `5a35f5a1001cf5a67b3ba3e58a7cbd5bde787a50` | Git ref `main` at `2026-12-22T14:53:02Z` |
| Upstream pin | `b17a92a47a8172d8f7cfa782525ef16e1356e9bf` (`b17a92a47a81`), recorded `2026-12-22T08:30:00Z` | `SYNC_STATE.toml:13-16`; `SYNC_STATE:1`; `docs/generated/stats.json:2-5` |
| Workspace size | `crate_count: 17` packages: the root `hermes` binary plus 16 library crates | `docs/generated/stats.json:6`; `Cargo.toml:3-20`; `Cargo.toml:107-120`; 16 `crates/*/Cargo.toml` files |
| Listed tests | `tests_listed: 4938` (`4,938`), `tests_ignored: 1`, `tests_source: cargo` | `docs/generated/stats.json:7-9`; counting rule at `scripts/gen-stats.sh:19-30` |
| Parity ledger | `parity_total: 72`, `parity_verified: 63`, `parity_ported: 3`, `parity_diverged: 3`, `parity_todo: 3`, `parity_not_applicable: 0`, `parity_pct: 87.5` | `docs/generated/stats.json:10-17`; `PARITY.md:7-8` |
| Golden fixtures | `golden_families: 46`, `golden_cases: 1937` | `docs/generated/stats.json:18-19`; `tests/parity/README.md:12` |
| Toolchain | `rust_toolchain: 1.100.1`, `rust_msrv: 1.100` | `docs/generated/stats.json:20-21`; `rust-toolchain.toml:2`; `Cargo.toml:25` |
| Python scope | `python_skills_count: 159` under `skills/` and `optional-skills/`; `python_runtime_core_count: 0` | `docs/generated/stats.json:22-23`; `scripts/gen-stats.sh:45-49`; `scripts/check-no-python.sh:145` |
| Workflows | `9` files under `.github/workflows/` | `release.yml`, `rust-workspace.yml`, `docs.yml`, `fuzz.yml`, `coverage.yml`, `codeql.yml`, `scorecard.yml`, `upstream-drift.yml`, `zizmor.yml` |
| Dependency updates | Renovate configuration is present; no `.github/dependabot.yml` exists | `.github/renovate.json:1-23`; `docs/OWNER_ACTIONS.md:26` |
| Release tooling | Pure-Rust `xtask` helper workspace | `xtask/Cargo.toml:1-18,38-45`; `xtask/src/main.rs:38-56` |
| Release tags | `69` `v*` tags exist; none is `v0.1.0` or a `v0.1.0-rc*` tag | Git tag refs in the audited checkout; `release.yml:5-6` defines the release trigger |

## 2. Gate status

The table separates what is enforced by configuration from what was actually executed for this document. Because Workstream 0 is read-only, the only measured values below are the recorded counts from the repository's generators.

| Gate | Status in this audit | Evidence |
|---|---|---|
| `cargo fmt` and Clippy with `-D warnings` | `RECORDED` at the parity evidence commit `551b57d4a5a`; not re-executed at `HEAD` | `PARITY.md:8`; CI definition at `rust-workspace.yml:69-82` |
| rustdoc with `-D warnings` | `CONFIGURED` in CI; not recorded in `PARITY.md` and not re-executed at `HEAD` | `rust-workspace.yml:84-87`; `PARITY.md:8` lists no rustdoc gate |
| Workspace tests | `RECORDED`: `4,938` listed, `1` ignored; not re-executed at `HEAD` | `docs/generated/stats.json:7-9`; `rust-workspace.yml:102-105,154-155,199-200` |
| Web tests and production build | `RECORDED`: `6/6` test files, `55/55` tests, and a successful Vite build at the parity evidence baseline; not re-executed at `HEAD` | `PARITY.md:33` |
| Web lint and TypeScript typecheck | `CONFIGURED` in CI; not re-executed at `HEAD` | `rust-workspace.yml:202-234` |
| `cargo audit`, `cargo deny check`, `cargo vet --locked`, exemption ratchet, gitleaks | `CONFIGURED` in required CI; not re-executed at `HEAD` | `rust-workspace.yml:236-411`; `deny.toml:1-31`; `supply-chain/config.toml:1-30` |
| Repository hygiene gates (`git diff --check`, shell syntax, Python scope, statistics drift, architecture, parity pages, Containerfile, OCI smoke self-test, SBOM self-test, benchmark self-test, installer self-test) | `CONFIGURED` in required CI | `rust-workspace.yml:413-455` |
| Docs site validation and mdBook build | `CONFIGURED`; link checking covers `docs/site/` only | `docs.yml:92-134` |
| Fuzz smoke and weekly pass | `CONFIGURED` | `fuzz.yml:4-14,35-45,90-116` |
| Release workflow | `CONFIGURED`; never executed from a `v*` tag in the audited checkout | `release.yml:1-882`; no `v0.1.0` tag |
| Published release artifacts | `UNVERIFIED` | No `v0.1.0` release tag or downloaded artifact set was audited |

## 3. Claim-by-claim verification

| Claim | Verdict | Evidence |
|---|---|---|
| The workspace has 17 packages: one binary and 16 libraries | `VERIFIED` | `docs/generated/stats.json:6`; `Cargo.toml:3-20`; `Cargo.toml:107-120`; 16 directories under `crates/` |
| Edition 2024, Rust floor `1.100`, pinned `1.100.1` | `VERIFIED` | `Cargo.toml:24-25`; `rust-toolchain.toml:2`; `docs/generated/stats.json:20-21` |
| `unsafe_code` is forbidden at the workspace and crate level | `VERIFIED` | `Cargo.toml:35-36`; `src/main.rs:3`; all 16 `crates/*/src/lib.rs` files carry the same crate attribute |
| Clippy `all` and `pedantic`, with `unwrap_used` and `expect_used`, are warnings that CI denies | `VERIFIED` | `Cargo.toml:39-43`; `rust-workspace.yml:81-82` |
| Upstream tracking is pinned and parity is tracked as a finite ledger, not a completeness claim | `VERIFIED` with an evidence-lag caveat | `SYNC_STATE.toml:13-16`; `UPSTREAM.md:5-7`; `UPSTREAM_CHANGELOG.md:9`; `PARITY.md:5,7-8`; `docs/generated/stats.json:10-17` |
| `PARITY.md` evidence is recorded at an older gate commit than the current sync pin | `VERIFIED` gap | `PARITY.md:3` names upstream `05c4b8c8030` and `PARITY.md:8` records the gate at `551b57d4a5a`; `SYNC_STATE.toml:14` pins `b17a92a47a81` |
| The golden fixture contract is 46 families and 1,937 cases, with two structured fixtures that carry no `cases` array | `VERIFIED` | `tests/parity/README.md:12`; `docs/generated/stats.json:18-19`; the two exceptions are named at `tests/parity/README.md:12` |
| The web dashboard is built with Node at build time only and served as static files at runtime | `VERIFIED` | `web/package.json:2-8`; `Containerfile:16-28` (web builder); `Containerfile:30-51` (runtime); `Containerfile:51` copies the built dashboard |
| All `159` tracked `.py` files are skill assets under `skills/` and `optional-skills/`; `0` tracked `.py` files exist outside those trees, and the shipped runtime has no Python dependency | `VERIFIED` | `docs/generated/stats.json:22-23`; `scripts/check-no-python.sh:1-13,145`; `Containerfile:30-63` installs no Python runtime |
| MCP support is client-only: HTTP and stdio clients, no server mode and no MCP Registry `server.json` | `VERIFIED` | `crates/hermes-tools/src/mcp.rs:683-695,1270,1325-1331,1391-1394`; `src/main.rs:734-772`; `crates/hermes-gateway/src/dashboard_api.rs:191`; `crates/hermes-gateway/src/ws_rpc.rs:79-81,109-112`; `README.md:438-445`; no `server.json` is tracked |
| The release matrix has four targets | `VERIFIED` as configured | `release.yml:117-129` |
| The release pipeline signs and verifies 13 primary artifacts: four archives, four SBOMs, four per-target checksum files, and one aggregate checksum file; the verify job then generates `RELEASE-MANIFEST.json` before publication | `VERIFIED` as configured | `release.yml:373-384`; `release.yml:393-411`; `release.yml:528-568`; `release.yml:592-615`; `release.yml:644-658`; `release.yml:660-666` |
| `SOURCE_DATE_EPOCH` is derived from the tagged commit and recorded in the release manifest | `VERIFIED` as configured | `release.yml:187-189`; `release.yml:524-526`; `release.yml:644-658` |
| SBOM generation and the telemetry/Python/Node policy gate are pure Rust and deterministic | `VERIFIED` in source and unit tests | `xtask/src/sbom.rs:1-14,353-360,2080`; `release.yml:297-303,586-590`; `benchmarks/verify_sbom_guarantees.sh:1-69` |
| Archives are deterministic: fixed ownership, modes, mtimes, and a sorted member stream | `VERIFIED` in source and unit tests | `xtask/src/package.rs:1-13,358-412,693-721`; `release.yml:322-338` |
| The packager bundles `skills/`, `optional-skills/`, `locales/`, and optional `web/dist/`, in addition to the binary, `LICENSE`, and `README.md` | `VERIFIED` | `xtask/src/package.rs:248-283` |
| The release workflow signs all primary artifacts with keyless cosign bundles and re-verifies them | `VERIFIED` as configured | `release.yml:393-411`; `release.yml:592-615` |
| The release workflow mints and re-verifies SLSA build-provenance attestations | `VERIFIED` as configured | `release.yml:413-427`; `release.yml:623-642` |
| Publication is draft-first and immutable: create a draft, verify every asset by release ID, then publish; an existing release is refused | `VERIFIED` as configured | `release.yml:774-802`; `release.yml:804-868`; `release.yml:869-882` |
| Release identity is fail-closed: the tag must resolve to the run commit, the Cargo version must match the tag, the Cargo repository must match the GitHub repository, and release-critical owner placeholders are refused | `VERIFIED` as configured | `release.yml:155-191`; `release.yml:193-255`; `release.yml:715-742`; `release.yml:744-772` |
| `xtask` is a pure-Rust helper workspace with no C library or FFI dependency | `VERIFIED` | `xtask/Cargo.toml:1-18,38-45`; `xtask/src/main.rs:38-56` |
| The POSIX installer performs SHA-256 plus keyless cosign verification and refuses unsafe archive members | `VERIFIED` | `scripts/install.sh:1-29`; `scripts/install.sh:318-364`; `scripts/install.sh:367-404` |
| The Windows installer performs SHA-256 plus keyless cosign verification and requires an externally supplied repository slug | `VERIFIED` | `scripts/install.ps1:1-23`; `scripts/install.ps1:88-105`; `scripts/install.ps1:198-225` |
| The offline installer test suite covers the POSIX installer paths | `VERIFIED` as source inspection | `scripts/test_install.sh:1-27` |
| `NOTICE`, `UPSTREAM_ATTRIBUTION.md`, and the preserved MIT notice are present | `VERIFIED` | `NOTICE:1-6`; `UPSTREAM_ATTRIBUTION.md:3-7`; `LICENSE:1-32`; `Cargo.toml:33`; `SOUL.md:1` |
| Governance and community files exist, but maintainer identity and contacts are still placeholders | `VERIFIED` | `CODE_OF_CONDUCT.md:1-6,62-63`; `GOVERNANCE.md:1-31`; `.github/CODEOWNERS:1-18`; `MAINTAINERS.md:1-22`; `docs/OWNER_ACTIONS.md:14-28` |
| Renovate owns dependency updates in configuration, with a seven-day routine cooldown and vulnerability bypass | `VERIFIED` in configuration; app installation is external | `.github/renovate.json:1-23`; `.github/renovate.json:14-23`; no `.github/dependabot.yml` exists |
| The docs site is an mdBook under `docs/site/`, alongside a repository-root `llms.txt` discovery map, machine-readable `SYNC_STATE.toml`, and a statistics generator | `VERIFIED` | `docs/site/book.toml:1-12`; `docs/site/src/SUMMARY.md:1-15`; `llms.txt:1-10`; `SYNC_STATE.toml:13-16`; `scripts/gen-stats.sh:1-70` |
| The docs workflow validates and builds the site but does not deploy it | `VERIFIED` | `docs.yml:14-18`; `docs.yml:92-134` |
| No standalone release is recorded as published (owner-tracked external state; `UNVERIFIED` locally from the checkout); `Cargo.toml` version is `0.1.0` | `VERIFIED` for the local version; external publication state `UNVERIFIED` | `Cargo.toml:23`; no `v0.1.0` tag in the audited checkout; `README.md:514-515` |
| `cargo-auditable` and `THIRD_PARTY_LICENSES` are not present in the release pipeline | `VERIFIED` absence | `release.yml:269` is a plain `cargo build`; `xtask/src/package.rs:278-283` lists archive members; no tracked `THIRD_PARTY_LICENSES` file exists |
| No OCI image, Homebrew formula, crates.io package, or public npm package is published from this workflow | `VERIFIED` absence | `release.yml:35-882` has no image or registry job; `Cargo.toml:32,115` sets `publish = false`; `web/package.json:4` is private |
| The last benchmark capture is at `3d19ced4139`, not at a release tag | `VERIFIED` | `docs/BENCHMARKS.md:473-482` |

## 4. Contradictions and gaps

| ID | Exact reference | Finding |
|---|---|---|
| C1 | `Cargo.toml:27-30`; `SECURITY.md:12-15`; `scripts/install.ps1:20-23`; `release.yml:236-255,744-772` | The repository still carries the upstream repository URL and unresolved owner placeholders; the release preflight fails a real tag push until the rename and owner values land. |
| C2 | `README.md:246`; `README.md:392-393`; `crates/hermes-gateway/src/server.rs:74,4654-4658` | The README cites `crates/hermes-gateway/src/server.rs:3444` as the CSP application site, but the policy is actually applied at `crates/hermes-gateway/src/server.rs:4654-4658`; the constant remains at `crates/hermes-gateway/src/server.rs:74-75`. |
| C3 | `CONTRIBUTING.md:12-14`; `web/package.json:7`; `xtask/Cargo.toml:38-45`; `CONTRIBUTING.md:131-132`; `rust-workspace.yml:94,219` | The contributor guide says Node `22+` while the README and package metadata declare a `>=20.19.0` floor; it describes Python `3.11+` as required for release tooling while SBOM generation and archive packaging are Rust `xtask` (benchmark and check scripts still use `python3`); and it forbids generated lockfiles outside `Cargo.lock` while `web/package-lock.json` is tracked and required by CI. |
| C4 | `SECURITY.md:439`; `xtask/src/package.rs:248-283` | The security policy describes the archive as binary, `LICENSE`, and `README.md`; the packager also bundles `skills/`, `optional-skills/`, `locales/`, and optional `web/dist/`. |
| C5 | `PARITY.md:3,8`; `SYNC_STATE.toml:14` | The parity ledger counts are current, but its recorded gate evidence names upstream `05c4b8c8030` at commit `551b57d4a5a`, while `SYNC_STATE.toml` pins `b17a92a47a81`. The matrix does not claim a refresh at the current pin. |
| C6 | `release.yml:266-269`; `xtask/src/package.rs:278-283`; `scripts/install.sh:318-323,344-364` | There is no `cargo-auditable`, no `THIRD_PARTY_LICENSES` archive member, and no rebuild-and-compare reproducibility gate; the POSIX and Windows installers verify the archive and checksum signatures, not the SBOM signature. |
| C7 | `scripts/install.sh:175-190,276,285-292`; `release.yml:117-129` | The release matrix includes `aarch64-apple-darwin` and `x86_64-pc-windows-msvc`; the POSIX installer covers Linux x86_64/aarch64 and macOS aarch64, still parses release JSON with `sed`, and leaves Windows to `install.ps1`. |
| C8 | `scripts/test_install.sh:3`; `scripts/install.ps1:1-23` | The offline installer test targets `install.sh`; there is no equivalent automated test for the PowerShell installer. |
| C9 | `docs/BENCHMARKS.md:473-482` | The only measured row is at `3d19ced4139`; there is no measured `v0.1.0` row because no `v0.1.0` tag exists. |
| C10 | `release.yml:778-785`; no tracked `CHANGELOG.md` | Release notes are a fixed inline body; there is no changelog or reusable release-notes template. |
| C11 | `.github/CODEOWNERS:3-18`; `GOVERNANCE.md:28-31`; `docs/OWNER_ACTIONS.md:19,27` | CODEOWNERS rules remain comment-gated, and the governance structure expects two maintainers while only placeholder ownership is recorded. |
| C12 | `Cargo.toml:27-30`; `scripts/install.sh:33,40`; `MAINTAINERS.md:3` | Repository identity is split: package metadata still names the upstream repository, the POSIX installer pins the current release identity strings, and the maintainer page names the repository slug. A rename must update all three. |
| C13 | `docs.yml:14-18`; `docs/OWNER_ACTIONS.md:23` | The docs site is validated and built but never deployed in this checkout; GitHub Pages is recorded as disabled pending the owner decision (owner-tracked external state; `UNVERIFIED` locally). |

## 5. Bus-factor continuity inventory

| Surface | Owner-controlled state today (evidence) | Continuity action |
|---|---|---|
| Repository administration and releases | No named second maintainer is recorded; CODEOWNERS is comment-gated (`.github/CODEOWNERS:3-18`; `GOVERNANCE.md:28-31`); release creation needs write access (`release.yml:774-882`). | `TODO(owner):maintainers`, `TODO(owner):secondary-maintainer-access`, `TODO(owner):branch-protection` |
| crates.io | Not configured: `publish = false` (`Cargo.toml:32,115`); no trusted-publisher job in `release.yml`. | `TODO(owner):crates-io-token` only if registry distribution is approved |
| Signing identity | Keyless Sigstore through GitHub Actions OIDC (`release.yml:348-356,388-391`); no long-lived signing key is stored in the repository. | Second maintainer with release access; protected tags |
| Homebrew tap | Absent; no formula or tap job in `release.yml`. | `TODO(owner):homebrew-tap` |
| GHCR | Absent; `Containerfile` exists but `release.yml` has no image job. | `TODO(owner):ghcr-namespace` |
| Domain and contacts | Security and Code of Conduct contacts remain placeholders (`SECURITY.md:12-15`; `CODE_OF_CONDUCT.md:62-63`). | `TODO(owner):public-domain`, `TODO(owner):security-contact`, `TODO(owner):coc-contact` |
| Dependency updates | Renovate configuration is present; the app installation is an owner action (`.github/renovate.json:1-23`; `docs/OWNER_ACTIONS.md:26`). | `TODO(owner):renovate-app` |
| Docs hosting | The mdBook site is built but not deployed (`docs.yml:14-18`). | `TODO(owner):github-pages`, `TODO(owner):public-domain` |

## 6. Audit method and reproduction

The audit resolved every file and line reference above against the checkout at `5a35f5a1001cf5a67b3ba3e58a7cbd5bde787a50`. Counts were cross-checked in four ways:

- `docs/generated/stats.json` for workspace, test, parity, fixture, toolchain, and Python counts (`docs/generated/stats.json:2-23`).
- `scripts/gen-stats.sh` for the definition of each count and its fail-closed rules (`scripts/gen-stats.sh:1-70`).
- Direct file inspection for workflow jobs, release artifacts, installer behavior, and governance placeholders.
- A direct `jq` sum over `tests/parity/*.json` confirmed 46 files, 44 `cases` arrays, and 1,937 total cases, matching `docs/generated/stats.json:18-19` and `tests/parity/README.md:12`.

External service state is `UNVERIFIED` because it cannot be read from the checkout: branch protection, Renovate App installation, GitHub Pages deployment, OpenSSF Scorecard results, and any published release assets. No build or test claim in this document should be read as a fresh execution at `HEAD`; the recorded gate evidence is dated at its source, and the release pipeline remains unexercised until the first approved tag.
