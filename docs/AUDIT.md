# OSS Readiness Audit (Workstream 0)

- **Date:** `2026-12-26`
- **Audited commit:** `main` at `206de7486e2b68574656e37eeea9433a40357e95` (`2026-12-25T22:16:05Z`), with fresh verification gates recorded at `2026-12-25T23:25:41Z`.
- **Method:** read-only inspection of the checkout and git refs with `git`, `rg`, `jq`, and line counts, combined with the recorded local gate output at `206de7486e2`. No build or test command was run while authoring this document. Fresh gate results below are transcribed from that recorded run; test counts remain anchored to `docs/generated/stats.json` and `PARITY.md`, and anything not re-executed here is labelled `RECORDED` or `UNVERIFIED`, never `PASS`.
- **Positioning contract:** this project is **an unofficial Rust port of Hermes Agent** and must never imply official upstream endorsement.
- **Scope guard:** this combined revision refreshes the audit and evidence documents, regenerates `docs/generated/stats.json`, `docs/assets/comparison-histogram.svg`, and the managed stats cell in `README.md`, and updates `docs/site/` SEO metadata plus the `.github/workflows/docs.yml` validation/build assertions; it makes zero runtime Rust source, manifest, `skills/`, `optional-skills/`, or `locales/` changes.

## 1. Recorded snapshot at the audited commit

| Fact | Recorded value | Evidence |
|---|---|---|
| Audit baseline | `206de7486e2b68574656e37eeea9433a40357e95` | Git ref `main`; fresh gate evidence timestamp `2026-12-25T23:25:41Z` |
| Upstream pin | `5436459f7695e7f2541a11167c3b6dda72d80c4c` (`5436459f7695`), recorded `2026-12-25T05:01:29Z` | `SYNC_STATE.toml:13-16`; `SYNC_STATE:1`; `docs/generated/stats.json:2-5` |
| Workspace size | `crate_count: 17` packages: the root `hermes` binary plus 16 library crates | `docs/generated/stats.json:6`; `Cargo.toml:3-20`; `Cargo.toml:103-118`; 16 `crates/*/Cargo.toml` files |
| Listed tests | `tests_listed: 8740` (`8,740`), `tests_ignored: 1`, `security_tests_count: 2617`, `tests_source: cargo` | `docs/generated/stats.json:7-10`; counting rule at `scripts/gen-stats.sh:19-30` |
| Parity ledger | `parity_total: 72`, `parity_verified: 67`, `parity_ported: 0`, `parity_diverged: 3`, `parity_todo: 2`, `parity_not_applicable: 0`, `parity_pct: 93.1` | `docs/generated/stats.json:11-18`; `PARITY.md:9` |
| Golden fixtures | `golden_families: 48`, `golden_cases: 2018` | `docs/generated/stats.json:19-20`; `tests/parity/README.md:12` |
| Toolchain | `rust_toolchain: 1.100.1`, `rust_msrv: 1.100` | `docs/generated/stats.json:21-22`; `rust-toolchain.toml:2`; `Cargo.toml:25` |
| Python scope | `python_skills_count: 159` under `skills/` and `optional-skills/`; `python_runtime_core_count: 0` | `docs/generated/stats.json:23-24`; `scripts/gen-stats.sh:45-49`; `scripts/check-no-python.sh:145` |
| Workflows | `9` files under `.github/workflows/` | `release.yml`, `rust-workspace.yml`, `docs.yml`, `fuzz.yml`, `coverage.yml`, `codeql.yml`, `scorecard.yml`, `upstream-drift.yml`, `zizmor.yml` |
| Dependency updates | Both Renovate and Dependabot configurations are present; `docs/OWNER_ACTIONS.md:50` still describes the earlier Renovate-only arrangement and calls `dependabot.yml` deleted | `.github/renovate.json:1-127`; `.github/dependabot.yml:1-63`; `docs/OWNER_ACTIONS.md:26,50` |
| Release tooling | Pure-Rust `xtask` helper workspace | `xtask/Cargo.toml:1-45`; `xtask/src/main.rs:1-1366`; `xtask/src/{ci,licenses,package,sbom}.rs` |
| Release tags | `69` `v*` tags exist; none is `v0.1.0` or a `v0.1.0-rc*` tag | Git tag refs in the audited checkout; `release.yml:4-6` defines the release trigger |

## 2. Gate status

The table separates what is enforced by configuration from what was actually executed for this document at `206de7486e2`. Fresh rows marked `PASS` come from the recorded gate output dated `2026-12-25T23:25:41Z`; the full workspace suite is not claimed as freshly passing.

| Gate | Status in this audit | Evidence |
|---|---|---|
| `cargo fmt --all --check` (root workspace) | `RECORDED` at the parity evidence commit `551b57d4a5a`; not re-executed in this gate set | `PARITY.md:10` |
| `cargo fmt --manifest-path xtask/Cargo.toml --check` and `cargo fmt --manifest-path fuzz/Cargo.toml --check` | `CONFIGURED` in CI; `xtask` and `fuzz` are separate workspaces that `cargo fmt --all` skips, and their standalone formatting checks are not separately evidenced in the local gate log | `.github/workflows/rust-workspace.yml:71-75` |
| Clippy with `-D warnings` | `PASS` at `206de7486e2` (`cargo clippy --workspace --all-targets --locked -- -D warnings`: `0` warnings) | Recorded gate output; CI definition at `rust-workspace.yml:82-83` |
| rustdoc with `-D warnings` | `CONFIGURED` in CI; not executed in this gate set | `rust-workspace.yml:85-89`; `PARITY.md:10` |
| Workspace tests | `RECORDED` counts: `8,740` listed, `1` ignored (`docs/generated/stats.json:7-9`); **no fresh full-suite pass is claimed at `206de7486e2`** (the captured partial `cargo nextest` run stopped at `114/8,738` tests with `105` passed, `9` failed, `1` skipped, so the recorded full-suite gate remains `551b57d4a5a`) | `docs/generated/stats.json:7-10`; `PARITY.md:10`; `rust-workspace.yml:96-99` |
| Web tests and production build | `RECORDED` at the parity evidence baseline: `6/6` test files, `55/55` tests, and a successful Vite build; not re-executed in this gate set | `PARITY.md:35` |
| Web lint and TypeScript typecheck | `CONFIGURED` in CI; not executed in this gate set | `rust-workspace.yml:211-215` |
| `cargo audit` (root `Cargo.lock` and `xtask/Cargo.lock`) | `PASS` at `206de7486e2`: root `367` crate dependencies with `0` vulnerabilities and `1` allowed unmaintained warning (`RUSTSEC-2024-0449`, `unsafe-libyaml 0.2.11`); `xtask/Cargo.lock` `61` crates with `0` vulnerabilities and `0` warnings | Recorded gate output; CI definition at `rust-workspace.yml:353-362` |
| `cargo deny check` | Mixed at `206de7486e2`: `cargo deny --config deny.toml --manifest-path xtask/Cargo.toml check` is `PASS` (`advisories ok, bans ok, licenses ok, sources ok`); root `cargo deny check` with local `cargo-deny 0.20.2` is `FAILED` on advisories for `RUSTSEC-2024-0449` (`unsafe-libyaml 0.2.11` unmaintained), with `bans ok, licenses ok, sources ok`. CI pins `cargo-deny 0.22.3` (`rust-workspace.yml:242-245,364-369`) | Recorded gate output; `deny.toml:1-31` |
| `cargo vet --locked` and exemption ratchet | `PASS` at `206de7486e2`: `Vetting Succeeded (74 fully audited, 276 exempted)`; `check-vet-ratchet: PASS: 276 exemptions (ceiling 276), 6 imported peers, 0 overlaps` | Recorded gate output; `supply-chain/config.toml`; `scripts/check-vet-ratchet.sh` |
| gitleaks secret scan | `CONFIGURED` in CI; not executed in this gate set | `rust-workspace.yml:377-406`; `.gitleaks.toml`; `.gitleaksignore` |
| Repository hygiene gates | `PASS` at `206de7486e2` for `./scripts/check-no-emdash.sh` (`1848` files scanned, `0` literal U+2014 occurrences), `./scripts/check-no-python.sh` (`159` skill assets under `skills/` and `optional-skills/`, `0` outside skill trees), `./scripts/check-oci-smoke.sh --self-test` (`97 of 97` cases passed), and `HERMES_STATS_OFFLINE=1 ./scripts/gen-stats.sh --check` (`up to date`); the remaining hygiene gates are `CONFIGURED` in CI | Recorded gate output; `rust-workspace.yml:438-451` |
| Docs site validation and mdBook build | `PASS` for `xtask docs-check --site docs/site` at `206de7486e2` (`7` chapters listed in `SUMMARY.md`, `8` markdown files checked); mdBook build is `CONFIGURED` in CI | Recorded gate output; `docs.yml:104-105,142-158` |
| Fuzz smoke and weekly pass | `CONFIGURED` | `fuzz.yml:4-14,35-45,90-116` |
| Release workflow | `CONFIGURED`; external release-workflow execution history is `UNVERIFIED` from this checkout, and no `v0.1.0` tag exists locally | `release.yml:1-1087`; no `v0.1.0` tag in the audited checkout |
| Published release artifacts | `UNVERIFIED` | No `v0.1.0` release tag or downloaded artifact set was audited |
| Upstream benchmark capture at `5436459f7695` | `UNVERIFIED` at this pin: commit `5436459f7695` is present in git history and Python `3.14.10` is available, but the pinned upstream runtime dependencies from its `pyproject.toml` are not installed on this Rust-only host, so no fresh capture was taken and no numbers are fabricated; the recorded comparison remains commit-pinned at `54b5ea7527be` vs `c7b0f5bd2c06` | Recorded gate output; `docs/BENCHMARKS.md:463-503` |

## 3. Claim-by-claim verification

| Claim | Verdict | Evidence |
|---|---|---|
| The workspace has 17 packages: one binary and 16 libraries | `VERIFIED` | `docs/generated/stats.json:6`; `Cargo.toml:3-20`; `Cargo.toml:103-118`; 16 directories under `crates/` |
| Edition 2024, Rust floor `1.100`, pinned `1.100.1` | `VERIFIED` | `Cargo.toml:24-25`; `rust-toolchain.toml:2`; `docs/generated/stats.json:21-22` |
| `unsafe_code` is forbidden at the workspace and crate level | `VERIFIED` | `Cargo.toml:33`; `src/main.rs:3`; all 16 `crates/*/src/lib.rs` files carry the same crate attribute |
| Clippy `all` and `pedantic`, with `unwrap_used` and `expect_used`, are warnings that CI denies | `VERIFIED` | `Cargo.toml:36-40`; `rust-workspace.yml:82-83` |
| Upstream tracking is pinned and parity is tracked as a finite ledger, not a completeness claim | `VERIFIED` with an evidence-lag caveat | `SYNC_STATE.toml:13-16`; `UPSTREAM.md:5-7`; `UPSTREAM_CHANGELOG.md:9`; `PARITY.md:5,9-10`; `docs/generated/stats.json:11-18` |
| `PARITY.md` evidence is recorded at an older gate commit than the current sync pin | `VERIFIED` gap | `PARITY.md:3` names upstream `e5ca00c84007`, and `PARITY.md:10` records the gate at `551b57d4a5a` (upstream `05c4b8c8030`), while `SYNC_STATE.toml:14` pins `5436459f7695` |
| The golden fixture contract is 48 families and 2,018 cases, with two structured fixtures that carry no `cases` array | `VERIFIED` | `tests/parity/README.md:12`; `docs/generated/stats.json:19-20`; the two exceptions are named at `tests/parity/README.md:12`, and a `jq` sum over `tests/parity/*.json` confirms 48 files, 46 `cases` arrays, and 2,018 total cases |
| The web dashboard is built with Node at build time only and served as static files at runtime | `VERIFIED` | `web/package.json:2-8`; `Containerfile:16-28` (web builder); `Containerfile:30-65` (runtime); `Containerfile:51` copies the built dashboard |
| All `159` tracked `.py` files are skill assets under `skills/` and `optional-skills/`; `0` tracked `.py` files exist outside those trees, and the shipped runtime has no Python dependency | `VERIFIED` | `docs/generated/stats.json:23-24`; `scripts/check-no-python.sh:1-13,145`; `Containerfile:28-63` installs no Python runtime |
| MCP support is client-only: HTTP and stdio clients, no server mode and no MCP Registry `server.json` | `VERIFIED` | `README.md:481-483`; `crates/hermes-tools/src/mcp.rs`; `src/main.rs`; `crates/hermes-gateway/src/dashboard_api.rs`; `crates/hermes-gateway/src/ws_rpc.rs`; no `server.json` is tracked |
| The release matrix has four targets | `VERIFIED` as configured | `release.yml:185-199` |
| The release pipeline signs and verifies 13 primary artifacts: four archives, four SBOMs, four per-target checksum files, and one aggregate checksum file; the verify job then generates `RELEASE-MANIFEST.json` before publication | `VERIFIED` as configured | `release.yml:592-611`; `release.yml:617-636`; `release.yml:752-792`; `release.yml:823-847`; `release.yml:875-890` |
| `SOURCE_DATE_EPOCH` is derived from the tagged commit and recorded in the release manifest | `VERIFIED` as configured | `release.yml:260-262`; `release.yml:748-750`; `release.yml:875-890` |
| SBOM generation and the telemetry/Python/Node policy gate are pure Rust and deterministic | `VERIFIED` in source and unit tests | `xtask/src/sbom.rs:1-14`; `release.yml:511-525,817-821`; `benchmarks/verify_sbom_guarantees.sh:1-69` |
| Archives are deterministic: fixed ownership, modes, mtimes, and a sorted member stream | `VERIFIED` in source and unit tests | `xtask/src/package.rs:1-13,380-480`; `release.yml:543-563` |
| The packager bundles `skills/`, `optional-skills/`, `locales/`, and optional `web/dist/`, in addition to the binary, `LICENSE`, `NOTICE`, `README.md`, `UPSTREAM_ATTRIBUTION.md`, and `THIRD_PARTY_LICENSES.txt` | `VERIFIED` | `xtask/src/package.rs:240-302`; `SECURITY.md:445` |
| Release binaries embed pinned `cargo-auditable` metadata and fail closed when `.dep-v0` is absent | `VERIFIED` as configured | `release.yml:205,372-479` |
| `THIRD_PARTY_LICENSES.txt` is generated per target and carried in every release archive | `VERIFIED` as configured | `release.yml:516-521,557,808`; `xtask/src/package.rs:295` |
| Reproducible rebuild-and-compare runs for both Linux targets | `VERIFIED` as configured | `release.yml:481-483`; `scripts/check-reproducible-build.sh:1-16,326-476`; no rebuild comparison runs for macOS or Windows |
| The release workflow signs all primary artifacts with keyless cosign bundles and re-verifies them | `VERIFIED` as configured | `release.yml:617-636`; `release.yml:823-847` |
| The release workflow mints and re-verifies SLSA build-provenance attestations | `VERIFIED` as configured | `release.yml:637-651`; `release.yml:854-873` |
| Publication is draft-first and immutable: create a draft, verify every asset by release ID, then publish; an existing release is refused | `VERIFIED` as configured | `release.yml:979-1007`; `release.yml:1035-1072`; `release.yml:1074-1087` |
| Release identity is fail-closed: the tag must resolve to the run commit, the Cargo version must match the tag, the Cargo repository must match the GitHub repository, and release-critical owner placeholders are refused | `VERIFIED` as configured | `release.yml:228-355`; `release.yml:693-720`; `release.yml:946-975` |
| `xtask` is a pure-Rust helper workspace with no C library or FFI dependency | `VERIFIED` | `xtask/Cargo.toml:1-45`; `xtask/src/main.rs:1-1366`; `xtask/src/{ci,licenses,package,sbom}.rs` |
| The POSIX installer verifies SHA-256 checksums and keyless cosign bundles for the checksum file, archive, and SBOM, parses release JSON with a strict recursive-descent AWK parser, and refuses unsafe archive members | `VERIFIED` | `scripts/install.sh:1-43`; `scripts/install.sh:143-450`; `scripts/install.sh:628-719`; `scripts/install.sh:725-762` |
| The Windows installer verifies SHA-256 checksums and keyless cosign bundles for the checksum file, archive, and SBOM, and requires an externally supplied repository slug | `VERIFIED` | `scripts/install.ps1:1-23`; `scripts/install.ps1:88-112`; `scripts/install.ps1:196-243` |
| The offline installer test suite covers the POSIX installer paths, including SBOM-signature verification | `VERIFIED` as source inspection | `scripts/test_install.sh:1-40`; `scripts/test_install.sh:361-377` |
| `NOTICE`, `UPSTREAM_ATTRIBUTION.md`, and the preserved MIT notice are present | `VERIFIED` | `NOTICE:1-6`; `UPSTREAM_ATTRIBUTION.md:3-7`; `LICENSE:1-32`; `Cargo.toml:26`; `SOUL.md:1` |
| Governance and community files exist, but maintainer identity and contacts are still placeholders | `VERIFIED` | `CODE_OF_CONDUCT.md:1-6,62-63`; `GOVERNANCE.md:1-31`; `.github/CODEOWNERS:1-18`; `MAINTAINERS.md:1-22`; `docs/OWNER_ACTIONS.md:14-28` |
| Renovate owns dependency updates in configuration, with a seven-day routine cooldown and vulnerability bypass; app installation is external | `VERIFIED` in configuration for Renovate; a Dependabot configuration is also present on `main` | `.github/renovate.json:1-127`; `.github/dependabot.yml:1-63`; app installation is tracked at `docs/OWNER_ACTIONS.md:26` |
| The docs site is an mdBook under `docs/site/`, alongside a repository-root `llms.txt` discovery map, machine-readable `SYNC_STATE.toml`, and a statistics generator | `VERIFIED` | `docs/site/book.toml:1-12`; `docs/site/src/SUMMARY.md:1-15`; `llms.txt:1-10`; `SYNC_STATE.toml:13-16`; `scripts/gen-stats.sh:1-70` |
| The docs workflow validates and builds the site but does not deploy it | `VERIFIED` | `docs.yml:19-23`; `docs.yml:104-105,142-158` |
| No standalone release is recorded as published (owner-tracked external state; `UNVERIFIED` locally from the checkout); `Cargo.toml` version is `0.1.0` | `VERIFIED` for the local version; external publication state `UNVERIFIED` | `Cargo.toml:23`; no `v0.1.0` tag in the audited checkout; `README.md:502` (also `README.md:173`) |
| `cargo-auditable` and `THIRD_PARTY_LICENSES` are implemented in the release pipeline | `VERIFIED` as configured | `release.yml:205,372-479`; `release.yml:516-521,557,794-815`; `xtask/src/package.rs:295` |
| No OCI image, Homebrew formula, crates.io package, or public npm package is published from this workflow | `VERIFIED` absence | `release.yml:1-1087` has no image or registry job; `Cargo.toml:29,112` sets `publish = false`; `web/package.json:4` is private |
| The last benchmark capture is the commit-pinned same-host comparison at `54b5ea7527be` vs `c7b0f5bd2c06`, not at a release tag | `VERIFIED` | `docs/BENCHMARKS.md:463-492` |
| `CHANGELOG.md` and `.github/release.yml` exist, while the publish step still writes an inline release-notes body rather than reading `CHANGELOG.md` | `VERIFIED` | `CHANGELOG.md:1`; `.github/release.yml:1`; `release.yml:979-1007` |

## 4. Contradictions and gaps

| ID | Exact reference | Finding |
|---|---|---|
| C1 | `SECURITY.md:12-15`; `scripts/install.ps1:20-23,100-106`; `release.yml:266-355` | Repository metadata now names `https://github.com/madronis/mad-hermes` (`Cargo.toml:27`), but unresolved owner placeholders remain in the security policy and Windows installer, and the release preflight refuses release-critical owner placeholders until they are resolved. |
| C2 | `README.md:389`; `crates/hermes-gateway/src/server.rs:80,6199` | The CSP constant and `router_from_runtime` application site are documented accurately by file path in the README, which no longer cites the stale line number from the earlier audit. |
| C3 | `CONTRIBUTING.md:9-18,27-28,143-147`; `web/package.json:7`; `Makefile:41-45` | The contributor guide now matches the Node `>=20.19.0` floor, scopes Python to optional benchmark and repository-check helper scripts, and documents the tracked `web/package-lock.json` required by CI. |
| C4 | `SECURITY.md:439-462`; `xtask/src/package.rs:240-302` | The security policy now lists the full archive member set, including `THIRD_PARTY_LICENSES.txt`, `UPSTREAM_ATTRIBUTION.md`, and the bundled runtime assets. |
| C5 | `PARITY.md:3,10`; `SYNC_STATE.toml:14` | The parity ledger counts are current, but its recorded gate evidence names upstream `05c4b8c8030` at commit `551b57d4a5a`, and its narrative baseline names `e5ca00c84007`, while `SYNC_STATE.toml` pins `5436459f7695`. The matrix does not claim a refresh at the current pin. |
| C6 | `release.yml:205,372-483,516-521,557`; `scripts/install.sh:640-719`; `scripts/install.ps1:196-243` | `cargo-auditable`, `THIRD_PARTY_LICENSES.txt`, and SBOM-signature verification are now implemented. The remaining reproducibility gap is that rebuild comparison runs only for Linux (`release.yml:481-483`); macOS and Windows have no rebuild comparison. |
| C7 | `release.yml:185-199`; `scripts/install.sh:628-638` | The release matrix includes `aarch64-apple-darwin` and `x86_64-pc-windows-msvc`; the POSIX installer covers Linux x86_64/aarch64 and macOS aarch64 and refuses Intel macOS, while Windows is handled by `install.ps1`. JSON release parsing now uses the strict recursive-descent AWK parser, not `sed`. |
| C8 | `scripts/test_install.sh:1-40`; `scripts/install.ps1:1-23` | The offline installer test targets `install.sh`; there is no equivalent offline test for the PowerShell installer. |
| C9 | `docs/BENCHMARKS.md:463-503` | The measured comparison is commit-pinned at `54b5ea7527be` vs `c7b0f5bd2c06`; there is no measured `v0.1.0` row because no `v0.1.0` tag exists, and no fresh capture at `5436459f7695` was run because upstream runtime dependencies are not installed on this Rust-only host. |
| C10 | `CHANGELOG.md:1`; `.github/release.yml:1`; `release.yml:979-1007` | `CHANGELOG.md` and `.github/release.yml` now exist. The publish step still renders a fixed inline release-notes body instead of reading `CHANGELOG.md`, and `docs/OWNER_ACTIONS.md`, `CONTRIBUTING.md`, and `SECURITY.md` still describe `.github/dependabot.yml` as deleted even though it is now tracked alongside `.github/renovate.json`. |
| C11 | `.github/CODEOWNERS:3-18`; `GOVERNANCE.md:28-31`; `docs/OWNER_ACTIONS.md:19,27` | CODEOWNERS rules remain comment-gated, and the governance structure expects two maintainers while only placeholder ownership is recorded. |
| C12 | `Cargo.toml:27`; `scripts/install.sh:3,36,43,646`; `MAINTAINERS.md:3`; `scripts/install.ps1:20-23,100-106` | Repository identity now consistently names the provisional `madronis/mad-hermes` slug in package metadata, the POSIX installer, and the maintainer page, while the Windows installer deliberately requires `-Repo`/`HERMES_REPO` and carries the owner placeholder. A rename must update all of these together. |
| C13 | `docs.yml:19-23`; `docs/OWNER_ACTIONS.md:23` | The docs site is validated and built but never deployed in this checkout; GitHub Pages is recorded as disabled pending the owner decision (owner-tracked external state; `UNVERIFIED` locally). |

## 5. Bus-factor continuity inventory

| Surface | Owner-controlled state today (evidence) | Continuity action |
|---|---|---|
| Repository administration and releases | No named second maintainer is recorded; CODEOWNERS is comment-gated (`.github/CODEOWNERS:3-18`; `GOVERNANCE.md:28-31`); release creation needs write access (`release.yml:979-1087`). | `TODO(owner):maintainers`, `TODO(owner):secondary-maintainer-access`, `TODO(owner):branch-protection` |
| crates.io | Not configured: `publish = false` (`Cargo.toml:29,112`); no trusted-publisher job in `release.yml`. | `TODO(owner):crates-io-token` only if registry distribution is approved |
| Signing identity | Keyless Sigstore through GitHub Actions OIDC (`release.yml:577-580,612-636`); no long-lived signing key is stored in the repository. | Second maintainer with release access; protected tags |
| Homebrew tap | Absent; no formula or tap job in `release.yml`. | `TODO(owner):homebrew-tap` |
| GHCR | Absent; `Containerfile` exists but `release.yml` has no image job. | `TODO(owner):ghcr-namespace` |
| Domain and contacts | Security and Code of Conduct contacts remain placeholders (`SECURITY.md:12-15`; `CODE_OF_CONDUCT.md:62-63`). | `TODO(owner):public-domain`, `TODO(owner):security-contact`, `TODO(owner):coc-contact` |
| Dependency updates | Renovate and Dependabot configurations are both present; the app installation is an owner action (`.github/renovate.json:1-127`; `.github/dependabot.yml:1-63`; `docs/OWNER_ACTIONS.md:26`). | `TODO(owner):renovate-app` |
| Docs hosting | The mdBook site is built but not deployed (`docs.yml:19-23`). | `TODO(owner):github-pages`, `TODO(owner):public-domain` |

## 6. Audit method and reproduction

The audit resolved every file and line reference above against the checkout at `206de7486e2b68574656e37eeea9433a40357e95`, and the fresh gate rows transcribe the recorded local execution at `2026-12-25T23:25:41Z`. Counts were cross-checked in four ways:

- `docs/generated/stats.json` for workspace, test, parity, fixture, toolchain, and Python counts (`docs/generated/stats.json:2-24`).
- `scripts/gen-stats.sh` for the definition of each count and its fail-closed rules (`scripts/gen-stats.sh:1-70`).
- Direct file inspection for workflow jobs, release artifacts, installer behavior, and governance placeholders.
- A direct `jq` sum over `tests/parity/*.json` confirmed 48 files, 46 `cases` arrays, and 2,018 total cases, matching `docs/generated/stats.json:19-20` and `tests/parity/README.md:12`.

External service state is `UNVERIFIED` because it cannot be read from the checkout: branch protection, Renovate App installation, GitHub Pages deployment, OpenSSF Scorecard results, and any published release assets. Workspace test counts remain anchored to `docs/generated/stats.json` (`8,740` listed, `1` ignored) and the recorded gate at `551b57d4a5a` in `PARITY.md:10`; no fresh full-suite test pass at `206de7486e2` is claimed. The upstream benchmark comparison remains commit-pinned at `54b5ea7527be` vs `c7b0f5bd2c06`; no fresh capture against `5436459f7695` was run because upstream's Python runtime dependencies are not installed on this Rust-only host. The release pipeline remains unexercised in the recorded evidence; external release-workflow run history is `UNVERIFIED` from this checkout, so the first approved tag is the first locally provable trigger.
