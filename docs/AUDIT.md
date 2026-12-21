# OSS Readiness Audit (Workstream 0)

- **Date:** `2026-12-21` (`2026-12-21T17:02Z`)
- **Audited commits:** `origin/main` `89015a85688` (clean baseline); `origin/release` `fe18474eb37` (touches 16 release/governance files — 14 added, 2 modified — over `89015a85688`).
- **Method:** read-only inspection of repository files and git refs. `cargo`/`rustc` were not run while authoring this document; gate results below are the recorded clean-`main` baseline measured `2026-12-21`. Unrun or unmeasured items are marked `UNVERIFIED`.
- **Positioning contract:** this project is **an unofficial Rust port of Hermes Agent** and must never imply official Nous Research endorsement.
- **Scope guard:** Workstream 0 changes no code, runtime, `skills/`, `optional-skills/`, or `locales/` files.

## 1. Clean-`main` baseline gates (`89015a85688`, Rust `1.100.1`)

| Gate | Result | Scope / evidence |
|---|---|---|
| `cargo fmt --all -- --check` | PASS | 17-crate workspace |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | PASS | `0` warnings across 17 crates |
| `cargo test --workspace --locked` | PASS | `3,472` passed, `0` failed, `1` ignored across `85` suites |
| `cargo test --test parity_provenance --locked` | PASS | `15/15` (`tests/parity_provenance.rs` defines 15 `#[test]` functions) |
| `cargo audit` | PASS | 1 allowed unmaintained warning: `RUSTSEC-2024-0449` (`unsafe-libyaml 0.2.11`) |
| `cargo deny check` | PASS | advisories/bans/licenses/sources ok (`deny.toml:4-31`; `openssl`/`openssl-sys` banned at `deny.toml:28-31`) |
| `cargo vet --locked` | PASS | `350` exempted crates (`supply-chain/config.toml` has 350 `[[exemptions.*]]` entries) |
| Web `npm test -- --run`; `vite build` | PASS | `6/6` files, `55/55` tests; production build succeeds |
| Release-only tooling: `scripts/test_install.sh`, `benchmarks/verify_sbom_guarantees.sh --self-test`, `scripts/package_archive.py`, `release.yml` | `UNVERIFIED` | Not executed at `fe18474eb37` in this audit; `verify_sbom_guarantees.sh` contains 17 self-test cases and `test_install.sh` is offline-only |

## 2. Claim-by-claim verification

| Claim | Verdict | Evidence |
|---|---|---|
| 17 workspace crates: root `hermes` binary + 16 libraries | VERIFIED | `Cargo.toml:3-20` lists 16 members; root `[package]`/`[[bin]]` at `Cargo.toml:102-115`; 16 `crates/*/Cargo.toml` files |
| Edition 2024, Rust floor `1.100`, pinned `1.100.1` | VERIFIED | `Cargo.toml:24-25`; `rust-toolchain.toml:2` |
| `forbid(unsafe_code)` | VERIFIED | Workspace lint `Cargo.toml:31-32`; `#![forbid(unsafe_code)]` in all 16 `crates/*/src/lib.rs` and `src/main.rs` (17/17) |
| Clippy pedantic + `unwrap_used`/`expect_used` | VERIFIED | `Cargo.toml:35-39` sets `all`/`pedantic`/`unwrap_used`/`expect_used` to `warn`; CI denies warnings via `-D warnings` (`rust-workspace.yml:41`) |
| `UPSTREAM.md` / `PARITY.md` tracking | VERIFIED (stale details below) | `UPSTREAM.md:3`; `SYNC_STATE:1` pins `43bc3bc3834c...`; `PARITY.md:3,7` baseline and counts: 67 rows = 59 verified, 2 ported, 3 diverged, 3 todo; todo rows at `PARITY.md:48,58,59` (`pm/`, macOS `CuaDriver.app`, Nous Portal/Electron) |
| Golden parity fixtures | VERIFIED | 43 top-level `tests/parity/*.json`; sum of `.cases` arrays = 1,673; 41 fixtures carry `cases`, 2 structured fixtures (`gateway_prompt_submit_contract.json`, `gateway_ws_rpc_contract.json`) carry contract tables and count as 0 in `count_fixture_cases` (`tests/parity_provenance.rs:140-152`); documented at `tests/parity/README.md:12` |
| Web dashboard: Node build-time only, static at runtime | VERIFIED | React 19.3.1 / Vite 8.3.8 / Vitest 5.1.2 (`web/package.json:21-22,42-43`); Node exists only in `web-builder` (`Containerfile:16-28`); runtime stage installs `ca-certificates` only and copies `web/dist` (`Containerfile:30-55`); gateway serves SPA with CSP (`crates/hermes-gateway/src/server.rs:74,3305-3318`) |
| Python inventory | VERIFIED for `main`; scoped for `release` | On `89015a85688`: 159 `.py` files, all under `skills/` (52) and `optional-skills/` (107), 0 outside. On `fe18474eb37`: 161 total, adding 2 build-time release scripts (`scripts/generate_cyclonedx_sbom.py`, `scripts/package_archive.py`); neither ships in the release binary (`Containerfile:48`) and the SBOM gate excludes Python/Node runtime components (`benchmarks/verify_sbom_guarantees.sh:6-9`) |
| MCP integration direction | VERIFIED: **client-only** | `McpClient` trait `crates/hermes-tools/src/mcp.rs:561-575`; HTTP client sends `tools/list`/`tools/call` (`mcp.rs:915-956`); stdio client (`mcp.rs:1219-1247`); CLI manages server config (`src/main.rs:668-740`); gateway router has no `/mcp` route (`crates/hermes-gateway/src/server.rs:3283-3302`, `dashboard_api.rs:144-175`); `/api/mcp` (`dashboard_api.rs:170,1338-1375`) and WS `mcp.servers.*` (`ws_rpc.rs:79-81,109-112`) only list/manage configured client servers; no MCP server crate in `crates/*/Cargo.toml`. `server.json` (MCP Registry) is **not applicable** |

## 3. Contradictions and gaps (verified at `fe18474eb37`)

| ID | Exact reference | Finding |
|---|---|---|
| C1 | `Cargo.toml:27`; `SOUL.md:1`; `README.md:1,226-228`; `UPSTREAM.md:3`; `LICENSE:3,25-32` | Metadata points at the upstream repository; `SOUL.md:1` says "built by Nous Research" and is copied into the image (`Containerfile:52`); README never states **"unofficial Rust port of Hermes Agent"**. MIT copyright + fork notice belong to upstream and must be preserved with new attribution files |
| C2 | `crates/hermes-ecosystem/src/oauth.rs:25-29` | Hardcodes two external CIMD OAuth metadata URLs (default + legacy upstream). `LICENSE:25-32` requires forks/redistributions to use their own Google Cloud OAuth client; owner must choose replacement or configurable override (Workstream 2) |
| C3 | `docs/BENCHMARKS.md` | At baseline `89015a85688`, root `BENCHMARKS.md` cited `9306ff76d26` / upstream `24acad4b6075` (`3148` tests across `78` suites, `325` SBOM components) while `89015a85688` had `3,472` tests across `85` suites; consolidated into `docs/BENCHMARKS.md` with a refreshed single-host Linux `x86_64` baseline (`3d19ced4139` / upstream `6d7a800b0cf3`, `3,637` tests, `366` SBOM components) |
| C4 | `UPSTREAM_CHANGELOG.md:9,15,20` vs `SYNC_STATE:1` | Changelog baseline `06b6d740e70a...` contradicts `SYNC_STATE` `43bc3bc3834c...`; the "0 behind" note refers to an older pin |
| C5 | `SECURITY.md:9-10,19,40,81,153,181-193,333,336-338,347` | Still documents the upstream Python runtime (`Python interpreter`, `plugins/platforms/`, `gateway/platforms/`, `acp_adapter/`, `tui_gateway/`), routes reports to the upstream GHSA/address, and claims CI supply-chain guards not present in `rust-workspace.yml:37-47` |
| C6 | `SECURITY.md:397,408,416,417`; `MAINTAINERS.md:3`; `.github/FUNDING.yml:1-2`; `scripts/install.sh:3,29,35,56` | Hardcodes the current repository slug. Any rename must update these plus binary/archive names: `Cargo.toml:103-115`, `scripts/package_archive.py:94,98`, `release.yml:148-165,295-298`, `scripts/install.sh:257,272,282,293` |
| C7 | `README.md:7,111,215` | Cite `crates/hermes-gateway/src/server.rs:71`; `DASHBOARD_CSP` is at `server.rs:74` and applied at `server.rs:3312` |
| C8 | `README.md:141,155`; `CONTRIBUTING.md:12-13`; `web/package.json:7`; `Containerfile:2,16`; `rust-toolchain.toml:2`; `release.yml:121,263`; `scripts/package_archive.py:10`; `scripts/generate_cyclonedx_sbom.py:24` | Toolchain drift: Node docs say `22+`, package engine `>=20.19.0`, CI `26`, container `node:26.13.1-trixie`; Rust image/docs say `1.100.0` while `rust-toolchain.toml:2` pins `1.100.1`; Python floor is `3.11+` in CONTRIBUTING, `3.8+` in `package_archive.py`, `3.11+` in SBOM script, and `3.13` in release CI |
| C9 | `CONTRIBUTING.md:96-97` vs tracked `web/package-lock.json` | Forbids generated lockfiles outside `Cargo.lock`, but `web/package-lock.json` is committed and required by CI (`rust-workspace.yml:66,69`) |
| C10 | `CONTRIBUTING.md:28-30,35,51-60`; `Makefile:17`; `rust-workspace.yml:37-47` | Claims CI enforces exactly the local gates, but `cargo audit`, `cargo deny`, `cargo vet`, `scripts/test_install.sh`, and the SBOM self-test are not in CI; `make clippy` and `CONTRIBUTING.md:35` omit `--locked` while CI (`rust-workspace.yml:41`) enforces it |
| C11 | `rust-workspace.yml:21,57` vs `release.yml:50,220,374` | All 16 `uses:` lines across both workflows are SHA-pinned (0 floating tags), but `actions/checkout` `# v7.0.1` uses two different SHAs (`f548e57e...` vs `3d3c42e5...`); re-pin both from upstream tag metadata (Workstream 3) |
| C12 | `README.md:86` | Lists "HTTP/stdio MCP" beside server protocols without stating client-only (see §2) |
| C13 | `PARITY.md:8` | Recorded evidence names `6c7ac54c946`; clean-`main` baseline at `89015a85688` reports identical counts |
| C14 | `VERSIONING.md:29-30`; `Cargo.toml:29,110`; `crates/*/Cargo.toml` | Every package sets `publish = false`; no registry publishing exists today, so crates.io credentials are optional |

### Release, packaging, and workflow gaps

| Area | Reference | Gap |
|---|---|---|
| Release targets and artifacts | `release.yml:34-41,116-202,316-360,420-440` | Four targets (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`); per-target `.tar.gz`/`.zip`, deterministic CycloneDX 1.5 SBOM, `SHA256SUMS-<target>`, keyless cosign `.bundle` for all 3 artifacts, SLSA provenance, fail-closed verify job, immutable GitHub Release. Missing: `SOURCE_DATE_EPOCH`, `cargo-auditable`, `THIRD_PARTY_LICENSES`, `.deb`/`.rpm`, DMG/MSI/AppImage, Homebrew, crates.io/npm, GHCR image |
| Installer parity | `scripts/install.sh:37,167,175-182,236-245` | Linux x86_64/aarch64 + macOS aarch64 only; no Windows support despite the `x86_64-pc-windows-msvc` asset (`release.yml:40`); verifies checksums plus archive/SHA256SUMS signatures, not the SBOM signature; parses latest tag with `sed`; `install.ps1` absent |
| Identity guard | `release.yml:14-15,26-29,367-368` | Tag/version binding is fail-closed (`release.yml:55-83,124-134`), but there is no `TODO(owner)` guard and no check that the repository slug matches the approved identity before publishing |
| Container image | `Containerfile:2,16,30,48-55,57` | Pinned multi-stage image runs as non-root `65532:65532`, but no workflow publishes it; builder stage lacks `--platform=$BUILDPLATFORM` (only `web-builder` has it, `Containerfile:16`); no image SBOM or signing |
| Cargo release profile | `Cargo.toml:1-151` | No `[profile.release]` tuning in the manifest; `Containerfile:14` only strips the container binary |
| Missing Workstream 1–7 files | Repository tree at `fe18474eb37` | Absent: `CODE_OF_CONDUCT.md`, `GOVERNANCE.md`, `NOTICE`, `UPSTREAM_ATTRIBUTION.md`, `CODEOWNERS`, `ROADMAP.md`, `SYNC_STATE.toml` (plain `SYNC_STATE` exists), `scripts/gen-stats.sh`, `scripts/install.ps1`, `scripts/create-issues.sh`, `fuzz/` (cargo-fuzz), zizmor config, `.github/workflows/scorecard.yml`, `.github/workflows/codeql.yml`, `.github/workflows/upstream-drift.yml`, mdBook (`book.toml`), `llms.txt`, `.gitleaks.toml`, issue/PR templates, dependabot config. `.github/` contains only `FUNDING.yml` and the two workflows |

## 4. Bus-factor continuity inventory

| Surface | Owner-controlled state today (evidence) | Continuity action |
|---|---|---|
| GitHub admin and releases | One GitHub account in `.github/FUNDING.yml:1-2`; roles described but no named second maintainer or `CODEOWNERS` (`MAINTAINERS.md:8-22`); release creation requires write access/tag push (`release.yml:436-439`) | `TODO(owner):maintainers`, `TODO(owner):secondary-maintainer-access`, `TODO(owner):branch-protection` |
| crates.io | Not configured: `publish = false` (`Cargo.toml:29,110`), no trusted-publisher job | `TODO(owner):crates-io-token` (only if registry distribution is approved) |
| Signing identity | Keyless Sigstore via GitHub Actions OIDC scoped to workflow + tag (`release.yml:168-186,213-214,316-336`); no long-lived signing key | Second maintainer with release access; protected tags |
| Homebrew tap | Absent; no formula or tap job in `release.yml` | `TODO(owner):homebrew-tap` |
| GHCR | Absent; `Containerfile` exists but no image publish job | `TODO(owner):ghcr-namespace` |
| Domain and contacts | No project domain in repo; security contacts still upstream (`SECURITY.md:9-10,347`) | `TODO(owner):public-domain`, `TODO(owner):security-contact`, `TODO(owner):coc-contact` |

## 5. Read-only competitor comparison (observed `2026-12-21`)

| Project | License | Stars | Forks | Open issues | HEAD | Latest release | Observable distribution and signing |
|---|---|---|---|---|---|---|---|
| This repository (the current repository slug audited refs) | MIT (`LICENSE:1-3`) | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` | `89015a85688` (`main`), `fe18474eb37` (`release`) | No `v0.1.0` tag in audited checkout; workspace version `0.1.0` (`Cargo.toml:23`) | Workflow defines 4 targets with `.tar.gz`/`.zip`, per-target CycloneDX SBOM, SHA256SUMS, cosign `.bundle`, SLSA attestations (`release.yml:34-41,136-194`); no published release or package artifacts verified (`UNVERIFIED`) |
| [`yungSNAT/reformed-agent`](https://github.com/yungSNAT/reformed-agent) (checked `2026-12-21`) | MIT | 899 | 125 | 128 | `c86591cd3197` (`2026-12-21`) | `v0.25.2` (`2026-12-17`) | Linux gnu/musl + deb/rpm, macOS x86_64/aarch64, Windows x86_64/aarch64/i686, AppImage/DMG/MSI, `.mcpb`, Homebrew `.rb`, `install.sh`/`install.ps1`, `.sigstore.json` bundles, `SHA256SUMS.sigstore.json`, 3 CycloneDX SBOMs |
| [`sheawinkler/hermes-agent-ultra`](https://github.com/sheawinkler/hermes-agent-ultra) (last push `2026-07-26`; inspected `2026-12-21`) | NOASSERTION | 120 | 24 | 5 | `c002f8c4efe4` (`2026-07-08`) | `v0.22.0` (`2026-07-07`) | Linux/macOS/Windows tarballs/zip, `.pem`/`.sig`, Homebrew `.rb`, `install.sh`, CycloneDX SBOM |

Only public repository metadata listed above was observed; no competitor code or release binaries were executed. This repository's stars/forks/issues and any published release artifacts remain `UNVERIFIED` until measured.
