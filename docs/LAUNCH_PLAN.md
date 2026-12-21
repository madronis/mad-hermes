# OSS Launch Plan (Workstreams 0–7)

- **Date:** `2026-12-21`
- **Inputs:** `docs/AUDIT.md` (truth audit) and `docs/OWNER_ACTIONS.md` (owner-only approvals).
- **Positioning:** strictly **an unofficial Rust port of Hermes Agent**; no official Nous Research endorsement is implied anywhere.
- **Workstream map:** Workstream 0 truth audit; Workstream 1 governance and community files; Workstream 2 naming, attribution, and legal; Workstream 3 CI and security scanning; Workstream 4 release engineering and distribution; Workstream 5 supply-chain and reproducibility; Workstream 6 documentation and developer experience; Workstream 7 launch operations and continuity.
- **Conventions:** effort `S`/`M`/`L`; owner values are roles (`owner`, `maintainer`, `release manager`); status is `[x] done`, `[ ] todo`, or `[ ] blocked`. Every `TODO(owner):...` token is enumerated in `docs/OWNER_ACTIONS.md`.
- **Upstream sync strategy:** [`docs/UPSTREAM_SYNC_STRATEGY.md`](UPSTREAM_SYNC_STRATEGY.md) is the public maintainer guide for read-only upstream tracking and security-first screening, clean-`main` trunk integration, and the Workstreams 0–7 release lifecycle below.

## 1. Prioritized checklist

### P0 — must land before the first public release

| Task | WS | Owner | Blocked-by | Effort | Status |
|---|---|---|---|---|---|
| Land `docs/AUDIT.md`, `docs/LAUNCH_PLAN.md`, `docs/OWNER_ACTIONS.md`; no code/runtime edits | Workstream 0 | maintainer | — | S | [x] landing on `release` |
| Adopt the project name (`TODO(owner):project-name`) and final slug (`TODO(owner):repo-slug`); rename binary/package metadata (`Cargo.toml:27,103-115`), archive names (`scripts/package_archive.py:94,98`, `release.yml:148-165,295-298`), installer allowlist (`scripts/install.sh:257,272,282,293`), and all hardcoded repo references (`SECURITY.md:397,408,416,417`, `MAINTAINERS.md:3`, `.github/FUNDING.yml:1-2`, `scripts/install.sh:3,29,35,56`) | Workstream 2 | maintainer | Batch A | M | [ ] blocked |
| Add `NOTICE` and `UPSTREAM_ATTRIBUTION.md`; state **"unofficial Rust port of Hermes Agent"** in `README.md`, `SOUL.md:1`, and `Cargo.toml:27` while preserving the upstream MIT notice and fork notice (`LICENSE:1-32`); resolve external OAuth metadata URLs (`crates/hermes-ecosystem/src/oauth.rs:25-29`, `TODO(owner):oauth-cimd-url`) | Workstream 2 | maintainer | Batch A | M | [ ] blocked |
| Rewrite `SECURITY.md` for the Rust workspace: `TODO(owner):security-contact`, `TODO(owner):private-vuln-reporting`, accurate trust boundaries; remove Python-only architecture and upstream GHSA/address (`SECURITY.md:9-10,19,40,81,153,181-193,333,347`) | Workstream 1 | maintainer | Batch A | M | [ ] blocked |
| Add `CODE_OF_CONDUCT.md` (`TODO(owner):coc-contact`), `GOVERNANCE.md`, and `CODEOWNERS` (`TODO(owner):maintainers`); document at least two maintainers to remove single-person continuity dependence (`MAINTAINERS.md:8-22`) | Workstream 1 | maintainer | Batch A | M | [ ] blocked |
| Deduplicate and verify the `actions/checkout` pin (`rust-workspace.yml:21,57` vs `release.yml:50,220,374`); add zizmor pin checks; run `cargo audit`, `cargo deny check`, and `cargo vet --locked` in CI (document `RUSTSEC-2024-0449` allow); add gitleaks with `.gitleaks.toml`; correct `CONTRIBUTING.md:28-30` or add the missing gates | Workstream 3 | maintainer | — | M | [ ] todo |
| Keep the hand-rolled `release.yml` (decision in §2); add a fail-closed `TODO(owner):repo-slug` identity guard before build/publish (`release.yml:14-15,26-29,367-368`) | Workstream 4 | maintainer | Batch A | M | [ ] blocked |
| Add `SOURCE_DATE_EPOCH`, `cargo-auditable`, and `THIRD_PARTY_LICENSES` to the release build and archive (`release.yml:116`, `scripts/package_archive.py:99-103`); extend `scripts/install.sh` (`install.sh:191-194,236-245`) to verify the SBOM signature (the release verify job already covers all 12 primary artifacts at `release.yml:316-336`) | Workstream 5 | maintainer | — | M | [ ] todo |
| Fix truth drift before announcement: `docs/BENCHMARKS.md`; `UPSTREAM_CHANGELOG.md:9,15` vs `SYNC_STATE:1`; CSP line references (`README.md:7,111,215`); Node/Rust/Python floors (`README.md:141,155`, `CONTRIBUTING.md:12-13`, `web/package.json:7`, `Containerfile:2`, `rust-toolchain.toml:2`); lockfile rule (`CONTRIBUTING.md:96-97` vs tracked `web/package-lock.json`); MCP client-only wording (`README.md:86`) | Workstream 6 | maintainer | — | S | [ ] todo |
| Apply owner repository controls: branch protection (`TODO(owner):branch-protection`), private vulnerability reporting (`TODO(owner):private-vuln-reporting`), Actions OIDC policy (`TODO(owner):actions-oidc-policy`), secondary maintainer access (`TODO(owner):secondary-maintainer-access`) | Workstream 7 | owner | — | S | [ ] blocked |
| Approve and push the first public release: green dry-run on the renamed repository, `v0.1.0` tag (`TODO(owner):first-release-tag`), independent artifact verification with cosign, `gh attestation verify`, and checksums | Workstream 4 | owner / release manager | Batch A, Batch C, all P0 | S | [ ] blocked |

### P1 — before or with public launch

| Task | WS | Owner | Blocked-by | Effort | Status |
|---|---|---|---|---|---|
| Add issue templates, PR template, `ROADMAP.md`, and `scripts/create-issues.sh`; owner runs live seeding (`TODO(owner):create-issues-run`) | Workstream 1 | maintainer | Batch A | M | [ ] blocked |
| Add OpenSSF Scorecard workflow, CodeQL for Rust and JS/TS, cargo-fuzz targets for config/MCP/SSRF/CLI parsers, and `.github/workflows/upstream-drift.yml` with owner opt-in `issues: write` (`TODO(owner):upstream-drift-issues`) | Workstream 3 | maintainer | Batch B | L | [ ] blocked |
| Add `scripts/install.ps1` for Windows; replace `sed` JSON tag parsing (`scripts/install.sh:167`); add `x86_64-apple-darwin` (and musl if demand) so installer platforms match `release.yml:34-41` | Workstream 4 | maintainer | Batch A | M | [ ] blocked |
| Add a reproducible-build check (rebuild and compare archive digests) and advisory-tracking notes for `RUSTSEC-2024-0449` | Workstream 5 | maintainer | Workstream 5 P0 | M | [ ] blocked |
| Add mdBook site (`book.toml`), `llms.txt`, machine-readable `SYNC_STATE.toml` (or documented schema for `SYNC_STATE`), and `scripts/gen-stats.sh` to keep counts from drifting | Workstream 6 | maintainer | Batch A (`TODO(owner):public-domain`) | L | [ ] blocked |
| Refresh `docs/BENCHMARKS.md` with measured `v0.1.0` numbers and environment; add `CHANGELOG.md` or a release-notes template | Workstream 6 | maintainer | Batch C | S | [ ] blocked |
| Complete OpenSSF Best Practices questionnaire (`TODO(owner):open-ssf-questionnaire`); enable GitHub Pages (`TODO(owner):github-pages`) for `TODO(owner):public-domain` | Workstream 7 | owner | Batch B | S | [ ] blocked |
| Publish Homebrew tap (`TODO(owner):homebrew-tap`); optional crates.io trusted publisher (`TODO(owner):crates-io-token`) only if `publish = false` (`Cargo.toml:29,110`) is deliberately changed | Workstream 4 | maintainer / owner | Batch A, Batch C | M | [ ] blocked |
| Publish multi-arch GHCR image from `Containerfile` (`TODO(owner):ghcr-namespace`); optional npm scope (`TODO(owner):npm-scope`) only if `web/` becomes public (`web/package.json:4`) | Workstream 4 | maintainer / owner | Batch B, Batch C | L | [ ] blocked |
| MCP Registry `server.json` | Workstream 4 | maintainer | — | S | [x] not applicable: client-only (see `docs/AUDIT.md` §2) |
| Document post-release verification runbook; run a second-maintainer release drill against protected tags | Workstream 7 | owner / maintainer | Batch B | M | [ ] blocked |

### P2 — post-launch hardening

| Task | WS | Owner | Blocked-by | Effort | Status |
|---|---|---|---|---|---|
| Re-evaluate `cargo-dist` after `1.0.0` or if targets exceed six (criteria in §2) | Workstream 4 | maintainer | `1.0.0` | M | [ ] todo |
| Extend packaging to `.deb`/`.rpm`, DMG/MSI/AppImage, and Windows arm64/i686 if demand exists | Workstream 4 | maintainer | Workstream 4 P1 | L | [ ] todo |
| Multi-arch OCI build with Rust builder stages on `--platform=$BUILDPLATFORM` (`Containerfile:2,16`), image SBOM/signing, and `[profile.release]` tuning if benchmarks justify | Workstream 5 | maintainer | Workstream 4 P1 | L | [ ] todo |
| Recurring dependency-advisory review, fuzz corpus maintenance, and workflow pin refresh cadence | Workstream 3 | maintainer | Workstream 3 P1 | M | [ ] todo |
| Periodic access and bus-factor review plus roadmap refresh after `1.0.0` | Workstream 7 | owner | Batch B | S | [ ] todo |

## 2. Architectural decision: `cargo-dist` vs hand-rolled `release.yml`

**Current asset base:** `.github/workflows/release.yml` (440 lines) plus its dedicated support scripts — `scripts/generate_cyclonedx_sbom.py` (342), `scripts/package_archive.py` (125), `scripts/install.sh` (296), `scripts/test_install.sh` (288), and `benchmarks/verify_sbom_guarantees.sh` (397) — total **1,888 lines** of release tooling.

**What the hand-rolled pipeline already guarantees:** fail-closed tag/version binding (`release.yml:55-83,124-134`); four-target matrix (`release.yml:34-41`); deterministic CycloneDX 1.5 SBOM (no timestamps, UUIDv5 serial, `scripts/generate_cyclonedx_sbom.py:19-24,302`) gated by the telemetry/Python/Node policy check (`release.yml:136-143`, `benchmarks/verify_sbom_guarantees.sh:6-9`); deterministic archives with fixed mtimes and modes (`scripts/package_archive.py:24-28,44-72`); `SHA256SUMS-<target>` (`scripts/package_archive.py:112-117`); keyless cosign bundles for archive, SBOM, and checksums (`release.yml:168-186`) re-verified in a separate job (`release.yml:316-336`); SLSA provenance attestations covering archive, SBOM, and checksums (`release.yml:188-194,344-360`); and immutable GitHub Release creation (`release.yml:420-440`).

`cargo-dist` was **not installed or trialled** in this audit (no pinned version), so every `cargo-dist` cell below is a capability expectation to verify before adoption, marked `UNVERIFIED`.

| Requirement | Hand-rolled `release.yml` today | `cargo-dist` (unverified) |
|---|---|---|
| `SOURCE_DATE_EPOCH` | Absent at `release.yml:116`; add in Workstream 5 | Needs explicit build env/hook — `UNVERIFIED` |
| `cargo-auditable` | Absent (`release.yml:116` plain `cargo build`); add in Workstream 5 | Needs custom build hook unless generated workflow supports it — `UNVERIFIED` |
| `THIRD_PARTY_LICENSES` | Absent: archive members are binary, `LICENSE`, `README.md` only (`scripts/package_archive.py:99-103`) | Needs custom archive hook — `UNVERIFIED` |
| `cosign` keyless bundles | Present for every archive, SBOM, and checksum (`release.yml:168-186`), re-verified (`release.yml:316-336`) | Needs custom sign/verify hooks — `UNVERIFIED` |
| `actions/attest-build-provenance` | Present (`release.yml:188-194`), verified with `gh attestation verify` (`release.yml:344-360`) | Needs configuration/pin parity — `UNVERIFIED` |
| Attested CycloneDX SBOM | Deterministic per-target SBOM (`release.yml:136-143`) covered as an attestation subject (`release.yml:188-194`) and gated by policy | Native SBOM + policy-gate parity — `UNVERIFIED`; likely custom hooks |
| Multi-arch GHCR | Absent in `release.yml`; `Containerfile` defines a single image but no publish workflow; owner-supplied `TODO(owner):ghcr-namespace` | Not a release-archive concern; would remain a separate image pipeline either way (`UNVERIFIED`) |
| `TODO(owner)` fail-closed guard | Absent; add explicit repo-slug check before build/publish (Workstream 4) | Generated workflows also need the same guard — `UNVERIFIED` |
| Installer/package breadth | `install.sh` covers Linux x86_64/aarch64 + macOS aarch64 only (`scripts/install.sh:175-182`); no `.deb`/`.rpm`/DMG/MSI/Homebrew/PowerShell | Generated installers (shell/PowerShell/Homebrew/npm) are the primary reason to consider adoption; exact coverage for a pinned version is `UNVERIFIED` |
| Maintenance cost | 1,888 lines owned in-tree; full control of fail-closed behavior and verification | Less bespoke code in steady state, but adds a tool dependency and generated-workflow review surface; requires hooks to retain the guarantees above (`UNVERIFIED` parity) |

**Recommendation: keep the hand-rolled `release.yml` for `v0.1.0` and harden it; do not adopt `cargo-dist` in this cycle.**

1. The existing workflow already implements the hard supply-chain properties (tag/version binding, per-target SBOM policy gate, per-artifact cosign bundles, SLSA provenance, verify-before-publish) in-tree with offline tests.
2. `cargo-dist` parity for SBOM policy gating, per-artifact cosign bundles, and reproducibility hooks is `UNVERIFIED`; replacing a proven pipeline before the first public release adds supply-chain risk without reducing urgent work.
3. The near-term gaps (`SOURCE_DATE_EPOCH`, `cargo-auditable`, `THIRD_PARTY_LICENSES`, fail-closed owner guard, `install.ps1`, GHCR workflow) are incremental changes to existing files.
4. **Revisit triggers after `1.0.0`:** more than six release targets, demand for generated PowerShell/Homebrew/npm formulae, or release-tooling maintenance exceeding one maintainer-day per release.

## 3. Candidate project names and coexistence strategy

Registry checks performed `2026-12-21`; re-check immediately before Batch A approval.

| Candidate | crates.io | npm | PyPI | Homebrew | Current GitHub org | Global GitHub repo matches | Assessment |
|---|---|---|---|---|---|---|---|
| `hermes-rs` | **COLLISION (HTTP 200)** | — | — | — | — | — | Already published on crates.io; eliminated |
| **`hermes-oxide`** | 404 | 404 | 404 | 404 | 404 | 0 | **Recommended:** short, aligns with "oxidized", no upstream `hermes` binary shadowing |
| `oxidized-hermes` | 404 | 404 | 404 | 404 | 404 | 0 | Clear meaning; longer and hyphenated |
| `caduceus-agent` | 404 | 404 | 404 | 404 | 404 | 0 | Zero Hermes trademark overlap; weaker continuity with repository lineage |

**PATH strategy.** The manifest currently builds a binary named `hermes` (`Cargo.toml:103-115`) and the installer defaults to a system binary directory (`scripts/install.sh:37,293`), which would shadow upstream `hermes`. In Workstream 2, rename the binary to the chosen candidate (`hermes-oxide` recommended), update archive member/binary names (`scripts/package_archive.py:94,98`, `release.yml:148-165,295-298`) and the installer allowlist (`scripts/install.sh:257,272,282,293`), and do **not** install an unconditional `hermes` shim; any short alias must be explicit opt-in.

**`~/.hermes` strategy.** The default profile root is `<HOME>/.hermes` (`crates/hermes-core/src/paths.rs:32,46`), overridable by `HERMES_HOME` (`src/main.rs:37`, `paths.rs:41`), and the container sets `HERMES_HOME` explicitly (`Containerfile:39`). Workstream 2 should change the default to a name-scoped directory (for example `~/.hermes-oxide`, pending `TODO(owner):project-name`), keep `HERMES_HOME` as the explicit override, and provide an opt-in migration/doctor check rather than silently sharing upstream's `~/.hermes`; `config.yaml` compatibility is partial (`README.md:223`), so sharing that directory risks schema collisions. Treat both PATH and home-directory changes as Workstream 2 code-plus-tests work, not Workstream 0.
