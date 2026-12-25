# OSS Launch Plan (Workstreams 0–7)

- **Date:** `2026-12-22`
- **Audited baseline:** `main` at `5a35f5a1001cf5a67b3ba3e58a7cbd5bde787a50` (`2026-12-22T14:53:02Z`), with `4,938` tests listed and `1` ignored (`docs/generated/stats.json:7-9`).
- **Inputs:** [`docs/AUDIT.md`](AUDIT.md) (truth audit) and [`docs/OWNER_ACTIONS.md`](OWNER_ACTIONS.md) (owner-only approvals).
- **Positioning:** strictly **an unofficial Rust port of Hermes Agent**; no official upstream endorsement is implied anywhere.
- **Workstream map:** Workstream 0 truth audit; Workstream 1 governance and community files; Workstream 2 naming, attribution, and legal; Workstream 3 CI and security scanning; Workstream 4 release engineering and distribution; Workstream 5 supply-chain and reproducibility; Workstream 6 documentation and developer experience; Workstream 7 launch operations and continuity.
- **Conventions:** effort `S`/`M`/`L`; owner values are roles (`owner`, `maintainer`, `release manager`); status is `[x] done`, `[ ] todo`, or `[ ] blocked`.
- **Evidence rule:** every `[x] done` row cites the file and line that proves it in the audited checkout. A row without a citation is not done. `[ ] blocked` rows name the owner decision that gates them; every `TODO(owner):...` token is registered in [`docs/OWNER_ACTIONS.md`](OWNER_ACTIONS.md).
- **Upstream sync strategy:** [`docs/UPSTREAM_SYNC_STRATEGY.md`](UPSTREAM_SYNC_STRATEGY.md) is the public maintainer guide for read-only upstream tracking and security-first screening, clean-`main` trunk integration, and the Workstreams 0–7 release lifecycle below.

## 1. Prioritized checklist

### P0 - must land before the first public release

| Task | WS | Owner | Blocked-by | Effort | Status |
|---|---|---|---|---|---|
| Refresh the truth audit and launch plan; no code, runtime, `skills/`, `optional-skills/`, or `locales/` edits | Workstream 0 | maintainer | - | S | [x] done (`docs/AUDIT.md:1`; `docs/LAUNCH_PLAN.md:1`; `docs/OWNER_ACTIONS.md:1`) |
| Adopt the final project name and repository slug (`TODO(owner):project-name`, `TODO(owner):repo-slug`); replace the upstream repository metadata and all release identity strings | Workstream 2 | maintainer | Batch A | M | [ ] blocked (`Cargo.toml:27-30`; `xtask/src/package.rs:246-247,289-298`; `scripts/install.sh:33,40,376-382`; `docs/OWNER_ACTIONS.md:14-15`) |
| Land upstream attribution: `NOTICE`, `UPSTREAM_ATTRIBUTION.md`, the preserved MIT copyright and fork notice, and the unofficial-port statement in package metadata and the bundled prompt | Workstream 2 | maintainer | - | S | [x] done (`NOTICE:1-6`; `UPSTREAM_ATTRIBUTION.md:3-7`; `LICENSE:1-32`; `Cargo.toml:33`; `SOUL.md:1`) |
| Align the README opening statement with the exact public wording and replace the two external OAuth Client ID Metadata Document URLs with owner-approved values (`TODO(owner):oauth-cimd-url`) | Workstream 2 | maintainer | Batch A | S | [ ] blocked (`README.md:3-6`; `crates/hermes-ecosystem/src/oauth.rs:24-29`; `docs/OWNER_ACTIONS.md:20`) |
| Rewrite `SECURITY.md` for the Rust workspace: trust boundaries, scope, deployment hardening, supply chain, and release-artifact verification | Workstream 1 | maintainer | - | M | [x] done (`SECURITY.md:1-8`; `SECURITY.md:36-384`; `SECURITY.md:385-540`) |
| Fill the private security contact (`TODO(owner):security-contact`), the Code of Conduct reporting contact (`TODO(owner):coc-contact`), and enable private vulnerability reporting (`TODO(owner):private-vuln-reporting`); remove the remaining repository-slug placeholders from the security and release instructions | Workstream 1 | maintainer / owner | Batch A, Batch B | S | [ ] blocked (`SECURITY.md:12-15`; `CODE_OF_CONDUCT.md:62-63`; `SECURITY.md:476-510`; `docs/OWNER_ACTIONS.md:16-17,22`) |
| Land the community and governance files: Code of Conduct, governance structure, maintainer roles, and CODEOWNERS scaffold | Workstream 1 | maintainer | - | M | [x] done (`CODE_OF_CONDUCT.md:1-6`; `GOVERNANCE.md:1-31`; `MAINTAINERS.md:1-22`; `.github/CODEOWNERS:1-18`) |
| Record named maintainers (`TODO(owner):maintainers`) and a second maintainer with release and recovery access (`TODO(owner):secondary-maintainer-access`); activate the commented CODEOWNERS rules | Workstream 1 | owner | Batch A, Batch B | S | [ ] blocked (`GOVERNANCE.md:28-31`; `.github/CODEOWNERS:3-18`; `docs/OWNER_ACTIONS.md:19,27`) |
| Enforce the supply-chain gates in required CI: `cargo audit` for all three lockfiles, `cargo deny check`, `cargo vet --locked` with the exemption ratchet, and gitleaks | Workstream 3 | maintainer | - | M | [x] done (`rust-workspace.yml:236-411`; `deny.toml:1-31`; `supply-chain/config.toml:1-30`; `.gitleaks.toml:1`; `.gitleaksignore:1`) |
| Pin every action to one `actions/checkout` commit and have zizmor, SARIF-exporting CodeQL, and OpenSSF Scorecard configured in CI (external run/OpenSSF Scorecard state `UNVERIFIED` locally) | Workstream 3 | maintainer | - | M | [x] done (`rust-workspace.yml:42-44`; `release.yml:46`; `zizmor.yml:35-42`; `codeql.yml:29-57`; `scorecard.yml:35-55`) |
| Guard release identity before build and publish: fail-closed tag/version binding, repository-slug comparison, required-document presence, and owner-placeholder refusal | Workstream 4 | maintainer | - | M | [x] done (`release.yml:155-191`; `release.yml:193-255`; `release.yml:744-772`) |
| Record `SOURCE_DATE_EPOCH` from the tagged commit and thread it into the deterministic release manifest | Workstream 5 | maintainer | - | S | [x] done (`release.yml:187-189`; `release.yml:524-526`; `release.yml:644-658`) |
| Add `cargo-auditable`, a `THIRD_PARTY_LICENSES` inventory, a rebuild-and-compare reproducibility gate, and SBOM-signature verification in the installers | Workstream 5 | maintainer | - | M | [x] done (pinned `cargo-auditable` install and `cargo auditable build` at `release.yml:205,372-389`, with the embedded `.dep-v0` check at `release.yml:391-474`; `THIRD_PARTY_LICENSES.txt` generation at `release.yml:516-521` and archive member at `xtask/src/package.rs:295`; Linux-only rebuild-and-compare gate at `release.yml:481-483` and `scripts/check-reproducible-build.sh:440-477,1201-1206,1238-1277`, with no rebuild comparison for macOS or Windows; direct SBOM `.bundle` staging and `cosign verify-blob` verification at `scripts/install.sh:671,719` and `scripts/install.ps1:158,235`, covered by the offline fail-closed tests at `scripts/test_install.sh:180,282,351`) |
| Consolidate benchmark definitions, fairness rules, reproduction commands, and the results template into `docs/BENCHMARKS.md` | Workstream 6 | maintainer | - | S | [x] done (`docs/BENCHMARKS.md:1-30`; `docs/BENCHMARKS.md:38-81`; `docs/BENCHMARKS.md:114-191`; `docs/BENCHMARKS.md:447-482`) |
| Correct the public README scope statements for MCP client-only operation and the `159` tracked Python skill files (`0` outside the skill trees) | Workstream 6 | maintainer | - | S | [x] done (`README.md:438-454`; `docs/generated/stats.json:22-23`) |
| Correct the public README toolchain floors: Rust `1.100.1`, Node `>=20.19.0`, and Node 26 in CI and the container | Workstream 6 | maintainer | - | S | [x] done (`README.md:279-282`; `web/package.json:7`; `Containerfile:1-2,16`; `rust-toolchain.toml:2`) |
| Align `UPSTREAM_CHANGELOG.md` with the `SYNC_STATE` pin | Workstream 6 | maintainer | - | S | [x] done (`UPSTREAM_CHANGELOG.md:9`; `SYNC_STATE:1`; `SYNC_STATE.toml:14`) |
| Fix the remaining truth drift: README CSP application line, CONTRIBUTING tooling and lockfile wording, and the SECURITY archive member list | Workstream 6 | maintainer | - | S | [x] done (`README.md:249,392-398` vs `crates/hermes-gateway/src/server.rs:75,4654-4658`; `CONTRIBUTING.md:9-18,27-28,143-147` vs `web/package.json:7`, `Makefile:41-45`, tracked `web/package-lock.json`, and `rust-toolchain.toml:2`; `SECURITY.md:439-445` vs `xtask/src/package.rs:258-302,321-331`) |
| Apply owner repository controls: branch protection (`TODO(owner):branch-protection`), private vulnerability reporting (`TODO(owner):private-vuln-reporting`), Actions OIDC policy (`TODO(owner):actions-oidc-policy`), and secondary maintainer access (`TODO(owner):secondary-maintainer-access`) | Workstream 7 | owner | Batch B | S | [ ] blocked (`docs/OWNER_ACTIONS.md:21-24,27`) |
| Approve and push the first public release (`TODO(owner):first-release-tag`): green dry-run on the renamed repository, `v0.1.0` tag, independent cosign and `gh attestation verify` checks, and checksum verification | Workstream 4 | owner / release manager | Batch A, Batch C, all P0 | S | [ ] blocked (`docs/OWNER_ACTIONS.md:29`; `release.yml:5-6,193-255`; no `v0.1.0` tag exists in the audited checkout) |

### P1 - before or with public launch

| Task | WS | Owner | Blocked-by | Effort | Status |
|---|---|---|---|---|---|
| Land issue forms, pull-request template, label taxonomy, `ROADMAP.md`, and the draft issue seeder | Workstream 1 | maintainer | - | M | [x] done (`.github/ISSUE_TEMPLATE/bug_report.yml:1`; `.github/ISSUE_TEMPLATE/feature_request.yml:1`; `.github/pull_request_template.md:1-6`; `.github/labels.yml:1-6`; `ROADMAP.md:1-6`; `scripts/create-issues.sh:1-31`) |
| Run the issue seeder live against the public tracker after owner approval (`TODO(owner):create-issues-run`) | Workstream 1 | owner | Batch C | S | [ ] blocked (`docs/OWNER_ACTIONS.md:34`) |
| Land the cargo-fuzz workspace and its four parser targets for configuration, skill documents, gateway frames, and platform webhooks | Workstream 3 | maintainer | - | L | [x] done (`fuzz/Cargo.toml:30-56`; `fuzz/README.md:10-17`; `fuzz.yml:41-121`) |
| Extend fuzz coverage to MCP message parsing and command-line parsers if the security requirements call for it | Workstream 3 | maintainer | - | M | [x] done (`fuzz/Cargo.toml:59-71` declares the `mcp_message_parse` and `cli_arg_parse` binaries; `fuzz/fuzz_targets/mcp_message_parse.rs:1,25` and `fuzz/fuzz_targets/cli_arg_parse.rs:1,27` implement them; `fuzz.yml:110-117` runs all six targets; `fuzz/README.md:17-18` documents both) |
| Land the read-only daily upstream drift report, with issue escalation left owner-gated | Workstream 3 | maintainer | - | M | [x] done (`upstream-drift.yml:1-20`; `upstream-drift.yml:32-198`) |
| Approve or deny `issues: write` for upstream drift escalation (`TODO(owner):upstream-drift-issues`) | Workstream 3 | owner | Batch B | S | [ ] blocked (`docs/OWNER_ACTIONS.md:25`) |
| Land the fail-closed Windows PowerShell installer with SHA-256 and keyless cosign verification | Workstream 4 | maintainer | - | M | [x] done (`scripts/install.ps1:1-23`; `scripts/install.ps1:88-105`; `scripts/install.ps1:198-225`) |
| Bring the POSIX installer to release-target parity: remove `sed` JSON tag parsing (Linux x86_64/aarch64 and macOS aarch64 targets are already covered; musl only if demand exists) | Workstream 4 | maintainer | - | M | [x] done (`scripts/install.sh:143-450` implements a strict recursive-descent AWK JSON parser, and release-tag resolution goes only through `json_release_tag` at `scripts/install.sh:474-480,616-621`; `scripts/test_install.sh:526-788` covers tag injection, truncation, malformed grammar, and release-list downgrade cases; the three published POSIX targets are dispatched at `scripts/install.sh:628-638`) |
| Keep the reviewed `RUSTSEC-2024-0449` allow documented in the supply-chain gate | Workstream 5 | maintainer | - | S | [x] done (`rust-workspace.yml:358-367`) |
| Add a reproducible-build check that rebuilds the release inputs and compares archive digests | Workstream 5 | maintainer | - | M | [x] done for the Linux targets (`scripts/check-reproducible-build.sh:203-363` builds twice in disjoint empty target directories and compares the binary and archive SHA-256; `rust-workspace.yml:453` runs its offline `--self-test`; `release.yml:369-374` runs the two-build comparison for both Linux targets before packaging and signing. The macOS and Windows targets are not rebuilt, the compared archive is the script's deterministic layout rather than the `xtask package` archive, and no tagged release has run the step yet) |
| Land the docs site, machine-readable sync state, `llms.txt`, and the statistics generator that keeps counts from drifting | Workstream 6 | maintainer | - | L | [x] done (`docs/site/book.toml:1-12`; `docs/site/src/SUMMARY.md:1-15`; `docs/llms.txt:1-10`; `SYNC_STATE.toml:13-16`; `scripts/gen-stats.sh:1-70`; `docs.yml:52-134`) |
| Refresh `docs/BENCHMARKS.md` with measured `v0.1.0` numbers and environment | Workstream 6 | maintainer | Batch C | S | [ ] blocked (`docs/BENCHMARKS.md:473-482` records the last measurement at `3d19ced4139`, not a release tag) |
| Add `CHANGELOG.md` or a reusable release-notes template | Workstream 6 | maintainer | - | S | [x] done (`CHANGELOG.md:1`; `.github/release.yml:1`; inline release notes at `release.yml:983-990`) |
| Complete the OpenSSF Best Practices questionnaire (`TODO(owner):open-ssf-questionnaire`) | Workstream 7 | owner | Batch B | S | [ ] blocked (`docs/OWNER_ACTIONS.md:28`) |
| Enable GitHub Pages for the docs site (`TODO(owner):github-pages`) and bind it to the public domain (`TODO(owner):public-domain`) | Workstream 7 | owner | Batch B | S | [ ] blocked (`docs.yml:14-18` deliberately does not deploy; `docs/OWNER_ACTIONS.md:23`) |
| Land the Renovate configuration so dependency updates are grouped, digest-pinned, cooled down, and vulnerability-aware | Workstream 3 | maintainer | - | S | [x] done (`.github/renovate.json:1-76`; no `.github/dependabot.yml`) |
| Install the Renovate App (`TODO(owner):renovate-app`) so dependency pull requests have an owner | Workstream 3 | owner | Batch B | S | [ ] blocked (`docs/OWNER_ACTIONS.md:26`) |
| Publish a Homebrew tap (`TODO(owner):homebrew-tap`) and, only if registry distribution is approved, a crates.io trusted publisher (`TODO(owner):crates-io-token`) | Workstream 4 | maintainer / owner | Batch A, Batch C | M | [ ] blocked (`Cargo.toml:32,115`; `docs/OWNER_ACTIONS.md:30-31`) |
| Publish a multi-arch OCI image (`TODO(owner):ghcr-namespace`) and, only if a public JavaScript package is approved, an npm package (`TODO(owner):npm-scope`) | Workstream 4 | maintainer / owner | Batch B, Batch C | L | [ ] blocked (`release.yml:35-882` has no image job; `web/package.json:4` is private; `docs/OWNER_ACTIONS.md:32-33`) |
| Publish an MCP Registry `server.json` | Workstream 4 | maintainer | - | S | [x] done: not applicable because MCP is client-only (`README.md:438-445`) |
| Document the release-artifact verification commands (checksums, cosign bundles, attestations, and SBOM policy re-check) | Workstream 7 | maintainer | - | S | [x] done (`SECURITY.md:428-540`) |
| Run a second-maintainer release drill against protected tags | Workstream 7 | owner | Batch B | M | [ ] blocked (`docs/OWNER_ACTIONS.md:27`) |

### P2 - post-launch hardening

| Task | WS | Owner | Blocked-by | Effort | Status |
|---|---|---|---|---|---|
| Re-evaluate `cargo-dist` after `1.0.0` or if targets exceed six (criteria in §2) | Workstream 4 | maintainer | `1.0.0` | M | [ ] todo |
| Extend packaging to `.deb`/`.rpm`, DMG/MSI/AppImage, and Windows arm64/i686 if demand exists | Workstream 4 | maintainer | Workstream 4 P1 | L | [ ] todo |
| Add a multi-arch OCI build with Rust builder stages on `--platform=$BUILDPLATFORM`, image SBOM/signing, and `[profile.release]` tuning if benchmarks justify | Workstream 5 | maintainer | Workstream 4 P1 | L | [ ] todo |
| Maintain a recurring dependency-advisory review, fuzz corpus, and workflow-pin refresh cadence | Workstream 3 | maintainer | Workstream 3 P1 | M | [ ] todo |
| Review access and bus factor, and refresh the roadmap after `1.0.0` | Workstream 7 | owner | Batch B | S | [ ] todo |

## 2. Architectural decision: `cargo-dist` vs hand-rolled `release.yml`

**Current asset base:** `.github/workflows/release.yml` is `882` lines; the pure-Rust `xtask` helper is `8,013` lines across `xtask/src/{main,ci,package,sbom}.rs`; the two installers are `800` lines (`scripts/install.sh` `511`, `scripts/install.ps1` `289`); the offline installer test is `359` lines (`.github/workflows/release.yml:1-882`; `xtask/src/main.rs:1-781`; `scripts/install.sh:1-511`; `scripts/install.ps1:1-289`; `scripts/test_install.sh:1-359`). The `SBOM` wrapper adds `69` lines (`benchmarks/verify_sbom_guarantees.sh:1-69`), for **10,123 lines** of in-tree release tooling in total.

**What `release.yml` already implements today:**

- Fail-closed tag/version binding and a non-publishing `workflow_dispatch` dry-run (`release.yml:155-191`; repeated in verify and publish at `release.yml:469-496,715-742`).
- A four-target matrix: `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, and `x86_64-pc-windows-msvc` (`release.yml:117-129`).
- `SOURCE_DATE_EPOCH` derived from the tagged commit and threaded into the release manifest (`release.yml:187-189`; `release.yml:524-526`; `release.yml:644-658`).
- A deterministic CycloneDX 1.5 SBOM generated by pure-Rust `xtask sbom` and enforced by `xtask verify-sbom` (`release.yml:297-303`; `release.yml:586-590`; `xtask/src/sbom.rs:1-14,353-360`).
- Deterministic archives with fixed ownership, modes, mtimes, a sorted member stream, bundled runtime assets, `LICENSE`, and `README.md` (`xtask/src/package.rs:1-13,248-314,358-412`).
- Four archives, four SBOMs, four per-target `SHA256SUMS-<target>` files, and one aggregate `SHA256SUMS`, all counted and checked before signing, verifying, and publishing (`release.yml:373-384`; `release.yml:528-568`).
- Thirteen primary artifacts signed with keyless cosign bundles and re-verified with `cosign verify-blob`; the verify job then writes `RELEASE-MANIFEST.json` and uploads it with the verified set (`release.yml:393-411`; `release.yml:592-615`; `release.yml:644-658`; `release.yml:660-666`).
- SLSA build-provenance attestations for archives, SBOMs, per-target checksums, and the aggregate checksum file, re-verified with `gh attestation verify` (`release.yml:413-427`; `release.yml:623-642`).
- Draft-first publication: create a draft, read every asset back by release ID, require non-null digests, then publish the verified draft; an existing release is immutable (`release.yml:774-802`; `release.yml:804-882`).
- A release preflight that requires the governance and installer files, refuses every owner placeholder in them, compares the Cargo repository URL with the GitHub repository, and blocks release-critical owner tokens before publishing (`release.yml:193-255`; `release.yml:744-772`).

**What is still absent today:** rebuild comparison for the macOS and Windows targets (`release.yml:481-483` runs it only when `runner.os == 'Linux'`), `.deb`/`.rpm`/DMG/MSI/AppImage/Homebrew artifacts, a GHCR publish job, and registry publishing (`Cargo.toml:29,112`; `web/package.json:4`).

`cargo-dist` was **not installed or trialled** in this audit, so every `cargo-dist` cell below is a capability expectation to verify before adoption, marked `UNVERIFIED`.

| Requirement | Hand-rolled `release.yml` today | `cargo-dist` (unverified) |
|---|---|---|
| `SOURCE_DATE_EPOCH` | Present and recorded from the tagged commit (`release.yml:260-262,748-750,888`); the Linux targets rebuild twice and compare binary and archive SHA-256 (`release.yml:481-483`; `scripts/check-reproducible-build.sh:440-477,1201-1206,1238-1277`), while macOS and Windows have no rebuild comparison | Needs an explicit build environment or hook - `UNVERIFIED` |
| `cargo-auditable` | Present: version `0.7.8` is pinned and installed, the release build runs `cargo auditable build`, and the embedded `.dep-v0` section is checked fail-closed (`release.yml:205,372-389,391-474`) | Needs a custom build step or hook - `UNVERIFIED` |
| `THIRD_PARTY_LICENSES` | Present: `xtask third-party-licenses` writes the inventory and the archive carries it as a member, alongside the binary, `LICENSE`, `NOTICE`, `README.md`, `UPSTREAM_ATTRIBUTION.md`, `skills/`, `optional-skills/`, `locales/`, and `web/dist/` when present (`release.yml:516-521`; `xtask/src/package.rs:290-302`) | Needs a custom archive hook - `UNVERIFIED` |
| Deterministic archives | Present: fixed tar and zip metadata, sorted members, explicit modes (`xtask/src/package.rs:358-412`) | Needs a custom archive hook - `UNVERIFIED` |
| `cosign` keyless bundles | Present for all 13 primary artifacts and re-verified (`release.yml:393-411,592-615`) | Needs custom sign/verify hooks - `UNVERIFIED` |
| `actions/attest-build-provenance` | Present and re-verified with `gh attestation verify` (`release.yml:413-427,623-642`) | Needs configuration and pin parity - `UNVERIFIED` |
| CycloneDX SBOM policy gate | Present: deterministic generation plus fail-closed telemetry/Python/Node policy checking (`release.yml:297-303,586-590`) | Native SBOM plus policy-gate parity - `UNVERIFIED`; likely custom hooks |
| Multi-arch GHCR | Absent; `Containerfile` exists but no image-publishing job (`release.yml:35-882`) | Not a release-archive concern; would remain a separate image pipeline - `UNVERIFIED` |
| Owner/repository guard | Present: tag binding, required-document check, repository comparison, and owner-token refusal (`release.yml:155-255,744-772`) | Generated workflows need the same guard - `UNVERIFIED` |
| Installer/package breadth | `install.sh` covers Linux x86_64/aarch64 and macOS aarch64; `install.ps1` covers Windows x86_64; no `.deb`/`.rpm`/DMG/MSI/AppImage/Homebrew (`scripts/install.sh:285-292`; `scripts/install.ps1:63`) | Generated installers (shell, PowerShell, Homebrew, npm) are the main adoption argument; exact coverage for a pinned version is `UNVERIFIED` |
| Maintenance cost | 10,123 in-tree lines with full control of fail-closed behavior and verification | Less bespoke code in steady state, but adds an external build dependency and a generated-workflow review surface; hooks are required to retain the guarantees above (`UNVERIFIED` parity) |

**Recommendation: keep the hand-rolled `release.yml` for `v0.1.0` and harden it; do not adopt `cargo-dist` in this cycle.**

1. The existing workflow already implements the hard supply-chain properties (tag/version binding, per-target SBOM policy gate, per-artifact cosign bundles, SLSA provenance, draft-first verification before publication) in-tree with offline tests.
2. `cargo-dist` parity for SBOM policy gating, per-artifact cosign bundles, and reproducibility hooks is `UNVERIFIED`; replacing a configured and offline-tested pipeline before the first public release adds supply-chain risk without reducing urgent work.
3. The near-term gaps (`cargo-auditable`, `THIRD_PARTY_LICENSES`, rebuild comparison, installer SBOM-signature verification, installer target parity) are incremental changes to existing files.
4. **Revisit triggers after `1.0.0`:** more than six release targets, demand for generated PowerShell/Homebrew/npm formulae, or release-tooling maintenance exceeding one maintainer-day per release.

## 3. Naming and coexistence status (owner-blocked)

No project name or repository slug has been adopted. The decisions remain `TODO(owner):project-name` and `TODO(owner):repo-slug` (`docs/OWNER_ACTIONS.md:14-15`). Candidate names discussed in earlier planning (for example `hermes-oxide`) are proposals only; no registry availability check from an earlier date is re-verified here, and no candidate is adopted.

Current facts that constrain the rename:

- The package and binary are still named `hermes` (`Cargo.toml:107-120`), and the package description already states that this is an unofficial Rust port of Hermes Agent (`Cargo.toml:33`).
- Workspace repository metadata still names the tracked upstream repository and carries an explicit owner placeholder (`Cargo.toml:27-30`).
- The POSIX installer pins release identity strings in the script (`scripts/install.sh:33,40`); the Windows installer deliberately requires `-Repo <owner/repo>` or `HERMES_REPO` and refuses to guess (`scripts/install.ps1:20-23,88-105`).
- The default profile root is `<HOME>/.hermes`, with `HERMES_HOME` as the explicit override (`crates/hermes-core/src/paths.rs:31-47`; `src/main.rs:37`); the container sets `HERMES_HOME=/var/lib/hermes` (`Containerfile:39`).
- A rename must update package and archive names (`Cargo.toml:107-120`; `xtask/src/package.rs:246-247,289-298`), installer identity strings (`scripts/install.sh:33-40`), and any documentation that names the repository. No rename or profile migration is performed by this plan.
