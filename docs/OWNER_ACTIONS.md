# Owner Actions and `TODO(owner)` Register

- **Date:** `2026-12-21`
- **Scope:** every irreversible, account-level, or contact-setting action that only the repository owner can approve or execute. Maintainers must not perform these on the owner's behalf.
- **Usage:** work top to bottom and tick boxes in batches. Batch A unblocks naming/attribution (Workstream 2), release engineering (Workstream 4), and documentation (Workstream 6); Batch B covers repository/org settings and bus-factor continuity; Batch C is the first public release and registry approvals.
- **Hard stop:** do not approve Batch C while any P0 item in `docs/LAUNCH_PLAN.md` is open. Published releases are immutable (`release.yml:24,1013`). Never place tokens or credentials in the repository; use GitHub Environments/secrets and OIDC.

## `TODO(owner)` register

Every owner-supplied value used anywhere in `docs/AUDIT.md` and `docs/LAUNCH_PLAN.md` is listed here.

| Placeholder | Meaning | Batch | Unblocks |
|---|---|---|---|
| `TODO(owner):project-name` | Final project/product name (recommended: `hermes-oxide`; see `docs/LAUNCH_PLAN.md` §3) | A | Workstream 2, Workstream 4, Workstream 6 |
| `TODO(owner):repo-slug` | Final GitHub `owner/repo` slug after rename | A | Workstream 2, Workstream 4, Workstream 6 |
| `TODO(owner):security-contact` | Private vulnerability reporting address/contact | A | Workstream 1, Workstream 6 |
| `TODO(owner):coc-contact` | Code of Conduct reporting contact | A | Workstream 1, Workstream 6 |
| `TODO(owner):public-domain` | Public project/docs domain | A | Workstream 4, Workstream 6, Workstream 7 |
| `TODO(owner):maintainers` | Named maintainers/reviewers for `GOVERNANCE.md` and `CODEOWNERS` | A | Workstream 1, Workstream 7 |
| `TODO(owner):oauth-cimd-url` | Project-owned OAuth CIMD metadata URL replacing external URLs at `crates/hermes-ecosystem/src/oauth.rs:32-37` | A | Workstream 2 |
| `TODO(owner):branch-protection` | Required branch protection and tag rules on `main` | B | Workstream 7 |
| `TODO(owner):private-vuln-reporting` | Enable GitHub private vulnerability reporting / advisories | B | Workstream 1, Workstream 6 |
| `TODO(owner):github-pages` | Enable GitHub Pages for the docs site | B | Workstream 6, Workstream 7 |
| `TODO(owner):actions-oidc-policy` | Allowed Actions permissions/OIDC policy for release jobs | B | Workstream 3, Workstream 4 |
| `TODO(owner):upstream-drift-issues` | Opt-in `issues: write` for `.github/workflows/upstream-drift.yml` | B | Workstream 3 |
| `TODO(owner):renovate-app` | Install the Mend Renovate GitHub App on `madronis/mad-hermes` so Renovate owns every dependency-update pull request | B | Workstream 3 |
| `TODO(owner):secondary-maintainer-access` | Second maintainer access for bus-factor continuity | B | Workstream 7 |
| `TODO(owner):open-ssf-questionnaire` | OpenSSF Best Practices questionnaire completion | B | Workstream 7 |
| `TODO(owner):first-release-tag` | Approval to push the first stable `vX.Y.Z` release tag (inherited upstream mirror tags such as `v0.21.6`–`v1.0.8` already exist and must be archived or clarified first) | C | Workstream 4, Workstream 7 |
| `TODO(owner):crates-io-token` | `CARGO_REGISTRY_TOKEN` or trusted-publisher binding (only if crates.io publishing is approved; packages are `publish = false` today at `Cargo.toml:29,112`) | C | Workstream 4 |
| `TODO(owner):homebrew-tap` | Homebrew tap repository and token | C | Workstream 4 |
| `TODO(owner):ghcr-namespace` | GHCR namespace (only if OCI image publishing is approved) | C | Workstream 4 |
| `TODO(owner):npm-scope` | npm scope (only if a public JS package is approved; `web/package.json:4` is `private: true`) | C | Workstream 4 |
| `TODO(owner):create-issues-run` | Approval to run `scripts/create-issues.sh` live against the public tracker | C | Workstream 1, Workstream 7 |

## Batch A - Naming and contacts (unblocks Workstream 2, Workstream 4-release, Workstream 6)

- [ ] **Pick the project name:** choose one candidate in `docs/LAUNCH_PLAN.md` §3 (recommended: `hermes-oxide`; `hermes-rs` is excluded by the crates.io collision) and record it as `TODO(owner):project-name`.
- [ ] **Confirm repository identity:** approve the final GitHub slug as `TODO(owner):repo-slug` and confirm that the rename updates `Cargo.toml:27,104-117`, `.github/FUNDING.yml:1-2`, `MAINTAINERS.md:3`, `SECURITY.md:492,517,525-526`, `scripts/install.sh:3,29,35,56`, and the archive naming and target checks in `release.yml:550-569,759-799`.
- [ ] **Security contact:** provide the private reporting address as `TODO(owner):security-contact` in `SECURITY.md:10-15` (the upstream contacts there are already replaced by the placeholder); decide whether to enable GitHub Security Advisories (`TODO(owner):private-vuln-reporting` in Batch B).
- [ ] **Code of Conduct contact:** provide the reporting contact as `TODO(owner):coc-contact` for `CODE_OF_CONDUCT.md`.
- [ ] **Public domain:** provide the project domain as `TODO(owner):public-domain` for documentation, repository About/Website metadata (currently cleared to empty after removing the upstream link), and release links; no project domain exists in the repository today.
- [ ] **Public handles/maintainers:** provide named maintainers and reviewers as `TODO(owner):maintainers` for `GOVERNANCE.md`/`CODEOWNERS` (include at least one secondary maintainer to satisfy `TODO(owner):secondary-maintainer-access`).
- [ ] **OAuth CIMD URL:** decide the project-owned OAuth Client ID Metadata Document URL as `TODO(owner):oauth-cimd-url`; the code currently hardcodes two external URLs (`crates/hermes-ecosystem/src/oauth.rs:32-37`), and the fork notice (`LICENSE:34-43`) says forks must not reuse upstream OAuth credentials.

## Batch B - Repository/org settings and continuity

- [ ] **Branch protection (`TODO(owner):branch-protection`):** protect `main` with pull requests, at least one review, required check `All required checks pass (v2)` (`rust-workspace.yml:503-511`), no force pushes or deletions, and protected `v*.*.*` tags.
- [ ] **Private vulnerability reporting (`TODO(owner):private-vuln-reporting`):** enable GitHub private vulnerability reporting/advisories and confirm the security contact from Batch A works.
- [ ] **Renovate GitHub App (`TODO(owner):renovate-app`):** install the Mend Renovate App so Renovate (`renovate[bot]`) owns every dependency-update pull request, replacing the deleted `.github/dependabot.yml` (one update stream; see `.github/renovate.json`):
  1. Open `https://github.com/apps/renovate` → **Install** → authorize for the `madronis` account → **Only select repositories** → pick `madronis/mad-hermes` → Install. The App needs no repository secrets and no workflow of its own.
  2. Verify the **Dependency Dashboard** issue opens on `madronis/mad-hermes` within the first run (it lists pending, grouped, and vulnerability-driven updates and is the single control panel for approving or closing updates).
  3. Verify the first Renovate pull requests run and pass **`All required checks pass (v2)`** (`rust-workspace.yml`), and verify that workflow-changing Renovate pull requests (touching `.github/workflows/**`) also run and pass **`Workflow security`** (`zizmor.yml`); branch protection on `main` must enforce required checks exactly as for human pull requests.
  4. In repository **Settings → Code security and analysis**, keep **Dependabot alerts** enabled (defense-in-depth detection alongside Renovate `osvVulnerabilityAlerts`) and disable **Dependabot security updates** so Dependabot never opens dependency pull requests; PR creation is owned solely by Renovate, which applies a seven-day release cooldown to routine updates (with automatic lock-file maintenance disabled fail-closed so transitive refreshes cannot bypass the cooldown) while vulnerability remediation opens immediately, ungrouped.
- [ ] **GitHub Pages (`TODO(owner):github-pages`):** enable Pages for the docs site after Workstream 6 lands, bound to `TODO(owner):public-domain`.
- [ ] **Actions OIDC permissions (`TODO(owner):actions-oidc-policy`):** set default `GITHUB_TOKEN` permissions to read-only; allow `id-token: write` and `attestations: write` only for release builds (`release.yml:586-587`), and `contents: write` only for the publish job (`release.yml:918`); restrict allowed Actions to approved pins.
- [ ] **`issues: write` opt-in (`TODO(owner):upstream-drift-issues`):** approve or deny write access for `.github/workflows/upstream-drift.yml` once Workstream 3 adds it; keep read-only/fail-closed if denied.
- [ ] **Secondary maintainer access (`TODO(owner):secondary-maintainer-access`):** grant a second maintainer repository admin, tag/release execution, and recovery access to the registries and domains covered by this document; record a recovery drill (no credentials stored in the repository).
- [ ] **OpenSSF Best Practices (`TODO(owner):open-ssf-questionnaire`):** complete the questionnaire after Workstream 1 governance files merge, and record the badge/listing only once approved.

## Batch C - First public release and registries (after P0 is green)

- [ ] **Archive or clarify inherited upstream tags (`v0.21.6`–`v1.0.8`):** before pushing the first `v0.1.0-rc.1` tag, archive, delete, or clearly annotate the inherited upstream mirror tags (`v0.21.6`–`v1.0.8`) so they cannot be mistaken for releases of this Rust port or collide with the release workflow's tag/version binding; record the chosen treatment before the release dry-run.
- [ ] **First release tag (`TODO(owner):first-release-tag`):** confirm the release dry-run is green on the renamed repository, `Cargo.toml:23` version matches the intended tag (currently `0.1.0`), then push the first stable `vX.Y.Z` release tag; never re-tag an immutable release (`release.yml:24,1013`).
- [ ] **crates.io (`TODO(owner):crates-io-token`):** supply `CARGO_REGISTRY_TOKEN` or a trusted-publisher binding **only if** crates.io publishing is approved; renaming and changing `publish = false` (`Cargo.toml:29,112`; `VERSIONING.md:29-30`) are prerequisites.
- [ ] **Homebrew tap (`TODO(owner):homebrew-tap`):** create the tap repository and token after the Workstream 4 formula exists.
- [ ] **GHCR publishing (`TODO(owner):ghcr-namespace`):** approve the GHCR namespace only if an OCI image workflow is added; `release.yml` has no image job today.
- [ ] **npm publishing (`TODO(owner):npm-scope`):** approve the npm scope only if a public JS package is produced; `web/package.json:4` is `private: true` today.
- [ ] **MCP Registry publishing:** **not applicable today** - this project is MCP client-only (verified in `docs/AUDIT.md` §2); do not publish a `server.json` unless an MCP server mode is implemented and separately approved.
- [ ] **Seed launch issues (`TODO(owner):create-issues-run`):** run `scripts/create-issues.sh` live once it lands in Workstream 1/Workstream 7, after branch protection and private reporting are active.

## Release sign-off gate

Release preflight reads only the table between the two marker comments below.
The `TODO(owner)` register and the batch lists above are informational: they
document owner-supplied values, but their presence never blocks a release by
itself. Status is exactly `PENDING` or `DONE` (uppercase). The gate defines
exactly `R1`, `R2`, and `R3`, each appearing once. A missing, duplicated,
unknown, or malformed entry fails closed. A real tag push proceeds only when
all three actions are `DONE`.

<!-- release-gate:start -->
| Action | Status | Release-blocking sign-off |
|---|---|---|
| R1 | PENDING | Naming, public contacts, and OAuth metadata document URL |
| R2 | PENDING | Repository controls, OIDC policy, and continuity access |
| R3 | PENDING | First stable release tag approval |
<!-- release-gate:end -->

`R1` covers `TODO(owner):project-name`, `TODO(owner):repo-slug`,
`TODO(owner):security-contact`, `TODO(owner):coc-contact`,
`TODO(owner):public-domain`, `TODO(owner):maintainers`, and
`TODO(owner):oauth-cimd-url`. `R2` covers `TODO(owner):branch-protection`,
`TODO(owner):private-vuln-reporting`, `TODO(owner):github-pages`,
`TODO(owner):actions-oidc-policy`, `TODO(owner):upstream-drift-issues`,
`TODO(owner):secondary-maintainer-access`, and
`TODO(owner):open-ssf-questionnaire`. `R3` covers
`TODO(owner):first-release-tag`. The `TODO(owner):renovate-app` approval and
the optional registry and issue-seeding entries in Batch C never gate a
release.

When an action is approved, change only its status cell to `DONE`; keep the
action IDs and both marker comments intact. `scripts/check-owner-actions.sh`
parses this section, and `scripts/test_release_preflight.sh` proves both the
passing and failing outcomes offline.
