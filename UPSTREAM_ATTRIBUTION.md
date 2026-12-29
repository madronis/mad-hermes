# Upstream Attribution

This project is **an unofficial Rust port of Hermes Agent**. It is not the
official Hermes Agent project and is not affiliated with, endorsed by, or
sponsored by the upstream authors. This file records, precisely and without
inflation, what this repository takes from the upstream project and what it
reimplements, so that every consumer of this code can see the provenance.

All counts below were recorded during the 2026-12-21 repository audit
(`docs/AUDIT.md`) against the clean-`main` baseline commit `89015a856884`.
No build or test tooling was executed while authoring this document;
re-verify the counts against `PARITY.md` and `tests/parity/` before
relying on them for downstream decisions.

## 1. Upstream project

- **Project:** Hermes Agent
- **Repository:** https://github.com/NousResearch/hermes-agent
- **License:** MIT - `Copyright (c) 2025 Nous Research`

This repository shares git history with upstream. `SYNC_STATE` records the
upstream repository and the merge-base commit this branch actually contains
(`43bc3bc3834cae559cf666d419f370f170282974` at the time of the audit).
Upstream changes reach this branch only through reviewed merges, and the
merge-base is refreshed with every merge. See `UPSTREAM.md` for the
disposition log of synchronized upstream ranges.

## 2. License

The upstream MIT copyright and permission notice are preserved verbatim in
`LICENSE` (alongside the Madronis copyright notice so standard license
detectors identify MIT unambiguously) and restated in `NOTICE`. The upstream
Third-Party Credentials and Fork Notice covering Google Cloud OAuth client
credentials is preserved in `NOTICE` (`NOTICE:32-40`). That fork notice applies to
this port: it must use its own OAuth client and must not reuse upstream
registered client credentials.

## 3. Mirrored verbatim from upstream

The following trees are mirrored byte for byte from
`NousResearch/hermes-agent` and are never edited on this branch:

| Tree | Contents at the audited baseline |
|---|---|
| `skills/` | Bundled skills, including 52 Python files |
| `optional-skills/` | Optional skills, including 107 Python files |
| `locales/` | Locale catalogs (17 languages, plus key manifests) |

- The 159 Python files in the mirrored trees are the only Python content in
  the repository's runtime trees at the audited baseline; nothing outside
  `skills/` and `optional-skills/` is Python. The release tooling added on
  the release branch consists of two build-time scripts under `scripts/`
  that produce release archives and SBOMs; neither ships in the release
  binary, and the release SBOM policy gate enforces that the shipped
  binary's runtime dependency graph contains no Python or Node.js runtime
  dependencies.
- The single file maintained by this port under those trees is
  `locales/_keys.desktop.json`, the locale key manifest for this port's own
  web dashboard.

### License files inside the mirrored trees

The mirrored trees carry their own license files, all MIT, mirrored verbatim
from upstream:

- Upstream-authored skill licenses, for example
  `skills/productivity/pdf/LICENSE` and
  `skills/productivity/microsoft-office/LICENSE`.
- Third-party skills bundled by upstream, each carrying its own MIT license
  file naming its copyright holder: `skills/creative/humanizer/LICENSE`;
  `optional-skills/creative/ai-presenter-video/LICENSE`,
  `optional-skills/creative/anatomy/LICENSE.txt`,
  `optional-skills/creative/auteur/LICENSE`,
  `optional-skills/creative/dream-loop/LICENSE.txt`,
  `optional-skills/creative/ip-as-logo/LICENSE`,
  `optional-skills/creative/mono-color/LICENSE.txt`,
  `optional-skills/creative/system-atlas/LICENSE.txt`,
  `optional-skills/software-development/ast-grep/LICENSE`,
  `optional-skills/software-development/pr-lens/LICENSE.txt`, and
  `optional-skills/web-development/scrollcraft/LICENSE.txt`.

Those files are the authoritative copyright attribution for the
corresponding skill content and must be preserved with it.

## 4. Reimplemented in Rust for this port

Everything else in this repository is a reimplementation written for this
port, not a translation of upstream source code:

- The 17-crate pure-Rust workspace: the `hermes` binary plus the
  `hermes-core`, `hermes-storage`, `hermes-security`, `hermes-providers`,
  `hermes-skills`, `hermes-terminal`, `hermes-tools`, `hermes-browser`,
  `hermes-media`, `hermes-sandbox`, `hermes-ecosystem`, `hermes-agent`,
  `hermes-cron`, `hermes-gateway`, `hermes-platforms`, and `hermes-tui`
  library crates (Edition 2024, Rust floor `1.100`, toolchain pinned to
  `1.100.1`, `#![forbid(unsafe_code)]` in every crate).
- The gateway and protocol surfaces (OpenAI-compatible HTTP, WebSocket
  JSON-RPC, signed webhooks, ACP over stdio) and the MCP support, which is
  **client-only**: this port connects to MCP servers over HTTP and stdio
  and verifies their tool descriptors with SHA-256 pins; it does not
  implement or expose an MCP server.
- The test suites, the golden parity fixtures under `tests/parity/`
  (43 fixtures carrying 1,673 recorded cases at the audited baseline), and
  the provenance checks in `tests/parity_provenance.rs`.
- The release tooling (workflow, archive packaging, deterministic SBOM
  generation, installer, verification jobs) and the hardened
  three-stage `Containerfile`.

Upstream capabilities are ported crate by crate under this port's
fail-closed boundaries, with the design reused rather than the upstream
implementation. `PARITY.md` tracks the state per capability: 67 rows at the
audited baseline - 59 verified, 2 ported, 3 diverged, 3 still to do
(upstream's shared test-environment pooling, the macOS workflow tooling app
bundle, and the Electron desktop portal application).

## 5. Original to this port

The React web dashboard under `web/` is a different application from
upstream's UIs and is maintained for this port, along with its
`locales/_keys.desktop.json` manifest. Features with no upstream
counterpart are documented as such in `PARITY.md` and `UPSTREAM.md`.

## 6. Open attribution items

- `crates/hermes-ecosystem/src/oauth.rs:25-29` still references external
  OAuth client metadata URLs inherited with the ported OAuth design. The
  owner must supply a project-owned replacement
  (`TODO(owner):oauth-cimd-url`), consistent with the fork notice in
  `NOTICE` (`NOTICE:32-40`).
- Copyright for the Rust reimplementation, web dashboard, tests, tooling,
  and documentation is held by Madronis (`Copyright (c) 2026 Madronis` in
  `LICENSE` and `NOTICE`); named individual maintainers for `GOVERNANCE.md`
  and `CODEOWNERS` remain tracked under `TODO(owner):maintainers`, alongside
  the final project name (`TODO(owner):project-name`) and repository slug
  (`TODO(owner):repo-slug`).

Every `TODO(owner):...` token used above is enumerated in
`docs/OWNER_ACTIONS.md`.

## 7. Keeping this record truthful

- Mirrored trees are byte-for-byte mirrors; do not edit them here. The
  exception is `locales/_keys.desktop.json` only.
- Every synchronized upstream range must be accounted for in `UPSTREAM.md`,
  `UPSTREAM_CHANGELOG.md`, and `PARITY.md` in the same change that lands
  it.
- Do not add claims to this file that are not verifiable from the
  repository itself or from `docs/AUDIT.md`; mark anything unverified as
  such.
