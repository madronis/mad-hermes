# Introduction

`hermes` is an unofficial Rust port of Hermes Agent: a single Edition 2024 Rust
binary that unifies a conversational runtime, an HTTP/WebSocket gateway that can
serve the React 19 web dashboard, MCP client integrations, terminal and cloud
execution backends, chat platform integrations, a persistent background job
runner, ecosystem functionality (OAuth flows, a Skills Hub, plugins, Kanban, git
worktrees, evals, an update guard, a read-only importer), and a Ratatui
terminal interface.

Sessions, memory, Kanban cards, jobs, and configuration are durable and
profile-scoped, and every operation crosses explicit approval, confinement,
and fail-closed network boundaries before it runs.

## Non-affiliation notice

This project is **an unofficial Rust port of Hermes Agent**. It is not
affiliated with, endorsed by, or sponsored by the upstream project or its
authors. The port shares git history with upstream and tracks upstream
releases through reviewed merges - see [Upstream parity tracking](parity.md)
for how that tracking is recorded and machine-checked. The project is
distributed under the MIT license, preserving the upstream copyright in
`LICENSE` and the fork notice in `NOTICE`.

## The 17-crate workspace

The workspace is an acyclic graph of the `hermes` binary plus 16 library
crates, with a companion React 19 dashboard under `web/` that is built ahead
of time and served statically by the gateway.

| Crate | Role |
|---|---|
| `hermes` | Composition root: the unified CLI binary wiring every library crate, the gateway, and the terminal interface. |
| `hermes-core` | Profile-scoped home directories, YAML configuration, canonical domain types, context assembly, i18n, and the `Zeroizing` secret store. |
| `hermes-security` | Four-mode approval engine, fail-closed `PathPolicy` confinement, IPv4/IPv6 SSRF validation, HMAC pairing, and secret redaction. |
| `hermes-storage` | SQLite sessions, transcripts, memory, FTS5 search, and job state; WAL journaling, transactional compaction, atomic `VACUUM INTO` backups. |
| `hermes-providers` | OpenAI-compatible and Anthropic clients, the provider catalog, streaming, and the credential pool with rotation and cooldown. |
| `hermes-skills` | `agentskills.io` frontmatter parsing, multi-root catalog discovery, and a learning curator; symlink-refusing, SHA-256-addressed installs. |
| `hermes-terminal` | Local execution plus hardened Docker, SSH, and Kubernetes backend adapters and the background process registry. |
| `hermes-tools` | The built-in operation registry and SHA-256-pinned MCP HTTP/stdio clients that reject mid-session descriptor changes. |
| `hermes-browser` | Chrome DevTools Protocol client, session-scoped tabs, URL policy, and the `browser` and `computer_use` operations. |
| `hermes-media` | Speech synthesis and transcription providers, voice activity and wake-word detection, and image/video generation clients. |
| `hermes-sandbox` | Multi-language execution kernel plus Modal, Daytona, and Vercel cloud sandbox backends. |
| `hermes-ecosystem` | Skills Hub with static security scanning, OAuth PKCE/Device flows, plugins, Kanban, git worktrees, evals, update guard, and the read-only importer. |
| `hermes-agent` | The turn engine: byte-stable system prompts, strict role alternation, context compression, capped delegation, redacted trajectory persistence. |
| `hermes-cron` | Persistent background job runner: five-field cron, interval, and natural-language expressions with bounded concurrency. |
| `hermes-gateway` | Axum OpenAI-compatible HTTP API, WebSocket JSON-RPC, signed webhooks, hardened static serving, and stdio ACP. |
| `hermes-platforms` | WhatsApp Cloud API and Microsoft Graph/Teams adapters, the idempotent delivery ledger, and media sniffing. |
| `hermes-tui` | Ratatui terminal interface with Markdown rendering, streaming caret, four semantic themes, and `NO_COLOR` support. |
| `web/` | Companion React 19 dashboard (not a workspace crate), served by the gateway under a hardened `Content-Security-Policy`. |

Every crate compiles under `#![forbid(unsafe_code)]` with `clippy::pedantic`,
`unwrap_used`/`expect_used`, and `missing_docs` guards - see
[Security invariants](security.md).

## Zero Python runtime core

The runtime is pure Rust and the binary embeds no Python interpreter. Python
appears in the repository tree only as optional bundled skills under
`skills/` and `optional-skills/`, and as build-time release scripts under
`scripts/` that never ship inside the binary. The hardened container image
installs only `ca-certificates` and ships no interpreter, so the host's
`python3` is invoked only when a user runs Python code through the
`code_execution` operation or executes an optional upstream skill helper
written in Python. The user-facing surfaces are the `hermes` CLI, the
terminal interface, the gateway, and the dashboard - none of them are
implemented in Python.

## Honest status

This project is pre-release and says so plainly:

- **No standalone release yet.** The workspace version is `0.1.0`, every crate
  sets `publish = false`, and release engineering has been exercised only
  inside CI. Published artifacts are `UNVERIFIED` until the first `v0.1.0`
  tag is approved (`TODO(owner):first-release-tag` in `docs/OWNER_ACTIONS.md`)
  - see [Release engineering](releases.md).
- **Partial upstream configuration compatibility.** Not every upstream
  `config.yaml` key has a counterpart here.
- **A different web dashboard.** The React dashboard is a different
  application from upstream's.
- **A recorded gateway surface.** The WebSocket JSON-RPC dispatcher serves
  the 83-method contract table in `tests/parity/gateway_ws_rpc_contract.json`,
  implemented one-to-one in `crates/hermes-gateway/src/ws_rpc.rs` and asserted
  against the live dispatcher by
  `crates/hermes-gateway/tests/parity_golden_gateway_ws_rpc.rs`; hosted
  billing, telemetry, and raw shell/CLI execution surfaces are excluded on
  purpose.
- **This documentation site is new.** Its content and links are validated in
  CI; public hosting is pending `TODO(owner):github-pages` in
  `docs/OWNER_ACTIONS.md`.

## Verify Every Claim in 30 Seconds

Run these commands from the repository root. The first block records the Rust
version and exact checkout, then checks repository invariants and recorded
statistics without compiling the workspace:

```bash
cargo --version
git rev-parse HEAD
scripts/check-no-python.sh
scripts/check-no-emdash.sh
scripts/check-oci-smoke.sh --self-test
HERMES_STATS_OFFLINE=1 scripts/gen-stats.sh --check
```

The second block runs the core workspace and dependency review gates; see
`./scripts/ci-local.sh` for the full local gate sequence, including formatting,
rustdoc, xtask, and fuzz lockfile checks. These can take longer than 30 seconds
on a cold checkout. `cargo audit`, `cargo deny`, and `cargo vet` require their
respective Cargo add-ons:

```bash
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo audit
cargo deny check
cargo vet --locked
```

A passing result verifies the named source checks and gates. It does not imply
that a release has been published or that this documentation is publicly
hosted; see [Honest status](#honest-status) and [Release engineering](releases.md).

## Where to go next

- Build and verify the workspace in [Quickstart](quickstart.md).
- Run this port next to an upstream Python installation in
  [Coexistence with upstream Python Hermes](coexistence.md).
- Read the enforced boundaries in [Security invariants](security.md).
