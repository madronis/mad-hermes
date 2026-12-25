# Mad Hermes Rust port of Hermes Agent

> **Independent Rust port of
> [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Madronis.**
> Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Madronis` for the
> Rust rewrite, web dashboard, tests, and tooling; preserved upstream MIT notices
> for mirrored skills and locales in [`NOTICE`](NOTICE) and
> [`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md)), with upstream tracking in
> [`UPSTREAM.md`](UPSTREAM.md).

[![Rust workspace](https://github.com/madronis/mad-hermes/actions/workflows/rust-workspace.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes/actions/workflows/rust-workspace.yml)
[![Workflow security](https://github.com/madronis/mad-hermes/actions/workflows/zizmor.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes/actions/workflows/zizmor.yml)
[![Scorecard](https://github.com/madronis/mad-hermes/actions/workflows/scorecard.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes/actions/workflows/scorecard.yml)
[![CodeQL](https://github.com/madronis/mad-hermes/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes/actions/workflows/codeql.yml)

![Rust 1.100.1 / Edition 2024](https://img.shields.io/badge/Rust-1.100.1%20%2F%20Edition%202024-4C1D95?style=flat-square&logo=rust&logoColor=white)
![Unsafe Code: forbidden](https://img.shields.io/badge/Unsafe%20Code-forbidden-6D28D9?style=flat-square)
![17-Crate Acyclic Workspace](https://img.shields.io/badge/Workspace-17%20Acyclic%20Crates-6D28D9?style=flat-square)
![Zero Runtime Python](https://img.shields.io/badge/Runtime%20Python-0%20files-3B0764?style=flat-square)
[![License: MIT (Madronis)](https://img.shields.io/badge/License-MIT%20--%20Madronis-5B21B6?style=flat-square)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Support-Ko--fi-6D28D9?style=flat-square&logo=kofi&logoColor=white)](https://ko-fi.com/madronis)

`hermes` is a single Edition 2024 Rust binary that unifies an agent runtime, an Axum
HTTP/WebSocket/ACP gateway with optional hardened static serving for the React 19 Web
Dashboard, native tools, terminal and cloud-sandbox backends, chat platform integrations,
a persistent cron job runner, ecosystem tooling (OAuth PKCE/Device flow, Skills Hub,
Plugins, Kanban, Git Worktrees, Evals, Self-Update Guard), and a Ratatui TUI. Sessions,
memory, Kanban cards, schedules, and configuration are durable and profile-scoped, while
every tool and network invocation crosses explicit approval, confinement, and fail-closed
SSRF boundaries.

## Quickstart

**Prerequisites:** Git, [Rust `1.100+`](https://rustup.rs/) (Edition 2024; pinned to `1.100.1` via `rust-toolchain.toml`), and [Node.js `20.19+`](https://nodejs.org/) (`npm`) for the Web Dashboard.

```bash
git clone https://github.com/madronis/mad-hermes.git && cd mad-hermes
cargo build --release --locked --bin hermes
npm --prefix web ci && npm --prefix web run build
./target/release/hermes web serve --bind 127.0.0.1 --port 8787 >/dev/null 2>&1 &
./target/release/hermes
```

This builds the single release binary and React 19 dashboard, starts the Web Dashboard at `http://127.0.0.1:8787` (using an auto-created per-profile gateway token), and opens the Ratatui Terminal UI. Configure a provider API key (see [`docs/site/src/quickstart.md`](docs/site/src/quickstart.md)) and run `./target/release/hermes setup` to initialize your profile before chatting.

## Verified comparison with upstream

![Mad Hermes vs Upstream Hermes Agent - Verified Comparison](docs/assets/comparison-histogram.svg)

| Group | Metric | Upstream (`NousResearch/hermes-agent`) | Mad Hermes (Madronis Rust) | Verified difference |
|---|---|---:|---:|---:|
| Codebase lightening | Tracked text lines | <!-- stats:begin:upstream_tracked_lines_human -->6.47M<!-- stats:end:upstream_tracked_lines_human --> | <!-- stats:begin:rust_tracked_lines_human -->1.29M<!-- stats:end:rust_tracked_lines_human --> | -<!-- stats:begin:net_lines_removed_human -->5.18M<!-- stats:end:net_lines_removed_human --> / -<!-- stats:begin:lines_reduction_pct -->80.1<!-- stats:end:lines_reduction_pct -->% |
| Codebase lightening | Source code lines | <!-- stats:begin:upstream_code_lines_human -->5.93M<!-- stats:end:upstream_code_lines_human --> | <!-- stats:begin:rust_code_lines_human -->1.05M<!-- stats:end:rust_code_lines_human --> | -<!-- stats:begin:net_code_lines_removed_human -->4.87M<!-- stats:end:net_code_lines_removed_human --> / -<!-- stats:begin:code_lines_reduction_pct -->82.2<!-- stats:end:code_lines_reduction_pct -->% |
| Codebase lightening | Tracked files | <!-- stats:begin:upstream_tracked_files_human -->33,114<!-- stats:end:upstream_tracked_files_human --> | <!-- stats:begin:rust_tracked_files_human -->1,843<!-- stats:end:rust_tracked_files_human --> | -<!-- stats:begin:files_reduction_pct -->94.4<!-- stats:end:files_reduction_pct -->% |
| Codebase lightening | Runtime `.py` files | <!-- stats:begin:upstream_runtime_py_files_human -->14,653<!-- stats:end:upstream_runtime_py_files_human --> | <!-- stats:begin:python_runtime_core_count -->0<!-- stats:end:python_runtime_core_count --> | -<!-- stats:begin:runtime_py_reduction_pct -->100.0<!-- stats:end:runtime_py_reduction_pct -->% |
| Execution speed &amp; footprint | Cold CLI startup `--version` (median) | <!-- stats:begin:upstream_startup_median_ms_human -->109.52 ms<!-- stats:end:upstream_startup_median_ms_human --> | <!-- stats:begin:rust_startup_median_ms_human -->3.95 ms<!-- stats:end:rust_startup_median_ms_human --> | <!-- stats:begin:startup_speedup_x -->27.7<!-- stats:end:startup_speedup_x -->× faster |
| Execution speed &amp; footprint | Secret redaction, 100 strings (median) | <!-- stats:begin:upstream_redact_100_median_ms_human -->4.54 ms<!-- stats:end:upstream_redact_100_median_ms_human --> | <!-- stats:begin:rust_redact_100_median_ms_human -->0.20 ms<!-- stats:end:rust_redact_100_median_ms_human --> | <!-- stats:begin:redact_speedup_x -->22.8<!-- stats:end:redact_speedup_x -->× faster |
| Execution speed &amp; footprint | Peak process RSS | <!-- stats:begin:upstream_peak_rss_kib_human -->27.1 MiB<!-- stats:end:upstream_peak_rss_kib_human --> | <!-- stats:begin:rust_peak_rss_kib_human -->15.0 MiB<!-- stats:end:rust_peak_rss_kib_human --> | -<!-- stats:begin:rss_reduction_pct -->44.6<!-- stats:end:rss_reduction_pct -->% RAM |
| Execution speed &amp; footprint | Tracked source size | <!-- stats:begin:upstream_tracked_bytes_human -->321.4 MiB<!-- stats:end:upstream_tracked_bytes_human --> | <!-- stats:begin:rust_tracked_bytes_human -->53.3 MiB<!-- stats:end:rust_tracked_bytes_human --> | -<!-- stats:begin:repo_size_reduction_pct -->83.4<!-- stats:end:repo_size_reduction_pct -->% |
| Security hardening | `#![forbid(unsafe_code)]` crates | <!-- stats:begin:upstream_forbid_unsafe_crates -->0<!-- stats:end:upstream_forbid_unsafe_crates --> | <!-- stats:begin:forbid_unsafe_crates_human -->17<!-- stats:end:forbid_unsafe_crates_human --> / <!-- stats:begin:crate_count_human -->17<!-- stats:end:crate_count_human --> | 100% safe Rust |
| Security hardening | Security-hardening commits added | `0` baseline | <!-- stats:begin:security_hardening_commits_human -->324<!-- stats:end:security_hardening_commits_human --> | +<!-- stats:begin:security_hardening_commits -->324<!-- stats:end:security_hardening_commits --> fixes |
| Security hardening | Security-focused automated tests | Not measured | <!-- stats:begin:security_tests_count_human -->2,617<!-- stats:end:security_tests_count_human --> of <!-- stats:begin:tests_listed_human -->8,740<!-- stats:end:tests_listed_human --> Rust tests | <!-- stats:begin:golden_cases_human -->2,018<!-- stats:end:golden_cases_human --> golden cases |
| Security hardening | Fail-closed CI security gates | Not measured | <!-- stats:begin:supply_chain_gate_names -->audit · deny · vet · gitleaks · CodeQL · Scorecard · zizmor · fuzz<!-- stats:end:supply_chain_gate_names --> | <!-- stats:begin:supply_chain_gates -->8<!-- stats:end:supply_chain_gates --> gates |

_Methodology and fairness rules: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md); raw generated data: [`docs/generated/stats.json`](docs/generated/stats.json); deterministic updater: [`scripts/gen-stats.sh`](scripts/gen-stats.sh)._

## Status at a glance

Every claim below is backed by a file in this repository; the claim-by-claim audit is
[`docs/AUDIT.md`](docs/AUDIT.md).

| Area | Current status |
|---|---|
| Upstream pin | [`SYNC_STATE`](SYNC_STATE) records the tracked upstream repository and merge-base (currently `NousResearch/hermes-agent@<!-- stats:begin:upstream_sha_short -->5436459f7695<!-- stats:end:upstream_sha_short -->`). |
| Parity | [`PARITY.md`](PARITY.md) tracks <!-- stats:begin:parity_total -->72<!-- stats:end:parity_total --> subsystem rows: <!-- stats:begin:parity_verified -->67<!-- stats:end:parity_verified --> `verified`, <!-- stats:begin:parity_ported -->0<!-- stats:end:parity_ported --> `ported`, <!-- stats:begin:parity_diverged -->3<!-- stats:end:parity_diverged --> `diverged`, <!-- stats:begin:parity_todo -->2<!-- stats:end:parity_todo --> `todo`. This is a bootstrap inventory - **not** a claim of complete behavioral equivalence or "100% parity". |
| Regression anchors | <!-- stats:begin:golden_families -->48<!-- stats:end:golden_families --> deterministic golden fixture families with <!-- stats:begin:golden_cases_human -->2,018<!-- stats:end:golden_cases_human --> cases under `tests/parity/`, provenance-checked by the `parity_provenance` suite. See [`tests/parity/README.md`](tests/parity/README.md) and [`docs/parity/README.md`](docs/parity/README.md). |
| Supply chain | `cargo audit` (one allowed unmaintained advisory: `RUSTSEC-2024-0449`), `cargo deny check`, and `cargo vet --locked` (`276` set-ratcheted exemptions plus `74` audited crates: 69 imported across 6 official registries plus 5 first-party crypto-core audits, enforced by `scripts/check-vet-ratchet.sh`) run in CI and in [`scripts/ci-local.sh`](scripts/ci-local.sh). |
| Release | Signing is **configured** in [`.github/workflows/release.yml`](.github/workflows/release.yml) (`cosign` bundles verified with `cosign verify-blob`, SLSA provenance, per-target CycloneDX SBOM, `SHA256SUMS`). No `v0.1.0` release tag has been published yet, so **published artifacts are `UNVERIFIED` until tagged and measured**. |
| Benchmarks | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) records the same-host Linux `x86_64` comparison of the Rust release binary at `54b5ea7527b` against the pinned upstream implementation. Reproducible release-artifact measurements remain `UNVERIFIED` until captured at a published release tag. |

## Architecture

The `hermes` CLI is the composition root for all **17 workspace crates** (`hermes` binary
+ 16 library crates). `hermes-tui` is decoupled from `hermes-agent` through the
`TuiDriver` trait (bridged by `AgentTuiDriver` in the binary); `hermes-gateway` exposes
HTTP/WebSocket/Webhook/ACP surfaces and serves the compiled React 19 Web Dashboard
(`web/dist`) with the `Content-Security-Policy` pinned in
`crates/hermes-gateway/src/server.rs:75` plus the other hardened security headers;
`hermes-gateway` consumes `hermes-platforms` (WhatsApp Cloud API, Microsoft Graph/Teams, and
the idempotent `DeliveryLedger`), preserving an acyclic DAG; and `hermes-core` anchors every
crate.

**1. Workspace Dependency DAG (17 Acyclic Crates + Web Dashboard)**

```mermaid
flowchart TB
    subgraph Entry["Entry"]
        WEB["web/ React 19 dashboard<br/>Vite 8 · Tailwind v4 · Biome · Vitest"]
        CLI["hermes binary<br/>clap 4.6 composition root"]
    end
    subgraph Ingress["Ingress"]
        TUI["hermes-tui<br/>ratatui 0.30 · 4 themes · NO_COLOR"]
        GATEWAY["hermes-gateway<br/>axum 0.8 · WS JSON-RPC · webhooks · ACP"]
        PLATFORMS["hermes-platforms<br/>23 mounted platforms: 4 built-in, 4 core, 15 native loops + DeliveryLedger"]
    end
    subgraph Runtime["Runtime"]
        AGENT["hermes-agent<br/>turn engine · compression · subagents"]
        CRON["hermes-cron<br/>bounded job runner"]
        ECOSYSTEM["hermes-ecosystem<br/>Skills Hub · OAuth · plugins · Kanban · evals"]
    end
    subgraph Backends["Backends"]
        TOOLS["hermes-tools<br/>native registry · SHA-256 pinned MCP clients"]
        BROWSER["hermes-browser<br/>SSRF-guarded CDP"]
        MEDIA["hermes-media<br/>TTS/STT · voice · image/video"]
        SANDBOX["hermes-sandbox<br/>code execution · Modal/Daytona/Vercel"]
        PROVIDERS["hermes-providers<br/>OpenAI-compatible · Anthropic caching · SSE"]
        SKILLS["hermes-skills<br/>catalog · learning curator"]
        TERMINAL["hermes-terminal<br/>Local · Docker · SSH · Kubernetes"]
    end
    subgraph Base["Base"]
        STORAGE["hermes-storage<br/>SQLite WAL · FTS5 · compaction"]
        SECURITY["hermes-security<br/>approvals · PathPolicy · SSRF · pairing · redaction"]
        CORE["hermes-core<br/>HermesHome · config · SecretScope · context · i18n"]
    end

    WEB -. "HTTP / WS JSON-RPC 2.0" .-> GATEWAY
    CLI --> TUI
    CLI --> GATEWAY
    CLI --> PLATFORMS
    CLI --> AGENT
    CLI --> CRON
    CLI --> ECOSYSTEM
    CLI --> TOOLS
    CLI --> BROWSER
    CLI --> MEDIA
    CLI --> SANDBOX
    CLI --> PROVIDERS
    CLI --> SKILLS
    CLI --> TERMINAL
    CLI --> STORAGE
    CLI --> SECURITY
    CLI --> CORE

    GATEWAY --> AGENT
    GATEWAY --> CRON
    GATEWAY --> PROVIDERS
    GATEWAY --> SKILLS
    GATEWAY --> STORAGE
    GATEWAY --> SECURITY
    GATEWAY --> CORE
    GATEWAY --> PLATFORMS
    GATEWAY -. "optional media-stt" .-> MEDIA
    PLATFORMS --> SECURITY
    PLATFORMS --> CORE
    TUI --> SECURITY
    TUI --> CORE
    AGENT --> TOOLS
    AGENT --> PROVIDERS
    AGENT --> SKILLS
    AGENT --> TERMINAL
    AGENT --> STORAGE
    AGENT --> SECURITY
    AGENT --> CORE
    CRON --> TERMINAL
    CRON --> STORAGE
    CRON --> SECURITY
    CRON --> CORE
    ECOSYSTEM --> TOOLS
    ECOSYSTEM --> SKILLS
    ECOSYSTEM --> STORAGE
    ECOSYSTEM --> SECURITY
    ECOSYSTEM --> CORE
    BROWSER --> TOOLS
    BROWSER --> SECURITY
    BROWSER --> CORE
    MEDIA --> TOOLS
    MEDIA --> SECURITY
    MEDIA --> CORE
    SANDBOX --> TOOLS
    SANDBOX --> TERMINAL
    SANDBOX --> SECURITY
    SANDBOX --> CORE
    TOOLS --> CRON
    TOOLS --> PROVIDERS
    TOOLS --> SKILLS
    TOOLS --> STORAGE
    TOOLS --> TERMINAL
    TOOLS --> SECURITY
    TOOLS --> CORE
    PROVIDERS --> SECURITY
    PROVIDERS --> CORE
    SKILLS --> SECURITY
    SKILLS --> CORE
    TERMINAL --> SECURITY
    TERMINAL --> CORE
    STORAGE --> CORE
    SECURITY --> CORE

    classDef surface fill:#6D28D9,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef root fill:#7C3AED,stroke:#F5F3FF,stroke-width:2px,color:#FFFFFF;
    classDef edge fill:#5B21B6,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef engine fill:#4C1D95,stroke:#DDD6FE,stroke-width:2px,color:#FFFFFF;
    classDef cap fill:#3B0764,stroke:#C4B5FD,stroke-width:1.5px,color:#F5F3FF;
    classDef infra fill:#2E1065,stroke:#A78BFA,stroke-width:2px,color:#EDE9FE;
    classDef foundation fill:#1E1B4B,stroke:#8B5CF6,stroke-width:2px,color:#EDE9FE;
    class WEB,TUI surface
    class CLI root
    class GATEWAY,PLATFORMS edge
    class AGENT,CRON,ECOSYSTEM engine
    class TOOLS,BROWSER,MEDIA,SANDBOX,PROVIDERS,SKILLS,TERMINAL cap
    class STORAGE infra
    class SECURITY,CORE foundation
    style Entry fill:#130B24,stroke:#7C3AED,stroke-width:2px,color:#EDE9FE
    style Ingress fill:#1B1033,stroke:#6D28D9,stroke-width:2px,color:#EDE9FE
    style Runtime fill:#221041,stroke:#5B21B6,stroke-width:2px,color:#EDE9FE
    style Backends fill:#2A1450,stroke:#4C1D95,stroke-width:2px,color:#EDE9FE
    style Base fill:#1E1B4B,stroke:#8B5CF6,stroke-width:2px,color:#EDE9FE
```

**2. Request & Security Boundary Flow**

```mermaid
flowchart LR
    CLIENT["Client<br/>CLI · TUI · React dashboard"]
    EDGE["HTTP Edge & Auth<br/>axum · bearer · HMAC-SHA256 · size limits"]
    TURN["AIAgent Turn Engine<br/>byte-stable prompt · strict alternation"]
    GATE["LLM / Policy Gate<br/>providers · PathPolicy · SSRF · approvals"]
    TOOLS["Tools / MCP / Sandboxes<br/>SHA-256 pinned · confined"]
    STORE["SQLite WAL + FTS5<br/>sessions · memory · audit"]

    CLIENT --> EDGE
    EDGE --> TURN
    TURN --> GATE
    GATE --> TOOLS
    GATE --> STORE
    TOOLS --> STORE

    classDef surface fill:#6D28D9,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef root fill:#7C3AED,stroke:#F5F3FF,stroke-width:2px,color:#FFFFFF;
    classDef edge fill:#5B21B6,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef engine fill:#4C1D95,stroke:#DDD6FE,stroke-width:2px,color:#FFFFFF;
    classDef cap fill:#3B0764,stroke:#C4B5FD,stroke-width:1.5px,color:#F5F3FF;
    classDef infra fill:#2E1065,stroke:#A78BFA,stroke-width:2px,color:#EDE9FE;
    classDef foundation fill:#1E1B4B,stroke:#8B5CF6,stroke-width:2px,color:#EDE9FE;
    class CLIENT root
    class EDGE edge
    class TURN,GATE engine
    class TOOLS cap
    class STORE infra
```

## Feature matrix

| Capability area | Components | Highlights |
|---|---|---|
| **Native tools** | `read_file`, `write_file`, `patch_file`, `search_files`, `terminal`, `process_manage`, `web_fetch`, `web_search`, `todo`, `memory`, `session_search`, `skills`, `skill_view`, `cronjob`, `clarify`, `delegate_task`, `browser`, `browser_exec`, `computer_use`, `speak`, `transcribe`, `image_generation`, `video_generation`, `code_execution`, `kanban` - the set `hermes tools list` prints | Per-toolset enable/disable filtering; `PathPolicy` confinement; fail-closed SSRF; redacted outputs; whole-skill loading without premature previews. |
| **7 terminal & cloud sandbox backends** | `Local`, `Docker`, `SSH`, `Kubernetes`, `Modal`, `Daytona`, `Vercel Sandbox` | Clean env filtering (`LD_PRELOAD`/`PATH` hygiene); hard timeouts; bounded head-and-tail capture; DNS-pinned cloud APIs. |
| **Chat platforms** | 23 mounted gateway webhook routes - 4 built-in adapters (`telegram`, `slack`, `discord`, `webhook`), 4 core routed `hermes-platforms` routes (`whatsapp`, `msgraph`, `matrix`, `mattermost`), and 15 relay routes for platforms that also run supervised native gateway loops (`dingtalk`, `feishu`, `wecom`, `sms`, `email`, `irc`, `simplex`, `signal`, `google_chat`, `line`, `bluebubbles`, `ntfy`, `weixin`, `qq`, `home_assistant`) with **0 relay-only routes** - plus 19 pure-Rust `PlatformAdapter` implementations in `crates/hermes-platforms` | Constant-time HMAC/token verification; native-loop callbacks on `POST /native/webhooks/{platform}` verify each vendor's own signature and reject replays; Signal SSE `Last-Event-ID` cursor resume, Google Chat RS256 service-account JWT OAuth2, Email TLS IMAP/SMTP with DMARC (`Authentication-Results`) verification, and Feishu/WeCom AES-256-CBC callback decryption; `GET /webhooks/whatsapp` challenge; `POST /webhooks/msgraph?validationToken=...`; per-platform `PairingGate`; bounded `DeliveryLedger`; `email` fails closed (`403`) unless `EMAIL_TRUST_FROM_HEADER=true`; `home_assistant` uses shared `group` classification with per-entity sessions. Only Telegram is verified against its live vendor service; Discord Gateway WS, Matrix `/sync`, Mattermost WS, and Weixin iLink remain tracked follow-up work (see [Platform status](#platform-status-mounted-routes-vs-native-vendor-transports)). |
| **Network & editor protocols** | OpenAI `/v1/chat/completions` (SSE), WebSocket JSON-RPC 2.0 (`/ws`, `/api/ws` - **73** live methods), stdio ACP, **MCP clients (HTTP & stdio - client-only, no MCP server)** | Constant-time bearer auth; race-free pre-booked cancellation; SHA-256 MCP descriptor rug-pull pinning. See [MCP scope](#mcp-scope-client-only). |
| **Ecosystem & developer workflows** | OAuth 2.0 PKCE/Device (`hermes auth`), Remote Skills Hub (`hermes skills hub`), Local Plugins (`hermes plugins`), Kanban (`hermes kanban`), Git Worktrees (`hermes worktree`), Evals (`hermes eval`), Self-Update Guard (`hermes update`) | Static 14+-rule skill security scanner; capability-guarded plugin lockfile; strict SemVer downgrade blocking; argv-only Git worktrees; bounded-concurrency JSONL evals. |
| **Browser, media & voice** | CDP WebSocket client, Vault Preview Redactor, OpenAI/ElevenLabs/Command TTS, Whisper/Command STT, VAD & Wake-Word Controller, OpenAI/FAL Image & Video Gen | Session-scoped browser tabs; `about:blank` + public-HTTP(S) URL policy; sentence-aware TTS streaming chunks; bounded audio/media downloads. |
| **Dual UIs** | Ratatui 0.30 TUI (`hermes`) + React 19 Web Dashboard (`web/`, `hermes web serve`) | Shared Dark / Light / HC-Dark / HC-Light semantic palettes; `NO_COLOR` TUI mode; `Content-Security-Policy: default-src 'self'; connect-src 'self'; style-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'` plus `X-Frame-Options: DENY`, `nosniff`, and `no-referrer` on Web assets. |

## Workspace crate map

The **17-crate acyclic workspace** consists of the `hermes` binary, 16 library crates, and
the companion `web/` React 19 dashboard. Every first-party workspace crate compiles under
`#![forbid(unsafe_code)]`, `missing_docs`, `unwrap_used`/`expect_used` guards, and
`clippy::pedantic` with `-D warnings` in CI.

| Module | Purpose | Key guarantees |
|---|---|---|
| **`hermes`** | Unified `clap 4.6` binary wiring all 16 library crates, the native tool registry, 7 terminal/sandbox backends, TUI, gateway, ACP, and ecosystem CLIs. | Composition root; `AgentTuiDriver` bridges `AIAgent` and `TuiDriver`; secret-redacted output and error reporting. |
| **`hermes-core`** | Multi-profile `HermesHome`, YAML config, canonical domain types, `SOUL.md`/`AGENTS.md` context, and i18n. | Profile-scoped paths; `Zeroizing` `SecretScope`; deterministic context assembly; zero unsafe code. |
| **`hermes-security`** | 4-mode approval engine, fail-closed `PathPolicy`, IPv4/IPv6 SSRF validation, HMAC-SHA256 pairing, and secret redactor. | Deny-by-default boundaries; constant-time comparisons; secrets zeroized and redacted before persistence. |
| **`hermes-storage`** | SQLite-backed sessions, transcripts, memory, FTS5 search, and cron state. | SQLite WAL journaling; FTS5 search; transactional compaction with audit log; atomic `VACUUM INTO` backups (`0600`); `PRAGMA application_id` ownership guard (see [Database isolation](#database-isolation-never-touch-an-upstream-statedb)). |
| **`hermes-providers`** | OpenAI-compatible and Anthropic model clients, model catalog, credential pool, and router. | SSE streaming; Anthropic `cache_control: ephemeral`; credential rotation with cooldown; fragmented tool-call assembly. |
| **`hermes-skills`** | `agentskills.io` YAML frontmatter parser/renderer, multi-root catalog discovery, and learning curator. | Symlink-refusing installs; SHA-256 content addressing; `/<skill>` user-message injection preserving prompt cache. |
| **`hermes-terminal`** | Local execution plus hardened Docker, SSH, and Kubernetes backend adapters and background process registry. | Bounded output; timeout process termination; clean env filtering; broadcast completion events. |
| **`hermes-tools`** | The native tool registry and SHA-256 pinned MCP HTTP/stdio **clients**. | SHA-256 descriptor pinning with mid-session rug-pull rejection; path confinement; default-deny private-IP SSRF checks. |
| **`hermes-browser`** | Async Chrome DevTools Protocol client, session tab manager, SSRF URL policy, `BrowserTool`, and `ComputerUseTool`. | Viewport-bounded coordinates; scheme/domain allow/deny policy; vault preview redaction; 4 MiB CDP frame cap. |
| **`hermes-media`** | TTS/STT providers, energy VAD, wake-word matcher, `VoiceModeController`, and the `speak`, `transcribe`, `image_generation`, and `video_generation` tools. | Magic-byte container sniffing; SSRF-guarded endpoints with redirects disabled; argv-only local CLI transports. |
| **`hermes-sandbox`** | Multi-language `CodeExecutionKernel` / `CodeExecutionTool` and `ModalTerminal`, `DaytonaTerminal`, `VercelSandboxTerminal`. | Ephemeral confined session dirs; stripped loader/PATH env; hard kill-on-timeout; DNS-pinned cloud sandbox APIs. |
| **`hermes-ecosystem`** | Remote Skills Hub + scanner, OAuth PKCE/Device flow, plugin manager, `KanbanStore`/`KanbanTool`, Git worktrees, eval runner, update checker, and the read-only home importer. | 14+-rule static security scanner; symlink-refusing `0600` atomic persistence; strict SemVer downgrade guard; dry-run-by-default imports. |
| **`hermes-agent`** | Prompt-stable turn engine, context compression, depth-capped subagent delegation, and redacted trajectory persistence. | Byte-stable index-0 system prompt; strict role alternation; single tools-disabled grace turn; deterministic compression fallback. |
| **`hermes-cron`** | Persistent job runner with standard 5-field cron, `@macro`, interval, and natural-language schedule parsing. | `Semaphore`-bounded concurrency; explicit `MissedRunPolicy`; redacted run summaries; graceful watch shutdown. |
| **`hermes-gateway`** | `axum 0.8` OpenAI-compatible API, WebSocket JSON-RPC (`/ws`, `/api/ws`), 23 mounted platform webhook routes (4 built-in, 4 core routed `hermes-platforms`, 15 with supervised native loops, 0 relay-only), hardened SPA static serving, and stdio ACP. | Constant-time bearer & HMAC-SHA256 verification; the `DASHBOARD_CSP` policy defined at `crates/hermes-gateway/src/server.rs:75` and applied by `router_from_runtime` at `crates/hermes-gateway/src/server.rs:4654-4658` to the dashboard SPA fallback (`web/dist` static assets plus the `index.html` fallback), with the other hardened security headers on the API, WebSocket, webhook, and dashboard routes; race-free cancellation. |
| **`hermes-platforms`** | WhatsApp Cloud API (`v21.0`) adapter, Microsoft Graph/Teams adapter, bounded `DeliveryLedger`, polyglot-rejecting media sniffer, and 19 pure-Rust `PlatformAdapter` implementations in total. | Layered above `hermes-gateway` (acyclic); DNS-pinned clients with redirects disabled; constant-time webhook/clientState checks. |
| **`hermes-tui`** | Ratatui terminal interface with Markdown rendering, streaming caret, tool cards, and modals. | `ratatui 0.30`; four semantic themes plus `NO_COLOR`; panic-safe `TerminalGuard`; `TestBackend` snapshot coverage. |
| **`web/`** | React 19 Web Dashboard (`@hermes/web`) built with Vite 8, Tailwind v4, Biome, and Vitest. | Live WebSocket JSON-RPC client; chat/sessions/tools/approvals/Kanban/telemetry views; WCAG AA theme parity and axe-core tests. |

## TUI & Web Dashboard

Running `hermes` without arguments opens the interactive terminal interface; running
`hermes web serve` launches the gateway with the compiled React 19 Web Dashboard
(`web/dist`). Both surfaces share a semantic palette across four themes, while `NO_COLOR`
strips TUI color without losing visual hierarchy.

| Theme | Canvas | Accent | Behavior |
|---|---|---|---|
| Dark | `#0D0A12` | `#8B5CF6` | Default dark palette. |
| Light | `#FAFAFB` | `#6D28D9` | Paper-toned light canvas with deep violet accent. |
| High-Contrast Dark | `#000000` | `#C4B5FD` | Pure black canvas with high-visibility violet accent. |
| High-Contrast Light | `#FFFFFF` | `#4C1D95` | Pure white canvas with high-contrast violet accent. |
| `NO_COLOR` | Reset | Reset | Suppresses all terminal colors; bold, reverse video, and text markers preserve structure. |

| Key | Action |
|---|---|
| `Ctrl+K` | Open the command palette. |
| `F4` | Cycle between Dark, Light, High-Contrast Dark, and High-Contrast Light. |
| `Ctrl+T` / `F3` | Toggle expanded model thinking/reasoning blocks. |
| `Ctrl+B` / `F2` | Toggle the context sidebar (sessions, tokens, subagents). |
| `Ctrl+S` | Open the session picker modal. |
| `Ctrl+N` | Start a new session. |
| `F1` | Open keyboard shortcut help. |
| `Esc` | Cancel an active turn or dismiss the active overlay. |

## Build, verify, and container

Hermes requires Rust `1.100+` (Edition 2024; the repository pins `1.100.1` via
`rust-toolchain.toml`). Building the optional React 19 Web Dashboard requires Node.js
`20.19+` (the floor declared by `web/package.json` `engines`; CI and the container build
use Node 26).

### Build and verify

```bash
cargo build --release --locked --bin hermes  # release binary from the committed Cargo.lock
make check                                  # fmt-check + clippy (-D warnings) + workspace tests
./scripts/ci-local.sh                      # core Rust workspace gates + supply-chain checks
                                           # (cargo audit / cargo deny check / cargo vet
                                           # --locked) when installed; --skip-supply-chain opts out
make web-install    # npm ci inside web/
make web-build      # Compile React 19 dashboard into web/dist
make check-all      # Full Rust + Web (Biome lint, tsc, Vitest, Vite build) verification
```

`./scripts/ci-local.sh` runs the core Rust workspace gates (`cargo fmt --all --check`,
`cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo doc` with warnings
denied, and the workspace tests) and the repository hygiene scripts, plus `cargo audit`,
`cargo deny check`, and `cargo vet --locked` when installed, unless `--skip-supply-chain` is
passed. [`.github/workflows/rust-workspace.yml`](.github/workflows/rust-workspace.yml)
additionally runs the release binary build and the workspace tests on macOS and Windows,
installs the pinned `cargo-audit`, `cargo-deny`, and `cargo-vet` archives, and runs the
`web/` checks; locally, `make check-all` covers Rust and Web. The recorded clean-baseline
gate results (formatting, clippy with zero warnings, workspace tests, provenance,
`cargo audit`, `cargo deny check`, `cargo vet --locked`) are in
[`docs/AUDIT.md`](docs/AUDIT.md).

### Hardened container

`Containerfile` runs a three-stage hardened build (`rust:1.100.1-slim-trixie` +
`node:26.13.1-trixie` -> `debian:trixie-20261104-slim`, each stage pinned by `sha256`
digest) whose Debian slim runtime executes as non-root UID/GID `65532:65532`, with the
compiled Web Dashboard pre-installed at `/usr/share/hermes/web`.

```bash
podman build --file Containerfile --tag hermes:latest .
# or with Docker:
docker build --file Containerfile --tag hermes:latest .
```

Default entrypoint is `/usr/local/bin/hermes` with command
`gateway serve --bind 0.0.0.0 --port 8642` (auto-serving `/usr/share/hermes/web` via
`HERMES_WEB_DIST_DIR`). Startup fails closed on this non-loopback bind unless
`HERMES_GATEWAY_BEARER_TOKEN` (or its `_FILE` variant) is set.

### Common commands

```bash
# Initialize and diagnose the active profile
hermes setup
hermes doctor

# Launch the interactive TUI or run a single headless turn
hermes
hermes -p "Summarize failing tests and propose the smallest fix"

# Run protocol servers and the React 19 Web Dashboard
hermes gateway serve --bind 127.0.0.1 --port 8642
hermes gateway platforms
hermes web status
hermes web serve --bind 127.0.0.1 --port 8642 --dist-dir web/dist
hermes acp

# Manage models, tools, config, sessions, skills, memory, cron, and themes
hermes model list
hermes tools list
hermes config show
hermes sessions list
hermes skills list
hermes skills hub audit ./skills/my-skill
hermes memory list
hermes cron preview "weekdays at 08:00" --count 3
hermes theme list
hermes theme preview

# Ecosystem & voice workflows
hermes kanban create "Ship release" --priority high
hermes kanban list
hermes plugins list
hermes worktree list
hermes eval inspect suite.jsonl
hermes auth status
hermes voice status
hermes voice chunk "First sentence. Second sentence." --max-chars 64
hermes update check
hermes version
```

## Security & reliability invariants

- **Memory safety.** All 17 first-party workspace crates enforce
  `#![forbid(unsafe_code)]`, `clippy::pedantic`, and `unwrap_used`/`expect_used` denial
  in production code via the workspace lint configuration.
- **Secret zeroization and redaction.** `SecretScope`, OAuth token sets, platform
  configs, and gateway credentials wrap secrets in `Zeroizing`; `Redactor` scrubs known
  secrets and token patterns from logs, tool outputs, CLI errors, voice transcripts, and
  persisted trajectories.
- **Prompt-cache immutability.** Index-0 system prompts remain byte-stable across turns,
  slash-skill injections, and context compression; Anthropic requests emit
  `cache_control: ephemeral` without mutating prior message bytes.
- **Strict role alternation.** Transcript persistence, compression boundaries, steering
  injections, and subagent failure paths maintain valid provider message alternation and
  the pairing of tool results with their tool calls.
- **Fail-closed path and SSRF boundaries.** `PathPolicy` canonicalizes and confines
  workspace reads/writes (rejecting symlink escapes); `SsrfPolicy` blocks loopback,
  RFC 1918, link-local/IMDS, Teredo, 6to4, and IPv4-mapped IPv6 targets with HTTP
  redirects disabled and DNS address pinning.
- **Hardened Web Dashboard & webhook endpoints.** Dashboard static/SPA responses enforce
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, and the `DASHBOARD_CSP` `Content-Security-Policy` defined
  in `crates/hermes-gateway/src/server.rs:75` (applied by `router_from_runtime` at
  `crates/hermes-gateway/src/server.rs:4654-4658`); WhatsApp `hub.challenge` and MS Graph
  `validationToken` echoes are length-bounded (`<= 512` chars) and reject control and
  HTML-significant characters.
- **SHA-256 MCP & supply-chain pinning.** MCP tool descriptors, installed plugins
  (`plugins.lock.json`), Skills Hub packages (`skills.lock.json`), and staged self-updates
  are SHA-256 verified in constant time with strict SemVer downgrade blocking.
- **Supply-chain gates.** `cargo audit` (one allowed unmaintained warning:
  `RUSTSEC-2024-0449`, `unsafe-libyaml 0.2.11`), `cargo deny check` (with `openssl`/
  `openssl-sys` banned), and `cargo vet --locked` (`276` set-ratcheted exemptions in
  `supply-chain/vet-exemption-baseline.txt` plus `74` audited crates: 69 imported
  across 6 official `cargo-vet` registries (`mozilla`, `google`, `isrg`,
  `bytecode-alliance`, `embark-studios`, `zcash`) and first-party audits for
  `crypto-common 0.1.7`, `digest 0.10.7`, `secrecy 0.10.3`, `zeroize 1.9.2`, and
  `zeroize_derive 1.5.0`; enforced by `scripts/check-vet-ratchet.sh`) run in CI
  and locally. The release SBOM gate additionally enforces **zero banned
  telemetry SDKs** and **zero Python/Node.js runtime dependencies** on the shipped
  binary's resolved runtime dependency SBOM (see
  [`benchmarks/verify_sbom_guarantees.sh`](benchmarks/verify_sbom_guarantees.sh)).
- **Non-root hardened runtime.** Release container images execute as `65532:65532` on a
  digest-pinned Debian slim runtime whose only added package is `ca-certificates`.

### Database isolation: never touch an upstream `state.db`

The default profile root is `~/.hermes` (override with `HERMES_HOME`) - the same path
convention as the upstream Python project, so an existing upstream installation may be
present on the same machine. Two fail-closed mechanisms keep that installation safe:

- **`PRAGMA application_id` ownership guard.** This port stamps its SQLite databases with
  the application id `0x48524D53` and checks it before any DDL or migration; a database
  owned by another application (for example, an upstream Python `state.db`) is refused
  with a hard error instead of being migrated or rewritten in place. Legacy
  pre-`application_id` databases are accepted only when every user table matches this
  port's known schema.
- **Read-only `import --from hermes`.** `hermes import --from hermes <SOURCE_DIR>` is
  dry-run by default and strictly read-only on the source home: it plans (or, with
  `--apply`, atomically writes) copies **into this port's profile**, never into the
  upstream home, and refuses detected secrets unless `--redact-secrets` opts in. The same
  command imports from other supported external homes; see `hermes import --help`.

Combined, these mean pointing this port at a shared `~/.hermes` cannot corrupt an
existing upstream `~/.hermes/state.db`: the store refuses foreign databases and the
importer never writes to the source.

## Honest scope

### MCP scope: client-only

This workspace implements **MCP clients only**. `hermes-tools` ships an HTTP client and a
stdio client whose tool descriptors are SHA-256 pinned and re-verified on every call
(rejecting mid-session descriptor rug-pulls). The `hermes mcp` CLI and the dashboard APIs
only list and manage **configured client servers**. There is **no MCP server**, no
gateway `/mcp` route, and no MCP Registry `server.json` (not applicable). This direction
was verified during the repository audit ([`docs/AUDIT.md`](docs/AUDIT.md)).

### Python scope: zero Python runtime, 159 files total

The shipped binary is pure Rust with zero Python (and zero Node.js) runtime dependencies -
a fail-closed release gate checks the shipped binary's SBOM for exactly this. The
repository's 159 Python files are bundled skill assets under [`skills/`](skills) (52
files) and [`optional-skills/`](optional-skills) (107 files), mirrored verbatim from
upstream. Bundled skills that call Python need an interpreter that the release image does
not ship. There are **0 Python files outside those skill trees**.

Release SBOM generation and archive packaging use the Rust helpers in [`xtask/`](xtask):

```bash
cargo run --manifest-path xtask/Cargo.toml --locked -- sbom --help
cargo run --manifest-path xtask/Cargo.toml --locked -- package --help
```

These build-time helpers never ship in the release binary and are excluded from the
runtime SBOM supply-chain claims.

### Platform status: mounted routes vs native vendor transports

Do not read "23 platform adapters" as "23 native vendor-protocol platforms" or as parity
with hosted services. The precise status:

- `crates/hermes-platforms` provides **19 pure-Rust `PlatformAdapter` implementations**
  (WhatsApp Cloud API, Microsoft Graph/Teams, Signal, Google Chat, LINE, BlueBubbles,
  SMS, Email, IRC, SimpleX, DingTalk, Feishu, WeCom, Weixin, QQ Bot, Home Assistant,
  Matrix, Mattermost, and ntfy), each carrying **library-level regression coverage**
  (crate-local tests plus shared hardened primitives: DNS-pinned redirect-disabled
  clients, constant-time auth, `PairingGate`).
- `crates/hermes-gateway` adds 4 built-in adapters (Telegram, Discord, Slack, generic
  signed webhook) - **23 workspace adapters in total**.
- **The gateway mounts all 23 platform webhook routes** in
  `crates/hermes-gateway/src/server.rs`:
  - **4 built-in routes:** `POST /webhooks/{telegram,discord,slack,webhook}`; the binary
    also supervises the Telegram `getUpdates` long-poller and the Slack Socket Mode
    runner.
  - **4 core routed `hermes-platforms` routes:** `GET`+`POST /webhooks/whatsapp`,
    `POST /webhooks/msgraph`, `POST /webhooks/matrix`, and `POST /webhooks/mattermost`.
  - **15 relay routes for platforms that also run supervised native loops:**
    `POST /webhooks/{signal,google_chat,line,bluebubbles,ntfy,dingtalk,feishu,wecom,weixin,qq,sms,email,irc,simplex,home_assistant}`,
    each dispatched through its `hermes_platforms` parser with live TCP E2E coverage in
    `crates/hermes-gateway/tests/platform_webhooks.rs`. Relay ingress accepts bearer or
    Hermes HMAC signatures; `email` fails closed with HTTP `403` unless
    `EMAIL_TRUST_FROM_HEADER=true` is explicitly opted in, and `home_assistant`
    classifies every event as a shared `group` chat keyed per entity with isolated
    per-entity sessions. `hermes gateway platforms` reports configuration status for
    WhatsApp, MS Graph, ntfy, Matrix, and Mattermost. There are **0 relay-only routes**.
- **15 platforms also run supervised native gateway loops** (registry tier
  `native_gateway_loop`), mounted by `crates/hermes-gateway/src/native_loops.rs` only
  when their keys are configured:
  - DingTalk, Feishu, WeCom, SMS (Twilio), Email, Google Chat, LINE, BlueBubbles, ntfy,
    Weixin, QQ, and Home Assistant accept vendor-signed or bearer-authenticated
    callbacks on `POST /native/webhooks/{platform}` (DingTalk HMAC-SHA256, Feishu
    `X-Lark-Signature` plus the URL challenge with AES-256-CBC encrypted event bodies,
    WeCom `msg_signature` over plaintext JSON or AES-encrypted XML envelopes, Twilio
    form HMAC-SHA1, email gateway bearer token, Google Chat constant-time bearer with
    direct-message re-classification, LINE `X-Line-Signature`, BlueBubbles password,
    ntfy bearer, Weixin `msg_signature` over AES-256-CBC encrypted XML, and QQ
    RFC 8032 Ed25519 over the raw body plus challenge signing) and reply through the
    vendor REST APIs.
  - Signal runs a supervised SSE `/v1/events` polling loop against signal-cli with
    frame-atomic `Last-Event-ID` cursor resume, permit-first replay handling, and
    conflict rejection against `SIGNAL_WEBHOOK_TOKEN`; Google Chat can authenticate
    outbound REST calls with RS256 PKCS#8 service-account JWT OAuth2 (Google origin
    pinning and a single-flight token cache) alongside its static bearer mode.
  - Email also gains a pure-Rust TLS IMAP4rev1 plus SMTP mailbox loop that verifies the
    topmost RFC 8601 `Authentication-Results` field (`dmarc=pass` with the exact
    `authserv-id` and a matching `header.from`) or requires the explicit
    isolated-mailbox opt-in, tracks deferred `\Seen` flags and skipped UIDs scoped by
    `UIDVALIDITY`, and refuses to mount together with the HTTP email mode.
  - IRC keeps a registered TLS client socket (plaintext only to a literal loopback
    bouncer; optional server password and IRCv3 SASL PLAIN) and SimpleX keeps a
    loopback WebSocket to the SimpleX CLI; both answer on the same connection.
  - Every message passes gateway pairing, `allow_from`, and turn controls. A partially
    configured or invalid loop fails gateway startup closed, naming the missing keys
    but never their values, and every loop stops on the gateway shutdown signal.
    `GET /api/platforms` reports mounted loops with `native_loop_active`. Deterministic
    loopback TCP/HTTP/SSE/IMAP/SMTP/WS E2E coverage lives in
    `crates/hermes-gateway/tests/native_loops.rs` (54 passing tests); only Telegram has
    been verified against its live vendor service.
- **Native vendor handshakes and streaming transports remain tracked follow-up work**
  rather than claimed native parity for the other platforms: Discord Gateway WebSocket,
  Matrix `/sync`, Mattermost WebSocket, and Weixin iLink. Row-by-row
  status is in [`PARITY.md`](PARITY.md).

### Release & benchmark status

Release signing and verification are **configured** in
[`.github/workflows/release.yml`](.github/workflows/release.yml) for four targets
(`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`,
`x86_64-pc-windows-msvc`): deterministic per-target CycloneDX 1.5 SBOMs gated by the
telemetry/Python/Node policy check, `SHA256SUMS-<target>`, keyless Sigstore `cosign`
bundles for every archive/SBOM/checksums artifact re-verified with
`cosign verify-blob` in a separate fail-closed job, SLSA provenance attestations, a
fail-closed tag/version binding preflight, and immutable GitHub Release creation
(`workflow_dispatch` runs are dry-runs; only a pushed `v*.*.*` tag publishes).

Honest status: **no `v0.1.0` release tag has been pushed yet, so published artifacts and
installers are `UNVERIFIED` until tagged and independently verified.** There is no
crates.io, Homebrew, or GHCR distribution today (all packages set `publish = false`).
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) defines the measurement methodology and records results
taken at specific commits; reproducible `v0.1.0` benchmark measurements are `UNVERIFIED`
until taken at a tagged release.

## What is not implemented

- The WebSocket JSON-RPC dispatcher serves all **73** live WebSocket JSON-RPC methods
  from the contract table in `tests/parity/gateway_ws_rpc_contract.json` (implemented in
  `crates/hermes-gateway/src/ws_rpc.rs` and asserted against the live dispatcher by
  `crates/hermes-gateway/tests/parity_golden_gateway_ws_rpc.rs`); hosted billing,
  telemetry, and raw shell/CLI execution surfaces are deliberately excluded. Native
  vendor platform handshakes and streaming transports remain tracked follow-up work.
- The React web dashboard is a different application from upstream's; there is no
  hosted-portal or Electron desktop counterpart.
- `config.yaml` compatibility is partial; not every upstream key has a counterpart here.
- Bundled skills that call Python need an interpreter the release image does not ship.
- The upstream Python `pm/` virtual-environment manager and hosted-portal/free-tier
  experiments are tracked as `todo` rows in [`PARITY.md`](PARITY.md), not implemented.

## Documentation map

| Document | Purpose |
|---|---|
| [`PARITY.md`](PARITY.md) | Upstream parity matrix with recorded evidence. |
| [`docs/parity/README.md`](docs/parity/README.md) | How parity is tracked: statuses, golden fixtures, the ledger formula. |
| [`UPSTREAM.md`](UPSTREAM.md) / [`UPSTREAM_CHANGELOG.md`](UPSTREAM_CHANGELOG.md) / [`SYNC_STATE`](SYNC_STATE) | Upstream relationship, disposition log, and the pinned merge-base. |
| [`SECURITY.md`](SECURITY.md) | Rust workspace security policy, trust boundaries, artifact verification commands, and private vulnerability reporting. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Build, verification, and pull request workflow. |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Benchmark methodology, reproduction commands, and recorded results. |
| [`docs/AUDIT.md`](docs/AUDIT.md) | Claim-by-claim truth audit of this repository. |
| [`docs/LAUNCH_PLAN.md`](docs/LAUNCH_PLAN.md) | Prioritized launch checklist. |
| [`docs/OWNER_ACTIONS.md`](docs/OWNER_ACTIONS.md) | Owner-only approvals register for naming, contacts, and release batches. |
| [`docs/llms.txt`](docs/llms.txt) | Machine-readable repository map for developer tools. |
| [`VERSIONING.md`](VERSIONING.md) / [`MAINTAINERS.md`](MAINTAINERS.md) | Versioning policy and maintainer roles. |

## License

MIT - Copyright (c) 2026 Madronis for the Rust rewrite (`src/`, `crates/`, `xtask/`,
`tests/`, `fuzz/`), web dashboard (`web/`), packaging, and documentation. Mirrored
upstream asset trees (`skills/`, `optional-skills/`, `locales/`) retain their
upstream MIT copyright notices; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE),
[`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md), and [`UPSTREAM.md`](UPSTREAM.md).
This project is an independent, unofficial Rust port and is not affiliated with or
endorsed by Nous Research.
