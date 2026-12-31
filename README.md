<h1 align="center">Mad Hermes</h1>

<p align="center">
  <strong>Independent pure-Rust port of <a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a> by Madronis</strong>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/site/src/quickstart.md">Docs</a> ·
  <a href="#why-rust-verified-comparison-with-upstream">Comparison</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="PARITY.md">Parity</a> ·
  <a href="#security">Security</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center">
  <a href="https://github.com/madronis/mad-hermes/actions/workflows/rust-workspace.yml"><img src="https://github.com/madronis/mad-hermes/actions/workflows/rust-workspace.yml/badge.svg?branch=main" alt="Rust workspace"></a>
  <a href="https://github.com/madronis/mad-hermes/actions/workflows/zizmor.yml"><img src="https://github.com/madronis/mad-hermes/actions/workflows/zizmor.yml/badge.svg?branch=main" alt="Workflow security"></a>
  <a href="https://github.com/madronis/mad-hermes/actions/workflows/scorecard.yml"><img src="https://github.com/madronis/mad-hermes/actions/workflows/scorecard.yml/badge.svg?branch=main" alt="Scorecard"></a>
  <a href="https://github.com/madronis/mad-hermes/actions/workflows/codeql.yml"><img src="https://github.com/madronis/mad-hermes/actions/workflows/codeql.yml/badge.svg?branch=main" alt="CodeQL"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.100.1%20%2F%20Edition%202024-4C1D95?style=flat-square&logo=rust&logoColor=white" alt="Rust 1.100.1 / Edition 2024">
  <img src="https://img.shields.io/badge/Unsafe%20Code-forbidden-6D28D9?style=flat-square" alt="Unsafe Code: forbidden">
  <img src="https://img.shields.io/badge/Workspace-17%20Acyclic%20Crates-6D28D9?style=flat-square" alt="17 Acyclic Crates">
  <img src="https://img.shields.io/badge/Runtime%20Python-0%20files-3B0764?style=flat-square" alt="Runtime Python: 0 files">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20--%20Madronis-5B21B6?style=flat-square" alt="License: MIT -- Madronis"></a>
  <a href="https://ko-fi.com/madronis"><img src="https://img.shields.io/badge/Support-Ko--fi-6D28D9?style=flat-square&logo=kofi&logoColor=white" alt="Support on Ko-fi"></a>
</p>

Mad Hermes remembers your preferences, searches past conversations via SQLite FTS5, and turns complex tasks into reusable [`agentskills.io`](https://agentskills.io) skills. It runs as a single pure-Rust binary across your terminal, a built-in React 19 Web Dashboard, and 23 messaging gateway routes - with explicit approvals, path confinement, and fail-closed SSRF protection on every tool call.

> **Independent Rust port by Madronis** under the [MIT License](LICENSE) (`Copyright (c) 2026 Madronis` for the Rust rewrite, web dashboard, tests, and tooling; preserved upstream MIT notices in [`NOTICE`](NOTICE) and [`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md); upstream tracking in [`UPSTREAM.md`](UPSTREAM.md)). This project is unofficial and is not affiliated with or endorsed by Nous Research.

<details>
<summary><strong>What can Mad Hermes do?</strong></summary>

Use any model you want - OpenAI, Anthropic, OpenRouter, Nous, DeepSeek, Groq, Together, LM Studio, or any OpenAI-compatible endpoint (`provider: compatible`). Switch anytime with `hermes model set <model>` or `/model` - no code changes, no lock-in.

<table>
<tr><td><b>A real terminal &amp; web interface</b></td><td>Ratatui 0.30 TUI with Markdown streaming, slash-command autocomplete, command palette (<code>Ctrl+K</code>), session picker (<code>Ctrl+S</code>), tool cards, 4 semantic themes, and <code>NO_COLOR</code> - paired with a React 19 Web Dashboard (<code>hermes web serve</code>) over WebSocket JSON-RPC 2.0 (83 live methods).</td></tr>
<tr><td><b>Lives where you do</b></td><td>23 mounted gateway webhook routes (Telegram, Slack, Discord, signed webhooks, WhatsApp, MS Graph/Teams, Matrix, Mattermost, plus 15 platforms with supervised native loops including Signal, Email IMAP/SMTP, IRC, SimpleX, Google Chat, LINE, BlueBubbles, Feishu, DingTalk, WeCom, Weixin, QQ, SMS, ntfy, and Home Assistant) and stdio ACP for editors.</td></tr>
<tr><td><b>A closed learning loop</b></td><td>Durable profile-scoped memory (<code>agent</code> and <code>user</code> scopes), SQLite WAL + FTS5 session search, shadow-git workspace checkpoints (<code>/undo</code>), context compaction (<code>/compact</code>), and <a href="https://agentskills.io">agentskills.io</a> skills with a static 14+-rule security scanner and prompt-cache-safe <code>/&lt;skill&gt;</code> injection.</td></tr>
<tr><td><b>Scheduled automations</b></td><td>Built-in persistent cron runner (<code>hermes cron</code>) supporting 5-field cron, <code>@macro</code>, interval, and natural-language schedules (<code>hermes cron preview "weekdays at 08:00"</code>), semaphore-bounded concurrency, and explicit missed-run policies.</td></tr>
<tr><td><b>Delegates and parallelizes</b></td><td>Depth-capped subagent delegation (<code>delegate_task</code>) with isolated child sessions and live roster tracking (<code>/agents</code>), plus persistent Kanban boards (<code>hermes kanban</code>), isolated Git worktrees (<code>hermes worktree</code>), and JSONL eval suites (<code>hermes eval</code>).</td></tr>
<tr><td><b>Runs anywhere (7 terminal &amp; cloud sandboxes)</b></td><td><code>Local</code>, <code>Docker</code>, <code>SSH</code>, <code>Kubernetes</code>, <code>Modal</code>, <code>Daytona</code>, and <code>Vercel Sandbox</code> backends - with clean environment filtering (<code>LD_PRELOAD</code>/<code>PATH</code> hygiene), hard timeouts, bounded output capture, and DNS-pinned cloud APIs.</td></tr>
<tr><td><b>Hardened pure-Rust security &amp; zero runtime Python</b></td><td>17/17 acyclic crates compiled with <code>#![forbid(unsafe_code)]</code>, <code>Zeroizing</code> secret scopes, constant-time auth &amp; HMAC verification, fail-closed <code>PathPolicy</code> and IPv4/IPv6 SSRF guards, SHA-256 pinned MCP clients, and <code>0</code> runtime Python files in the shipped binary.</td></tr>
</table>

</details>

## Quickstart

<table>
<tr>
  <td width="33%" align="center" valign="top">
    <strong>Terminal UI (<code>hermes</code>)</strong>
    <p>Single Edition 2024 Rust binary with Ratatui TUI, 4 themes, and <code>NO_COLOR</code>.</p>
    <a href="#build-and-run-the-cli"><strong>Build &amp; run the CLI &rarr;</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <strong>Web Dashboard (<code>hermes web serve</code>)</strong>
    <p>Built-in React 19 dashboard over hardened Axum HTTP/WebSocket JSON-RPC.</p>
    <a href="#web-dashboard"><strong>Launch Web Dashboard &rarr;</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <strong>Container (<code>Containerfile</code>)</strong>
    <p>Rootless UID <code>65532</code> Debian slim image with Web Dashboard pre-built.</p>
    <a href="#container"><strong>Build hardened container &rarr;</strong></a>
  </td>
</tr>
</table>

**Prerequisites:** Git, [Rust `1.100+`](https://rustup.rs/) (Edition 2024; pinned to `1.100.1` via [`rust-toolchain.toml`](rust-toolchain.toml)), and [Node.js `20.19+`](https://nodejs.org/) (`npm`) only for the optional Web Dashboard (CI and `Containerfile` use Node 26).

### Build and run the CLI

```bash
git clone https://github.com/madronis/mad-hermes.git && cd mad-hermes
cargo build --release --locked --bin hermes
./target/release/hermes setup    # initialize profile layout, config.yaml, and state.db
./target/release/hermes          # start chatting in the Ratatui TUI
```

Place provider API keys in `<profile_root>/.env` (default profile root `~/.hermes`, or set `HERMES_HOME="$HOME/.hermes-rust"` to keep it separate from an upstream Python installation).

### Web Dashboard

```bash
npm --prefix web ci && npm --prefix web run build
./target/release/hermes web serve --bind 127.0.0.1 --port 8787
```

Opens the compiled React 19 Web Dashboard (`web/dist`) at `http://127.0.0.1:8787` using an auto-created per-profile gateway token, strict `Content-Security-Policy` headers, and live WebSocket JSON-RPC (`/ws`, `/api/ws`).

### Container

```bash
podman build --file Containerfile --tag hermes:latest .
# or with Docker:
docker build --file Containerfile --tag hermes:latest .
```

[`Containerfile`](Containerfile) runs a three-stage digest-pinned build (`rust:1.100.1-slim-trixie` + `node:26.13.1-trixie` -> `debian:trixie-20261104-slim`) executing as non-root `65532:65532` with `/usr/share/hermes/web` pre-installed. Default command is `gateway serve --bind 0.0.0.0 --port 8642` (auto-serving the Web Dashboard via `HERMES_WEB_DIST_DIR`); non-loopback startup fails closed unless `HERMES_GATEWAY_BEARER_TOKEN` (or its `_FILE` variant) is set.

## Getting Started

```bash
hermes                              # Interactive Ratatui TUI - start a conversation
hermes -p "Summarize failing tests" # Run a single headless turn
hermes setup                        # Initialize the active profile and SQLite store
hermes model list                   # Browse catalog models (switch with: hermes model set <model>)
hermes tools list                   # Inspect registered native tools and toolsets
hermes config show                  # Print redacted config (use config get/set for single keys)
hermes web serve                    # Start the React 19 Web Dashboard (default 127.0.0.1:8787)
hermes gateway serve                # Start the HTTP/WS/webhook messaging gateway
hermes doctor                       # Diagnose profile health without exposing secrets
hermes update check                 # Check for SHA-256 verified updates (downgrade-protected)
```

Read the **[Quickstart Guide](docs/site/src/quickstart.md)** for provider configuration and profile setup, or inspect the claim-by-claim verification ledger in **[`docs/AUDIT.md`](docs/AUDIT.md)**.

## CLI vs Web vs Messaging Quick Reference

Mad Hermes shares one durable SQLite store, security policy, and skill catalog across the Terminal UI, React 19 Web Dashboard, and Messaging Gateway.

| Action | Terminal UI (`hermes`) | Web Dashboard (`hermes web serve`) | Messaging Gateway (`hermes gateway serve`) |
|---|---|---|---|
| Start chatting | `hermes` (or `hermes -p "..."` headless) | Open `http://127.0.0.1:8787` (**Chat & Stream**) | Pair with `/pair <code>`, then send a message |
| Start fresh session | `/new` or `Ctrl+N` | Create session in **Chat & Stream** or **Sessions** | `/new` (Telegram) |
| Change model | `/model <name>` or `hermes model set <name>` | Model selector in **Chat & Stream** | `hermes model set <name>` |
| Compact context | `/compact` (or `hermes sessions compress <id>`) | Compact button in **Sessions** (REST `POST /api/sessions/{id}/compact`) | `/compact` (Telegram) |
| Roll back or retry | `/undo` (checkpoint rollback), `/retry` | Checkpoint diff/restore over WS JSON-RPC | `/undo`, `/retry` (Telegram) |
| Fork or plan safely | `/fork [label]`, `/plan` (`on`, `off`, `status`) | Fork in **Sessions** (REST `POST /api/sessions/{id}/fork`); no web plan-mode toggle | `/plan` (`on`, `off`, `status`, Telegram) |
| Manage approvals | Approval modal or `/approvals <mode>` | Live **Approval Modal** | `/approve`, `/deny`, `/approvals <mode>` |
| Browse or run skills | `hermes skills list` / `show`; headless `hermes -p "/<skill-name> ..."` | **Operations** tab (`skills`, `memory`, `cron`, `kanban`) and `/<skill-name>` in chat | `/<skill-name>` in chat |
| Steer or stop a turn | `/steer <text>`, `/stop`, or `Esc` | Steer input or **Cancel Turn** button | `/stop` or `/cancel` |
| Check status | `/status`, `/agents`, `/cron`, `/hooks` | Connection badge, **Operations**, **Settings** | `/status`, `/usage` (Telegram), `hermes gateway platforms` |

## Migrating safely from upstream Hermes or another agent

Mad Hermes is built to coexist safely alongside an upstream Python Hermes installation on the same machine, and can import instructions, memories, skills, and MCP server configuration from upstream Hermes, Claude Code, Codex, Cursor, or OpenClaw.

```bash
# Keep your Rust profile disjoint from an existing upstream Python ~/.hermes
export HERMES_HOME="$HOME/.hermes-rust"

# Dry-run by default: previews the import plan without touching any files
hermes import --from hermes ~/.hermes

# Apply atomically into the active Rust profile (strictly read-only on source)
hermes import --from hermes ~/.hermes --apply

# Scrub detected secrets instead of blocking secret-bearing files
hermes import --from hermes ~/.hermes --apply --redact-secrets

# Import chat sessions and transcripts read-only from an upstream Python state.db
hermes import sessions --from ~/.hermes/state.db

# Also supports --from claude-code, --from codex, --from cursor, and --from openclaw
hermes import --from openclaw ~/.openclaw
```

- **Fail-closed `PRAGMA application_id` guard (`0x48524D53`).** Rust-created SQLite databases stamp `"HRMS"` (`0x48524D53`) in the SQLite header and perform a read-only ownership preflight before any DDL or migration. Pointing Mad Hermes at an upstream Python `~/.hermes/state.db` refuses the foreign database with a hard error and leaves it byte-for-byte untouched.
- **Strictly read-only on source, atomic on target.** `hermes import` rejects symlinks, path escapes, oversized files (`1 MiB` default / `4 MiB` hard cap), and raw secrets unless `--redact-secrets` is set; raw MCP environment credentials are always replaced with `${REDACTED_SECRET}`. Existing target files are never overwritten unless `--overwrite` is explicitly passed.

See [`docs/site/src/coexistence.md`](docs/site/src/coexistence.md) for the complete side-by-side coexistence guide.

## Why Rust? Verified comparison with upstream

![Mad Hermes vs Upstream Hermes Agent - Verified Comparison](docs/assets/comparison-histogram.svg)

| Group | Metric | Upstream (`NousResearch/hermes-agent`) | Mad Hermes (Madronis Rust) | Verified difference |
|---|---|---:|---:|---:|
| Codebase lightening | Tracked text lines | <!-- stats:begin:upstream_tracked_lines_human -->6.90M<!-- stats:end:upstream_tracked_lines_human --> | <!-- stats:begin:rust_tracked_lines_human -->1.87M<!-- stats:end:rust_tracked_lines_human --> | -<!-- stats:begin:net_lines_removed_human -->5.03M<!-- stats:end:net_lines_removed_human --> / -<!-- stats:begin:lines_reduction_pct -->72.9<!-- stats:end:lines_reduction_pct -->% |
| Codebase lightening | Source code lines | <!-- stats:begin:upstream_code_lines_human -->6.36M<!-- stats:end:upstream_code_lines_human --> | <!-- stats:begin:rust_code_lines_human -->1.64M<!-- stats:end:rust_code_lines_human --> | -<!-- stats:begin:net_code_lines_removed_human -->4.72M<!-- stats:end:net_code_lines_removed_human --> / -<!-- stats:begin:code_lines_reduction_pct -->74.3<!-- stats:end:code_lines_reduction_pct -->% |
| Codebase lightening | Tracked files | <!-- stats:begin:upstream_tracked_files_human -->35,232<!-- stats:end:upstream_tracked_files_human --> | <!-- stats:begin:rust_tracked_files_human -->2,178<!-- stats:end:rust_tracked_files_human --> | -<!-- stats:begin:files_reduction_pct -->93.8<!-- stats:end:files_reduction_pct -->% |
| Codebase lightening | Runtime `.py` files | <!-- stats:begin:upstream_runtime_py_files_human -->15,531<!-- stats:end:upstream_runtime_py_files_human --> | <!-- stats:begin:python_runtime_core_count -->0<!-- stats:end:python_runtime_core_count --> | -<!-- stats:begin:runtime_py_reduction_pct -->100.0<!-- stats:end:runtime_py_reduction_pct -->% |
| Execution speed &amp; footprint | Cold CLI startup `--version` (median) | <!-- stats:begin:upstream_startup_median_ms_human -->127.12 ms<!-- stats:end:upstream_startup_median_ms_human --> | <!-- stats:begin:rust_startup_median_ms_human -->3.84 ms<!-- stats:end:rust_startup_median_ms_human --> | <!-- stats:begin:startup_speedup_x -->33.1<!-- stats:end:startup_speedup_x -->× faster |
| Execution speed &amp; footprint | Secret redaction, 100 strings (median) | <!-- stats:begin:upstream_redact_100_median_ms_human -->4.54 ms<!-- stats:end:upstream_redact_100_median_ms_human --> | <!-- stats:begin:rust_redact_100_median_ms_human -->0.20 ms<!-- stats:end:rust_redact_100_median_ms_human --> | <!-- stats:begin:redact_speedup_x -->22.8<!-- stats:end:redact_speedup_x -->× faster |
| Execution speed &amp; footprint | Peak process RSS | <!-- stats:begin:upstream_peak_rss_kib_human -->31.8 MiB<!-- stats:end:upstream_peak_rss_kib_human --> | <!-- stats:begin:rust_peak_rss_kib_human -->14.9 MiB<!-- stats:end:rust_peak_rss_kib_human --> | -<!-- stats:begin:rss_reduction_pct -->53.0<!-- stats:end:rss_reduction_pct -->% RAM |
| Execution speed &amp; footprint | Tracked source size | <!-- stats:begin:upstream_tracked_bytes_human -->341.0 MiB<!-- stats:end:upstream_tracked_bytes_human --> | <!-- stats:begin:rust_tracked_bytes_human -->73.9 MiB<!-- stats:end:rust_tracked_bytes_human --> | -<!-- stats:begin:repo_size_reduction_pct -->78.3<!-- stats:end:repo_size_reduction_pct -->% |
| Security hardening | `#![forbid(unsafe_code)]` crates | <!-- stats:begin:upstream_forbid_unsafe_crates -->0<!-- stats:end:upstream_forbid_unsafe_crates --> | <!-- stats:begin:forbid_unsafe_crates_human -->17<!-- stats:end:forbid_unsafe_crates_human --> / <!-- stats:begin:crate_count_human -->17<!-- stats:end:crate_count_human --> | 100% safe Rust |
| Security hardening | Security-hardening commits added | `0` baseline | <!-- stats:begin:security_hardening_commits_human -->502<!-- stats:end:security_hardening_commits_human --> | +<!-- stats:begin:security_hardening_commits -->502<!-- stats:end:security_hardening_commits --> fixes |
| Security hardening | Security-focused automated tests | Not measured | <!-- stats:begin:security_tests_count_human -->4,635<!-- stats:end:security_tests_count_human --> of <!-- stats:begin:tests_listed_human -->15,781<!-- stats:end:tests_listed_human --> Rust tests | <!-- stats:begin:golden_cases_human -->2,019<!-- stats:end:golden_cases_human --> golden cases |
| Security hardening | Fail-closed CI security gates | Not measured | <!-- stats:begin:supply_chain_gate_names -->audit · deny · vet · gitleaks · CodeQL · Scorecard · zizmor · fuzz<!-- stats:end:supply_chain_gate_names --> | <!-- stats:begin:supply_chain_gates -->8<!-- stats:end:supply_chain_gates --> gates |

_Methodology and fairness rules: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md); raw generated data: [`docs/generated/stats.json`](docs/generated/stats.json); deterministic updater: [`scripts/gen-stats.sh`](scripts/gen-stats.sh)._

### Status at a glance

Every claim below is backed by a file in this repository; see [`docs/AUDIT.md`](docs/AUDIT.md).

| Area | Current status |
|---|---|
| Upstream pin | [`SYNC_STATE`](SYNC_STATE) tracks `NousResearch/hermes-agent@<!-- stats:begin:upstream_sha_short -->1acb4f6c920e<!-- stats:end:upstream_sha_short -->`. |
| Parity | [`PARITY.md`](PARITY.md) tracks <!-- stats:begin:parity_total -->72<!-- stats:end:parity_total --> subsystem rows: <!-- stats:begin:parity_verified -->67<!-- stats:end:parity_verified --> `verified`, <!-- stats:begin:parity_ported -->0<!-- stats:end:parity_ported --> `ported`, <!-- stats:begin:parity_diverged -->3<!-- stats:end:parity_diverged --> `diverged`, <!-- stats:begin:parity_todo -->2<!-- stats:end:parity_todo --> `todo`. This is a bootstrap inventory - **not** a claim of complete behavioral equivalence or "100% parity". |
| Regression anchors | <!-- stats:begin:golden_families -->49<!-- stats:end:golden_families --> deterministic golden fixture families with <!-- stats:begin:golden_cases_human -->2,019<!-- stats:end:golden_cases_human --> cases under `tests/parity/`, provenance-checked by `parity_provenance` ([`tests/parity/README.md`](tests/parity/README.md)). |
| Supply chain | `cargo audit` (one allowed unmaintained advisory: `RUSTSEC-2024-0449`), `cargo deny check`, and `cargo vet --locked` (`276` set-ratcheted exemptions + `74` audited crates, enforced by `scripts/check-vet-ratchet.sh`) run in CI and [`scripts/ci-local.sh`](scripts/ci-local.sh). |
| Release | Signing is **configured** in [`.github/workflows/release.yml`](.github/workflows/release.yml) (`cosign` bundles verified with `cosign verify-blob`, SLSA provenance, per-target CycloneDX SBOM, `SHA256SUMS`). No `v0.1.0` tag has been published yet, so **published artifacts are `UNVERIFIED` until tagged and measured**. |
| Benchmarks | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) records the same-host Linux `x86_64` comparison of the Rust release binary at `<!-- stats:begin:benchmark_measured_commit_short -->f1743d130341<!-- stats:end:benchmark_measured_commit_short -->` against the pinned upstream implementation. Reproducible release-artifact measurements remain `UNVERIFIED` until captured at a published release tag. |

## Architecture

The `hermes` binary is the composition root for all **17 acyclic workspace crates** (`hermes` + 16 library crates) plus the companion `web/` React 19 dashboard. `hermes-tui` decouples from `hermes-agent` via the `TuiDriver` trait; `hermes-gateway` exposes HTTP/WebSocket/Webhook/ACP surfaces, serves `web/dist` with the hardened `DASHBOARD_CSP` policy in `crates/hermes-gateway/src/server.rs`, and layers cleanly over `hermes-platforms`; `hermes-core` anchors every crate.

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

<details>
<summary><strong>Workspace crate map (17 acyclic crates + web/)</strong></summary>

Every first-party workspace crate compiles under `#![forbid(unsafe_code)]`, `missing_docs`, `unwrap_used`/`expect_used` guards, and `clippy::pedantic` with `-D warnings` in CI. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the generated dependency graph (`scripts/gen-architecture.sh`).

| Module | Purpose | Key guarantees |
|---|---|---|
| **`hermes`** | Unified `clap 4.6` binary wiring all 16 library crates, the native tool registry, 7 terminal/sandbox backends, TUI, gateway, ACP, and ecosystem CLIs. | Composition root; `AgentTuiDriver` bridges `AIAgent` and `TuiDriver`; secret-redacted output and error reporting. |
| **`hermes-core`** | Multi-profile `HermesHome`, YAML config, canonical domain types, `SOUL.md`/`AGENTS.md` context, and i18n. | Profile-scoped paths; `Zeroizing` `SecretScope`; deterministic context assembly; zero unsafe code. |
| **`hermes-security`** | 4-mode approval engine, fail-closed `PathPolicy`, IPv4/IPv6 SSRF validation, HMAC-SHA256 pairing, and secret redactor. | Deny-by-default boundaries; constant-time comparisons; secrets zeroized and redacted before persistence. |
| **`hermes-storage`** | SQLite-backed sessions, transcripts, memory, FTS5 search, and cron state. | SQLite WAL journaling; FTS5 search; transactional compaction with audit log; atomic `VACUUM INTO` backups (`0600`); `PRAGMA application_id` (`0x48524D53`) ownership guard. |
| **`hermes-providers`** | OpenAI-compatible and Anthropic model clients, model catalog, credential pool, and router. | SSE streaming; Anthropic `cache_control: ephemeral`; credential rotation with cooldown; fragmented tool-call assembly. |
| **`hermes-skills`** | `agentskills.io` YAML frontmatter parser/renderer, multi-root catalog discovery, and learning curator. | Symlink-refusing installs; SHA-256 content addressing; `/<skill>` user-message injection preserving prompt cache. |
| **`hermes-terminal`** | Local execution plus hardened Docker, SSH, and Kubernetes backend adapters and background process registry. | Bounded output; timeout process termination; clean env filtering; broadcast completion events. |
| **`hermes-tools`** | Native tool registry and SHA-256 pinned MCP HTTP/stdio **clients**. | SHA-256 descriptor pinning with mid-session rug-pull rejection; path confinement; default-deny private-IP SSRF checks. |
| **`hermes-browser`** | Async Chrome DevTools Protocol client, session tab manager, SSRF URL policy, `BrowserTool`, `BrowserDialogTool`, `BrowserExecTool`, and `ComputerUseTool`. | Viewport-bounded coordinates; scheme/domain allow/deny policy; vault preview redaction; 4 MiB CDP frame cap. |
| **`hermes-media`** | TTS/STT providers, energy VAD, wake-word matcher, `VoiceModeController`, and media/vision tools (`speak`, `transcribe`, `image_generation`, `video_generation`, `vision_analyze`, `video_analyze`). | Magic-byte container sniffing; SSRF-guarded endpoints with redirects disabled; argv-only local CLI transports. |
| **`hermes-sandbox`** | Multi-language `CodeExecutionKernel` / `CodeExecutionTool` and `ModalTerminal`, `DaytonaTerminal`, `VercelSandboxTerminal`. | Ephemeral confined session dirs; stripped loader/PATH env; hard kill-on-timeout; DNS-pinned cloud sandbox APIs. |
| **`hermes-ecosystem`** | Remote Skills Hub + scanner, OAuth PKCE/Device flow, plugin manager, `KanbanStore`/`KanbanTool`, Git worktrees, eval runner, update checker, and the read-only home importer. | 14+-rule static security scanner; symlink-refusing `0600` atomic persistence; strict SemVer downgrade guard; dry-run-by-default imports. |
| **`hermes-agent`** | Prompt-stable turn engine, context compression, depth-capped subagent delegation, and redacted trajectory persistence. | Byte-stable index-0 system prompt; strict role alternation; single tools-disabled grace turn; deterministic compression fallback. |
| **`hermes-cron`** | Persistent job runner with standard 5-field cron, `@macro`, interval, and natural-language schedule parsing. | `Semaphore`-bounded concurrency; explicit `MissedRunPolicy`; redacted run summaries; graceful watch shutdown. |
| **`hermes-gateway`** | `axum 0.8` OpenAI-compatible API, WebSocket JSON-RPC (`/ws`, `/api/ws` - 83 live methods), 23 mounted platform webhook routes, hardened SPA static serving, and stdio ACP. | Constant-time bearer & HMAC-SHA256 verification; `DASHBOARD_CSP` applied by `router_from_runtime` in `crates/hermes-gateway/src/server.rs` to dashboard assets/SPA fallback plus security headers across routes; race-free cancellation. |
| **`hermes-platforms`** | WhatsApp Cloud API (`v21.0`), Microsoft Graph/Teams, bounded `DeliveryLedger`, polyglot-rejecting media sniffer, and 19 pure-Rust `PlatformAdapter` implementations. | Consumed by `hermes-gateway` (acyclic); DNS-pinned clients with redirects disabled; constant-time webhook/clientState checks. |
| **`hermes-tui`** | Ratatui terminal interface with Markdown rendering, streaming caret, tool cards, and modals. | `ratatui 0.30`; four semantic themes plus `NO_COLOR`; panic-safe `TerminalGuard`; `TestBackend` snapshot coverage. |
| **`web/`** | React 19 Web Dashboard (`@hermes/web`) built with Vite 8, Tailwind v4, Biome, and Vitest. | Live WebSocket JSON-RPC client; chat/sessions/operations/settings views; WCAG AA theme parity and axe-core tests. |

</details>

<details>
<summary><strong>TUI themes, keyboard shortcuts &amp; extended CLI commands</strong></summary>

The Ratatui TUI (`hermes`) ships four semantic themes plus `NO_COLOR` (`--no-color`), while the React 19 Web Dashboard (`hermes web serve`) shares the Dark and Light base palettes (`#0D0A12`/`#8B5CF6` and `#FAFAFB`/`#6D28D9`) and applies WCAG AA high-contrast overrides to borders, text, status colors, and focus rings (`web/src/styles/tokens.css`).

| Theme (TUI) | Canvas | Accent | Behavior |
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
| `Esc` | Cancel an active turn or dismiss the active overlay (`Ctrl+C` / `Ctrl+Q` exits). |

**Build & local verification:**

```bash
make check          # fmt-check + clippy (-D warnings) + workspace tests
./scripts/ci-local.sh  # core Rust gates + hygiene + audit/deny/vet (--skip-supply-chain opts out)
make web-install    # npm ci inside web/
make web-build      # compile React 19 dashboard into web/dist
make check-all      # full Rust + Web (Biome lint, tsc, Vitest, Vite build) verification
```

**Extended CLI commands:**

```bash
# Protocol servers, sessions, skills, memory, cron, and themes
hermes gateway serve --bind 127.0.0.1 --port 8787
hermes gateway platforms
hermes web status
hermes acp
hermes sessions list
hermes skills list
hermes skills hub audit ./skills/my-skill
hermes memory list
hermes cron preview "weekdays at 08:00" --count 3
hermes theme list
hermes theme preview

# Ecosystem, backup, voice, and diagnostics
hermes kanban create "Ship release" --priority high
hermes kanban list
hermes plugins list
hermes worktree list
hermes eval inspect suite.jsonl
hermes auth status
hermes voice status
hermes voice chunk "First sentence. Second sentence." --max-chars 64
hermes backup create --output profile-backup.json
hermes status
hermes version
```

</details>

## Security

Every tool invocation, filesystem path, outbound request, and dashboard asset crosses explicit fail-closed boundaries:

- **100% safe Rust workspace:** All 17 first-party crates enforce `#![forbid(unsafe_code)]`, `clippy::pedantic`, and `unwrap_used`/`expect_used` denial in production code.
- **Secret zeroization & redaction:** `SecretScope`, OAuth tokens, and gateway credentials wrap secrets in `Zeroizing`; `Redactor` scrubs known secrets and token shapes from logs, tool output, CLI errors, voice transcripts, and trajectories.
- **Fail-closed confinement & SSRF:** `PathPolicy` canonicalizes workspace paths and rejects symlink escapes; `SsrfPolicy` blocks loopback, RFC 1918, link-local/IMDS, Teredo, 6to4, and IPv4-mapped IPv6 targets with HTTP redirects disabled and DNS pinning.
- **SHA-256 MCP & supply-chain pinning:** MCP client tool descriptors, installed plugins (`plugins.lock.json`), Skills Hub packages (`skills.lock.json`), and staged updates verify SHA-256 digests in constant time with strict SemVer downgrade blocking.
- **Hardened Web Dashboard & runtime:** Dashboard SPA responses enforce `DASHBOARD_CSP` (`default-src 'self'; connect-src 'self'; style-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'self'; base-uri 'none'; form-action 'self'`), `X-Frame-Options: SAMEORIGIN`, `nosniff`, and `no-referrer`; the container runs rootless as `65532:65532`.
- **Fail-closed CI security gates:** `cargo audit`, `cargo deny check` (banning `openssl`/`openssl-sys`), `cargo vet --locked`, `gitleaks`, CodeQL, OpenSSF Scorecard, `zizmor`, and fuzzing.

<details>
<summary><strong>Security invariants, supply-chain gates &amp; platform transport status</strong></summary>

#### Additional runtime & supply-chain invariants

- **Prompt-cache immutability & strict role alternation.** Index-0 system prompts remain byte-stable across turns, `/<skill>` user-message injections, and context compression; Anthropic requests emit `cache_control: ephemeral` without mutating prior message bytes, and transcript/steering/subagent paths preserve valid role alternation and tool-call/tool-result pairing.
- **Supply-chain audits & SBOM guarantees.** `cargo audit` (one allowed unmaintained warning: `RUSTSEC-2024-0449`, `unsafe-libyaml 0.2.11`), `cargo deny check` (banning `openssl`/`openssl-sys`), and `cargo vet --locked` (`276` set-ratcheted exemptions in `supply-chain/vet-exemption-baseline.txt` plus `74` audited crates: 69 imported across 6 official registries `mozilla`, `google`, `isrg`, `bytecode-alliance`, `embark-studios`, `zcash` plus 5 first-party crypto-core audits for `crypto-common 0.1.7`, `digest 0.10.7`, `secrecy 0.10.3`, `zeroize 1.9.2`, and `zeroize_derive 1.5.0`, enforced by `scripts/check-vet-ratchet.sh`) run in CI and locally. The release SBOM gate additionally enforces **zero banned telemetry SDKs** and **zero Python/Node.js runtime dependencies** on the shipped binary ([`benchmarks/verify_sbom_guarantees.sh`](benchmarks/verify_sbom_guarantees.sh)).

#### MCP scope: client-only

This workspace implements **MCP clients only** (`hermes-tools` ships HTTP and stdio clients with SHA-256 descriptor pinning and mid-session rug-pull rejection). `hermes mcp` and dashboard APIs only manage configured client servers. There is **no MCP server**, no gateway `/mcp` route, and no MCP Registry `server.json` (not applicable; verified in [`docs/AUDIT.md`](docs/AUDIT.md)).

#### Python scope: zero runtime Python, 159 skill assets

The shipped binary is pure Rust with zero Python (and zero Node.js) runtime dependencies. All 159 tracked Python files in the repository are bundled skill assets under [`skills/`](skills) (52 files) and [`optional-skills/`](optional-skills) (107 files) mirrored verbatim from upstream, with **0 Python files outside those skill trees**. Bundled skills that invoke Python require a host interpreter that the release image does not ship. Release SBOM generation and archive packaging use Rust build-time helpers in [`xtask/`](xtask) (`cargo run --manifest-path xtask/Cargo.toml --locked -- sbom --help` / `package --help`), which never ship in the release binary.

#### Platform transport status: mounted routes vs native vendor transports

Do not read "23 platform adapters" as "23 live-verified vendor-protocol transports":

- **19 pure-Rust `PlatformAdapter` implementations** live in `crates/hermes-platforms` (WhatsApp Cloud API, Microsoft Graph/Teams, Signal, Google Chat, LINE, BlueBubbles, SMS, Email, IRC, SimpleX, DingTalk, Feishu, WeCom, Weixin, QQ Bot, Home Assistant, Matrix, Mattermost, ntfy), plus **4 built-in adapters** in `crates/hermes-gateway` (Telegram, Discord, Slack, generic signed webhook) - **23 adapters total**.
- **All 23 gateway webhook routes are mounted** in `crates/hermes-gateway/src/server.rs`:
  - **4 built-in routes:** `POST /webhooks/{telegram,discord,slack,webhook}` (plus Telegram `getUpdates` long-poller and Slack Socket Mode runner).
  - **4 core routed `hermes-platforms` routes:** `GET`+`POST /webhooks/whatsapp` (length-bounded `<= 512` `hub.challenge`), `POST /webhooks/msgraph` (length-bounded `validationToken`), `POST /webhooks/matrix`, `POST /webhooks/mattermost`.
  - **15 relay routes for platforms that also run supervised native loops** (`crates/hermes-gateway/src/native_loops.rs`, **0 relay-only routes**): `POST /webhooks/{signal,google_chat,line,bluebubbles,ntfy,dingtalk,feishu,wecom,weixin,qq,sms,email,irc,simplex,home_assistant}` and vendor-verified callbacks on `POST /native/webhooks/{platform}` (DingTalk HMAC-SHA256, Feishu `X-Lark-Signature` + AES-256-CBC, WeCom/Weixin `msg_signature` + AES-256-CBC, Twilio HMAC-SHA1, LINE `X-Line-Signature`, QQ Ed25519, BlueBubbles password, ntfy/Google Chat/email bearer), plus Signal SSE `/v1/events` with frame-atomic `Last-Event-ID` resume, Google Chat RS256 PKCS#8 service-account JWT OAuth2, Email TLS IMAP4rev1/SMTP with DMARC (`Authentication-Results`) verification (`email` webhook fails closed `403` unless `EMAIL_TRUST_FROM_HEADER=true`), IRC TLS client, SimpleX loopback WebSocket, and `home_assistant` shared-group per-entity sessions.
- Deterministic loopback E2E tests live in `crates/hermes-gateway/tests/platform_webhooks.rs` and `crates/hermes-gateway/tests/native_loops.rs` (54 tests); **only Telegram has been verified against its live vendor service**. Discord Gateway WebSocket, Matrix `/sync`, Mattermost WebSocket, and Weixin iLink remain tracked follow-up work in [`PARITY.md`](PARITY.md).

#### Release & benchmark status

Release signing is **configured** in [`.github/workflows/release.yml`](.github/workflows/release.yml) for 4 targets (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`) with deterministic CycloneDX 1.5 SBOMs, `SHA256SUMS-<target>`, keyless Sigstore `cosign` bundles re-verified via `cosign verify-blob`, and SLSA provenance. **No `v0.1.0` release tag has been pushed yet**, so published artifacts, installers, and release-tag benchmark numbers are `UNVERIFIED` until tagged (no crates.io, Homebrew, or GHCR packages; all crates set `publish = false`).

#### What is not implemented

- All **83** live WebSocket JSON-RPC methods from `tests/parity/gateway_ws_rpc_contract.json` are served; hosted billing, telemetry, and raw shell/CLI execution surfaces are deliberately excluded.
- The React 19 web dashboard is a standalone local UI; there is no hosted-portal or Electron desktop app.
- `config.yaml` compatibility with upstream Python Hermes is partial; not every upstream key has a counterpart.
- Bundled skills that invoke Python require an external Python interpreter not shipped in the release container.
- Upstream Python `pm/` virtual-environment management and hosted-portal/free-tier experiments remain `todo` rows in [`PARITY.md`](PARITY.md).

</details>

## Documentation

| Document | Purpose |
|---|---|
| [`docs/site/src/quickstart.md`](docs/site/src/quickstart.md) | Prerequisites, source build, provider setup, and first run. |
| [`docs/site/src/coexistence.md`](docs/site/src/coexistence.md) | Safe side-by-side operation with upstream Python Hermes and read-only import. |
| [`docs/site/src/security.md`](docs/site/src/security.md) / [`SECURITY.md`](SECURITY.md) | Trust boundaries, security invariants, artifact verification, and vulnerability reporting. |
| [`PARITY.md`](PARITY.md) / [`docs/parity/README.md`](docs/parity/README.md) | Upstream parity matrix, golden fixture ledger, and status methodology. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Generated 17-crate acyclic workspace dependency graph and inventory. |
| [`UPSTREAM.md`](UPSTREAM.md) / [`UPSTREAM_CHANGELOG.md`](UPSTREAM_CHANGELOG.md) / [`SYNC_STATE`](SYNC_STATE) | Upstream relationship, disposition log, and pinned merge-base. |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Benchmark methodology, reproduction commands, and recorded results. |
| [`docs/AUDIT.md`](docs/AUDIT.md) | Claim-by-claim truth audit of this repository. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) / [`docs/site/src/contributing.md`](docs/site/src/contributing.md) | Local verification gates, code style, and pull request workflow. |
| [`docs/LAUNCH_PLAN.md`](docs/LAUNCH_PLAN.md) / [`docs/OWNER_ACTIONS.md`](docs/OWNER_ACTIONS.md) | Launch checklist and owner-only approvals register. |
| [`llms.txt`](llms.txt) / [`VERSIONING.md`](VERSIONING.md) / [`MAINTAINERS.md`](MAINTAINERS.md) | Machine-readable repository map, versioning policy, and maintainer roles. |

## Contributing

Contributions are welcome! Read [`CONTRIBUTING.md`](CONTRIBUTING.md) (and [`docs/site/src/contributing.md`](docs/site/src/contributing.md)) for development setup and pull request expectations, and run `make check` (or `./scripts/ci-local.sh` / `make check-all`) before submitting changes.

## License

MIT - Copyright (c) 2026 Madronis for the Rust rewrite (`src/`, `crates/`, `xtask/`, `tests/`, `fuzz/`), web dashboard (`web/`), packaging, and documentation. Mirrored upstream asset trees (`skills/`, `optional-skills/`, `locales/`) retain their upstream MIT copyright notices; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md), and [`UPSTREAM.md`](UPSTREAM.md). This project is an independent, unofficial Rust port and is not affiliated with or endorsed by Nous Research.
