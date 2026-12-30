# Security Policy

This document describes the security posture of **Hermes - an unofficial
Rust port of Hermes Agent**. It names the one security boundary the
project treats as load-bearing, defines the scope for vulnerability
reports, describes what the CI and release pipelines actually verify, and
gives the exact commands for verifying release artifacts. It is written
for operators and reporters: read §2 and §3 before submitting a report.

## 1. Reporting a Vulnerability

Report privately to **`TODO(owner):security-contact`**. Once the owner
enables GitHub private vulnerability reporting
(`TODO(owner):private-vuln-reporting`), that channel is preferred for
advisory tracking. **Do not open public issues for security
vulnerabilities.** This project does not operate a bug bounty program.

A useful report includes:

- A concise description and severity assessment.
- The affected component, identified by file path and line range
  (e.g. `crates/hermes-gateway/src/server.rs:120-145`).
- Environment details: the `hermes --version` output, the commit SHA or
  release tag, the target triple, and how the binary was obtained
  (release archive, self-built, container).
- A reproduction against `main` or the latest release.
- A statement of which trust boundary in §2 is crossed.

Reports that demonstrate limits of an in-process heuristic this policy
does not treat as a boundary will be closed as out-of-scope under §3.2 -
but they are still welcome as regular issues or pull requests, just not
through the private security channel.

---

## 2. Trust Model

Hermes is a single-tenant personal agent implemented as a pure-Rust
workspace: one native `hermes` binary composing 16 library crates, with
`#![forbid(unsafe_code)]` in every crate. The runtime ships no interpreter;
the bundled skills mirrored from upstream (see
`UPSTREAM_ATTRIBUTION.md`) are data until an operator invokes them, and
skill scripts that call Python require a host interpreter that the release
image does not include. Rust's memory safety removes whole bug classes
from the agent process, but it does not change the boundary analysis
below: nothing in-process contains an adversarial model.

### 2.1 Definitions

- **Agent process.** The native `hermes` binary the operator runs,
  including every crate it loaded, plus any subprocesses it spawns on the
  operator's behalf (terminal commands, code-execution kernels, MCP
  stdio servers, skill scripts).
- **Terminal backend.** A pluggable execution target for the `terminal()`
  tool: `Local` (default, runs on the host), `Docker`, `SSH`,
  `Kubernetes`, or a cloud sandbox (`Modal`, `Daytona`, `Vercel
  Sandbox`). The `code_execution` tool does not run through these
  backends; its default local confinement and its opt-in OS-level
  isolation are described in §2.2.
- **Input surface.** Any channel through which content enters the
  agent's context: operator input, web fetches, browser sessions, gateway
  messages, platform messages, file reads, MCP server responses, tool
  results, skill content.
- **Trust envelope.** The set of resources an operator has implicitly
  granted Hermes access to by running it - typically, whatever the
  operator's own user account can reach on the host.
- **Stance.** An explicit statement in this project's documentation or
  code about how a consuming layer (adapter, UI, file writer, shell)
  should treat agent output - e.g. "the web dashboard serves agent output
  under a strict `Content-Security-Policy`".

### 2.2 The Boundary: OS-Level Isolation

**The only security boundary against an adversarial model is the
operating system.** Nothing inside the agent process constitutes
containment - not the approval gate, not output redaction, not the
skills scanner, not `PathPolicy`, not any tool allowlist. Any in-process
component that screens model output is a heuristic operating on an
attacker-influenced string, and this policy treats it as such. Hermes
supports two OS-level isolation postures; an operator should choose
deliberately.

#### Terminal-backend isolation

A non-default terminal backend runs model-emitted shell commands inside
a container, remote host, or cloud sandbox. The native file tools
(`read_file`, `write_file`, `patch`) are not shell-based in this port;
they are confined in the agent process by the fail-closed `PathPolicy`
(canonicalized workspace roots, symlink-escape rejection).

What this confines: anything the agent does by issuing shell operations
through the backend, and remote code execution through the sandbox
backends. What this does **not** confine: everything else the agent does
in its own process and on the host it runs on - the `Local` file tools,
the local `code_execution` kernel (which has its own contract, below),
MCP stdio subprocesses spawned from the agent's environment, skill
scripts the agent invokes, and any other subprocess that is not routed
through the sandbox backends.

Terminal-backend isolation is the right posture when the concern is
model-emitted destructive shell or unwanted writes, and the operator is
otherwise trusted.

#### Local code execution

The `code_execution` tool runs through a local code-execution kernel,
not the terminal backends. The confinement the default guarantees is
procedural, not OS-level: every snippet executes inside an ephemeral,
owner-only session directory under the workspace root that is removed
when the execution ends, in a rebuilt environment that strips loader
hooks, shell startup hooks, and `PATH` overrides, and under the bounded
deadline, per-stream output capture, and snippet-size limits of
`KernelLimits::default()`. Captured output is secret-redacted. None of
that is containment: without OS-level isolation a snippet still runs as
the operator's user on the host, with the host filesystem and network
reachable.

OS-level namespace and network isolation goes through Linux `bwrap`
(bubblewrap) and is not guaranteed by default: executions are wrapped
in a `bwrap` namespace whenever `bwrap` resolves as an executable regular
file on the ambient system `PATH` (never the injected interpreter search
list). The wrapper enforces `--die-with-parent`, `--new-session`, PID,
IPC, and UTS namespaces, a best-effort cgroup namespace
(`--unshare-cgroup-try`), a network namespace whenever networking is
disabled, and `--cap-drop ALL`. It binds `/usr`, `/bin`, `/lib`, and
`/lib64` read-only when present, mounts the session directory writable at
`/work`, provides fresh `/proc` and `/dev`, and mounts a fresh `/tmp`
tmpfs bounded with `--size 67108864`. Both the custom interpreter
directory injected through the interpreter search list and the canonical
directory of the executable it resolves to (including the target
directory of a symlinked interpreter) are bound read-only after the
`/tmp` mount, so an interpreter under `/opt`, a temporary bin directory,
or a symlink into a runtime directory still executes. The session bind
source, the interpreter directory, and the resolved executable are
canonicalized fail-closed before use, and the sandboxed child `PATH`
carries the normalized/canonical spelling of every entry so a `..`
component cannot name a directory the fresh tmpfs never creates.
`KernelLimits::require_os_isolation` opts in to a guaranteed posture:
when set to `true`, execution fails closed with a security error unless
a supported sandbox binary is available, so that posture requires
`bwrap` installed on the host (and is unavailable on non-Linux hosts,
which have no supported sandbox binary). The shipped wiring builds the
kernel with `KernelLimits::default()`, where `require_os_isolation` is
`false` and the `bwrap` wrapper is applied only opportunistically - a
host without `bwrap` degrades to the procedural confinement described
above. Operators who need guaranteed OS-level isolation for
`code_execution` should run the agent under whole-process wrapping
(below) rather than relying on the default posture.

#### Whole-process wrapping

Whole-process wrapping runs the entire agent process tree inside a
sandbox of the operator's choosing (container runtime, VM, or sandboxing
supervisor), so every code path - shell, code execution, MCP, file
tools, skill scripts - is subject to the same filesystem, network, and
process policy. The project ships a hardened `Containerfile` for this
posture: a digest-pinned multi-stage build whose runtime image adds only
`ca-certificates` and executes as non-root UID/GID `65532:65532`.

Whole-process wrapping is the supported posture when the agent ingests
content from surfaces the operator does not control - the open web,
inbound platform messages, untrusted MCP servers - and for production or
shared deployments. Operators running the `Local` backend with untrusted
input surfaces, or running a terminal-backend sandbox and expecting it to
contain code paths that do not go through it, are operating outside the
supported security posture.

### 2.3 Credential Scoping

Hermes filters the environment it passes to lower-trust subprocesses:
terminal commands and sandbox executions run under cleaned environments
(`LD_PRELOAD`/`PATH` hygiene), and provider credentials are held in
`Zeroizing` secret scopes and scrubbed by the `Redactor` from logs, tool
outputs, CLI errors, voice transcripts, and persisted trajectories.
Credential files are written with tight permissions; secrets never belong
in the main config or in version control.

This reduces casual exfiltration. It is not containment. Any component
running inside the agent process can read whatever the agent itself can
read, including in-memory credentials. The mitigation against a
compromised in-process component is operator review before install
(§2.5), not environment scrubbing.

### 2.4 In-Process Heuristics

The following components screen or warn about model behavior. They are
useful. They are not boundaries.

- The **approval gate** (four approval modes) detects common destructive
  shell patterns and prompts the operator before execution. Shell is
  Turing-complete; a denylist over shell strings is structurally
  incomplete. The gate catches cooperative-mode mistakes, not
  adversarial output.
- **Output redaction** strips secret-like patterns from display and
  persistence. A motivated output producer can defeat it.
- The **skills security scanner** statically scans installable skills
  against a 14-plus-rule security ruleset. It is a review aid; the
  boundary for third-party skills is operator review before install.

### 2.5 Skills and Plugins

Skills and plugins are operator-installed content, not part of the trust
surface:

- **Skills** execute scripts (including the Python files in the mirrored
  `skills/` and `optional-skills/` trees) only when invoked, using the
  host's interpreters. Reviewing a skill means reading its scripts, not
  just its manifest. Skills Hub packages are SHA-256 content-addressed,
  installs refuse symlinks, and scanner output is a review aid.
- **Plugins** are local, capability-guarded, and recorded in a SHA-256
  verified lockfile; they run with the agent's privileges on the
  operator's machine.

A malicious or buggy skill or plugin is not a vulnerability in Hermes
itself. Bugs in the skill-install or plugin-install path that prevent
the operator from seeing what they are installing are in scope under
§3.1.

### 2.6 External Surfaces

An **external surface** is any channel outside the local agent process
through which a caller can dispatch agent work, resolve approvals, or
receive agent output. Each surface has its own authorization model, but
the rules below apply uniformly.

**Surfaces in this port:**

- **The gateway** (`hermes gateway serve`): the runtime-mounted HTTP
  surface - an OpenAI-compatible API with constant-time bearer-token
  verification, WebSocket JSON-RPC endpoints (`/ws`, `/api/ws`), and
  the webhook routes the running server actually mounts
  (`/webhooks/{platform}` and `/webhooks/msgraph`, with constant-time
  HMAC-SHA256 verification, including the WhatsApp `hub.challenge` and
  Microsoft Graph `validationToken` endpoints).
- **The opt-in A2A API** (`crates/hermes-gateway/src/a2a.rs`), a second
  runtime surface: when the gateway configuration enables
  `gateway.a2a` with a scoped bearer token, the gateway serve path
  (`src/commands.rs:3368-3374`) mounts `POST /a2a`, a bounded
  JSON-RPC endpoint that dispatches agent work via `tasks/send` (plus
  `tasks/get` and `tasks/cancel` for task state), guarded by its own
  independent bearer authentication - a token separate from the
  gateway's - and serves the public `GET /.well-known/agent.json`
  agent card, which advertises the authentication scheme without
  disclosing credentials. A2A stays unmounted unless explicitly
  enabled; enabling it without a configured token fails closed at
  startup.
- **Chat platform adapters**, in two distinct classes. The
  webhook-mounted adapters (Telegram, Discord, Slack, WhatsApp Cloud
  API, Microsoft Graph/Teams) are layered above the running gateway,
  each behind a per-platform pairing gate with bounded, idempotent
  delivery. The remaining `crates/hermes-platforms` adapters (ntfy,
  Matrix, Mattermost, and the other extended platforms) are
  library-only outbound delivery adapters with no gateway webhook
  route mounted by the running server; `hermes gateway platforms`
  advertises their configured status for inspection only
  (`src/commands_extra.rs`).
- **The web dashboard**: the React single-page application served by the
  gateway under a strict `Content-Security-Policy` plus
  `X-Frame-Options: SAMEORIGIN`, `nosniff`, and `no-referrer` headers.
- **Editor / local-IPC surfaces**: ACP over stdio, and the terminal UI -
  reached from the operator's own user account.

**Uniform rules:**

1. **Authorization is required at every surface that crosses a trust
   boundary.** For network surfaces the boundary is the network:
   authorization means the configured bearer token, webhook signature,
   or platform pairing. For local-IPC surfaces (ACP, TUI) the boundary
   is the host's user account: authorization means relying on OS-level
   access control and loopback binds, and not exposing the surface
   beyond the local user without an explicit network authorization
   layer.
2. **Every enabled network-exposed surface must have its authorization
   configured.** Code paths that fail open when authorization is
   unconfigured are code bugs in scope under §3.1.
3. **Session identifiers are routing handles, not authorization
   boundaries.** Authorization is always re-checked against the
   configured credentials; knowing another caller's session ID grants
   nothing.
4. **Within the authorized set, all callers are equally trusted.**
   **Profiles are not tenants.** Every profile under one OS user is
   inside the same trust envelope: an authorized gateway caller, and the
   agent itself, can reach any sibling profile's files. Isolating users
   from each other requires separate OS users or containers (§2.2);
   reports that an authorized caller reaches a sibling profile are out
   of scope (§3.2).
5. **Binding a local-only surface to a non-loopback interface is a
   break-glass operator decision (§3.2).** The gateway and dashboard
   default to loopback; exposing them via `--bind 0.0.0.0` or
   equivalent makes public-exposure hardening (§4) the operator's
   responsibility. The one shipped exception is the container image,
   whose default command runs the gateway with `--bind 0.0.0.0` so it
   stays reachable through container service networking; startup
   fails closed on that non-loopback bind unless gateway bearer
   authentication is configured, and the operator can explicitly
   override the default.

---

## 3. Scope

### 3.1 In Scope

- **Escape from a declared OS-level isolation posture (§2.2):** an
  attacker-controlled code path reaching state that the posture claimed
  to confine.
- **Unauthorized external-surface access:** a caller outside the
  configured authorization set (§2.6) dispatching work, receiving output,
  or resolving approvals.
- **Credential exfiltration:** leakage of operator credentials or session
  authorization material to a destination outside the trust envelope, via
  a mechanism that should have prevented it (redaction bug, environment
  scrubbing bug, adapter logging, a transport error that flushes
  credentials to an upstream).
- **Trust-model documentation violations:** code behaving contrary to a
  documented stance - including the fail-closed `PathPolicy` confinement,
  the deny-by-default SSRF validation on outbound fetches (loopback,
  RFC 1918, link-local/IMDS, Teredo, 6to4, and IPv4-mapped IPv6 targets,
  with redirects disabled and DNS pinning), the SHA-256 pinning of MCP
  tool descriptors and plugin/skill lockfiles, the constant-time
  credential comparisons, or the dashboard's published
  `Content-Security-Policy`.

### 3.2 Out of Scope

"Out of scope" means "not a security vulnerability under this policy," not
"not worth reporting." Improvements to the in-process heuristics,
hardening ideas, and UX fixes are welcome as regular issues or pull
requests; they just do not go through the private-disclosure channel.

- **Bypasses of in-process heuristics (§2.4)** - approval-gate pattern
  bypasses, redaction bypasses, skills-scanner pattern bypasses, and
  analogous reports against future heuristics.
- **Prompt injection per se.** Getting the model to emit unusual output
  is not itself a vulnerability. "I achieved prompt injection" without a
  chained §3.1 outcome is not an actionable report.
- **Consequences of a chosen isolation posture.** Reports that a code
  path operating within its posture's scope can do what that posture
  permits are not vulnerabilities - e.g. `Local` file tools reaching
  host state under the local backend, or MCP/skill subprocesses reaching
  host state under terminal-backend isolation that only sandboxes
  shell. Reports whose preconditions require pre-existing write access
  to operator-owned configuration or credential files are already inside
  the trust envelope.
- **Sibling-profile reach from an authorized caller.** Profiles under
  one OS user share one trust envelope (§2.6 rule 4). Separate users
  need separate OS users or containers (§2.2).
- **Documented break-glass settings.** Operator-selected trade-offs that
  explicitly disable protections: binding local surfaces to
  non-loopback interfaces, disabling approvals, skipping signature
  verification (e.g. the installer's
  `--unsafe-skip-signature-verify` flag, which still enforces
  checksums). Reports against those configurations are not
  vulnerabilities - that is the setting's job.
- **Community-contributed skills and plugins.** Third-party content is
  in the operator's review surface (§2.5). Bugs in the install path that
  prevent the operator from seeing what they are installing remain in
  scope under §3.1.
- **Public exposure without external controls.** Exposing the gateway
  or dashboard to the public internet without authentication, VPN, or
  firewall protection.

---

## 4. Deployment Hardening

The single most important hardening decision is matching isolation
(§2.2) to the trust of the content the agent will ingest. Beyond that:

- Run the agent as a non-root user. The supplied container image does
  this by default (`65532:65532`).
- Keep credentials in the operator credential store with tight
  permissions - never in the main config, never in version control.
- Do not expose the gateway or dashboard beyond loopback without VPN,
  firewall, or an explicit authorization layer (§2.6 rule 5).
- Review third-party skills and plugins before install: read the
  scripts, not just the manifest (§2.5). Scanner reports are the review
  aid, not the review.
- Keep MCP servers pinned; descriptor pinning rejects servers whose
  tools change mid-session.
- Verify every release artifact before running it (§6).

---

## 5. Supply Chain

What is actually verified, and where - stated precisely:

- **CI on every pull request and push to `main`** enforces: `cargo fmt
  --all --check`; `cargo clippy --workspace --all-targets --locked --
  -D warnings` (pedantic, `unwrap_used`, `expect_used` denied); a
  `cargo doc` build without warnings; the full workspace test suite on
  Linux, macOS, and Windows; a release binary build; and, for the web
  dashboard, lint, typecheck, tests, and a production build.
- **CI supply-chain gates:** `.github/workflows/rust-workspace.yml`
  enforces `cargo audit`, `cargo deny check` (license allowlist and crate
  bans, e.g. `openssl`/`openssl-sys`), and `cargo vet --locked` with the
  exemption record in `supply-chain/` in its `supply-chain` job (included
  in `all-required-checks`) on pull requests and pushes to `main`.
  `./scripts/ci-local.sh` runs them locally when installed.
- **Automated dependency updates:** the Mend Renovate GitHub App
  (`.github/renovate.json`) owns every dependency-update pull request:
  weekly grouped minor/patch batches after a seven-day release cooldown
  (`minimumReleaseAge`), ungrouped major bumps for manual review,
  automatic lock-file maintenance disabled fail-closed so transitive
  refreshes cannot bypass the release cooldown, and immediate ungrouped
  OSV/GHSA vulnerability remediation (`osvVulnerabilityAlerts`) labeled
  `security` + `dependencies`. GitHub's Dependabot alerts remain
  enabled as defense-in-depth detection, but Dependabot opens no pull
  requests - `.github/dependabot.yml` was removed so the two bots
  never collide on `Cargo.lock`, `web/package-lock.json`, or
  `.github/workflows/`.
- **Workspace invariants:** `#![forbid(unsafe_code)]` in all 17 crates;
  Rust toolchain pinned to `1.100.1` by `rust-toolchain.toml`; CI
  workflow actions pinned by commit SHA.
- **Release gates (fail-closed):** tag/version binding - the release
  workflow refuses a tag that does not match the workspace version;
  audit metadata embedding - every release binary is built through a
  pinned `cargo-auditable` (installed with `--locked` at an exact
  version), so its exact resolved dependency list ships inside the
  binary in a `.dep-v0` section; the build fails when that section is
  missing, and the reproducibility gate proves the embedded metadata is
  byte-stable across clean rebuilds; a
  deterministic CycloneDX 1.5 SBOM per target, gated by a policy check
  that rejects banned telemetry SDKs and any Python or Node.js runtime
  dependency in the shipped binary's resolved runtime dependency graph;
  keyless Sigstore signatures for every archive, SBOM, and checksum
  file; SLSA build-provenance attestations; and a separate verify job
  that re-verifies all 12 primary artifacts (four targets times three
  files) before the immutable GitHub Release is created.

---

## 6. Release Artifact Verification

Every published release of `hermes` is built from a tagged commit by the
release workflow, signed keyless with Sigstore (OIDC identity of the
workflow run), covered by SLSA build-provenance attestations, and
checksummed. Verify every download before extracting or running anything.

Each release carries, per target:

| File | Purpose |
|---|---|
| `hermes-X.Y.Z-<target>.tar.gz` or `.zip` | release archive: the `hermes` binary (`hermes.exe` on Windows), `LICENSE`, `NOTICE`, `README.md`, the generated `THIRD_PARTY_LICENSES.txt` inventory, `UPSTREAM_ATTRIBUTION.md`, and the runtime assets under `share/hermes/` (`skills/`, `optional-skills/`, `locales/`, and `web/dist/` when built) |
| `sbom-<target>.cdx.json` | CycloneDX 1.5 SBOM of the target's resolved runtime dependencies, generated deterministically from `Cargo.lock` and per-target `cargo metadata` |
| `SHA256SUMS-<target>` | SHA-256 checksums for that target's archive and SBOM |
| `*.bundle` | Sigstore bundle (keyless signature, certificate, and transparency-log entry) for each file above |

`THIRD_PARTY_LICENSES.txt` is generated per target by `xtask
third-party-licenses` from the same resolved dependency graph as the SBOM.

The supported targets are `x86_64-unknown-linux-gnu`,
`aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, and
`x86_64-pc-windows-msvc`.

Every `hermes` binary is built through a pinned `cargo-auditable`, so its
full resolved Rust dependency list is embedded in the binary itself as
audit metadata (the `.dep-v0` section). Tooling such as `cargo audit bin`
(cargo-audit v0.17.3+), `trivy`, `grype`, or `syft` reads that embedded
list directly from the shipped binary, so the exact crate versions can be
audited without the SBOM.

### Verified installer (`scripts/install.sh`)

`scripts/install.sh` runs the checks in this section:

```bash
scripts/install.sh [--version vX.Y.Z] [--dest <dir>] [--offline-dir <dir>]
```

It covers Linux `x86_64`/`aarch64` and macOS `aarch64`, while
`scripts/install.ps1` provides the Windows `x86_64` PowerShell installer
with SHA-256 and keyless `cosign` verification. It resolves the latest
release when `--version` is omitted, downloads the archive,
`SHA256SUMS-<target>`, `SHA256SUMS-<target>.bundle`, and the archive's
`.bundle` into a private temporary directory, and installs nothing unless
**both** checks pass: the archive's SHA-256 checksum matches
`SHA256SUMS-<target>`, and keyless `cosign verify-blob` succeeds for both
`SHA256SUMS-<target>` and the archive, pinned to the `release.yml` workflow
identity and the `token.actions.githubusercontent.com` OIDC issuer. The
installer fails closed (non-zero exit) when `cosign` is missing or any
check fails.
Signature verification can only be skipped with the explicit
`--unsafe-skip-signature-verify` flag, which still enforces the SHA-256
checksum; `--offline-dir <dir>` verifies and installs from an
already-downloaded release directory without network access.

### Manual verification

Download a release from the GitHub Releases page of the project
repository (`TODO(owner):repo-slug`), then verify it. The examples use
tag `vX.Y.Z` on `x86_64-unknown-linux-gnu`; substitute the tag and target
you downloaded, and run the commands from the directory holding the
downloaded files. Prerequisites: `bash`, `git`, `sha256sum`, `python3`,
and `jq` on the host, plus [cosign](https://github.com/sigstore/cosign)
and the [GitHub CLI](https://cli.github.com/) (`gh`, authenticated
against the project repository). Steps 3–4 additionally require a local
git checkout of the release tag: `git rev-parse` resolves the tag commit,
and `benchmarks/verify_sbom_guarantees.sh` lives in the repository
checkout rather than inside the downloaded binary archive.

The SBOM guarantee check (`benchmarks/verify_sbom_guarantees.sh`) delegates to
the native Rust `xtask` checker:
`cargo run --manifest-path xtask/Cargo.toml --locked -- verify-sbom`, or a
prebuilt `hermes-xtask` binary via `HERMES_XTASK_BIN`. It therefore requires a
Rust toolchain or the prebuilt binary rather than Python.

```bash
# 1. Archive and SBOM integrity
sha256sum -c SHA256SUMS-x86_64-unknown-linux-gnu

# 2. Sigstore keyless signature bundle (signature, certificate, and
#    transparency-log entry)
cosign verify-blob \
  --bundle hermes-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz.bundle \
  --certificate-identity "https://github.com/TODO(owner):repo-slug/.github/workflows/release.yml@refs/tags/vX.Y.Z" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  hermes-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz

# 3. SLSA build provenance
TAG=vX.Y.Z
TAG_COMMIT="$(git rev-parse "${TAG}^{commit}")"
gh attestation verify hermes-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz \
  --repo TODO(owner):repo-slug \
  --signer-workflow TODO(owner):repo-slug/.github/workflows/release.yml \
  --source-ref "refs/tags/${TAG}" \
  --source-digest "${TAG_COMMIT}"

# 4. SBOM inspection and re-check
python3 -m json.tool sbom-x86_64-unknown-linux-gnu.cdx.json
jq -r '.components[].purl' sbom-x86_64-unknown-linux-gnu.cdx.json | sort
bash benchmarks/verify_sbom_guarantees.sh sbom-x86_64-unknown-linux-gnu.cdx.json
```

Notes:

- Every archive, SBOM, and `SHA256SUMS-<target>` file is individually
  signed and attested; repeat steps 2–3 for each file you rely on, not
  just the archive.
- The certificate identity embeds the tag ref the release was built
  from. Both tag pushes and manual `workflow_dispatch` re-runs execute
  from `refs/tags/<tag>` (the workflow fails closed otherwise), so the
  certificate identity `...@refs/tags/vX.Y.Z`,
  `--source-ref "refs/tags/<tag>"`, and `--source-digest "<commit>"`
  always match.
- The SBOM lists every crate in the target's resolved runtime dependency
  graph - normal and build dependencies, with dev-dependencies and
  other targets' dependencies excluded - with its package URL. Every
  external registry crate carries its `Cargo.lock` SHA-256 checksum;
  local workspace crates do not carry external registry hashes. The
  release gate additionally enforces that the SBOM contains zero banned
  telemetry SDKs and zero Python or Node.js runtime dependencies. Both
  claims are scoped to the resolved runtime dependency SBOM of the
  shipped Rust release binary; build- and skill-helper scripts that
  exist only in the source repository are outside them.

---

## 7. Disclosure

- **Coordinated disclosure window:** 90 days from report, or until a fix
  is released, whichever comes first.
- **Channel:** the private reporting thread with
  `TODO(owner):security-contact` (GitHub Security Advisories once
  `TODO(owner):private-vuln-reporting` is enabled by the owner).
- **Credit:** reporters are credited in release notes unless anonymity is
  requested.
- Security fixes are released as patch versions; see `VERSIONING.md`
  and the release sign-off process in `GOVERNANCE.md`.
