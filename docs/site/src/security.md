# Security invariants

The workspace enforces its boundaries in code and in CI, fail-closed by
default. This chapter summarizes the invariants a contributor or auditor
should know; the full policy, scope, and reporting process live in
`SECURITY.md` at the repository root.

## Memory safety

Every one of the 17 crates - the binary included - declares
`#![forbid(unsafe_code)]`, inherited from the workspace lint configuration in
`Cargo.toml`. On top of that floor, CI denies all warnings from
`clippy::pedantic` plus `unwrap_used`, `expect_used`, and `missing_docs`, so
panicking helpers and undocumented public APIs fail the build rather than
ship.

## Path confinement

All workspace reads and writes go through `PathPolicy`
(`crates/hermes-security/src/path.rs`):

- it pins a canonical workspace root - on Unix, held open through a file
  descriptor - and canonicalizes every candidate path against it;
- symlink escapes out of the root are rejected, and the descriptor-relative
  open helpers (`open_read`, `write_atomic`, `update_file_atomic`)
  eliminate check-to-open TOCTOU races by resolving and opening through the
  pinned root descriptor;
- directory walks are depth- and entry-bounded.

## Outbound network safety

Outbound requests from the runtime, MCP clients, browser navigation, media
fetches, and platform integrations cross the same fail-closed boundary in
`crates/hermes-security/src/ssrf.rs`:

- **Deny-by-default address ranges.** IPv4 loopback, RFC 1918 private space,
  CGNAT, link-local (including cloud metadata at `169.254.169.254`),
  multicast, documentation, and benchmarking ranges; IPv6 loopback,
  link-local, Teredo, and 6to4; IPv4-mapped and IPv4-translated IPv6 forms
  are unwrapped and re-checked.
- **DNS resolution with per-address validation.** Hosts are resolved first
  and every concrete address is validated before the connection is made,
  which is the mitigation for DNS rebinding: the address that was validated
  is the address that is dialed.
- **Redirect refusal.** HTTP clients are built with redirects disabled
  (`redirect::Policy::none()`); an MCP HTTP server that answers with a
  redirect is refused outright rather than followed with credentials
  attached. Platform clients (WhatsApp Cloud API, Microsoft Graph/Teams) are
  DNS-pinned and redirect-disabled the same way.
- **Scoped exceptions.** `security.allow_private_urls` defaults to `false`
  and stays off unless explicitly configured. A narrower, planned key -
  `security.allowed_private_provider_hosts` - restricts any private-range
  exception to individually named provider hosts whose entries are
  normalized and validated at load.
  > **Status:** `UNVERIFIED` until that key lands in
  > `crates/hermes-core/src/config.rs`; until then the only switch is the
  > default-false `security.allow_private_urls`.

## Secret handling

- Secrets live in the profile-scoped `.env` store backed by
  `zeroize::Zeroizing` (`SecretScope`, `crates/hermes-core/src/secrets.rs`);
  values are zeroized when dropped.
- The `Redactor` (`crates/hermes-security/src/redact.rs`) scrubs known secret
  and token patterns from logs, operation outputs, CLI errors, voice
  transcripts, and persisted trajectories before anything is written or
  displayed.

## Supply-chain pinning inside the runtime

- **MCP descriptor pinning.** MCP server descriptors are pinned by SHA-256
  for the lifetime of a session (`crates/hermes-tools/src/mcp.rs`); a
  descriptor that changes mid-session - a rug pull - is rejected instead of
  silently re-trusted.
- **Plugins and skills.** Installed plugins are pinned in
  `plugins.lock.json` and Skills Hub packages in `skills.lock.json`, both
  SHA-256 verified with constant-time comparison.
- **Self-updates.** Staged updates are hash-verified and strict SemVer
  downgrade blocking applies.

## Dependency auditing

The dependency graph is checked with three gates, all runnable locally (see
[Quickstart](quickstart.md)):

| Gate | What it enforces |
|---|---|
| `cargo audit` | RustSec advisories; one allowed unmaintained-crate notice (`RUSTSEC-2024-0449`, `unsafe-libyaml`) |
| `cargo deny check` | License allowlist and bans (`deny.toml`); `openssl`/`openssl-sys` are banned outright |
| `cargo vet --locked` | The checked-in `supply-chain/` store (audits, exemptions, imports) |

All three gates run in CI on every pull request and push to `main`: the
`supply-chain` job in `.github/workflows/rust-workspace.yml` installs
digest-pinned prebuilt `cargo-audit`, `cargo-deny`, and `cargo-vet`
archives, runs each gate, and is required by the workflow's
`all-required-checks` job. `scripts/ci-local.sh` reproduces the same gates
locally (each supply-chain gate runs when its tool is installed).

## Reporting

Vulnerabilities are not reported through public issues - follow the
coordinated disclosure process in `SECURITY.md` (§1) and the reporting contact
tracked as `TODO(owner):security-contact` in `docs/OWNER_ACTIONS.md`. How to
verify signed release artifacts is covered in
[Release engineering](releases.md).
