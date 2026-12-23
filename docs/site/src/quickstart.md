# Quickstart

## Prerequisites

- **Rust `1.100+`** (Edition 2024). The exact channel is pinned by
  `rust-toolchain.toml`; any rustup-managed invocation from the repository
  root selects it automatically.
- **Node.js `>= 20.19.0`** only if you build the optional web dashboard
  under `web/` - that is the `engines` floor in `web/package.json`, and CI
  builds the dashboard with Node 26.
- **git.**

## Build from source

```bash
git clone <this-repository> hermes && cd hermes
cargo build --release --locked --bin hermes
```

`--locked` builds against the committed `Cargo.lock` so the result is
reproducible from the checkout. The binary lands at `target/release/hermes`.
`make release` wraps the same invocation, and `make build` builds the whole
workspace.

## Verify your build

`make check` runs the three gates CI enforces on the Rust workspace:

```bash
make check   # format check + clippy with warnings denied + workspace tests
```

- `make fmt-check` - `cargo fmt --all --check`
- `make clippy` - `cargo clippy --workspace --all-targets --locked` with
  warnings denied
- `make test` - `cargo test --workspace --locked`

If you touched `web/`, run `make web-install` once, then `make check-all` to
add the dashboard gates (lint, typecheck, tests, production build).

Targeted suites while iterating:

```bash
cargo test -p hermes-security --locked         # one crate
cargo test --test parity_provenance --locked  # parity fixture hygiene
```

### One command for the CI gate

`./scripts/ci-local.sh` reproduces the CI gate in one command: format check,
clippy and rustdoc with `--locked` and warnings denied, the workspace test
suite, and the supply-chain gates (`cargo audit`, `cargo deny check`, `cargo
vet --locked`, each run when its add-on is installed; skip all three with
`--skip-supply-chain`), plus the repository hygiene scripts CI runs (such as
`scripts/check-no-python.sh` and `scripts/gen-stats.sh --check`) when they are
executable.

### Supply-chain checks

```bash
cargo install cargo-audit cargo-deny cargo-vet --locked
cargo audit
cargo deny check
cargo vet --locked
```

`deny.toml` pins the license allowlist and bans `openssl`/`openssl-sys`;
`supply-chain/` carries the cargo-vet store. One advisory is currently
allowed: the unmaintained-crate notice for `unsafe-libyaml`
(`RUSTSEC-2024-0449`).

## First run

```bash
./target/release/hermes setup    # initialize the active profile
./target/release/hermes doctor   # diagnose the active profile
./target/release/hermes          # open the terminal interface
./target/release/hermes -p "Summarize this repository"
```

`hermes setup` initializes the profile root; `hermes doctor` reports what is
missing or inconsistent.

## Configuring providers cleanly

1. **Pick the profile root.** It defaults to `~/.hermes`; set `HERMES_HOME` to
   keep this port fully separate from any other installation (see
   [Coexistence with upstream Python Hermes](coexistence.md)).
2. **Set the provider in `config.yaml`.** Provider selection uses the
   top-level `provider`, `model`, and `base_url` keys with an ordered
   `fallbacks` list - not a `providers:`/`custom_providers:` map. The
   router's built-in core providers are `openai`, `anthropic`, `openrouter`,
   `nous`, `compatible`, and `local`; catalog presets such as `deepseek`,
   `groq`, `together`, and `lmstudio` contribute their own default base URL
   and API-key variable, and any other OpenAI-compatible endpoint is
   `provider: compatible` plus a `base_url`. Each fallback entry carries
   `provider`, `model`, `base_url`, `api_key_env`, and `cooldown_secs`.
3. **Keep credentials out of configuration.** The profile-scoped
   `<profile_root>/.env` secret store is the intended place for provider
   keys; never commit them.
4. **Leave network boundaries alone.** `security.allow_private_urls` stays
   `false` unless you deliberately accept private-range endpoints; see
   [Security invariants](security.md).
5. **Confirm the result.** `hermes config show` prints the effective
   configuration.

## Where to go next

- [Coexistence with upstream Python Hermes](coexistence.md) for safe
  side-by-side operation and the read-only import path.
- [Contributing](contributing.md) before opening your first pull request.
