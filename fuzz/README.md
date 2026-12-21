# Fuzz targets

Standalone [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) crate for
the parser surfaces that accept remote or file-fed text. It is deliberately
**not** a member of the root workspace: the `[workspace]` table in
`fuzz/Cargo.toml` keeps the root `Cargo.lock` and cargo vet metadata
untouched, and fuzz dependencies resolve in their own lockfile.

## Targets

| Target | Crate | Parser surface |
|---|---|---|
| `config_parse` | `hermes-core` | YAML alias pre-scan, config key-path classifier, ignored top-level keys |
| `skill_frontmatter` | `hermes-ecosystem` | In-memory `SKILL.md` security scanning with bundled script entries |
| `gateway_frame` | `hermes-gateway` | JSON-RPC request decode + validation, control commands, approval callbacks, Slack Socket Mode envelopes |
| `platform_webhook` | `hermes-platforms` | Webhook signature and challenge verifiers, platform identifier validators, normalized JSON payload parsers, WeCom encrypted XML envelope, shared callback-token checks, `MEDIA:` marker extraction/filtering |

Every target caps its input at 64 KiB and only parses valid UTF-8, so the
parsers are exercised within the sizes they accept in production.
`platform_webhook` spends its first byte on platform dispatch, decodes text
roles lossily so invalid bytes still reach the parsers, feeds raw bytes
to the signature and XML-envelope verifiers, and splits the WhatsApp and
Microsoft Graph arms into an expected identifier and a JSON payload so the
identifier filters see both matches and mismatches.

## Running locally

`cargo fuzz` needs a nightly compiler with the `rust-src` component
(it compiles the targets with sanitizer instrumentation):

```sh
rustup toolchain install nightly --profile minimal --component rust-src
cargo install cargo-fuzz
```

Run each target for a bounded time (seconds per target):

```sh
cd fuzz
cargo +nightly fuzz run config_parse     -- -max_total_time=60
cargo +nightly fuzz run skill_frontmatter -- -max_total_time=60
cargo +nightly fuzz run gateway_frame    -- -max_total_time=60
cargo +nightly fuzz run platform_webhook -- -max_total_time=60
```

Corpora and crash artifacts are written under `fuzz/corpus/<target>/` and
`fuzz/artifacts/<target>/`. When a crash is found, minimize it with
`cargo +nightly fuzz tmin <target> <artifact>` and add the reduced input to
`fuzz/corpus/<target>/` as a regression case. Continuous integration runs a
short smoke pass on pull requests and a longer weekly pass; see
`.github/workflows/fuzz.yml`.

`fuzz/Cargo.lock` is committed as the standalone lockfile of this crate: it
pins the fuzz dependencies without touching the root `Cargo.lock` or the
`supply-chain/` vet metadata. Only `target/`, `corpus/`, `artifacts/`, and
`coverage/` are gitignored.
