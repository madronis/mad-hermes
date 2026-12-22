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
| `mcp_message_parse` | `hermes-tools`, `hermes-core` | MCP JSON-RPC request/response/error decode, remote tool manifests with SHA-256 pin verification, CIMD client-id URL validation, MCP server entries and full config validation, YAML alias pre-scan |
| `cli_arg_parse` | `hermes-tools`, `hermes-core` | Connector target normalization, secret hygiene, status/action filters, toolset aliases and tool-name canonicalization, environment-reference extraction, MCP launcher commands and endpoints, config dot-path reads and mutations |

Every target caps its input at 64 KiB. Targets that parse text either require
valid UTF-8 or decode the bytes lossily, so the parsers are exercised only
within the sizes and shapes they accept in production. `platform_webhook`
spends its first byte on platform dispatch, decodes text roles lossily so
invalid bytes still reach the parsers, feeds raw bytes to the signature and
XML-envelope verifiers, and splits the WhatsApp and Microsoft Graph arms into
an expected identifier and a JSON payload so the identifier filters see both
matches and mismatches. `mcp_message_parse` runs JSON-RPC, tool-manifest, and
server-config decoders on the same lossily decoded payload, and
`cli_arg_parse` splits its payload into a dot-path key/value pair while also
feeding the complete text to the JSON argument validators.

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
cargo +nightly fuzz run config_parse       -- -max_total_time=60
cargo +nightly fuzz run skill_frontmatter  -- -max_total_time=60
cargo +nightly fuzz run gateway_frame      -- -max_total_time=60
cargo +nightly fuzz run platform_webhook   -- -max_total_time=60
cargo +nightly fuzz run mcp_message_parse  -- -max_total_time=60
cargo +nightly fuzz run cli_arg_parse      -- -max_total_time=60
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
