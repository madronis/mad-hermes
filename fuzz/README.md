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

Every target caps its input at 64 KiB and only parses valid UTF-8, so the
parsers are exercised within the sizes they accept in production.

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
```

Corpora and crash artifacts are written under `fuzz/corpus/<target>/` and
`fuzz/artifacts/<target>/`. When a crash is found, minimize it with
`cargo +nightly fuzz tmin <target> <artifact>` and add the reduced input to
`fuzz/corpus/<target>/` as a regression case. Continuous integration runs a
short smoke pass on pull requests and a longer weekly pass; see
`.github/workflows/fuzz.yml`.

The first local run generates `fuzz/Cargo.lock`, which is intentionally
gitignored along with `target/`, `corpus/`, `artifacts/`, and `coverage/`.
