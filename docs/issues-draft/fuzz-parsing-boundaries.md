---
title: Add fuzz targets for signature and config parsers
labels:
  - security
  - enhancement
  - area:gateway
  - area:platforms
---

## Summary

Every inbound message path eventually funnels through a hand-written parser
or signature verifier that runs on untrusted bytes, but the workspace has no
fuzzing harness at all (no `fuzz/` directory, no `cargo-fuzz` targets). The
highest-value surfaces to fuzz first are:

- Webhook signature framing in `crates/hermes-gateway/src/server.rs`:
  `canonical_webhook_signing_bytes`, `validate_webhook_timestamp`, and
  `verify_hermes_webhook_headers` (length-prefixed HMAC inputs, timestamp
  digits, event-id reconciliation).
- Per-platform signature verification in `crates/hermes-platforms/src/`:
  the `verify_webhook_signature` implementations in `dingtalk.rs`, `feishu.rs`,
  `line.rs`, `qq.rs`, `sms.rs`, `wecom.rs`, and `weixin.rs`, plus the
  envelope/XML parsing in `wecom.rs` and `weixin.rs`.
- Hardened YAML pre-parsing in `crates/hermes-core/src/yaml.rs`
  (`reject_yaml_aliases`), which guards every profile and configuration
  load performed by `crates/hermes-core/src/config.rs`.
- Environment decoding in `crates/hermes-core/src/systemd_env.rs`, whose
  golden contract lives in `tests/parity/systemd_env_decode_contract.json`.

## Tasks

- Add a `fuzz/` workspace member following the `cargo-fuzz` layout with one
  target per listed surface (for example `webhook_signature`, `platform_signatures`,
  `yaml_guard`, and `systemd_env`).
- Seed each target with the existing golden fixtures under `tests/parity/`
  and keep corpora checked in under `fuzz/corpus/`.
- Keep the new crate out of the shipped build (exclude it from the release
  binary path; `cargo build --release --locked --bin hermes` must be
  unaffected).
- Regenerate `docs/ARCHITECTURE.md` with `scripts/gen-architecture.sh` once
  the workspace member list changes.

## Acceptance criteria

- Each target runs for a bounded time (for example 60 seconds) with zero
  crashes, panics, or timeouts on the seed corpus.
- Any discovered defect is fixed in the parser, not suppressed in the
  target.
- The workspace still passes `make check` with the new member excluded from
  lint policy only if needed, and the exclusion is documented.

## Test commands

```bash
cargo +nightly fuzz run webhook_signature -- -max_total_time=60
cargo +nightly fuzz run yaml_guard -- -max_total_time=60
cargo +nightly fuzz run systemd_env -- -max_total_time=60
cargo test --workspace --locked
```
