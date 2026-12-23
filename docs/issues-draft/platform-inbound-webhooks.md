---
title: Wire remaining hermes-platforms adapters into gateway webhooks
labels:
  - enhancement
  - parity
  - area:platforms
  - area:gateway
---

## Summary

`crates/hermes-platforms` ships nineteen platform adapters, and most of them
already implement their own inbound signature or token verification (for
example `X-Line-Signature` in `line.rs`, `X-Twilio-Signature` in `sms.rs`,
SHA-256 callback signatures in `feishu.rs`, SHA-1 `msg_signature` XML in
`wecom.rs` and `weixin.rs`, Ed25519 or HMAC verification in `qq.rs`, and
timestamped HMAC in `dingtalk.rs`). The gateway, however, only exposes two
dedicated inbound routes - `GET/POST /webhooks/whatsapp` and
`POST /webhooks/msgraph` - plus the generic `POST /webhooks/{platform}`
route in `crates/hermes-gateway/src/server.rs` (`webhook_inner`), whose
platform allowlist admits only `telegram`, `discord`, `slack`, `whatsapp`,
`msgraph`, and `webhook` under the shared `x-hermes-signature` scheme.

Adapters such as `line`, `sms` (Twilio), `feishu`, `wecom`, `weixin`, `qq`,
`dingtalk`, `google_chat`, `bluebubbles`, `email`, and `home_assistant`
therefore have verification logic that no HTTP route can reach.

## Tasks

- For each adapter that implements inbound verification, register a
  dedicated route in `router_from_runtime` (following the existing
  `whatsapp_webhook_verify`/`whatsapp_webhook_post` and `msgraph_webhook`
  pattern) and forward verified payloads into the existing
  `process_webhook_message` pipeline.
- Keep the generic `/webhooks/{platform}` allowlist unchanged; new routes
  are per-platform because each uses its own signature scheme.
- Preserve the security invariants already enforced for WhatsApp and
  Microsoft Graph: constant-time verification, bounded payload sizes,
  pairing-gated replies, event-id deduplication, and redacted error
  responses.
- Add loopback end-to-end tests in `crates/hermes-gateway/src/server.rs`
  alongside the existing `raw_http_post` webhook tests: bind the server on
  a random loopback port, POST signed and unsigned payloads, and assert
  acceptance, rejection, replay refusal, and ledger deduplication.
- Update the gateway row in `PARITY.md` and the route table in
  `tests/parity/README.md`-adjacent docs if the WebSocket RPC surface
  grows to expose the new platforms.

## Acceptance criteria

- Every adapter listed above either has a reachable inbound route or an
  explicit documented decision not to (for send-only adapters).
- Unsigned, stale, malformed, and replayed deliveries are rejected with
  the correct status codes; no secret material appears in any response.
- Loopback tests cover each new route end to end without network access.

## Test commands

```bash
cargo test -p hermes-platforms --locked
cargo test -p hermes-gateway --locked webhook
cargo test --workspace --locked
```
