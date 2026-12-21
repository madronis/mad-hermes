# Upstream changelog

Upstream pull requests and the pinned baseline, mapped to the commits on
this branch that ported or accounted for them. Rows are ordered newest
port first; the upstream side is limited to commits reachable from the
`SYNC_STATE` merge-base.

- Upstream: the upstream Hermes repository
- Baseline merge-base (`SYNC_STATE`): `0ce8cd7912a0c270cd4f9327d3ed0bf535451175`
- Regenerate with `scripts/update-upstream-changelog.sh --write`
  (or use `--check` to fail on drift).

## Sync range `7945d567ccb..0ce8cd7912a`

**Range:** 4 commits, 60 files; disposition `ported` / `N/A`.

**Ported in Rust:**

- `3cfa0e09936` + `50610585a74` clean startup context-file prompt-injection scanning with Unicode NFKC normalization and a 128-entry SHA-256 LRU digest cache shared across fresh sessions (`crates/hermes-security/src/context_scan.rs`, `crates/hermes-agent/src/prompt.rs`).

**Intentionally out of scope / N/A:**

- `3f021e84b86` (#174238) desktop Connect/Install chat cards and excluded desktop shared-metrics.
- `0ce8cd7912a` (#174305) desktop narrow-window header. Electron desktop / zero-telemetry excluded; zero Python runtime files added.

| Upstream PR / Commit | Rust Port Commit | Summary |
|---|---|---|
| `0ce8cd7912a` (baseline per `SYNC_STATE`) | `c442464dd11` | merge(upstream): record sync to NousResearch/hermes-agent@0ce8cd7912a |
| `#172926` `9be65bdb9340` feat(plugins): expose profile-owned speech and media operations (#172926) | `fd212bfc1aa8` | docs: sync upstream 62d8d8523fc0 and fix unsafe_code badge |
| `#172747` `46c7ec589e6b` feat(terminal): let providers wrap the managed shell (#172747) | `c54c0f3d61de` | docs: sync upstream tracking through 1032a3b694f4 |
| `#172880` `1032a3b694f4` feat(plugins): expose profile inventory and typed delegation events (#172880) | `c54c0f3d61de` | docs: sync upstream tracking through 1032a3b694f4 |
| `#172218` `c317008c173a` Merge pull request #172218 from upstream/fix/skills-hub-replaces-same-named | `03fa3f8a0958` | Sync through a34e8e1836c3 and add Skills Hub --force install gate |
| `#172213` `481b26ece69b` Merge pull request #172213 from upstream/deps/minor-patch-2026-12-17 | `2f0ff86638d9` | docs(skills,upstream): mirror PR #172213 skill pins and sync UPSTREAM.md through 481b26ece69b (0 behind) |

## Sync range `b938355219d..7945d567ccb`

**Ported in Rust:**

- `provider_auth_health` core (`crates/hermes-providers/src/auth_health.rs`).
- `00a2a374317` home-credential file media skip.
- `f586bcb245c` Claude Opus/Sonnet 5.6 catalog and mandatory-thinking omission.
- `8d1d4914d52` `input_id` cancel with principal-isolated pre-admission tombstones.
- `56f4a4363a3` Docker attachment pinning and partial `DeliveryOutcome::DeliveredIncomplete` reporting.
- `2d1afdef788` manual and automatic carry-aware session compression.

**Queued Rust follow-ups:**

- `19bc33670d1` `llm_http_response` plugin hook observer.

**Intentionally out of scope / N/A:**

- Electron desktop (`0e2ea7f77a7`, `03c0e52ea2a`, `7945d567ccb`).
- Python bare-`rg` cache (`32287442bf4`).
- External plugin catalog bump (`d02acbd7034`).
