# Upstream parity tracking

This port does not guess at its distance from upstream — it records it, and
the record is machine-checked. Four artifacts carry the tracking state:

| Artifact | What it records |
|---|---|
| `SYNC_STATE` | The upstream repository and the exact merge-base commit this branch actually contains. |
| `UPSTREAM.md` | How history is shared with upstream, and a disposition log mapping upstream ranges to ported, tracked, or out-of-scope outcomes. |
| `UPSTREAM_CHANGELOG.md` | Upstream pull requests mapped to the commits that ported or accounted for them; regenerate with `scripts/update-upstream-changelog.sh --write`. |
| `PARITY.md` | The per-feature parity matrix against the pinned upstream baseline, with status, evidence, and follow-ups. |

Any change that synchronizes with upstream must keep all four consistent.

## Deterministic golden contracts

Behavior that claims parity is pinned by golden contracts under
`tests/parity/` — 46 fixture families containing 1,937 recorded cases. Most
families are one JSON contract file carrying its upstream source revision, a
stable family identifier, and an ordered array of named cases; the two
gateway lane fixtures — `gateway_prompt_submit_contract.json` and
`gateway_ws_rpc_contract.json` — instead carry structured contract tables. A
checked-in golden test per family evaluates the contract twice and compares
byte-identical results, so a pass means the behavior is both correct and
deterministic.

Examples of what the families pin:

- `cli_commands_contract.json` — the CLI hierarchy exercised through `--help`
  across 543 upstream paths and 114 local paths.
- `config_keys_contract.json` — the canonical upstream default configuration
  schema (1,197 paths) with round-trip and unknown-key classification.
- `gateway_ws_rpc_contract.json` — the complete 73-method WebSocket JSON-RPC
  lane table and its exclusions.
- `browser_url_policy_contract.json` — fail-closed navigation scheme,
  credential, and private-literal rejection.

Fixture hygiene itself is tested: `tests/parity_provenance.rs` validates
upstream provenance, derivation descriptions, and filesystem hygiene for
every fixture, so a change that adds or edits contracts must keep that suite
green. `tests/parity/README.md` documents the fixture format and the full
family-to-test mapping.

## The machine-checked inventory ledger

> **Status:** `UNVERIFIED` until it lands in your checkout — the ledger and
> its check are planned additions (`docs/parity/inventory_ledger.json`
> validated by `tests/parity_ledger.rs`).

The matrix and fixtures say *what* is implemented; the inventory ledger says
*where it is reachable*. For every upstream feature it records one of:

- **binary-wired** (`verified_binary`): the feature has a concrete entrypoint
  in the shipped binary and, for platform adapters, a live route in
  `crates/hermes-gateway/src/server.rs`. The check refuses this
  classification unless at least one test target and a concrete entrypoint
  are listed.
- **library-only adapter** (`library_tested_only`): the implementation exists
  and is unit-tested in a crate, but no live route exposes it — for example a
  platform adapter that exists in `hermes-platforms` without a gateway route
  wired for it. The check rejects any attempt to record such an adapter as
  binary-wired.

The distinction matters to users: a platform that is only a library adapter
cannot be reached by running the binary, whatever the parity matrix says
about the code existing. The ledger keeps that honest per item, against the
same pinned upstream baseline as `SYNC_STATE`.

## Known gaps, stated plainly

- A subset of upstream's subsystem surface is deliberately out of scope for
  the pure-Rust workspace: hosted/portal, billing, and desktop-only
  upstream surfaces are recorded as such in `PARITY.md`.
- Upstream `config.yaml` compatibility is partial; the golden config schema
  records exactly which keys exist here.
- The WebSocket JSON-RPC dispatcher implements the full 73-method contract
  table from `gateway_ws_rpc_contract.json` one-for-one, asserted against
  the live dispatcher by the golden gateway test; what is left out — hosted
  billing, telemetry, and raw shell/CLI execution surfaces — is recorded as
  explicit exclusions in the same fixture.
- Open follow-ups (including macOS-specific `computer-use` support) are
  tracked as todo rows in `PARITY.md`.
