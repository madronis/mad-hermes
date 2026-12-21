# Upstream parity tracking

This guide explains how this repository measures and records parity with the upstream
Hermes Agent project. It is the companion to [`PARITY.md`](../../PARITY.md) (the matrix
itself) and [`UPSTREAM.md`](../../UPSTREAM.md) (how history is shared).

**The headline rule:** parity numbers here are a bootstrap inventory backed by recorded
evidence — never a claim of complete behavioral equivalence, and never a bare
"verified platforms" count. Anything not cited is not claimed.

## The four tracking mechanisms

### 1. `SYNC_STATE` — the pin

[`SYNC_STATE`](../../SYNC_STATE) records the upstream repository and the merge-base
commit this branch actually contains (`git merge-base HEAD upstream/main`). It is
refreshed with every reviewed merge of `upstream/main`. Upstream changes are disposed
per range in the disposition log in [`UPSTREAM.md`](../../UPSTREAM.md):
`ported`, `tracked`, or `N/A` (not applicable to this pure-Rust workspace).

### 2. `PARITY.md` — the subsystem matrix

[`PARITY.md`](../../PARITY.md) tracks **subsystems**, not individual upstream items, with
these statuses:

| Status | Meaning |
|---|---|
| `verified` | The implementation **and** in-tree regression coverage are backed by the recorded gate run named under *Recorded Rust evidence* in that file. |
| `ported` | The implementation or shared assets exist, without a specific passing record cited for that row. |
| `diverged` | An intentional, documented contract difference from upstream. |
| `todo` | Remaining work. |

Current snapshot: **67 rows — 59 `verified`, 2 `ported`, 3 `diverged`, 3 `todo`.** The
file also carries the script-derived upstream inventory (990 inventoried symbols across
tools, toolsets, CLI commands, config keys, gateway methods, web routes, prompt/error/
contract modules, and platforms) with per-category accounting of what is string-matched
in the Rust workspace.

### 3. `tests/parity/*.json` — golden fixture contracts

Item-level anchors. **45 checked-in fixture families hold 1,786 cases**; the contract is
fixed by [`tests/parity/README.md`](../../tests/parity/README.md):

- One UTF-8 JSON object per family with `upstream_sha`, `family`, `description`, and an
  ordered `cases` array of uniquely named records (two structured contract files use
  contract tables instead of `cases`).
- Fixtures use only fixed inputs from the pinned upstream revision — no network access,
  wall-clock time, random values, or environment-dependent data; any future seeded input
  uses a fixed seed.
- Each family is consumed by a checked-in golden test under
  `crates/hermes-*/tests/parity_golden*.rs`, or by
  `tests/parity_golden_cli_commands.rs` for the root CLI command contract, evaluated
  **twice** with byte-identical results.
- [`tests/parity_provenance.rs`](../../tests/parity_provenance.rs) (15 tests) validates
  provenance metadata, derivation descriptions, and filesystem hygiene for every
  fixture; `parity_counts_match_tree` keeps the documented counts from drifting.

### 4. `docs/parity/inventory_ledger.json` — the machine-checked ledger (upcoming)

The inventory above is currently script-derived and recorded by hand. A machine-checked
ledger at `docs/parity/inventory_ledger.json` is planned: a generated, diff-reviewable
register of every inventoried upstream item with its disposition and evidence reference,
checked in CI so the counts cannot drift silently. Its coverage ratio is defined as:

```text
parity ratio = verified / (total - not_applicable)
```

- `total` — every inventoried upstream item, all categories.
- `not_applicable` — items that cannot apply to this port by design (hosted billing,
  desktop Electron/portal surfaces, upstream Python-only infrastructure).
- `verified` — items whose implementation and coverage are backed by a recorded gate
  run.

Items marked `ported`, `diverged`, or `todo` are **excluded from the numerator**, not
hidden from the denominator; `diverged` rows are deliberate and documented, never
counted as silent gaps. The ratio is always reported alongside the raw counts and the
recorded evidence — never as an unqualified percentage or a "100% parity" claim.

## Library-tested adapters vs binary-wired end-to-end routes

Platform parity is where the distinction matters most, so it is stated once, precisely:

- **Library-tested adapters.** `crates/hermes-platforms` provides 19 pure-Rust
  `PlatformAdapter` implementations and `crates/hermes-gateway` provides 4 more
  (Telegram, Discord, Slack, generic signed webhooks) — **23 adapters with
  library-level verification** (crate-local regression tests plus shared hardened
  primitives: DNS-pinned redirect-disabled clients, constant-time auth, `PairingGate`).
  A library-verified adapter is a claim about the adapter and its tests — nothing more.
- **Binary-wired end-to-end routes.** A smaller subset is actually wired through the
  shipped binary: the gateway's signed webhook routes
  (`POST /webhooks/{telegram,discord,slack,webhook}`,
  `GET`+`POST /webhooks/whatsapp`, `POST /webhooks/msgraph`), the supervised Telegram
  `getUpdates` long-poller, and the Slack Socket Mode runner. `hermes gateway platforms`
  reports configuration status for WhatsApp, MS Graph, ntfy, Matrix, and Mattermost.

Counting the 23 library adapters as "23 verified platforms" would overstate the
end-to-end wiring; counting only the wired routes would understate the library work.
`PARITY.md` is the source of truth for which row is which.

## Keeping parity records honest

When porting or changing a tracked surface:

1. Add or extend the `PARITY.md` row with the exact location and the evidence name.
2. Add or extend a `tests/parity/*.json` fixture (and its golden test) when a
   deterministic contract exists; update `tests/parity/README.md` and keep
   `parity_provenance` green.
3. Record the upstream range disposition in `UPSTREAM.md` and refresh `SYNC_STATE` on
   merge.
4. Never delete a `diverged` row; divergences are documented, not erased.

See [`docs/AUDIT.md`](../AUDIT.md) for the claim-by-claim audit of the baseline snapshot
(43 fixtures / 1,673 cases at the audited baseline; live [`PARITY.md`](../../PARITY.md) and
[`tests/parity/README.md`](../../tests/parity/README.md) hold 45 fixtures / 1,786 cases), and
[`docs/llms.txt`](../llms.txt) for the full documentation map.

## Generated parity row views

[`scripts/gen-parity-pages.sh`](../../scripts/gen-parity-pages.sh) regenerates the two
pages below from the [`PARITY.md`](../../PARITY.md) rows; run it with `--check` to fail
when either page is stale.

- [`by-status.md`](by-status.md) — every capability row grouped by status, with the parity
  formula and per-status counts.
- [`by-area.md`](by-area.md) — the same capability rows grouped by crate domain, with
  per-area verified and total counts.
