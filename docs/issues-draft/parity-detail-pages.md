---
title: Add per-feature detail pages under docs/parity
labels:
  - documentation
  - parity
  - help wanted
---

## Summary

`PARITY.md` is a single dense matrix (67 rows across verified, ported,
diverged, and todo statuses) whose evidence cells compress test names,
fixture references, and known caveats into one line each. `tests/parity/README.md`
maps 43 golden fixtures (1,673 cases) to their harness files, but there is
no per-feature view linking a matrix row to its sources, tests, fixtures,
and remaining gaps.

## Tasks

- Create `docs/parity/` with one detail page per matrix area (for example
  `cli.md`, `core.md`, `security.md`, `storage.md`, `providers.md`, `skills.md`,
  `terminal.md`, `tools.md`, `agent.md`, `cron.md`, `gateway.md`, `tui.md`,
  `browser.md`, `media.md`, `sandbox.md`, `ecosystem.md`, `platforms.md`,
  `web.md`, and `packaging.md`).
- Each page expands every row of that area from `PARITY.md` with: the
  feature description, status with rationale, Rust locations, the golden
  fixtures covering it (from `tests/parity/README.md`), and explicitly
  remaining gaps (the `diverged` and `todo` rows must explain the decision).
- Link `PARITY.md` rows to their detail pages and link each detail page back
  to the matrix.
- Keep `docs/parity/README.md` as a generated-feeling index page listing
  every detail page with its row count and status totals.

## Acceptance criteria

- Every one of the 67 matrix rows appears in exactly one detail page, with
  status, locations, and evidence preserved (no softening of diverged or
  todo wording).
- The row total in each detail page matches the matrix, and the index
  totals match `PARITY.md` (59 verified, 2 ported, 3 diverged, 3 todo).
- No page invents features, tests, or fixtures that do not exist in the
  repository.

## Test commands

```bash
cargo test --test parity_provenance --locked
grep -c "^| " PARITY.md
```
