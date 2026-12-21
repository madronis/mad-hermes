---
title: Unify the two actions/checkout pin digests
labels:
  - good first issue
  - ci
---

## Summary

All workflow `uses:` lines are commit-pinned, but the `actions/checkout`
step is pinned to two different digests while both comments claim the same
version tag:

- `.github/workflows/rust-workspace.yml` uses
  `actions/checkout@f548e57e544e1ff5a4c46bf1e1b8685f8e4a348a` (two steps).
- `.github/workflows/release.yml` uses
  `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1`.

Exactly one of the two digests can be the commit the shared version comment
refers to; the other is stale or mislabeled, and neither workflow states
which is authoritative.

## Tasks

- Resolve the correct commit digest for the pinned version from the
  upstream `actions/checkout` tag metadata (do not trust either existing
  comment by default).
- Update all `actions/checkout` uses across both workflow files to a single
  digest with an accurate version comment.
- While editing, verify the remaining pinned actions still have their
  version comments in a consistent format.

## Acceptance criteria

- `grep -n "actions/checkout" .github/workflows/*.yml` shows the same digest
  in every use site.
- Every `uses:` line in both workflows remains commit-pinned (no bare tags).
- CI runs green on the pull request that unifies the pins.

## Test commands

```bash
grep -n "uses:" .github/workflows/rust-workspace.yml
grep -n "uses:" .github/workflows/release.yml
```
