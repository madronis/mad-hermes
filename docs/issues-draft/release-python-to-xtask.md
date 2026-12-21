---
title: Remove the remaining Python from release automation
labels:
  - enhancement
  - ci
---

## Current state

`xtask sbom` and `xtask package` are landed in `xtask/`, and both former
Python helper scripts have been deleted. The repository has no Python files
outside `skills/` and `optional-skills/`.

## Remaining follow-up

The release workflow still uses inline Python snippets in
`.github/workflows/release.yml`, with `actions/setup-python` providing the
interpreter. Port those snippets to Rust or shell and remove the Python setup
steps so release jobs no longer install or invoke Python.

## Acceptance criteria

- `.github/workflows/release.yml` contains no Python setup or invocation.
- Existing release, SBOM, packaging, installer, and SBOM-policy checks pass.
- `scripts/check-no-python.sh` continues to report zero Python files outside
  the two skill trees.
