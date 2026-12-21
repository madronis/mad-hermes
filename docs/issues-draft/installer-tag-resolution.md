---
title: Replace sed JSON tag parsing in install.sh
labels:
  - good first issue
  - enhancement
---

## Summary

When `scripts/install.sh` resolves the latest release without an explicit
`--version`, it fetches the GitHub Releases API document and extracts
`tag_name` with a permissive `sed` substitution that assumes the JSON is
serialized in one specific shape (single-line, keys in a fixed order, no
nested `tag_name` fields). API responses are not a stable format, and the
same script already refuses to trust unverified inputs everywhere else.

## Tasks

- Replace the `sed` extraction with a stricter resolution path. Either:
  - resolve the latest tag from the `releases/latest` HTTP redirect
    (follow it and read the final URL's trailing `vX.Y.Z` segment), or
  - keep the API call but parse it with an explicit JSON tool when one is
    available, falling back with a clear error.
- Keep the existing `VERSION_PATTERN` validation and the fail-closed error
  when the resolved tag does not match `vX.Y.Z`.
- Keep the offline (`--offline-dir`) path completely unaffected.
- Extend `scripts/test_install.sh` with offline fixtures for the new
  resolution helper (well-formed response, missing field, and malformed
  payloads).

## Acceptance criteria

- No `sed` regular expression parses API JSON anywhere in the installer.
- Resolution fails closed with a specific message when the response is not
  shaped as expected.
- The full offline test suite passes.

## Test commands

```bash
bash scripts/test_install.sh
bash -n scripts/install.sh
```
