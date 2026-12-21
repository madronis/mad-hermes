<!-- Pull request template for this port of Hermes Agent. -->

## Summary

<!-- One-paragraph description of the change and the motivating behavior. -->

## Change type

<!-- Check the smallest category that applies. -->

- [ ] Bug fix
- [ ] New capability
- [ ] Upstream synchronization or parity port
- [ ] Security-relevant change (touches a `SECURITY.md` boundary)
- [ ] Documentation, governance, or release tooling
- [ ] Other

## Verification

<!-- Every PR must state the evidence, not the intention. -->

- [ ] `make check` passes locally (fmt-check + clippy with warnings denied + workspace tests).
- [ ] `make check-all` passes (required when `web/` changed: lint, typecheck, tests, build).
- [ ] `cargo test --test parity_provenance --locked` passes (required when `tests/parity/` changed).
- [ ] Supply-chain checks run when dependencies changed (`cargo audit`, `cargo deny check`, `cargo vet --locked`).

## Parity checklist (required for upstream synchronization or parity ports)

- [ ] `UPSTREAM.md`, `SYNC_STATE`, and `UPSTREAM_CHANGELOG.md` are consistent in this same change.
- [ ] `PARITY.md` rows are updated for every ported or accounted-for capability.
- [ ] The mirrored trees `skills/`, `optional-skills/`, and `locales/` are untouched (sole exception: `locales/_keys.desktop.json`).
- [ ] Golden parity fixtures are added or updated with provenance metadata for any ported behavior.
- [ ] No Python runtime is (re)introduced outside the mirrored trees.

## Security checklist (required when a `SECURITY.md` boundary is touched)

<!-- Name the boundary below: approvals, PathPolicy confinement, SSRF,
     SHA-256 pinning, redaction/secret handling, gateway authentication,
     webhook verification, dashboard CSP, or "none". -->

- Boundary touched: <!-- name it, or write "none" -->
- [ ] The change keeps the boundary fail-closed; the review records which boundary moved and why the new state still fails closed.
- [ ] `SECURITY.md` is updated if the boundary's documented behavior changed.
- [ ] A maintainer who did not author this change will review it before merge.

## Hygiene

- [ ] Commit messages follow Conventional Commits (`type(scope): subject`).
- [ ] One logical change per pull request.
- [ ] No secrets, credentials, or generated lockfiles (outside `Cargo.lock` and `web/package-lock.json`) are committed.
- [ ] No new `unsafe` code (the workspace forbids `unsafe_code`).

## Developer Certificate of Origin

By submitting this pull request, I certify that I wrote or otherwise have
the right to submit the contribution under the MIT license, and that the
contribution complies with the [Developer Certificate of Origin](https://developercertificate.org/)
(DCO) version 1.1. Every commit must carry the DCO sign-off: create commits
with `git commit -s`, which appends the standard DCO sign-off trailer to
the commit message using the name and email of the commit author as
configured in Git. Existing commits can gain the sign-off with
`git rebase --signoff` or `git commit --amend -s` before the pull request
is submitted.

- [ ] Every commit in this pull request carries a DCO sign-off added via `git commit -s` matching its author.
