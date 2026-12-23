# Maintainers

Governance and operating policy for the `madronis/mad-hermes` repository.
All coordination happens through GitHub issues, pull requests, and
security advisories on this repository; no individual contact
information is published or used for project decisions.

## Roles

- **Contributor:** anyone who submits a change. Contributors follow
  `CONTRIBUTING.md` and keep the verification set green.
- **Reviewer:** a contributor with authority to review pull requests.
  Every pull request requires at least one review before merge; changes
  that touch a security boundary described in `SECURITY.md` require a
  review from a maintainer who did not author the change.
- **Maintainer:** a reviewer with merge authority and responsibility
  for release execution, upstream synchronization, and advisory
  handling. Maintainers are added or removed by consensus of the
  existing maintainers, recorded in a pull request that updates this
  document's review expectations if needed.
- **Release manager:** the maintainer who executes a release. Any
  maintainer may act as release manager for a given release.

## Decision process

- Ordinary changes: one review plus green CI (formatting, clippy with
  warnings denied, the workspace test suite, and the web checks when
  `web/` changes).
- Changes to approval, confinement, or network boundaries: review
  explicitly records which boundary moved and why the new state fails
  closed. Regressions that weaken a boundary are not merged without a
  corresponding `SECURITY.md` update.
- Disagreements are resolved by maintainer consensus on the pull
  request. There is no separate governance body.

## Upstream synchronization policy

This repository is a Rust port of an upstream implementation, and it
shares git history with it. Synchronization is a maintainer activity
and follows these rules:

1. `SYNC_STATE` records the upstream repository and the merge-base -
   the upstream commit this branch actually contains. It is advanced
   only through reviewed merges of upstream; it is never edited
   independently.
2. The `skills/`, `optional-skills/`, and `locales/` trees are
   mirrored byte for byte from upstream and are never edited on this
   branch. The single exception is `locales/_keys.desktop.json`, the
   locale key manifest for this branch's own web dashboard.
3. Upstream changes are incorporated by porting them crate by crate
   under the workspace's fail-closed boundaries. The port reuses the
   boundary design rather than the upstream implementation details, and
   carries local regression coverage.
4. Every synchronized upstream range is accounted for: ported changes
   are recorded in `PARITY.md`, and ranges with no counterpart in this
   workspace are recorded in `UPSTREAM.md` with the evidence that no
   such subsystem exists here.
5. `UPSTREAM_CHANGELOG.md` is regenerated with
   `scripts/update-upstream-changelog.sh --write` in the same change
   that lands a synchronization or a port, so the upstream-to-port
   mapping never drifts.
6. The branch carries no Python runtime: upstream's Python
   implementation is not restored by merges, and any change that
   reintroduces one is rejected.

## Release process

Releases follow `VERSIONING.md`:

1. The workspace version in `Cargo.toml` is bumped and merged.
2. The release manager tags `v{version}` on the release commit. The
   release workflow refuses a tag that does not match the workspace
   version.
3. The release workflow builds the four supported targets from the
   toolchain pinned by `rust-toolchain.toml`, generates a CycloneDX
   SBOM per target, enforces the SBOM guarantees, keyless-signs every
   archive, SBOM, and checksum file with Sigstore, and records SLSA
   build-provenance attestations.
4. A fail-closed `verify` job must pass - signatures, checksums, and
   attestations are all re-verified - before the GitHub Release is
   created.
5. Consumers verify artifacts as described in `SECURITY.md`
   ("Release Artifact Verification").

## Security handling

- Vulnerability reports follow the coordinated disclosure process in
   `SECURITY.md` (90-day window, credit by default).
- A security fix is released as a patch version; see `VERSIONING.md`.
- Maintainers do not discuss unresolved vulnerabilities in public
   issues; communication happens on the advisory thread.
