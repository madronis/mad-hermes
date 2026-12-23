# Governance

This document describes how decisions are made in this project - an
unofficial Rust port of Hermes Agent maintained independently of the
upstream project. It is written to be transparent: anyone can see who
decides what, on what evidence, and how to appeal.

## 1. Roles

- **Contributor.** Anyone who submits a change. Contributors follow
  `CONTRIBUTING.md`, the Code of Conduct, and keep the verification set
  (`make check`, plus the web checks when `web/` changes) green.
- **Reviewer.** A contributor with authority to review pull requests.
  Reviewers are listed as part of `TODO(owner):maintainers`.
- **Maintainer.** A reviewer with merge authority and responsibility for
  release execution, upstream synchronization, and advisory handling.
  Maintainers are listed as `TODO(owner):maintainers` until the owner
  records them; changes to the maintainer list are made by consensus of
  the existing maintainers, recorded in a pull request that updates
  `MAINTAINERS.md`.
- **Release manager.** The maintainer who executes a given release. Any
  maintainer may act as release manager.
- **Lead maintainer.** The benevolent maintainer of last resort
  (`TODO(owner):maintainers`). The lead maintainer breaks deadlocks, holds
  the tie-breaking vote on contested changes, and is accountable to the
  community for using it sparingly and transparently.

At least two maintainers are expected at all times so that no single
person is a continuity or security-sign-off bottleneck; the secondary
maintainer arrangement is tracked as `TODO(owner):maintainers` and
`TODO(owner):secondary-maintainer-access` in `docs/OWNER_ACTIONS.md`.

## 2. Decision process

### 2.1 Ordinary changes

One approving review plus green CI (formatting, clippy with warnings
denied, the workspace test suite, and the web checks when `web/` changes).
Maintainers practice lazy consensus: silence from other maintainers after
a review is approval, not obstruction.

### 2.2 Changes that need an RFC

An RFC (request for comments) is a design document posted as a pull
request against `docs/` describing a problem, the proposed solution, the
alternatives considered, and the security and parity consequences. An RFC
is required for:

- changes to a security boundary described in `SECURITY.md` (approvals,
  confinement, SSRF, pinning, redaction, authentication);
- breaking changes to the CLI, configuration schema, gateway protocols,
  or persisted formats;
- changes to the upstream synchronization or mirroring policy;
- new release targets, signing or attestation changes, or distribution
  channels;
- changes to this governance document, the Code of Conduct, or the
  license posture.

RFC lifecycle: **proposed** (open for comment, minimum one week or until
substantive comments resolve) → **accepted** or **declined** (maintainer
consensus, recorded in the RFC with the rationale) → **implemented**
(tracked to completion by normal changes). Every RFC decision - including
rejections - stays in the repository history so the reasoning is public.

### 2.3 Changes to security boundaries

Reviews of boundary-touching changes must explicitly record which
boundary moved and why the new state still fails closed. Regressions that
weaken a boundary are not merged without a corresponding `SECURITY.md`
update. The author of the change cannot be its sole reviewer for these
changes.

### 2.4 Disagreements

Disagreements are resolved by maintainer consensus on the pull request or
RFC. If consensus cannot be reached, the lead maintainer makes the final
call and records the reasoning in the thread. There is no separate
governance body.

## 3. Review policy

- Every pull request requires at least one review before merge.
- Reviews verify claims: reviewers run or read the evidence that the
  verification set passes rather than trusting the description.
- Security-boundary changes require a maintainer who did not author the
  change (see §2.3).
- Changes that synchronize with upstream must keep `UPSTREAM.md`,
  `SYNC_STATE`, `UPSTREAM_CHANGELOG.md`, and `PARITY.md` consistent in the
  same change, and must not edit the mirrored `skills/`,
  `optional-skills/`, and `locales/` trees (the sole exception is
  `locales/_keys.desktop.json`).
- The branch must never reintroduce a Python runtime outside the mirrored
  trees; any change that does is rejected.

## 4. Release process and security sign-off

Releases follow `VERSIONING.md`:

1. The workspace version in `Cargo.toml` is bumped and merged.
2. The release manager tags `v{version}` on the release commit. The
   release workflow fails closed on any tag that does not match the
   workspace version.
3. The release workflow builds the supported targets from the pinned
   toolchain, generates and policy-gates a CycloneDX SBOM per target,
   keyless-signs every archive, SBOM, and checksum file with Sigstore,
   and records SLSA build-provenance attestations.
4. **Security release sign-off.** Before the GitHub Release is created, a
   fail-closed `verify` job must pass - checksums, signatures, and
   attestations re-verified - and the release manager confirms on the
   release thread that:
   - no known unpatched vulnerability affecting the release is pending
     coordinated disclosure;
   - every security fix included lists its advisory or report reference;
   - the SBOM policy gate passed (no banned telemetry SDK, no Python or
     Node.js runtime dependencies in the shipped binary).
   A maintainer who did not author the underlying security fixes
   countersigns where the fix set is security-relevant. Published
   releases are immutable and are never re-tagged.
5. Consumers verify artifacts as described in `SECURITY.md`.

Security fixes are released as patch versions. Maintainers do not discuss
unresolved vulnerabilities in public issues; communication happens on the
advisory thread (see `SECURITY.md` for reporting and disclosure windows).

## 5. Transparency commitments

- All non-security decisions happen in public issues, pull requests, and
  RFCs on this repository. No individual contact information is published
  or used for project decisions.
- Contact points and named maintainers are recorded through the
  `TODO(owner)` register in `docs/OWNER_ACTIONS.md`; placeholders are
  replaced by the owner, never guessed or fabricated.
- The roadmap (`ROADMAP.md`) records status truthfully, including what is
  not yet done and what is blocked on owner decisions.
- This project is an unofficial Rust port of Hermes Agent. It never
  claims official upstream status; attribution is maintained in `NOTICE`,
  `UPSTREAM_ATTRIBUTION.md`, and `LICENSE`.

## 6. Changes to governance

Changes to this document require an RFC (§2.2) and maintainer consensus,
merged through the same review policy as any other change.
