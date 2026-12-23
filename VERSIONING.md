# Versioning

## Scheme

This repository follows [Semantic Versioning](https://semver.org/) with
`v`-prefixed tags (`vX.Y.Z`).

While the major version is `0`, the minor version carries breaking
changes and the patch version carries fixes and non-breaking changes.
The first `1.0.0` tag will mark the point where the surfaces below are
frozen to SemVer guarantees.

## What counts as the public interface

A release is breaking (minor bump before `1.0.0`, major bump after) if
it changes any of:

- the `hermes` CLI: subcommands, flags, defaults, exit codes, and the
  output contract of commands consumed programmatically;
- the configuration surface: the `config.yaml` schema, profile layout
  under the Hermes home, and environment variables read by the binary;
- the gateway HTTP, WebSocket, and webhook API served by
  `hermes gateway`/`hermes web`;
- the web dashboard protocol consumed by `web/dist` against the
  gateway;
- the archive layout, naming, or verification surface of release
  artifacts (see `SECURITY.md`, "Release Artifact Verification").

Internal crate APIs are not public interface: the workspace is not
published to a registry and every crate is versioned together.

## Source of truth

The release version is `[workspace.package].version` in `Cargo.toml`,
inherited by every crate and embedded in the binary. A release tag must
be exactly `v{workspace version}`; the release workflow fails closed on
a mismatch, so the tag can never describe a different version than the
one embedded in the shipped binaries.

## Release cadence and upstream pin tracking

This repository's version tracks the Rust port, not the upstream
project. Upstream changes reach this branch through the synchronization
process in `MAINTAINERS.md`; they are released under this repository's
version when ported, not under upstream's own numbering.

`SYNC_STATE` records the upstream merge-base each release was built
against, and `UPSTREAM_CHANGELOG.md` maps the upstream pull requests
accounted for at that pin. Neither file changes the version number on
its own; they document provenance.

A release whose only changes are upstream synchronization with no
portable behavior change may be a patch release.

## Security patch releases

A fix for a vulnerability in a released version:

1. lands on the release branch first, coordinated through the
   disclosure process in `SECURITY.md`;
2. is released as a patch bump of the affected minor
   (`vX.Y.(Z+1)`, e.g. `v1.2.3` -> `v1.2.4`) unless the fix itself
   changes public interface;
3. is published with a GitHub security advisory (GHSA) listing the
   affected version range and the fixed version; and
4. appears in `UPSTREAM_CHANGELOG.md` if the underlying issue
   originates from upstream, with a note if upstream has no fix at the
   time of release.

## Deprecation

A CLI flag or configuration key is deprecated by documentation for one
minor release before removal; removal is a breaking change. Gateway
API fields are never silently repurposed - a changed meaning is a new
field with the old one deprecated.
