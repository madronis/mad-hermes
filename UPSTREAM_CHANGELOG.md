# Upstream changelog

Upstream pull requests and the pinned baseline, mapped to the commits on
this branch that ported or accounted for them. Rows are ordered newest
port first; the upstream side is limited to commits reachable from the
`SYNC_STATE` merge-base.

- Upstream: the upstream Hermes repository
- Baseline merge-base (`SYNC_STATE`): `03425d7634dfdbb7975386bcf4d44bbd205a4d08`
- Regenerate with `scripts/update-upstream-changelog.sh --write`
  (or use `--check` to fail on drift).

| Upstream PR / Commit | Rust Port Commit | Summary |
|---|---|---|
| `03425d7634df` (baseline per `SYNC_STATE`) | `9c2cdda07b07` | feat(security,parity,sync): harden 4 security waves, graduate MCP OAuth, and sync 03425d7634df |
| `#174334` `85a83eb2e976` Merge pull request #174334 from upstream/fix/hermes-agent-main-02a2e7bf-remove | `49f8f0993752` | merge(upstream): record sync to upstream/hermes-agent@05c4b8c8030 |
| `#174336` `8b49bf576dc1` Merge pull request #174336 from upstream/fix/hermes-agent-main-02a2e7bf-strip | `49f8f0993752` | merge(upstream): record sync to upstream/hermes-agent@05c4b8c8030 |
| `#174349` `fc64a5dfb5fe` Merge pull request #174349 from upstream/fix/plugin-manifest-source | `49f8f0993752` | merge(upstream): record sync to upstream/hermes-agent@05c4b8c8030 |
| `#172926` `9be65bdb9340` feat(plugins): expose profile-owned speech and media operations (#172926) | `fd212bfc1aa8` | docs: sync upstream 62d8d8523fc0 and fix unsafe_code badge |
| `#172747` `46c7ec589e6b` feat(terminal): let providers wrap the managed shell (#172747) | `c54c0f3d61de` | docs: sync upstream tracking through 1032a3b694f4 |
| `#172880` `1032a3b694f4` feat(plugins): expose profile inventory and typed delegation events (#172880) | `c54c0f3d61de` | docs: sync upstream tracking through 1032a3b694f4 |
| `#172218` `c317008c173a` Merge pull request #172218 from upstream/fix/skills-hub-replaces-same-named | `03fa3f8a0958` | Sync through a34e8e1836c3 and add Skills Hub --force install gate |
| `#172213` `481b26ece69b` Merge pull request #172213 from upstream/deps/minor-patch-2026-12-17 | `2f0ff86638d9` | docs(skills,upstream): mirror PR #172213 skill pins and sync UPSTREAM.md through 481b26ece69b (0 behind) |
