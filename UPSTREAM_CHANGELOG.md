# Upstream changelog

Upstream pull requests and the pinned baseline, mapped to the commits on
this branch that ported or accounted for them. Rows are ordered newest
port first; the upstream side is limited to commits reachable from the
`SYNC_STATE` merge-base.

- Upstream: the upstream Hermes repository
- Baseline merge-base (`SYNC_STATE`): `06b6d740e70a81d85aa00f40cf97ad8e4d095fcd`
- Regenerate with `scripts/update-upstream-changelog.sh --write`
  (or use `--check` to fail on drift).

| Upstream PR / Commit | Rust Port Commit | Summary |
|---|---|---|
| `06b6d740e70a` (baseline per `SYNC_STATE`) | `3726a2e3d5b1` | chore(sync): merge upstream 06b6d740e70a |
| `#172926` `9be65bdb9340` feat(plugins): expose profile-owned speech and media operations (#172926) | `fd212bfc1aa8` | docs: sync upstream 62d8d8523fc0 and fix unsafe_code badge |
| `#172747` `46c7ec589e6b` feat(terminal): let providers wrap the managed shell (#172747) | `c54c0f3d61de` | docs: sync upstream tracking through 1032a3b694f4 |
| `#172880` `1032a3b694f4` feat(plugins): expose profile inventory and typed delegation events (#172880) | `c54c0f3d61de` | docs: sync upstream tracking through 1032a3b694f4 |
| `#172218` `c317008c173a` Merge pull request #172218 from upstream/fix/skills-hub-replaces-same-named | `03fa3f8a0958` | Sync through a34e8e1836c3 and add Skills Hub --force install gate |
| `#172213` `481b26ece69b` Merge pull request #172213 from upstream/deps/minor-patch-2026-12-17 | `2f0ff86638d9` | docs(skills,upstream): mirror PR #172213 skill pins and sync UPSTREAM.md through 481b26ece69b (0 behind) |
