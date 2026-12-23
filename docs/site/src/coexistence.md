# Coexistence with upstream Python Hermes

This port is designed to run side-by-side with an upstream Python Hermes
installation on the same machine. That is harder than it sounds: both projects
install a binary named `hermes`, both default to the `~/.hermes` profile root,
and both keep a SQLite database named `state.db` there. This chapter explains
what keeps the two apart today, what is planned, and how to move data from one
to the other without ever mutating the source installation.

## Keep the profiles separate

The single most effective safety measure is a distinct profile root:

```bash
export HERMES_HOME="$HOME/.hermes-rust"
```

`HERMES_HOME` relocates the entire profile - `config.yaml`, the `.env` secret
store, `state.db`, skills, and memory - so nothing this port writes can land
inside an upstream installation's directory. Set it in your shell profile
before the first `hermes setup`.

## SQLite ownership guard

Database ownership is recorded in SQLite's `PRAGMA application_id` header
field (`crates/hermes-storage/src/schema.rs`). Rust-created databases carry
a dedicated magic value, and schema initialization performs a **read-only
ownership preflight before any DDL or migration**:

- a database already carrying this port's `application_id` is opened
  normally;
- a database whose header carries **another application's id** - for example
  an upstream Python `state.db` - is refused with a fail-closed error that
  says so explicitly and points to the read-only import instead; the schema
  tests assert the refused file is left byte-for-byte unchanged, and it is
  never migrated in place;
- a database with no `application_id` is accepted only when every user table
  belongs to this port's known schema (pre-stamp databases); anything else is
  refused.

Connection-local settings (busy timeout, foreign keys) never write to the
file, and journal-mode settings that do persist state are applied only after
the preflight has accepted the database. The schema version itself is tracked
in a `schema_version` table rather than `PRAGMA user_version`, keeping
migration history inspectable and transactional.

## Read-only import from an upstream home

Moving data in is a first-class, non-destructive workflow:

```bash
# Plan only: prints what would be imported; mutates nothing.
hermes import --from hermes ~/path/to/upstream-home

# Apply the planned import into the active profile.
hermes import --from hermes ~/path/to/upstream-home --apply
```

The importer (`crates/hermes-ecosystem/src/importer.rs`) copies a narrow,
source-specific view of another installation's home - instructions,
memories, skills, and MCP configuration - and nothing else:

- **Planning never mutates the filesystem.** Without `--apply` the command
  only prints the plan.
- **Applying is atomic and explicit.** Writes go through `0600` temporary
  files published by hard link; existing targets are never replaced unless
  `--overwrite` was passed.
- **Fail-closed source handling.** Symlinked files, path escapes, oversized
  files (1 MiB default per file, 4 MiB hard cap), and secret-bearing content
  are rejected. `--redact-secrets` imports scrubbed copies instead of blocking
  secret-bearing files; raw MCP environment credentials are always replaced
  with a redaction placeholder.
- **Bounded walks.** Directory depth and entry counts are capped so a hostile
  source tree cannot exhaust the process.

The same command accepts other source formats: `--from claude-code`,
`--from codex`, `--from cursor`, and `--from openclaw`.

## Planned standalone binary and home rename

Today the binary is named `hermes` and the default profile root is
`~/.hermes`, both of which can shadow an upstream installation on `PATH` and
in the home directory. A rename is planned and deliberately owner-gated:

- the final project name and repository slug are pending
  (`TODO(owner):project-name`, `TODO(owner):repo-slug` in
  `docs/OWNER_ACTIONS.md`);
- the binary, archives, and installer will carry the new name, with **no
  unconditional `hermes` shim** installed - any short alias must be an
  explicit opt-in;
- the default profile root becomes a name-scoped directory, `HERMES_HOME`
  remains the explicit override, and migration is opt-in rather than silently
  sharing upstream's `~/.hermes`;
- upstream `config.yaml` compatibility is partial, so sharing one directory
  risks schema collisions by design.

Until the rename lands, the combination of a distinct `HERMES_HOME` and an
install prefix of your choosing keeps the two installations fully disjoint.

## Summary

| Concern | Today | Planned |
|---|---|---|
| Profile root | `HERMES_HOME` override | Name-scoped default home, opt-in migration |
| Binary name | `hermes` (install it under a private prefix) | Renamed binary, no unconditional shim |
| Foreign `state.db` | Fail-closed `PRAGMA application_id` refusal | Same |
| Moving data in | `hermes import --from hermes` (read-only planning) | Same |
