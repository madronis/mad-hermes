# Revoked skills

A skill that turns out to be malicious can be delisted, but that does not reach
anyone who already installed it. Hermes therefore keeps a reviewed revocation
list that is checked at install, update, preview and load time.

An entry names a source repository (`repo`) or the content digest of a skill
(`hash`). It never names a skill by name: names are reused, so a name alone
would refuse an unrelated skill.

## Where the list lives

- `crates/hermes-skills/data/revoked-skills.json` ships with the binary
  (`hermes_skills::revoked::SHIPPED_REVOKED_SKILLS_JSON`).
- The same document is published, so a new entry reaches an installed copy
  without an update. `crates/hermes-ecosystem/src/revocation_feed.rs` lists the
  published URLs.
- The last fetched copy is saved to `<HERMES_HOME>/cache/revoked-skills.json`.
- The shipped list and the saved copy always apply together. Offline, or after
  a malformed fetch, the saved copy and the shipped list still refuse every
  entry they know.

The saved copy is only replaced by a payload that parses as
`{"revoked": [...]}` and names at least one usable entry. A malformed,
oversized, empty or timed-out download is refused, and the previous copy is
kept.

## What it refuses

- **Install**: `SkillsHubClient::install` and `hermes skills hub install`
  refuse a listed source or content before anything is downloaded, written or
  prompted for. `--force` and `--yes` do not override it.
- **Update and update checks**: `SkillsHubClient::update` and
  `SkillsHubClient::check_updates` refuse an installed record the list matches.
  A listed download that an update would install reports `status: "revoked"`
  with `was not updated` and does not call the installed copy compromised.
- **Load**: `SkillManager::load`, the `skills` and `skill_view` tools, slash
  skill commands and the prompt catalog refuse a listed skill and surface the
  reason, the required action and the removal hint. Its files stay on disk.
- **Previews**: `SkillsHubClient::preview` refuses before the download and
  after it (by bundle digest); `SkillPendingStore::preview_diff` shows the
  revocation reason instead of a diff that could never apply.

Revocation outranks the skills.sh and ClawHub refusal. A skill installed from
either registry while Hermes still sourced it reports `revoked`, not
`no longer sources`, and an identifier naming a listed repository gives the
revocation reason first. Every client spelling names the same registry:
`skills-sh`, `skills.sh`, `skills_sh`, `skillssh`, `skils-sh`, `skils.sh`,
`@owner/slug`, and `http(s)://` addresses including `www.`.

The record that decides a skill is the hub lock that owns its tree:
`<skills>/.hub/lock.json` or `<home>/skills.lock.json`, including a shared
root, shared subfolder or linked skill owned by another profile. An empty
recorded install path names no directory; a path that resolves outside the
skills tree, or leaves it through a link, names no directory either.

## Adding an entry

1. Add a row to `crates/hermes-skills/data/revoked-skills.json`:

   ```json
   {
     "repo": "owner/repository",
     "reason": "Why the skill is listed.",
     "date": "YYYY-MM-DD",
     "action": "If this skill ever ran, this computer may be compromised. From a clean device, change your passwords and replace your API keys."
   }
   ```

   Use `"hash": "sha256:<16 lowercase hex>"` instead of `repo` when only the
   content is known. A `repo` is a lower-case `owner/repository`. A row that
   names neither, or whose repository or digest is malformed, is ignored; a
   half-valid row keeps the field it can use and is treated as damaged, so a
   fetch carrying it is merged with the saved copy.

2. `action` is what someone who already has the skill must do. It is carried
   by every load refusal and kept out of install refusals, which must not claim
   an installed skill is compromised.
3. Run the revocation tests (`cargo test -p hermes-skills --test
   revoked_skills`, `cargo test -p hermes-ecosystem revocation`) and the
   no-em-dash gate (`scripts/check-no-emdash.sh`).
4. Publish the same document with the catalog feeds. An installed client
   fetches it on its next online refresh; no release is required for the
   entry to take effect.

## Refresh bounds

An online install refreshes the list before it resolves the entry, and
`hermes skills hub install --refresh-revocation-list` forces the fetch even
while the saved copy is still fresh. A bundled `official` install is local and
makes no request. In code, `SkillsHubClient::refresh_revocation_list` only
fetches after `SkillsHubClient::with_revocation_list_refresh` and only when a
remote index URL is configured, so an offline or hermetic client never waits
for the network. A refresh:

- makes no request while the saved copy is younger than five minutes (the flag
  skips that window);
- tries each published URL in order over HTTPS with the shared SSRF policy;
- caps the body at 512 KiB and the whole attempt at ten seconds of wall-clock
  time, covering connect, redirects and the body;
- accepts one leading UTF-8 byte order mark;
- refuses a payload naming no usable entry, and merges a damaged row with the
  saved copy so a damaged row cannot drop a known entry;
- saves the compact deduplicated form, and refuses a payload whose saved form
  would exceed 512 KiB before the existing copy is touched;
- writes the saved copy atomically with `0600` permissions;
- records a failure in `<HERMES_HOME>/cache/revoked-skills.failure` so the next
  minute does not pay the timeout again.

No load path touches the network. Sessions read the shipped list and the saved
copy only.

## Removing a refused skill

The load refusal ends with the command that removes it:

```text
hermes skills uninstall <name>
```

A skill owned by another profile names that profile:

```text
hermes -p <profile> skills uninstall <name>
```

Deleting the skill directory is equivalent. Removing it does not undo anything
the skill did while it was allowed to run; the `action` field says what to do
in that case.
