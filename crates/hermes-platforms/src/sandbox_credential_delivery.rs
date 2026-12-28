//! Credential stores a reply must never attach, in every profile's Docker
//! sandbox home too.
//!
//! A persistent Docker sandbox maps `MEDIA:/root/...` onto
//! `<sandboxes>/docker/<name>/home`. The home credential denylist did not
//! cover that home, so a credential store there still delivered, and only
//! the active profile's sandboxes were covered. The rules ported here:
//!
//! * the denylist covers the host home, every `{home}/home` a re-homed tool
//!   subprocess sees, and the Docker sandbox homes under every profile's
//!   `sandboxes` root;
//! * an active sandbox directory that cannot be created leaves no sandbox
//!   homes to deny and never breaks an attachment check;
//! * a bare path in reply prose that the check refuses (an env file, or a
//!   denylisted credential or system path) is neither attached nor cut from
//!   the text, so the reader keeps its name.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

/// System trees never delivered from, even for a freshly produced file.
pub const DENIED_SYSTEM_PREFIXES: &[&str] = &[
    "/etc", "/proc", "/sys", "/dev", "/root", "/boot", "/var/log", "/var/lib", "/var/run",
];

/// Credential stores and directories denied under every home.
pub const DENIED_HOME_SUBPATHS: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".config",
    ".azure",
    ".gcloud",
    ".claude",
    ".claude.json",
    ".codex",
    "Library/Keychains",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
];

/// Credential stores denied at each Hermes home root.
///
/// An entry denies the path it names and everything whose name continues it,
/// so `state.db` and `kanban.db` also cover their `-wal`, `-shm`, and
/// journal sidecars, and `auth.json` its backups. A name continues an entry
/// only when `.`, `-`, or `_` follows the entry's name, so a store never
/// covers an unrelated name or directory.
pub const DENIED_ROOT_CREDENTIAL_FILES: &[&str] = &[
    "auth.json",
    "auth.lock",
    "auth/google_oauth.json",
    "config.yaml",
    "credentials",
    ".anthropic_oauth.json",
    "google_client_secret.json",
    "google_oauth_pending.json",
    "google_token.json",
    "proxy_token",
    "webhook_subscriptions.json",
    "kanban.db",
    "state.db",
];

/// Credential directories denied at each Hermes home root.
pub const DENIED_ROOT_CREDENTIAL_DIRS: &[&str] = &[
    "browser-profile",
    "mcp-tokens",
    "pairing",
    "sessions",
    "vault",
    "webapp",
];

/// Extensions a bare path in reply prose may be attached with.
pub const DELIVERABLE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "webp", "bmp", "tiff", "svg", "mp4", "mov", "avi", "mkv", "webm",
    "3gp", "mp3", "m2a", "wav", "ogg", "opus", "m4a", "flac", "pdf", "docx", "doc", "odt", "rtf",
];

/// Every Hermes home whose credential stores the denylist must cover, and
/// the active sandbox root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialRoots {
    /// The active home, the shared root, and every profile directory.
    pub homes: Vec<PathBuf>,
    /// The active sandbox root, or `None` when it cannot be created.
    pub active_sandbox: Option<PathBuf>,
}

/// `path` with symlinks resolved, or `path` itself when it cannot be resolved.
fn resolved(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// `path` with the symlinks in its directory resolved, or `path` itself
/// when its directory cannot be resolved.
fn with_resolved_dir(path: &Path) -> PathBuf {
    match (path.parent(), path.file_name()) {
        (Some(dir), Some(name)) => resolved(dir).join(name),
        _ => path.to_path_buf(),
    }
}

/// The paths the store at `path` is denied under, so that its sidecars are
/// denied too.
///
/// A candidate path arrives with its symlinks resolved, so a store that is
/// a link is denied under its target, and the target's sidecars
/// (`/dotfiles/netrc.bak`) are denied with it. A backup written beside the
/// link (`~/.netrc.bak`) is no sidecar of the target, so the store is
/// denied under its own name as well, with its directory resolved the way
/// a candidate's is.
fn store_paths(path: &Path) -> Vec<PathBuf> {
    let own = with_resolved_dir(path);
    let mut paths = vec![own.clone()];
    paths.extend(fs::canonicalize(path).ok().filter(|target| *target != own));
    paths
}

/// Every Docker sandbox home under `sandbox_root` (`docker/<name>/home`).
///
/// None when the root cannot be read: an unwritable sandbox directory leaves
/// no sandbox homes to deny.
#[must_use]
pub fn docker_sandbox_homes(sandbox_root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(sandbox_root.join("docker")) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path().join("home"))
        .filter(|home| home.is_dir())
        .collect()
}

/// Every Docker sandbox home the denylist covers: under the active sandbox
/// root and under every home's `sandboxes` directory, so a reply in one
/// profile cannot attach another profile's credential file.
#[must_use]
pub fn all_docker_sandbox_homes(roots: &CredentialRoots) -> Vec<PathBuf> {
    let mut sandbox_roots: Vec<PathBuf> = roots.active_sandbox.iter().cloned().collect();
    sandbox_roots.extend(roots.homes.iter().map(|home| home.join("sandboxes")));
    let mut homes: Vec<PathBuf> = sandbox_roots
        .iter()
        .flat_map(|root| docker_sandbox_homes(root))
        .map(|home| resolved(&home))
        .collect();
    homes.sort();
    homes.dedup();
    homes
}

/// Paths delivery never leaves from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryDenylist {
    denied: Vec<PathBuf>,
    /// The denied stores of [`DENIED_ROOT_CREDENTIAL_FILES`] and
    /// [`DENIED_HOME_SUBPATHS`], whose sidecars in the same directory are
    /// denied too.
    stores: Vec<PathBuf>,
}

impl DeliveryDenylist {
    /// Build the denylist for `roots`; `home` is the host home the gateway
    /// runs under.
    ///
    /// Every entry is stored with its symlinks resolved, the way a candidate
    /// path is: a store reached through a link (`~/.ssh` pointing elsewhere,
    /// `/var/run` to `/run`) is denied under its real name.
    ///
    /// Every entry denied under a home is a store too, so a backup that
    /// continues its name (`.netrc.bak`, `.config-old`) is denied beside
    /// it, in each home the denylist covers. A store that is a link itself
    /// is denied beside the link and beside its target, since a backup is
    /// a sidecar of one of the two names only.
    #[must_use]
    pub fn build(roots: &CredentialRoots, home: Option<&Path>) -> Self {
        let hermes_homes: Vec<PathBuf> = roots.homes.iter().map(|root| resolved(root)).collect();
        let mut stores: Vec<PathBuf> = hermes_homes
            .iter()
            .flat_map(|root| {
                DENIED_ROOT_CREDENTIAL_FILES
                    .iter()
                    .flat_map(move |name| store_paths(&root.join(name)))
            })
            .collect();
        let mut denied: Vec<PathBuf> = DENIED_SYSTEM_PREFIXES
            .iter()
            .map(|prefix| resolved(Path::new(prefix)))
            .collect();
        denied.extend(stores.iter().cloned());
        let mut homes: Vec<PathBuf> = hermes_homes.iter().map(|root| root.join("home")).collect();
        homes.extend(all_docker_sandbox_homes(roots));
        homes.extend(home.map(resolved));
        homes.sort();
        homes.dedup();
        let home_stores: Vec<PathBuf> = DENIED_HOME_SUBPATHS
            .iter()
            .flat_map(|sub| {
                homes
                    .iter()
                    .flat_map(move |home| store_paths(&home.join(sub)))
            })
            .collect();
        denied.extend(home_stores.iter().cloned());
        stores.extend(home_stores);
        stores.sort();
        stores.dedup();
        denied.extend(hermes_homes.iter().flat_map(|root| {
            DENIED_ROOT_CREDENTIAL_FILES
                .iter()
                .chain(DENIED_ROOT_CREDENTIAL_DIRS)
                .map(move |name| resolved(&root.join(name)))
        }));
        Self { denied, stores }
    }

    /// Paths never delivered from, in a stable order.
    #[must_use]
    pub fn denied_paths(&self) -> &[PathBuf] {
        &self.denied
    }

    /// Whether `candidate_resolved` lives under a denied path or beside a
    /// denied store as one of its sidecars.
    ///
    /// A denied prefix that is the gateway's own home is skipped: `/root` is
    /// listed so a non-root gateway cannot deliver another user's home, but a
    /// root-run gateway's deliverables live there. The credential entries
    /// under it stay blocked.
    #[must_use]
    pub fn denies(&self, candidate_resolved: &Path, home: Option<&Path>) -> bool {
        let own_home = home.map(resolved);
        let under_denied = self.denied.iter().any(|denied| {
            candidate_resolved.starts_with(denied) && own_home.as_deref() != Some(denied.as_path())
        });
        under_denied
            || self.stores.iter().any(|store| {
                candidate_resolved
                    .ancestors()
                    .any(|path| is_sidecar(path, store))
            })
    }
}

/// Whether `candidate` is a sidecar of the denied store `store`: a path in
/// the store's directory whose name continues the store's name and then
/// carries `.`, `-`, or `_`, as the `-wal` and `-shm` journals and the
/// backups of a store do.
fn is_sidecar(candidate: &Path, store: &Path) -> bool {
    if candidate.parent() != store.parent() {
        return false;
    }
    let Some(rest) = candidate
        .file_name()
        .and_then(OsStr::to_str)
        .zip(store.file_name().and_then(OsStr::to_str))
        .and_then(|(candidate_name, store_name)| candidate_name.strip_prefix(store_name))
    else {
        return false;
    };
    rest.is_empty() || rest.starts_with(['.', '-', '_'])
}

/// What the delivery check decided about a resolved path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryVerdict {
    /// Never deliverable in any mode: an env file, or under the denylist.
    Denied,
    /// Under a cache or operator allowlist root: trusted in every mode.
    Allowed,
    /// Neither: the default mode delivers it, strict mode trusts only files
    /// produced recently.
    Unlisted,
}

/// Judge a resolved path for every caller of the delivery check.
///
/// A project env file is denied even under an allowlist root, judged on the
/// resolved name so a symlink to one is caught. The denylist outranks the
/// allowlist, so an allowlist root that holds a denied path does not open
/// it; everything else under the allowlist is trusted.
#[must_use]
pub fn delivery_verdict(
    resolved: &Path,
    denylist: &DeliveryDenylist,
    allow_roots: &[PathBuf],
    home: Option<&Path>,
) -> DeliveryVerdict {
    let env_file = resolved
        .file_name()
        .is_some_and(|name| hermes_security::is_project_env_basename(&name.to_string_lossy()));
    if env_file || denylist.denies(resolved, home) {
        return DeliveryVerdict::Denied;
    }
    if allow_roots.iter().any(|root| resolved.starts_with(root)) {
        return DeliveryVerdict::Allowed;
    }
    DeliveryVerdict::Unlisted
}

/// Expand a leading `~/` against `home`.
fn expand_home(raw: &str, home: Option<&Path>) -> Option<PathBuf> {
    match raw.strip_prefix("~/") {
        Some(rest) => home.map(|home| home.join(rest)),
        None => Some(PathBuf::from(raw)),
    }
}

/// The file `raw` names, with symlinks resolved; `None` when it is not a file.
fn resolve_existing(raw: &str, home: Option<&Path>) -> Option<PathBuf> {
    let expanded = expand_home(raw, home)?;
    let canonical = fs::canonicalize(&expanded).ok()?;
    canonical.is_file().then_some(canonical)
}

/// Bare paths a reply may attach, and the text with those paths removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarePathExtraction {
    /// Existing files the delivery check accepted.
    pub local_files: Vec<PathBuf>,
    /// The reply text without the attached paths.
    pub text: String,
}

/// Extract the bare local paths of a reply for native delivery.
///
/// Absolute, `~/`, or drive-letter paths with a deliverable extension are
/// candidates; paths inside fenced or inline code are skipped so code
/// samples are never mutilated. A candidate the check refuses is neither
/// returned nor cut from the text.
#[must_use]
pub fn extract_local_files(
    text: &str,
    home: Option<&Path>,
    verdict: impl Fn(&Path) -> DeliveryVerdict,
) -> BarePathExtraction {
    let mut local_files = Vec::new();
    let mut kept = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, raw) in bare_path_candidates(text) {
        let Some(candidate) = resolve_existing(&raw, home) else {
            continue;
        };
        if verdict(&candidate) == DeliveryVerdict::Denied {
            continue;
        }
        kept.push_str(&text[cursor..start]);
        cursor = start + raw.len();
        local_files.push(candidate);
    }
    kept.push_str(&text[cursor..]);
    local_files.sort();
    local_files.dedup();
    BarePathExtraction {
        local_files,
        text: kept,
    }
}

fn is_path_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'/' | b'\\')
}

/// Whether a bare path starts at `index`: anchored to `~/`, `/`, or a drive
/// letter, and not preceded by `/`, `:`, a word character, or `.`.
fn starts_bare_path(bytes: &[u8], index: usize) -> bool {
    let preceded = index > 0
        && (bytes[index - 1].is_ascii_alphanumeric()
            || matches!(bytes[index - 1], b'/' | b':' | b'.' | b'_'));
    if preceded {
        return false;
    }
    let first = bytes[index];
    let second = bytes.get(index + 1).copied().unwrap_or(0);
    (first == b'/' && second != b'/')
        || (first == b'~' && second == b'/')
        || (first.is_ascii_alphabetic() && second == b':')
}

fn scan_line(line: &str, offset: usize, found: &mut Vec<(usize, String)>) {
    let bytes = line.as_bytes();
    let mut inline_code = false;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'`' {
            inline_code = !inline_code;
            index += 1;
            continue;
        }
        if inline_code || !starts_bare_path(bytes, index) {
            index += 1;
            continue;
        }
        // A drive-letter path keeps its `C:` prefix and a home path its `~`;
        // neither is a path byte, so the scan starts after it.
        let drive = bytes[index].is_ascii_alphabetic() && bytes.get(index + 1) == Some(&b':');
        let body = if drive {
            index + 2
        } else if bytes[index] == b'~' {
            index + 1
        } else {
            index
        };
        let end = bytes[body..]
            .iter()
            .position(|byte| !is_path_byte(*byte))
            .map_or(bytes.len(), |length| body + length);
        let token = &line[index..end];
        let deliverable = token.rsplit_once('.').is_some_and(|(_, extension)| {
            DELIVERABLE_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str())
        });
        if deliverable {
            found.push((offset + index, token.to_owned()));
            index = end;
        } else {
            index += 1;
        }
    }
}

/// Bare paths in `text` outside code, as `(byte offset, raw path)` pairs.
#[must_use]
pub fn bare_path_candidates(text: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    let mut fenced = false;
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fenced = !fenced;
        } else if !fenced {
            scan_line(line, offset, &mut found);
        }
        offset += line.len();
    }
    found
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    const HOME_STORES: [&str; 7] = [
        ".claude/settings.json",
        ".claude/.credentials.json",
        ".claude.json",
        ".codex/auth.json",
        ".netrc",
        ".git-credentials",
        ".npmrc",
    ];

    fn write(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "AUTH_TOKEN=placeholder").unwrap();
    }

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    fn roots(home: &Path) -> CredentialRoots {
        CredentialRoots {
            homes: vec![home.to_path_buf()],
            active_sandbox: Some(home.parent().unwrap().join("sandboxes")),
        }
    }

    #[test]
    fn home_credential_stores_are_never_deliverable_in_a_sandbox_home_either() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        let sandbox_home = tmp.path().join("sandboxes/docker/default/home");
        for rel in HOME_STORES {
            write(&home.join(rel));
            write(&sandbox_home.join(rel));
        }
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));
        for rel in HOME_STORES {
            let store = home.join(rel);
            assert_eq!(
                delivery_verdict(&resolved(&store), &denylist, &[], Some(&home)),
                DeliveryVerdict::Denied,
                "{rel}"
            );
            assert_eq!(
                delivery_verdict(
                    &resolved(&sandbox_home.join(rel)),
                    &denylist,
                    &[],
                    Some(&home)
                ),
                DeliveryVerdict::Denied,
                "sandbox {rel}"
            );
        }
        let report = home.join("report.pdf");
        write(&report);
        assert_eq!(
            delivery_verdict(&resolved(&report), &denylist, &[], Some(&home)),
            DeliveryVerdict::Unlisted
        );
    }

    #[test]
    fn other_profiles_sandbox_credentials_are_refused() {
        let tmp = tempdir();
        let root = tmp.path().join("root");
        let homes = vec![
            root.join("profiles/a"),
            root.join("profiles/b"),
            root.clone(),
        ];
        for owner in &homes {
            write(&owner.join("sandboxes/docker/default/home/.claude.json"));
        }
        let roots = CredentialRoots {
            homes: homes.clone(),
            active_sandbox: None,
        };
        assert_eq!(all_docker_sandbox_homes(&roots).len(), 3);
        let denylist = DeliveryDenylist::build(&roots, None);
        for owner in &homes {
            let store = owner.join("sandboxes/docker/default/home/.claude.json");
            assert!(
                denylist.denies(&resolved(&store), None),
                "{} was not denied",
                store.display()
            );
        }
    }

    #[test]
    fn an_uncreatable_sandbox_dir_does_not_break_delivery() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        write(&home.join("report.pdf"));
        let blocked = tmp.path().join("file-not-a-dir");
        write(&blocked);
        assert!(docker_sandbox_homes(&blocked).is_empty());
        assert!(docker_sandbox_homes(&tmp.path().join("missing")).is_empty());
        let roots = CredentialRoots {
            homes: vec![home.clone()],
            active_sandbox: Some(blocked.join("sandboxes")),
        };
        let denylist = DeliveryDenylist::build(&roots, Some(&home));
        let report = resolved(&home.join("report.pdf"));
        assert_eq!(
            delivery_verdict(&report, &denylist, &[], Some(&home)),
            DeliveryVerdict::Unlisted
        );
    }

    #[test]
    fn a_refused_bare_path_stays_in_the_reply_text() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        for rel in [".claude/settings.json", ".claude.json", "report.pdf"] {
            write(&home.join(rel));
        }
        let home = resolved(&home);
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));
        let text = "Token config (【~/.claude/settings.json】, mode 600). State: 【~/.claude.json】.\nReport: ~/report.pdf";
        let out = extract_local_files(text, Some(&home), |path| {
            delivery_verdict(path, &denylist, &[], Some(&home))
        });
        assert_eq!(out.local_files, [home.join("report.pdf")]);
        assert!(out.text.contains("【~/.claude/settings.json】"));
        assert!(out.text.contains("【~/.claude.json】"));
        assert!(!out.text.contains("~/report.pdf"));
        assert!(out.text.ends_with("Report: "));
    }

    #[test]
    fn a_denied_prefix_that_is_the_own_home_still_blocks_its_credentials() {
        let roots = CredentialRoots {
            homes: Vec::new(),
            active_sandbox: None,
        };
        let own_home = resolved(Path::new("/root"));
        let denylist = DeliveryDenylist::build(&roots, Some(&own_home));
        assert!(!denylist.denies(&own_home.join("report.pdf"), Some(&own_home)));
        let etc = resolved(Path::new("/etc"));
        assert!(denylist.denies(&etc.join("report.pdf"), Some(&own_home)));
        assert!(denylist.denies(&own_home.join(".ssh").join("id_rsa"), Some(&own_home)));
    }

    #[test]
    fn every_credential_store_at_a_profile_root_is_denied() {
        let tmp = tempdir();
        let root = tmp.path().join("profile");
        fs::create_dir_all(&root).unwrap();
        let denylist = DeliveryDenylist::build(&roots(&root), None);
        for name in [
            "credentials",
            "proxy_token",
            "google_oauth_pending.json",
            "auth/google_oauth.json",
            "webhook_subscriptions.json",
            "vault/item.json",
            "mcp-tokens/token.json",
            "pairing/request.json",
            "webapp/index.html",
            "sessions/session.json",
            "browser-profile/default/preferences.json",
            "state.db",
            "state.db-wal",
            "kanban.db",
            "kanban.db-shm",
        ] {
            let store = root.join(name);
            write(&store);
            assert_eq!(
                delivery_verdict(&resolved(&store), &denylist, &[], None),
                DeliveryVerdict::Denied,
                "{name}"
            );
        }
        let report = root.join("report.pdf");
        write(&report);
        assert_eq!(
            delivery_verdict(&resolved(&report), &denylist, &[], None),
            DeliveryVerdict::Unlisted
        );
    }

    #[test]
    fn a_denied_store_is_denied_by_its_sidecars_too() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        for name in [
            "state.db-wal",
            "state.db-shm",
            "kanban.db-shm",
            "auth.json.bak",
            "credentials.bak",
            "config.yaml.bak",
            "credentials.old/token.json",
            "state.dbx",
            "other/state.db",
        ] {
            write(&home.join(name));
        }
        let home = resolved(&home);
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));
        for name in [
            "state.db-wal",
            "state.db-shm",
            "kanban.db-shm",
            "auth.json.bak",
            "credentials.bak",
            "config.yaml.bak",
            "credentials.old/token.json",
        ] {
            assert!(
                denylist.denies(&resolved(&home.join(name)), Some(&home)),
                "{name} was not denied"
            );
        }
        // A name a store does not continue, or the store's name in another
        // directory, is no sidecar.
        for name in ["state.dbx", "other/state.db"] {
            assert!(
                !denylist.denies(&resolved(&home.join(name)), Some(&home)),
                "{name} was denied"
            );
        }
    }

    #[test]
    fn a_home_credential_store_is_denied_by_its_sidecars_too() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        let sandbox_home = tmp.path().join("sandboxes/docker/default/home");
        let sidecars = [
            ".netrc.bak",
            ".npmrc.old",
            ".pgpass-backup",
            ".git-credentials_2",
            ".claude.json.bak",
            ".config.bak",
            ".ssh-old",
            "Library/Keychains.bak",
        ];
        let unrelated = [".netrcx", "netrc.bak", "notes.bak"];
        for rel in sidecars.iter().chain(unrelated.iter()) {
            write(&home.join(rel));
            write(&sandbox_home.join(rel));
        }
        write(&home.join(".netrc"));
        let home = resolved(&home);
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));
        assert!(denylist.denies(&resolved(&home.join(".netrc")), Some(&home)));
        for rel in sidecars {
            for base in [&home, &sandbox_home] {
                assert!(
                    denylist.denies(&resolved(&base.join(rel)), Some(&home)),
                    "{rel} was not denied"
                );
            }
        }
        // A name that does not continue a store's name is no sidecar.
        for rel in unrelated {
            assert!(
                !denylist.denies(&resolved(&home.join(rel)), Some(&home)),
                "{rel} was denied"
            );
        }
    }

    #[test]
    fn a_denied_path_inside_an_allowlist_root_is_denied() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        for name in ["state.db", "state.db-wal", "report.pdf"] {
            write(&home.join(name));
        }
        let home = resolved(&home);
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));
        let allow_roots = [resolved(tmp.path())];
        for name in ["state.db", "state.db-wal"] {
            assert_eq!(
                delivery_verdict(
                    &resolved(&home.join(name)),
                    &denylist,
                    &allow_roots,
                    Some(&home)
                ),
                DeliveryVerdict::Denied,
                "{name}"
            );
        }
        let report = resolved(&home.join("report.pdf"));
        assert_eq!(
            delivery_verdict(&report, &denylist, &allow_roots, Some(&home)),
            DeliveryVerdict::Allowed
        );
    }

    #[test]
    #[cfg(unix)]
    fn a_store_reached_through_a_symlink_is_denied_by_its_real_name() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        let elsewhere = tmp.path().join("elsewhere");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();
        fs::write(elsewhere.join("id_rsa"), "placeholder").unwrap();
        std::os::unix::fs::symlink(&elsewhere, home.join(".ssh")).unwrap();
        let home = resolved(&home);
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));

        // The candidate is resolved too, so it carries the link's target.
        let store = resolved(&home.join(".ssh").join("id_rsa"));
        assert_eq!(store, resolved(&elsewhere.join("id_rsa")));
        assert_eq!(
            delivery_verdict(&store, &denylist, &[], Some(&home)),
            DeliveryVerdict::Denied
        );
    }

    #[test]
    #[cfg(unix)]
    fn a_symlinked_store_is_denied_by_the_sidecars_of_both_its_names() {
        let tmp = tempdir();
        let home = tmp.path().join("home");
        let elsewhere = tmp.path().join("elsewhere");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();
        fs::write(elsewhere.join("netrc"), "machine example login placeholder").unwrap();
        std::os::unix::fs::symlink(elsewhere.join("netrc"), home.join(".netrc")).unwrap();
        write(&home.join(".netrc.bak"));
        write(&elsewhere.join("netrc.bak"));
        write(&elsewhere.join("netrcx"));
        // A directory store that is a link has sidecars beside the link too.
        fs::create_dir_all(elsewhere.join("ssh")).unwrap();
        std::os::unix::fs::symlink(elsewhere.join("ssh"), home.join(".ssh")).unwrap();
        write(&home.join(".ssh-old").join("id_rsa"));
        let home = resolved(&home);
        let elsewhere = resolved(&elsewhere);
        let denylist = DeliveryDenylist::build(&roots(&home), Some(&home));

        // The store itself is denied under its real name.
        assert_eq!(
            delivery_verdict(&resolved(&home.join(".netrc")), &denylist, &[], Some(&home)),
            DeliveryVerdict::Denied
        );
        // A backup beside the link and one beside the target are sidecars.
        for sidecar in [
            home.join(".netrc.bak"),
            elsewhere.join("netrc.bak"),
            home.join(".ssh-old").join("id_rsa"),
        ] {
            assert_eq!(
                delivery_verdict(&resolved(&sidecar), &denylist, &[], Some(&home)),
                DeliveryVerdict::Denied,
                "{} was not denied",
                sidecar.display()
            );
        }
        // A name the target does not continue is no sidecar.
        assert_eq!(
            delivery_verdict(
                &resolved(&elsewhere.join("netrcx")),
                &denylist,
                &[],
                Some(&home)
            ),
            DeliveryVerdict::Unlisted
        );
    }

    #[test]
    fn an_env_file_is_denied_even_under_an_allowlist_root() {
        let denylist = DeliveryDenylist::build(
            &CredentialRoots {
                homes: Vec::new(),
                active_sandbox: None,
            },
            None,
        );
        let cache = PathBuf::from("/cache");
        let roots = [cache.clone()];
        for name in [
            ".env.local",
            ".env.production.local",
            ".env.backup",
            ".op.env",
            ".op.env.bak",
            ".op.env.local",
        ] {
            assert_eq!(
                delivery_verdict(&cache.join(name), &denylist, &roots, None),
                DeliveryVerdict::Denied,
                "{name}"
            );
        }
        // A template holds no credentials: it is delivered like any other
        // file under the allowlist root.
        for name in [".env.example", ".env.sample", ".op.env.example"] {
            assert_eq!(
                delivery_verdict(&cache.join(name), &denylist, &roots, None),
                DeliveryVerdict::Allowed,
                "{name}"
            );
        }
        assert_eq!(
            delivery_verdict(Path::new("/cache/report.pdf"), &denylist, &roots, None),
            DeliveryVerdict::Allowed
        );
        assert_eq!(
            delivery_verdict(
                Path::new("/home/alice/.aws/credentials"),
                &denylist,
                &roots,
                None
            ),
            DeliveryVerdict::Unlisted
        );
    }

    #[test]
    fn bare_paths_in_code_or_urls_are_not_candidates() {
        let text = "See https://example.org/img.png and ./local.png.\n```\n/tmp/fenced.png\n```\n`/tmp/inline.png` plus C:\\docs\\report.pdf or /tmp/plain.txt";
        let found = bare_path_candidates(text);
        assert_eq!(
            found,
            [(
                text.find("C:\\").unwrap(),
                "C:\\docs\\report.pdf".to_owned()
            )]
        );
        assert_eq!(
            bare_path_candidates("/tmp/a.png and /tmp/b.jpg\n"),
            [(0, "/tmp/a.png".to_owned()), (15, "/tmp/b.jpg".to_owned()),]
        );
        // The home prefix stays on the path, so it can be expanded later.
        assert_eq!(
            bare_path_candidates("Report: ~/report.pdf and ~/docs/notes.pdf"),
            [
                (8, "~/report.pdf".to_owned()),
                (25, "~/docs/notes.pdf".to_owned()),
            ]
        );
        assert!(bare_path_candidates("Home is ~ alone").is_empty());
    }
}
