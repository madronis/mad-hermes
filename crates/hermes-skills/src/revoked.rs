//! Skill revocation: the reviewed list of skills Hermes refuses to install,
//! update or load.
//!
//! The list ships with Hermes (`data/revoked-skills.json`, embedded below) and
//! the same document is published for clients, so a new entry reaches an
//! installed copy without an update. An entry names a GitHub repository
//! (`repo`) or a content digest (`hash`), never a skill name: names are
//! reused.
//!
//! The shipped list and the last saved online copy both apply
//! ([`RevocationList::load`]). Reading them never touches the network: the
//! bounded refresh lives in `hermes-ecosystem` (see
//! `hermes_ecosystem::revocation_feed`). A damaged or missing saved copy
//! therefore cannot clear a known entry, and a malformed or oversized
//! published payload is refused instead of replacing a usable saved copy.
//!
//! Matching follows the install's recorded provenance:
//!
//! - installation (and update/preview) refuses an identifier whose source
//!   repository is listed ([`RevocationList::refuse_install`]);
//! - a hub lock record is matched by the identifier, source repository and
//!   digest it recorded ([`RevocationList::match_installed`]);
//! - a skill on disk is matched through the `.hub/lock.json` (or
//!   `skills.lock.json`) of the tree that owns it, and by the hash of its
//!   files when no record names it ([`InstalledRevocations`]).

use std::cell::RefCell;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use hermes_core::{HermesError, HermesResult, ensure_private_dir, open_regular_nofollow};
use hermes_security::{mask_url_credentials, strip_windows_verbatim_drive};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;
use walkdir::WalkDir;

/// The shipped revoked skills document, embedded at build time.
pub const SHIPPED_REVOKED_SKILLS_JSON: &str = include_str!("../data/revoked-skills.json");

/// Maximum bytes accepted for a published or saved revocation feed (512 KiB).
pub const MAX_REVOKED_FEED_BYTES: usize = 512 * 1024;

/// How long a saved online copy stays fresh for a background refresh (one hour).
pub const REVOCATION_REFRESH_SECS: u64 = 60 * 60;

/// How old a saved online copy may be when an install or update check asks
/// for one (five minutes).
pub const REVOCATION_INSTALL_REFRESH_SECS: u64 = 5 * 60;

/// Wall-clock limit for one published list download, in seconds.
pub const REVOCATION_DOWNLOAD_TIMEOUT_SECS: u64 = 10;

/// How long a failed refresh keeps callers on the saved copy, in seconds.
pub const REVOCATION_FAILURE_BACKOFF_SECS: u64 = 60;

/// First words of every load refusal, so callers can tell it from "not found".
pub const REVOKED_SKILL_PREFIX: &str = "Revoked skill ";

/// UTF-8 byte order mark some published JSON snapshots start with.
pub const UTF8_BOM: &[u8] = b"\xef\xbb\xbf";

/// Maximum bytes accepted for a hub lock file (2 MiB).
const MAX_LOCK_BYTES: u64 = 2 * 1024 * 1024;

/// How many ancestors of a skill folder are inspected for an owning lock.
const MAX_TREE_ANCESTORS: usize = 8;

/// Maximum regular files hashed for one installed skill directory.
const MAX_HASH_FILES: usize = 512;

/// Maximum total bytes hashed for one installed skill directory (32 MiB).
const MAX_HASH_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum directory depth hashed for one installed skill directory.
const MAX_HASH_DEPTH: usize = 16;

/// Maximum directory entries visited by [`InstalledRevocations::notices`].
const MAX_NOTICE_ENTRIES: usize = 4_096;

/// Skill trees searched for revoked installs by [`InstalledRevocations::notices`].
const MAX_NOTICE_DEPTH: usize = 8;

/// Identifier prefixes accepted for the skills.sh registry, including its
/// historical typo spellings, so every client form names the same registry.
const SKILLS_SH_PREFIXES: [&str; 5] = [
    "skills-sh/",
    "skills.sh/",
    "skills_sh/",
    "skils-sh/",
    "skils.sh/",
];

/// Identifier prefixes the skills.sh registry also accepts.
const SKILLS_SH_ALIAS_PREFIXES: [&str; 1] = ["skillssh/"];

/// Metadata keys an install adapter records the resolved repository under.
const REPO_METADATA: [&str; 3] = ["source_url", "repo_url", "upstream_repo"];

/// Identifiers these registries own: their second segment is a category, slug
/// or host, not a repository.
const REGISTRY_PREFIXES: [&str; 6] = [
    "official/",
    "clawhub/",
    "claw_hub/",
    "lobehub/",
    "browse-sh/",
    "@",
];

/// Parsed shipped list. Embedded JSON is trusted input; a parse failure still
/// yields an empty list instead of panicking.
static BUNDLED_REVOCATIONS: LazyLock<Vec<Revocation>> =
    LazyLock::new(
        || match parse_feed_bytes(SHIPPED_REVOKED_SKILLS_JSON.as_bytes()) {
            Ok((entries, _intact)) => entries,
            Err(_) => Vec::new(),
        },
    );

/// One reviewed entry: a source repository or a content digest, never a name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Revocation {
    /// Why the skill is listed.
    #[serde(default)]
    pub reason: String,
    /// When the entry was added (`YYYY-MM-DD`), or empty.
    #[serde(default)]
    pub date: String,
    /// Lower-case `owner/repo` of the source repository, when it names one.
    #[serde(default)]
    pub repo: String,
    /// `sha256:<16 hex>` content digest, when it names one.
    #[serde(default)]
    pub hash: String,
    /// What someone who already has the skill must do. An install refusal
    /// leaves it out; a load refusal always carries it.
    #[serde(default)]
    pub action: String,
}

impl Revocation {
    /// The reason and listing date every refusal prints.
    #[must_use]
    pub fn why(&self) -> String {
        let reason = self.reason.trim_end_matches(['.', ' ']);
        let reason = if reason.is_empty() {
            "no reason recorded"
        } else {
            reason
        };
        let date = if self.date.is_empty() {
            "undated"
        } else {
            self.date.as_str()
        };
        format!("{reason} (listed {date})")
    }

    /// Parse one row, refusing a row that names neither a repository nor a
    /// digest, or whose repository/digest is malformed.
    fn from_row(row: &serde_json::Value) -> Option<Self> {
        let object = row.as_object()?;
        let repo = object
            .get("repo")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let hash = object
            .get("hash")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let repo = if valid_repo(&repo) {
            repo
        } else {
            String::new()
        };
        let hash = if valid_hash(&hash) {
            hash
        } else {
            String::new()
        };
        if repo.is_empty() && hash.is_empty() {
            return None;
        }
        Some(Self {
            reason: object
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned(),
            date: object
                .get("date")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned(),
            repo,
            hash,
            action: object
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned(),
        })
    }
}

/// A revoked skill was refused; the message is the user-facing reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevocationRefusal {
    message: String,
}

impl RevocationRefusal {
    /// Build a refusal from its user-facing message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// The user-facing reason.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Consume the refusal, yielding its user-facing reason.
    #[must_use]
    pub fn into_message(self) -> String {
        self.message
    }
}

impl fmt::Display for RevocationRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for RevocationRefusal {}

/// Why a published revocation payload was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RevocationFeedError {
    /// The body is not valid JSON, or has no `revoked` array.
    #[error("revoked skills payload is not valid: {0}")]
    Malformed(String),
    /// The body exceeds [`MAX_REVOKED_FEED_BYTES`].
    #[error("revoked skills payload exceeds the {0}-byte limit")]
    Oversized(usize),
    /// The body names no usable entry.
    #[error("revoked skills payload names no usable entry")]
    Empty,
}

/// One identifier and whatever an install resolved it to, checked together.
#[derive(Debug, Clone, Copy)]
pub struct RevocationCandidate<'a> {
    /// The identifier as requested, or as resolved by an adapter.
    pub identifier: &'a str,
    /// The registry source id the identifier was fetched from.
    pub source: &'a str,
    /// Install metadata naming the repository an adapter resolved to.
    pub metadata: Option<&'a BTreeMap<String, String>>,
    /// Content digest of the downloaded bundle, when one was computed.
    pub content_hash: &'a str,
}

/// One hub lock record, read from either lock layout this build understands:
/// the shared `.hub/lock.json` (`installed`) or `skills.lock.json` (`skills`).
///
/// The derived ordering compares the name first and the provenance after it,
/// so records sorted by it keep one skill's variants together and always in
/// the same order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LockRecord {
    /// Installed skill name.
    pub name: String,
    /// Identifier the skill was installed from.
    pub identifier: String,
    /// Registry source id, normalized to its policy spelling.
    pub source: String,
    /// Install metadata naming the resolved repository.
    pub metadata: BTreeMap<String, String>,
    /// Recorded content digest, when the lock layout records one.
    pub content_hash: String,
    /// Recorded install path. `None` is an older record that names no path
    /// (the skill sits directly under its name); `Some("")` names none at
    /// all and must never claim a same-named folder.
    pub install_path: Option<String>,
}

impl LockRecord {
    /// Build a record from the fields this build's `skills.lock.json` stores.
    #[must_use]
    pub fn from_lock_fields(
        name: &str,
        identifier: &str,
        source: &str,
        download_url: &str,
        installed_path: Option<&str>,
    ) -> Self {
        let normalized_source = policy_source_id(source).to_owned();
        let identifier = identifier.trim();
        let identifier = if identifier.is_empty() {
            format!("{normalized_source}/{name}")
        } else {
            identifier.to_owned()
        };
        let mut metadata = BTreeMap::new();
        if !download_url.trim().is_empty() {
            metadata.insert("source_url".to_owned(), download_url.trim().to_owned());
        }
        Self {
            name: name.to_owned(),
            identifier,
            source: normalized_source,
            metadata,
            content_hash: String::new(),
            install_path: installed_path.map(str::to_owned),
        }
    }
}

/// The shipped list plus the last saved online copy.
#[derive(Debug, Clone, Default)]
pub struct RevocationList {
    entries: Vec<Revocation>,
}

impl RevocationList {
    /// Load the shipped list and the saved online copy of `home`, whatever its
    /// age. No network. `None` loads only the shipped list.
    #[must_use]
    pub fn load(home: Option<&Path>) -> Self {
        let mut entries = bundled_revocations().to_vec();
        if let Some(home) = home {
            entries.extend(read_feed_file(&saved_feed_path(home)));
        }
        Self { entries }
    }

    /// Load the shipped list, `home`'s saved copy and any additional profile
    /// homes' saved copies (a shared skill tree is judged by its owner too).
    #[must_use]
    pub fn with_saved_lists(home: &Path, extra_homes: &[&Path]) -> Self {
        let mut entries = bundled_revocations().to_vec();
        entries.extend(read_feed_file(&saved_feed_path(home)));
        for extra in extra_homes {
            if *extra != home {
                entries.extend(read_feed_file(&saved_feed_path(extra)));
            }
        }
        Self { entries }
    }

    /// The shipped list plus the saved copy of every distinct profile home.
    ///
    /// A tree that sits under no profile home (`home` is [`None`]) reads no
    /// saved copy at all; the shipped list still applies to it.
    #[must_use]
    fn for_homes(home: Option<&Path>, extra_homes: &[PathBuf]) -> Self {
        let mut entries = bundled_revocations().to_vec();
        if let Some(home) = home {
            entries.extend(read_feed_file(&saved_feed_path(home)));
        }
        for extra in extra_homes {
            if Some(extra.as_path()) != home {
                entries.extend(read_feed_file(&saved_feed_path(extra)));
            }
        }
        Self { entries }
    }

    /// Build a list from already-parsed entries (tests and callers that
    /// fetched the list themselves).
    #[must_use]
    pub fn from_entries(entries: Vec<Revocation>) -> Self {
        Self { entries }
    }

    /// Every entry, shipped entries first.
    #[must_use]
    pub fn entries(&self) -> &[Revocation] {
        &self.entries
    }

    /// Whether the list holds no entry at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether any entry matches by content digest, so hashing a directory can
    /// ever refuse it.
    #[must_use]
    pub fn has_hash_entries(&self) -> bool {
        self.entries.iter().any(|entry| !entry.hash.is_empty())
    }

    /// The entry matching one identifier and its resolved metadata/digest.
    #[must_use]
    pub fn match_source(
        &self,
        identifier: &str,
        source: &str,
        metadata: Option<&BTreeMap<String, String>>,
        content_hash: &str,
    ) -> Option<&Revocation> {
        let repos = source_repos(identifier, source, metadata);
        match_entry(&self.entries, &repos, content_hash)
    }

    /// The entry matching a hub lock record by the source, identifiers and
    /// digest it recorded, so local edits do not matter.
    #[must_use]
    pub fn match_installed(&self, record: &LockRecord) -> Option<&Revocation> {
        let repos = source_repos(&record.identifier, &record.source, Some(&record.metadata));
        match_entry(&self.entries, &repos, &record.content_hash)
    }

    /// Refuse an identifier whose source repository or content is listed.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationRefusal`] when the list names this source or
    /// content. No flag skips it.
    pub fn refuse_install(
        &self,
        identifier: &str,
        source: &str,
        metadata: Option<&BTreeMap<String, String>>,
        content_hash: &str,
    ) -> Result<(), RevocationRefusal> {
        if let Some(entry) = self.match_source(identifier, source, metadata, content_hash) {
            return Err(install_refusal(identifier, entry));
        }
        Ok(())
    }

    /// Refuse the first of several candidates: both the requested and the
    /// canonical identifier, every registry spelling, and the download's
    /// digest.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationRefusal`] as [`Self::refuse_install`] does.
    pub fn refuse_candidates(
        &self,
        candidates: &[RevocationCandidate<'_>],
    ) -> Result<(), RevocationRefusal> {
        for candidate in candidates {
            if let Some(entry) = self.match_source(
                candidate.identifier,
                candidate.source,
                candidate.metadata,
                candidate.content_hash,
            ) {
                return Err(install_refusal(candidate.identifier, entry));
            }
        }
        Ok(())
    }
}

/// The shipped list, embedded in the binary.
#[must_use]
pub fn bundled_revocations() -> &'static [Revocation] {
    BUNDLED_REVOCATIONS.as_slice()
}

/// The shipped list plus `home`'s saved online copy, whatever its age.
#[must_use]
pub fn revocations_for_home(home: &Path) -> Vec<Revocation> {
    RevocationList::load(Some(home)).entries().to_vec()
}

/// The saved online copy for `home`.
#[must_use]
pub fn saved_feed_path(home: &Path) -> PathBuf {
    home.join("cache").join("revoked-skills.json")
}

/// Strip one leading UTF-8 byte order mark, if present.
#[must_use]
pub fn strip_utf8_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(UTF8_BOM).unwrap_or(bytes)
}

/// Parse a published revocation payload, refusing anything unusable.
///
/// A payload is accepted only when it is a JSON object with a `revoked` array
/// holding at least one usable entry. The returned flag says whether every
/// row was usable; a damaged row may have named an entry the saved copy still
/// carries.
///
/// # Errors
///
/// Returns [`RevocationFeedError`] for an oversized body, invalid JSON, a
/// missing `revoked` array, or a payload naming no usable entry.
pub fn parse_feed_bytes(bytes: &[u8]) -> Result<(Vec<Revocation>, bool), RevocationFeedError> {
    if bytes.len() > MAX_REVOKED_FEED_BYTES {
        return Err(RevocationFeedError::Oversized(MAX_REVOKED_FEED_BYTES));
    }
    let body = strip_utf8_bom(bytes);
    let document: serde_json::Value = serde_json::from_slice(body)
        .map_err(|error| RevocationFeedError::Malformed(error.to_string()))?;
    let rows = document
        .get("revoked")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| RevocationFeedError::Malformed("missing a 'revoked' array".to_owned()))?;
    let entries: Vec<Revocation> = rows.iter().filter_map(Revocation::from_row).collect();
    if entries.is_empty() {
        return Err(RevocationFeedError::Empty);
    }
    let intact = rows.iter().all(row_is_intact);
    Ok((entries, intact))
}

/// Read a saved feed file (bounded, symlink-refusing). Any error yields an
/// empty list: a damaged local copy names nothing and never clears the shipped
/// list.
#[must_use]
pub fn read_feed_file(path: &Path) -> Vec<Revocation> {
    let Ok(Some((file, metadata))) = open_regular_nofollow(path, "revoked skills list", false)
    else {
        return Vec::new();
    };
    if metadata.len() > MAX_REVOKED_FEED_BYTES as u64 {
        return Vec::new();
    }
    let mut bytes = Vec::new();
    let mut limited = file.take(MAX_REVOKED_FEED_BYTES as u64 + 1);
    if limited.read_to_end(&mut bytes).is_err() || bytes.len() > MAX_REVOKED_FEED_BYTES {
        return Vec::new();
    }
    match parse_feed_bytes(&bytes) {
        Ok((entries, _intact)) => entries,
        Err(_) => Vec::new(),
    }
}

/// Validate a published payload and save it as `home`'s online copy.
///
/// The saved copy is the compact serialization of the distinct entries, and it
/// is written only when that form stays within [`MAX_REVOKED_FEED_BYTES`]: a
/// payload whose saved form would be oversized is refused before the existing
/// copy is touched. Duplicate rows sharing one `(repo, hash)` identity are
/// collapsed at their first publication position, preferring a non-empty
/// `action`, so a feed repeating metadata variants cannot inflate the saved
/// copy. A damaged row is merged with the entries the saved copy already holds,
/// so a damaged row can never drop a known entry. Malformed input is refused
/// before anything is written.
///
/// # Errors
///
/// Returns a validation error for an unusable or oversized payload and an
/// I/O/security error when the saved copy cannot be replaced.
pub fn save_feed_bytes(home: &Path, bytes: &[u8]) -> HermesResult<usize> {
    let (parsed, intact) =
        parse_feed_bytes(bytes).map_err(|error| HermesError::Validation(error.to_string()))?;
    let saved = saved_feed_path(home);
    let mut entries = parsed;
    if !intact {
        for entry in read_feed_file(&saved) {
            entries.push(entry);
        }
    }
    // Keep the first publication position of each `(repo, hash)` identity so
    // repeated metadata variants cannot inflate the saved feed. When duplicate
    // rows disagree, the first non-empty action wins.
    let mut positions: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut distinct: Vec<Revocation> = Vec::with_capacity(entries.len());
    for entry in entries {
        let identity = (entry.repo.clone(), entry.hash.clone());
        match positions.entry(identity) {
            Entry::Occupied(position) => {
                let index = *position.get();
                if let Some(existing) = distinct.get_mut(index)
                    && existing.action.is_empty()
                    && !entry.action.is_empty()
                {
                    *existing = entry;
                }
            }
            Entry::Vacant(position) => {
                position.insert(distinct.len());
                distinct.push(entry);
            }
        }
    }
    let count = distinct.len();
    let document = serde_json::json!({ "revoked": distinct });
    let payload = serde_json::to_vec(&document)?;
    if payload.len() > MAX_REVOKED_FEED_BYTES {
        return Err(HermesError::Validation(format!(
            "revoked skills list would be saved as {} bytes, over the {MAX_REVOKED_FEED_BYTES}-byte \
             limit",
            payload.len()
        )));
    }
    write_private_atomic(&saved, &payload)?;
    Ok(count)
}

/// Whether a saved feed file is younger than `max_age` and a regular file.
#[must_use]
pub fn feed_is_fresh(path: &Path, max_age: Duration) -> bool {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    let Ok(modified) = metadata.modified() else {
        return false;
    };
    let Ok(age) = SystemTime::now().duration_since(modified) else {
        return false;
    };
    age < max_age
}

/// Every lower-case `owner/repo` a hub identifier and its recorded install
/// metadata name.
///
/// Empty for a registry skill (ClawHub, LobeHub) that names none. Every
/// client spelling of the skills.sh prefix is stripped, and a bare
/// `owner/repo/skill` (percent-decoded with `.` and `..` segments normalized),
/// an SCP-style `git@github.com:owner/repo.git`, a GitHub download/API/jsDelivr
/// address, GitHub gist/object/media mirrors and an `<owner>.github.io` site all
/// name their repository.
#[must_use]
pub fn source_repos(
    identifier: &str,
    source: &str,
    metadata: Option<&BTreeMap<String, String>>,
) -> BTreeSet<String> {
    let source = policy_source_id(source).to_ascii_lowercase();
    let mut texts: Vec<String> = Vec::new();
    if let Some(metadata) = metadata {
        for key in REPO_METADATA {
            if let Some(value) = metadata.get(key) {
                let value = value.trim().to_ascii_lowercase();
                if !value.is_empty() {
                    texts.push(value);
                }
            }
        }
    }
    let mut text = crate::hub_search::trimmed_identifier(identifier).to_ascii_lowercase();
    if text.starts_with("well-known:") {
        text.drain(.."well-known:".len());
    }
    for prefix in SKILLS_SH_PREFIXES {
        if text.starts_with(prefix) {
            text.drain(..prefix.len());
        }
    }
    for prefix in SKILLS_SH_ALIAS_PREFIXES {
        if text.starts_with(prefix) {
            text.drain(..prefix.len());
        }
    }
    let qualified_source = format!("{source}/");
    let source_is_registry = REGISTRY_PREFIXES.contains(&qualified_source.as_str());
    let text_is_registry = REGISTRY_PREFIXES
        .iter()
        .any(|prefix| text.starts_with(*prefix));
    if source == "github" || (!source_is_registry && !text_is_registry) {
        texts.push(text);
    }
    let mut found = BTreeSet::new();
    for text in texts {
        let repos = if let Some(url) = scp_git_url(&text) {
            url_repos(&url)
        } else if text.contains("://") {
            url_repos(&text)
        } else {
            let parts = normalized_path_segments(&text);
            let mut named = BTreeSet::new();
            if let [owner, repo, ..] = parts.as_slice() {
                named.insert(format!("{owner}/{repo}"));
            }
            named
        };
        for repo in repos {
            let trimmed = repo.strip_suffix(".git").unwrap_or(repo.as_str());
            if valid_repo(trimmed) {
                found.insert(trimmed.to_owned());
            }
        }
    }
    found
}

/// Normalize a lock source spelling to the policy id it names.
#[must_use]
pub fn policy_source_id(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "github" | "git_hub" => "github",
        "clawhub" | "claw_hub" => "clawhub",
        "official" => "official",
        "skills-sh" | "skills_sh" | "skills.sh" | "skillssh" | "skils-sh" | "skils.sh" => {
            "skills-sh"
        }
        "lobehub" => "lobehub",
        "browse-sh" => "browse-sh",
        "well-known" => "well-known",
        _ => raw.trim(),
    }
}

/// The user-facing install refusal for one listed identifier.
///
/// The identifier is shown with any embedded credentials masked, so a revoked
/// link that carries a token or password never reaches the terminal; the
/// refusal itself still names the entry's reason.
#[must_use]
pub fn install_refusal(identifier: &str, entry: &Revocation) -> RevocationRefusal {
    RevocationRefusal::new(format!(
        "'{}' is on the revoked skills list: {}. --force and --yes do not override this.",
        mask_url_credentials(identifier),
        entry.why()
    ))
}

/// What to tell a user about hub-installed skill `name`: why, what to do,
/// then how to remove it.
#[must_use]
pub fn installed_notice(name: &str, entry: &Revocation) -> String {
    notice(
        name,
        entry,
        &format!("Remove it with `hermes skills uninstall {name}`."),
    )
}

fn notice(name: &str, entry: &Revocation, remove: &str) -> String {
    let mut parts = vec![format!(
        "{REVOKED_SKILL_PREFIX}'{name}' will not load: {}.",
        entry.why()
    )];
    if !entry.action.is_empty() {
        parts.push(entry.action.clone());
    }
    parts.push("Its files were kept.".to_owned());
    if !remove.is_empty() {
        parts.push(remove.to_owned());
    }
    parts.join(" ")
}

fn match_entry<'a>(
    entries: &'a [Revocation],
    repos: &BTreeSet<String>,
    content_hash: &str,
) -> Option<&'a Revocation> {
    let digest = content_hash.trim().to_ascii_lowercase();
    let matches: Vec<&Revocation> = entries
        .iter()
        .filter(|entry| {
            (!entry.repo.is_empty() && repos.contains(&entry.repo))
                || (!digest.is_empty() && entry.hash == digest)
        })
        .collect();
    // The shipped and online list can hold two versions of one entry: the one
    // that warns the user wins.
    if let Some(entry) = matches.iter().find(|entry| !entry.action.is_empty()) {
        return Some(*entry);
    }
    matches.first().copied()
}

fn row_is_intact(row: &serde_json::Value) -> bool {
    let Some(entry) = Revocation::from_row(row) else {
        return false;
    };
    for (key, parsed) in [
        ("repo", !entry.repo.is_empty()),
        ("hash", !entry.hash.is_empty()),
    ] {
        let supplied = row
            .get(key)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.is_empty());
        if supplied != parsed {
            return false;
        }
    }
    true
}

fn valid_repo(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let mut owner_bytes = owner.bytes();
    let Some(head) = owner_bytes.next() else {
        return false;
    };
    if !head.is_ascii_lowercase() && !head.is_ascii_digit() {
        return false;
    }
    if !owner_bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-') {
        return false;
    }
    !name.is_empty()
        && name.bytes().all(|byte| {
            byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || byte == b'.'
                || byte == b'_'
                || byte == b'-'
        })
}

fn valid_hash(hash: &str) -> bool {
    let Some(hex) = hash.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 16
        && hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn scp_git_url(raw: &str) -> Option<String> {
    let (authority, path) = raw.strip_prefix("git@")?.split_once(':')?;
    if authority.is_empty()
        || path.is_empty()
        || authority
            .chars()
            .any(|character| character.is_control() || matches!(character, '/' | '@' | '\\'))
        || path
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
    {
        return None;
    }
    Some(format!("ssh://git@{authority}/{path}"))
}

fn url_repos(raw: &str) -> BTreeSet<String> {
    let Ok(parsed) = Url::parse(raw) else {
        return BTreeSet::new();
    };
    let Some(host) = parsed.host_str() else {
        return BTreeSet::new();
    };
    let lowered = host.trim_end_matches('.').to_ascii_lowercase();
    let host = lowered
        .strip_prefix("www.")
        .unwrap_or(lowered.as_str())
        .to_owned();
    let segments = normalized_path_segments(parsed.path());
    if let Some(account) = host.strip_suffix(".github.io") {
        let mut named = BTreeSet::new();
        named.insert(format!("{account}/{host}"));
        if let Some(first) = segments.first() {
            named.insert(format!("{account}/{first}"));
        }
        return named;
    }
    let required = match host.as_str() {
        "github.com"
        | "raw.githubusercontent.com"
        | "codeload.github.com"
        | "skills.sh"
        | "gist.github.com"
        | "objects.githubusercontent.com"
        | "media.githubusercontent.com" => "",
        "api.github.com" => "repos",
        "cdn.jsdelivr.net" => "gh",
        _ => return BTreeSet::new(),
    };
    let mut path = segments;
    if host == "media.githubusercontent.com"
        && path
            .first()
            .is_some_and(|segment| segment.as_str() == "media")
    {
        path.remove(0);
    }
    if !required.is_empty() {
        if path.first().map(String::as_str) != Some(required) {
            return BTreeSet::new();
        }
        path.remove(0);
    }
    let mut owner_repo: Vec<String> = path.into_iter().take(2).collect();
    if host == "cdn.jsdelivr.net" && owner_repo.len() == 2 {
        let repo = owner_repo[1]
            .split_once('@')
            .map(|(name, _version)| name.to_owned());
        if let Some(repo) = repo {
            owner_repo[1] = repo;
        }
    }
    let mut named = BTreeSet::new();
    if owner_repo.len() == 2 {
        named.insert(owner_repo.join("/"));
    }
    named
}

fn normalized_path_segments(raw: &str) -> Vec<String> {
    let decoded = percent_decode(raw).to_lowercase();
    let mut segments: Vec<String> = Vec::new();
    for part in decoded.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                let _ = segments.pop();
            }
            other => segments.push(other.to_owned()),
        }
    }
    segments
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) =
                (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
        {
            decoded.push(high * 16 + low);
            index += 3;
            continue;
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

const fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// A content digest over `(POSIX relative path, bytes)` pairs, ordered by the
/// path string, in the same shape the upstream installer and scanner use.
#[must_use]
pub fn bundle_content_hash(skill_markdown: &[u8], extras: &[(String, Vec<u8>)]) -> String {
    let mut files: Vec<(&str, &[u8])> = Vec::with_capacity(extras.len().saturating_add(1));
    files.push(("SKILL.md", skill_markdown));
    for (path, bytes) in extras {
        files.push((path.as_str(), bytes.as_slice()));
    }
    files.sort_by_key(|file| file.0);
    let mut hasher = Sha256::new();
    for (path, bytes) in files {
        hasher.update(path.as_bytes());
        hasher.update([0_u8]);
        hasher.update(bytes);
    }
    let digest = hasher.finalize();
    short_digest(&digest)
}

/// The short content digest of one skill directory (or one skill file), or
/// [`None`] when it cannot be read within the bounds.
///
/// Only plain regular files take part. A symbolic link, a Windows reparse
/// point, a FIFO, a socket, or a device anywhere in the tree leaves the digest
/// unavailable instead of being opened: a link would name a file outside the
/// tree, and opening a FIFO or device can block for as long as the caller
/// waits. Every file is opened without following a link, checked to be
/// regular on the opened handle, and read under one shared byte budget.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn content_hash(skill_path: &Path) -> Option<String> {
    let mut hasher = Sha256::new();
    let metadata = std::fs::symlink_metadata(skill_path).ok()?;
    if redirects_like_link(&metadata) {
        return None;
    }
    if metadata.is_file() {
        let bytes = read_hashable_file(skill_path, MAX_HASH_TOTAL_BYTES)?;
        hasher.update(&bytes);
        let digest = hasher.finalize();
        return Some(short_digest(&digest));
    }
    if !metadata.is_dir() {
        return None;
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let mut total_bytes: u64 = 0;
    for entry in WalkDir::new(skill_path)
        .max_depth(MAX_HASH_DEPTH)
        .follow_links(false)
    {
        let entry = entry.ok()?;
        if entry.depth() == 0 {
            continue;
        }
        let file_type = entry.file_type();
        if file_type.is_symlink() {
            return None;
        }
        if file_type.is_dir() {
            #[cfg(windows)]
            {
                // A junction or mount point is a directory to the walker and
                // leads out of the tree.
                let linked = std::fs::symlink_metadata(entry.path())
                    .is_ok_and(|metadata| is_reparse_point(&metadata));
                if linked {
                    return None;
                }
            }
            continue;
        }
        if !file_type.is_file() {
            return None;
        }
        // The size pre-check bounds the file count and the work ahead; the
        // bytes read are bounded again by the shared budget below.
        let metadata = entry.metadata().ok()?;
        if !metadata.is_file() {
            return None;
        }
        if files.len() >= MAX_HASH_FILES {
            return None;
        }
        total_bytes = total_bytes.saturating_add(metadata.len());
        if total_bytes > MAX_HASH_TOTAL_BYTES {
            return None;
        }
        let relative = entry.path().strip_prefix(skill_path).ok()?;
        let relative = relative_slash_path(relative)?;
        files.push((relative, entry.path().to_path_buf()));
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    // Every listed file spends from one budget, in path order, so many small
    // files cannot exceed the per-skill cap the directory pre-check enforces.
    let mut remaining = MAX_HASH_TOTAL_BYTES;
    for (relative, path) in files {
        let bytes = read_hashable_file(&path, remaining)?;
        hasher.update(relative.as_bytes());
        hasher.update([0_u8]);
        hasher.update(&bytes);
        remaining = remaining.saturating_sub(bytes.len() as u64);
    }
    let digest = hasher.finalize();
    Some(short_digest(&digest))
}

/// Read one plain regular file for hashing, keeping it within `limit` bytes.
///
/// The file is opened without following a link and must be regular on the
/// opened handle itself, so an entry swapped between the listing and the open
/// is refused rather than read.
fn read_hashable_file(path: &Path, limit: u64) -> Option<Vec<u8>> {
    let (file, metadata) = open_regular_nofollow(path, "skill file", false).ok()??;
    if !metadata.is_file() || metadata.len() > limit {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 <= limit).then_some(bytes)
}

/// Whether an entry is a link the digest must refuse: a symbolic link
/// everywhere, and on Windows any other reparse point (an NTFS junction or
/// mount point) as well.
fn redirects_like_link(metadata: &std::fs::Metadata) -> bool {
    metadata.file_type().is_symlink() || is_reparse_point(metadata)
}

/// Whether a Windows entry is a reparse point; never elsewhere.
fn is_reparse_point(metadata: &std::fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;

        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

        metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    {
        let _ = metadata;
        false
    }
}

fn relative_slash_path(path: &Path) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for component in path.components() {
        match component {
            std::path::Component::Normal(part) => parts.push(part.to_str()?),
            std::path::Component::CurDir => {}
            _ => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn short_digest(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(16);
    for byte in digest.iter().take(8) {
        let _ = write!(hex, "{byte:02x}");
    }
    format!("sha256:{hex}")
}

/// Normalize a lock record's install directory under `tree`, without
/// requiring the folder to exist.
///
/// `recorded` is the lock record's install path:
///
/// - [`None`] is an older record, installed under its name;
/// - `Some("")` names no directory at all;
/// - an absolute path is accepted when it carries no parent segment (a drive
///   prefix is legitimate on Windows);
/// - a relative path is normalized (`.` segments dropped, `..`, drive colons,
///   NUL bytes and Windows trailing dots/spaces refused) and must end in
///   `name`.
#[must_use]
pub fn resolve_install_path(tree: &Path, name: &str, recorded: Option<&str>) -> Option<PathBuf> {
    let folder = match recorded {
        None => tree.join(name),
        Some("") => return None,
        Some(raw) => {
            let path = Path::new(raw);
            if path.is_absolute() {
                // A drive prefix is legitimate on Windows; a parent segment
                // is never, however the path spells it.
                if path
                    .components()
                    .any(|component| component == std::path::Component::ParentDir)
                {
                    return None;
                }
                path.to_path_buf()
            } else {
                let relative = normalize_lock_install_path(raw, name)?;
                tree.join(relative)
            }
        }
    };
    if folder.file_name().and_then(std::ffi::OsStr::to_str) != Some(name) {
        return None;
    }
    Some(folder)
}

/// Resolve a lock record's install directory and require its resolved path to
/// stay strictly below `tree`.
///
/// Returns [`None`] when [`resolve_install_path`] names nothing, the folder
/// does not exist, or resolving links leads outside `tree`.
#[must_use]
pub fn resolve_install_dir(tree: &Path, name: &str, recorded: Option<&str>) -> Option<PathBuf> {
    let folder = resolve_install_path(tree, name, recorded)?;
    let root = strip_windows_verbatim_drive(&std::fs::canonicalize(tree).ok()?);
    let resolved = strip_windows_verbatim_drive(&std::fs::canonicalize(&folder).ok()?);
    if resolved == root || !resolved.starts_with(&root) {
        return None;
    }
    Some(folder)
}

/// Normalize a relative lock install path, refusing anything that is not
/// strictly a relative path ending in `name`.
fn normalize_lock_install_path(raw: &str, name: &str) -> Option<String> {
    let raw = raw.replace('\\', "/");
    if raw.is_empty() || raw.starts_with('/') || raw.contains('\0') || raw.contains(':') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for part in raw.split('/') {
        match part {
            "" | "." => {}
            ".." => return None,
            other => {
                if other.trim_end_matches(['.', ' ']).is_empty()
                    || other.ends_with('.')
                    || other.ends_with(' ')
                    || is_reserved_device_name(other)
                {
                    return None;
                }
                parts.push(other);
            }
        }
    }
    let last = parts.last().copied()?;
    if last != name {
        return None;
    }
    Some(parts.join("/"))
}

fn is_reserved_device_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    let stem = upper
        .split_once(['.', ':'])
        .map_or(upper.as_str(), |(stem, _)| stem);
    let stem = stem.trim_end_matches(['.', ' ']);
    if matches!(
        stem,
        "CON" | "PRN" | "AUX" | "NUL" | "CLOCK$" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    ["COM", "LPT"].into_iter().any(|prefix| {
        stem.strip_prefix(prefix)
            .is_some_and(|digits| digits.len() == 1 && digits.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// The distinct records of the lock files that own one skills tree.
///
/// Two layouts in one file, or two lock files for one tree, may name a skill
/// with different provenance. Each distinct record still names the install, so
/// each is matched and the strictest match decides; nothing is overwritten.
/// A record is told apart by its whole content, so the same row read twice is
/// one record. The set keeps them sorted: one lookup places each row, and the
/// order in which the layouts or the files named them never changes the
/// result.
type LockRecords = BTreeSet<LockRecord>;

/// Read every record of one hub lock file, supporting both the shared
/// `.hub/lock.json` layout and this build's `skills.lock.json` layout.
///
/// Both layouts may name one skill. Every distinct record is kept and matched
/// on its own, so a later row never hides an earlier one that names a
/// revoked source; identical rows are returned once. The records come back
/// sorted by name and then by provenance (see [`LockRecord`]).
#[must_use]
pub fn read_lock_records(lock_path: &Path) -> Vec<LockRecord> {
    let Some(document) = read_lock_document(lock_path) else {
        return Vec::new();
    };
    let mut records = LockRecords::default();
    if let Some(installed) = document
        .get("installed")
        .and_then(serde_json::Value::as_object)
    {
        for (name, record) in installed {
            if let Some(record) = shared_lock_record(name, record) {
                records.insert(record);
            }
        }
    }
    if let Some(skills) = document
        .get("skills")
        .and_then(serde_json::Value::as_object)
    {
        for (name, record) in skills {
            if let Some(record) = cli_lock_record(name, record) {
                records.insert(record);
            }
        }
    }
    records.into_iter().collect()
}

fn read_lock_document(lock_path: &Path) -> Option<serde_json::Value> {
    let (file, metadata) =
        open_regular_nofollow(lock_path, "skills hub lockfile", false).ok()??;
    if metadata.len() > MAX_LOCK_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    let mut limited = file.take(MAX_LOCK_BYTES + 1);
    limited.read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_LOCK_BYTES {
        return None;
    }
    serde_json::from_slice(strip_utf8_bom(&bytes)).ok()
}

fn shared_lock_record(name: &str, record: &serde_json::Value) -> Option<LockRecord> {
    let object = record.as_object()?;
    let identifier = object
        .get("identifier")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let source = object
        .get("source")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_owned();
    let metadata: BTreeMap<String, String> = match object.get("metadata") {
        Some(serde_json::Value::Object(map)) => map
            .iter()
            .filter_map(|(key, value)| value.as_str().map(|value| (key.clone(), value.to_owned())))
            .collect(),
        _ => BTreeMap::new(),
    };
    let content_hash = object
        .get("content_hash")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_owned();
    let install_path = match object.get("install_path") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(raw)) => Some(raw.clone()),
        Some(_) => Some(String::new()),
    };
    Some(LockRecord {
        name: name.to_owned(),
        identifier,
        source: policy_source_id(&source).to_owned(),
        metadata,
        content_hash,
        install_path,
    })
}

fn cli_lock_record(name: &str, record: &serde_json::Value) -> Option<LockRecord> {
    let object = record.as_object()?;
    let source = object
        .get("source")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let download_url = object
        .get("download_url")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let installed_path = object
        .get("installed_path")
        .and_then(serde_json::Value::as_str);
    let identifier = object
        .get("lock_identifier")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    Some(LockRecord::from_lock_fields(
        name,
        identifier,
        source,
        download_url,
        installed_path,
    ))
}

/// One revoked hub install: its folder as the lock names it, its folder with
/// links resolved, the skill name and the matching entry.
#[derive(Debug, Clone)]
struct InstalledSkill {
    folder: PathBuf,
    resolved: PathBuf,
    name: String,
    entry: Revocation,
}

/// Revoked hub installs as one home sees them.
///
/// The record that counts is in the lock file that owns a skill's tree, which
/// may be another profile's (a shared root, a shared subfolder or a link).
/// Make one per check: it looks at each folder once.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum FolderIdentity {
    #[cfg(unix)]
    DeviceInode { device: u64, inode: u64 },
    #[cfg(not(unix))]
    Canonical(PathBuf),
}

/// Cached revocation lookup state over installed skill trees for one discovery pass.
#[derive(Debug)]
#[allow(clippy::type_complexity)]
pub struct InstalledRevocations {
    /// The profile home whose saved online copy applies. [`None`] for a tree
    /// that sits under no profile home: no saved copy is read for it, and the
    /// shipped list still applies.
    home: Option<PathBuf>,
    /// The skills tree this view reports installs for.
    own: PathBuf,
    lists: RevocationList,
    real_cache: RefCell<BTreeMap<PathBuf, PathBuf>>,
    identity_cache: RefCell<BTreeMap<PathBuf, Option<FolderIdentity>>>,
    ancestor_cache: RefCell<BTreeMap<PathBuf, Rc<BTreeSet<FolderIdentity>>>>,
    tree_cache: RefCell<BTreeMap<PathBuf, Rc<[PathBuf]>>>,
    install_cache: RefCell<BTreeMap<PathBuf, Rc<[InstalledSkill]>>>,
    #[cfg(test)]
    install_lookups: RefCell<usize>,
}

impl InstalledRevocations {
    /// Build the view of revoked installs under `home`.
    #[must_use]
    pub fn new(home: &Path) -> Self {
        Self::anchored_at(Some(home), home.join("skills"))
    }

    /// Build the view of a skills tree that sits under no profile home.
    ///
    /// No saved online copy is read for it, because no profile owns one. The
    /// shipped list is never skipped: an install it names is refused wherever
    /// its tree lives.
    #[must_use]
    pub fn without_home(skills_tree: &Path) -> Self {
        Self::anchored_at(None, skills_tree.to_path_buf())
    }

    fn anchored_at(home: Option<&Path>, own: PathBuf) -> Self {
        Self {
            home: home.map(Path::to_path_buf),
            own,
            lists: RevocationList::load(home),
            real_cache: RefCell::new(BTreeMap::new()),
            identity_cache: RefCell::new(BTreeMap::new()),
            ancestor_cache: RefCell::new(BTreeMap::new()),
            tree_cache: RefCell::new(BTreeMap::new()),
            install_cache: RefCell::new(BTreeMap::new()),
            #[cfg(test)]
            install_lookups: RefCell::new(0),
        }
    }

    /// The profile home this view was built for, or [`None`] when its skills
    /// tree sits under none.
    #[must_use]
    pub fn home(&self) -> Option<&Path> {
        self.home.as_deref()
    }

    /// Whether any list names a content digest, so hashing can ever refuse.
    #[must_use]
    pub fn has_hash_entries(&self) -> bool {
        self.lists.has_hash_entries()
    }

    /// Why the hub install holding `skill_md` is revoked, else empty.
    ///
    /// Looked for where the skill's directory was found, where that directory
    /// leads and where the file leads, through every lock file that owns one
    /// of those folders. Directory matching uses real folder identity as well
    /// as lexical paths, so case-only aliases match on case-insensitive disks.
    #[must_use]
    pub fn notice(&self, skill_md: &Path) -> Option<String> {
        let folder = skill_md.parent()?;
        let resolved_folder = self.real(folder);
        let resolved_file = self.real(skill_md);
        let mut folders = vec![folder.to_path_buf()];
        push_unique(&mut folders, resolved_folder);
        if let Some(parent) = resolved_file.parent() {
            push_unique(&mut folders, parent.to_path_buf());
        }
        let mut trees = vec![self.own.clone()];
        for candidate in &folders {
            for tree in self.trees_for(candidate).iter() {
                push_unique(&mut trees, tree.clone());
            }
        }
        for tree in &trees {
            for install in self.installs_for(tree).iter() {
                if folders.iter().any(|directory| {
                    self.in_folder(directory, &install.folder)
                        || (install.resolved != install.folder
                            && self.in_folder(directory, &install.resolved))
                }) {
                    return Some(self.describe(tree, install));
                }
            }
        }
        None
    }

    /// Why the files in `skill_dir` match a listed hash, else empty. A hand
    /// copy has no lock record, so only the digest can name it.
    #[must_use]
    pub fn hash_refusal(&self, skill_dir: &Path) -> Option<String> {
        if !self.lists.has_hash_entries() {
            return None;
        }
        let digest = content_hash(skill_dir)?;
        let entry = self
            .lists
            .entries()
            .iter()
            .find(|entry| !entry.hash.is_empty() && entry.hash == digest)?;
        let name = skill_dir
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("skill");
        Some(notice(
            name,
            entry,
            &format!("Remove it by deleting {}.", skill_dir.display()),
        ))
    }

    /// Why this skill must not load, else empty.
    #[must_use]
    pub fn load_refusal(&self, skill_md: &Path, skill_dir: Option<&Path>) -> String {
        self.notice(skill_md)
            .or_else(|| skill_dir.and_then(|dir| self.hash_refusal(dir)))
            .unwrap_or_default()
    }

    /// `{install folder: what to tell the user}` for every revoked install
    /// this home has or can load from a shared tree.
    #[must_use]
    pub fn notices(&self) -> BTreeMap<PathBuf, String> {
        let mut found = BTreeMap::new();
        for install in self.installs_for(&self.own).iter() {
            found.insert(install.folder.clone(), self.describe(&self.own, install));
        }
        let mut visited = 0_usize;
        for entry in WalkDir::new(&self.own)
            .max_depth(MAX_NOTICE_DEPTH)
            .follow_links(false)
        {
            visited = visited.saturating_add(1);
            if visited > MAX_NOTICE_ENTRIES {
                break;
            }
            let Ok(entry) = entry else {
                continue;
            };
            if entry.file_type().is_symlink() {
                let Ok(metadata) = std::fs::metadata(entry.path()) else {
                    continue;
                };
                if metadata.is_dir()
                    && let Some(revoked) = self.notice(&entry.path().join("SKILL.md"))
                {
                    found.entry(entry.path().to_path_buf()).or_insert(revoked);
                }
                continue;
            }
            if entry.file_type().is_file()
                && entry.file_name().to_str() == Some("SKILL.md")
                && let Some(revoked) = self.notice(entry.path())
                && let Some(parent) = entry.path().parent()
            {
                found.entry(parent.to_path_buf()).or_insert(revoked);
            }
        }
        found
    }

    /// Same notice map as [`Self::notices`], projected from a turn's existing
    /// walk instead of walking the skills tree again.
    ///
    /// Every listed document still goes through [`Self::notice`], so a hub
    /// lock, a linked tree, and a folder identity are rechecked exactly as the
    /// full walk checked them. The caller supplies only paths and linked
    /// directories the walk observed.
    #[must_use]
    pub(crate) fn notices_for_walk(
        &self,
        skill_files: &[PathBuf],
        linked_dirs: &[PathBuf],
    ) -> BTreeMap<PathBuf, String> {
        let mut found = BTreeMap::new();
        for install in self.installs_for(&self.own).iter() {
            found.insert(install.folder.clone(), self.describe(&self.own, install));
        }
        let mut visited = 0_usize;
        for path in skill_files {
            visited = visited.saturating_add(1);
            if visited > MAX_NOTICE_ENTRIES {
                break;
            }
            if let Some(revoked) = self.notice(path)
                && let Some(parent) = path.parent()
            {
                found.entry(parent.to_path_buf()).or_insert(revoked);
            }
        }
        for directory in linked_dirs {
            if visited > MAX_NOTICE_ENTRIES {
                break;
            }
            visited = visited.saturating_add(1);
            if let Some(revoked) = self.notice(&directory.join("SKILL.md")) {
                found.entry(directory.clone()).or_insert(revoked);
            }
        }
        found
    }

    /// `{SKILL.md: notice}` for those of `skill_mds` that belong to a revoked
    /// hub install.
    #[must_use]
    pub fn revoked_skill_files(&self, skill_mds: &[PathBuf]) -> BTreeMap<PathBuf, String> {
        skill_mds
            .iter()
            .filter_map(|path| self.notice(path).map(|revoked| (path.clone(), revoked)))
            .collect()
    }

    fn real(&self, path: &Path) -> PathBuf {
        if let Some(found) = self.real_cache.borrow().get(path) {
            return found.clone();
        }
        let found = std::fs::canonicalize(path).map_or_else(
            |_| strip_windows_verbatim_drive(path),
            |canonical| strip_windows_verbatim_drive(&canonical),
        );
        self.real_cache
            .borrow_mut()
            .insert(path.to_path_buf(), found.clone());
        found
    }

    fn path_key(path: &Path) -> PathBuf {
        #[cfg(windows)]
        {
            PathBuf::from(path.to_string_lossy().to_lowercase())
        }
        #[cfg(not(windows))]
        {
            path.to_path_buf()
        }
    }

    fn same(&self, first: &Path, second: &Path) -> bool {
        let first = strip_windows_verbatim_drive(first);
        let second = strip_windows_verbatim_drive(second);
        if Self::path_key(&first) == Self::path_key(&second) {
            return true;
        }
        let real_first = self.real(&first);
        let real_second = self.real(&second);
        if Self::path_key(&real_first) == Self::path_key(&real_second) {
            return true;
        }
        self.identity(&real_first)
            .is_some_and(|identity| self.identity(&real_second).as_ref() == Some(&identity))
    }

    fn identity(&self, path: &Path) -> Option<FolderIdentity> {
        if let Some(found) = self.identity_cache.borrow().get(path).cloned() {
            return found;
        }
        let metadata = std::fs::metadata(path).ok();
        #[cfg(unix)]
        let found = metadata.and_then(|metadata| {
            use std::os::unix::fs::MetadataExt as _;

            (metadata.ino() != 0).then_some(FolderIdentity::DeviceInode {
                device: metadata.dev(),
                inode: metadata.ino(),
            })
        });
        #[cfg(not(unix))]
        let found = metadata.map(|_| FolderIdentity::Canonical(Self::path_key(&self.real(path))));
        self.identity_cache
            .borrow_mut()
            .insert(path.to_path_buf(), found.clone());
        found
    }

    fn ancestors(&self, folder: &Path) -> Rc<BTreeSet<FolderIdentity>> {
        if let Some(found) = self.ancestor_cache.borrow().get(folder) {
            return Rc::clone(found);
        }
        let mut identities = folder
            .parent()
            .map(|parent| self.ancestors(parent))
            .map_or_else(BTreeSet::new, |ancestors| (*ancestors).clone());
        if let Some(identity) = self.identity(folder) {
            identities.insert(identity);
        }
        let found = Rc::new(identities);
        self.ancestor_cache
            .borrow_mut()
            .insert(folder.to_path_buf(), Rc::clone(&found));
        found
    }

    fn in_folder(&self, directory: &Path, folder: &Path) -> bool {
        let directory = strip_windows_verbatim_drive(directory);
        let folder = strip_windows_verbatim_drive(folder);
        if directory.starts_with(&folder) {
            return true;
        }
        let real_directory = self.real(&directory);
        let real_folder = self.real(&folder);
        if Self::path_key(&real_directory).starts_with(Self::path_key(&real_folder)) {
            return true;
        }
        self.identity(&folder)
            .is_some_and(|target| self.ancestors(&directory).contains(&target))
    }

    fn trees_for(&self, folder: &Path) -> Rc<[PathBuf]> {
        if let Some(found) = self.tree_cache.borrow().get(folder) {
            return Rc::clone(found);
        }
        let mut trees = Vec::new();
        let mut current = Some(folder.to_path_buf());
        let mut depth = 0_usize;
        while let Some(tree) = current {
            if tree_has_lock(&tree) {
                trees.push(tree.clone());
            }
            if depth >= MAX_TREE_ANCESTORS {
                break;
            }
            current = tree.parent().map(Path::to_path_buf);
            depth = depth.saturating_add(1);
        }
        let found: Rc<[PathBuf]> = Rc::from(trees);
        self.tree_cache
            .borrow_mut()
            .insert(folder.to_path_buf(), Rc::clone(&found));
        found
    }

    fn installs_for(&self, tree: &Path) -> Rc<[InstalledSkill]> {
        if let Some(found) = self.install_cache.borrow().get(tree) {
            return Rc::clone(found);
        }
        #[cfg(test)]
        {
            let mut lookups = self.install_lookups.borrow_mut();
            *lookups = lookups.saturating_add(1);
        }
        let owner = tree.parent().map(Path::to_path_buf);
        let mut extra_homes: Vec<PathBuf> = Vec::new();
        if let Some(owner) = &owner {
            push_unique(&mut extra_homes, owner.clone());
        }
        // A lock in a shared subfolder is still owned by the profile whose
        // `skills` directory sits above it, so include that profile's saved
        // list as well.
        for ancestor in tree.ancestors().take(MAX_TREE_ANCESTORS) {
            if ancestor.file_name().and_then(std::ffi::OsStr::to_str) == Some("skills")
                && let Some(profile) = ancestor.parent()
            {
                push_unique(&mut extra_homes, profile.to_path_buf());
            }
        }
        let lists = RevocationList::for_homes(self.home.as_deref(), &extra_homes);
        // Both lock files may name one skill. Every record is kept, so the
        // stricter provenance is matched instead of being overwritten.
        let mut records = LockRecords::default();
        for record in read_lock_records(&tree.join(".hub").join("lock.json")) {
            records.insert(record);
        }
        if let Some(owner) = &owner {
            let lock = owner.join("skills.lock.json");
            if lock != tree.join(".hub").join("lock.json") {
                for record in read_lock_records(&lock) {
                    records.insert(record);
                }
            }
        }
        let mut found = Vec::new();
        for record in records {
            let Some(entry) = lists.match_installed(&record) else {
                continue;
            };
            let Some(folder) =
                resolve_install_dir(tree, &record.name, record.install_path.as_deref())
            else {
                continue;
            };
            let resolved = self.real(&folder);
            keep_revoked_install(
                &mut found,
                InstalledSkill {
                    folder,
                    resolved,
                    name: record.name,
                    entry: entry.clone(),
                },
            );
        }
        let found: Rc<[InstalledSkill]> = Rc::from(found);
        self.install_cache
            .borrow_mut()
            .insert(tree.to_path_buf(), Rc::clone(&found));
        found
    }

    fn describe(&self, tree: &Path, install: &InstalledSkill) -> String {
        if self.same(tree, &self.own) {
            return installed_notice(&install.name, &install.entry);
        }
        let remove = if let Some(owner) = tree.parent()
            && owner
                .parent()
                .and_then(Path::file_name)
                .and_then(std::ffi::OsStr::to_str)
                == Some("profiles")
            && let Some(profile) = owner.file_name().and_then(std::ffi::OsStr::to_str)
            && valid_profile_component(profile)
        {
            format!(
                "Remove it with `hermes -p {profile} skills uninstall {}`.",
                install.name
            )
        } else {
            format!("Remove it by deleting {}.", install.folder.display())
        };
        notice(&install.name, &install.entry, &remove)
    }
}

fn tree_has_lock(tree: &Path) -> bool {
    regular_file_exists(&tree.join(".hub").join("lock.json"))
        || tree
            .parent()
            .is_some_and(|owner| regular_file_exists(&owner.join("skills.lock.json")))
}

fn regular_file_exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_file())
}

fn valid_profile_component(profile: &str) -> bool {
    !profile.is_empty()
        && profile.len() <= 64
        && profile
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn push_unique(items: &mut Vec<PathBuf>, value: PathBuf) {
    if !items.contains(&value) {
        items.push(value);
    }
}

/// Record one revoked install, keeping one row per skill folder.
///
/// Two records may name one folder. The row kept carries the entry that
/// tells the user what to do, so a warning is never lost to a plainer match.
fn keep_revoked_install(found: &mut Vec<InstalledSkill>, install: InstalledSkill) {
    if let Some(existing) = found
        .iter_mut()
        .find(|known| known.name == install.name && known.folder == install.folder)
    {
        if existing.entry.action.is_empty() && !install.entry.action.is_empty() {
            existing.entry = install.entry;
        }
        return;
    }
    found.push(install);
}

/// `{install folder: what to tell the user}` for every revoked skill installed
/// under `home`, including one reached through a shared tree.
#[must_use]
pub fn installed_notices(home: &Path) -> BTreeMap<PathBuf, String> {
    InstalledRevocations::new(home).notices()
}

/// Why this skill must not load, or empty.
///
/// Without a profile home no saved online copy exists to read; the shipped
/// list still decides, so it is never skipped for want of a home.
#[must_use]
pub fn load_refusal(skill_md: &Path, skill_dir: Option<&Path>, home: Option<&Path>) -> String {
    let view = match home {
        Some(home) => InstalledRevocations::new(home),
        None => InstalledRevocations::without_home(
            skill_dir.or_else(|| skill_md.parent()).unwrap_or(skill_md),
        ),
    };
    view.load_refusal(skill_md, skill_dir)
}

fn write_private_atomic(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    let parent = path
        .parent()
        .ok_or_else(|| HermesError::Validation("revoked list path has no parent".to_owned()))?;
    ensure_private_dir(parent)?;
    let file_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("revoked-skills.json");
    let unique = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let temp = parent.join(format!(".{file_name}.{}.{unique}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&temp);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp).map_err(HermesError::Io)?;
    file.write_all(bytes).map_err(HermesError::Io)?;
    file.sync_all().map_err(HermesError::Io)?;
    drop(file);
    std::fs::rename(&temp, path).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        HermesError::Io(error)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;

    fn write_shared_install(root: &Path) -> PathBuf {
        let skill_md = root.join("alpha/SKILL.md");
        fs::create_dir_all(skill_md.parent().unwrap()).unwrap();
        fs::write(
            &skill_md,
            "---\nname: alpha\ndescription: fixture\n---\nbody\n",
        )
        .unwrap();
        fs::create_dir_all(root.join(".hub")).unwrap();
        let lock = serde_json::json!({
            "version": 1,
            "installed": {
                "alpha": {
                    "source": "github",
                    "identifier": "invented/pack/alpha",
                    "install_path": "alpha"
                }
            }
        });
        fs::write(
            root.join(".hub/lock.json"),
            serde_json::to_vec(&lock).unwrap(),
        )
        .unwrap();
        skill_md
    }

    #[test]
    fn install_refusal_masks_credentials_in_the_identifier() {
        let entry = Revocation {
            reason: "fixture".to_owned(),
            date: "2026-12-24".to_owned(),
            repo: "invented/pack".to_owned(),
            hash: String::new(),
            action: String::new(),
        };
        let masked = install_refusal("https://user:secret@github.com/invented/pack", &entry);
        assert_eq!(
            masked.message(),
            "'https://***@github.com/invented/pack' is on the revoked skills list: fixture (listed 2026-12-24). --force and --yes do not override this."
        );

        let plain = install_refusal("invented/pack/alpha", &entry);
        assert_eq!(
            plain.message(),
            "'invented/pack/alpha' is on the revoked skills list: fixture (listed 2026-12-24). --force and --yes do not override this."
        );
    }

    fn revoke_invented_pack(home: &Path) {
        let list = serde_json::json!({
            "revoked": [{
                "repo": "invented/pack",
                "reason": "fixture",
                "date": "2026-12-24"
            }]
        });
        save_feed_bytes(home, &serde_json::to_vec(&list).unwrap()).unwrap();
    }

    #[test]
    fn revocation_lookups_dedupe_per_home_per_pass_and_refresh_between_passes() {
        let directory = tempdir().unwrap();
        let shared = directory.path().join("shared");
        let skill_md = write_shared_install(&shared);
        let home_one = directory.path().join("one");
        let home_two = directory.path().join("two");
        for home in [&home_one, &home_two] {
            fs::create_dir_all(home.join("skills")).unwrap();
        }
        let files = || vec![skill_md.clone(), skill_md.clone()];

        let first_pass = InstalledRevocations::new(&home_one);
        let before = first_pass.revoked_skill_files(&files());
        assert!(before.is_empty());
        let first_lookups = *first_pass.install_lookups.borrow();
        assert!(first_lookups > 0);
        assert!(first_pass.revoked_skill_files(&files()).is_empty());
        assert_eq!(*first_pass.install_lookups.borrow(), first_lookups);

        revoke_invented_pack(&home_two);
        let second_home_pass = InstalledRevocations::new(&home_two);
        let second_home = second_home_pass.revoked_skill_files(&files());
        assert_eq!(second_home.len(), 1, "the second home revokes its copy");
        let second_lookups = *second_home_pass.install_lookups.borrow();
        assert!(second_lookups > 0);
        assert_eq!(second_home_pass.revoked_skill_files(&files()).len(), 1);
        assert_eq!(*second_home_pass.install_lookups.borrow(), second_lookups);
        assert!(before.is_empty(), "the first home remains isolated");

        revoke_invented_pack(&home_one);
        let after = InstalledRevocations::new(&home_one).revoked_skill_files(&files());
        assert_ne!(before, after, "a new pass sees the new revocation");
        assert_eq!(after.len(), 1);
        assert!(
            first_pass.revoked_skill_files(&files()).is_empty(),
            "an existing pass keeps its consistent snapshot"
        );
        assert_eq!(*first_pass.install_lookups.borrow(), first_lookups);
    }

    /// Write one plain skill folder under `tree` and return its `SKILL.md`.
    fn write_install(tree: &Path, relative: &str, name: &str) -> PathBuf {
        let skill_md = tree.join(relative).join("SKILL.md");
        fs::create_dir_all(skill_md.parent().unwrap()).unwrap();
        fs::write(
            &skill_md,
            format!("---\nname: {name}\ndescription: fixture\n---\nbody\n"),
        )
        .unwrap();
        skill_md
    }

    fn write_json(path: &Path, document: &serde_json::Value) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, serde_json::to_vec(document).unwrap()).unwrap();
    }

    fn revoke_repo(home: &Path, repo: &str) {
        let list = serde_json::json!({
            "revoked": [{
                "repo": repo,
                "reason": "fixture",
                "date": "2026-12-24"
            }]
        });
        save_feed_bytes(home, &serde_json::to_vec(&list).unwrap()).unwrap();
    }

    /// One lock row naming `repository` that either lock layout can read.
    fn provenance_row(repository: &str) -> serde_json::Value {
        serde_json::json!({
            "identifier": format!("{repository}/helper"),
            "lock_identifier": format!("{repository}/helper"),
            "source": "github",
            "install_path": "hub/helper",
            "installed_path": "hub/helper",
            "download_url": format!("https://github.com/{repository}"),
        })
    }

    #[cfg(unix)]
    #[test]
    fn content_hash_refuses_links_and_never_opens_what_they_name() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let skill = directory.path().join("skill");
        fs::create_dir_all(skill.join("scripts")).unwrap();
        fs::write(skill.join("SKILL.md"), b"body").unwrap();
        fs::write(skill.join("scripts/check.sh"), b"echo ok\n").unwrap();
        let extras = vec![("scripts/check.sh".to_owned(), b"echo ok\n".to_vec())];
        let plain = content_hash(&skill).expect("plain files hash");
        assert_eq!(plain, bundle_content_hash(b"body", &extras));

        // A link to a file outside the tree is not hashed through its target.
        let outside = directory.path().join("outside.txt");
        fs::write(&outside, b"outside").unwrap();
        symlink(&outside, skill.join("leak.txt")).unwrap();
        assert_eq!(content_hash(&skill), None);
        assert_eq!(fs::read(&outside).unwrap(), b"outside");

        // A link to a file inside the tree is refused all the same.
        fs::remove_file(skill.join("leak.txt")).unwrap();
        symlink(skill.join("scripts/check.sh"), skill.join("alias.sh")).unwrap();
        assert_eq!(content_hash(&skill), None);

        // A dangling link and a link to a directory are refused too.
        fs::remove_file(skill.join("alias.sh")).unwrap();
        symlink(directory.path().join("missing"), skill.join("dangling")).unwrap();
        assert_eq!(content_hash(&skill), None);
        fs::remove_file(skill.join("dangling")).unwrap();
        symlink(skill.join("scripts"), skill.join("linked-dir")).unwrap();
        assert_eq!(content_hash(&skill), None);
        fs::remove_file(skill.join("linked-dir")).unwrap();

        // One skill file named directly must be plain as well.
        assert!(content_hash(&skill.join("SKILL.md")).is_some());
        fs::remove_file(skill.join("SKILL.md")).unwrap();
        symlink(&outside, skill.join("SKILL.md")).unwrap();
        assert_eq!(content_hash(&skill.join("SKILL.md")), None);
        assert_eq!(content_hash(&skill), None);
        fs::remove_file(skill.join("SKILL.md")).unwrap();

        // With every link gone the digest is the plain one again.
        fs::write(skill.join("SKILL.md"), b"body").unwrap();
        assert_eq!(content_hash(&skill), Some(plain));
    }

    #[cfg(unix)]
    #[test]
    fn content_hash_refuses_a_fifo_instead_of_opening_it() {
        let directory = tempdir().unwrap();
        let skill = directory.path().join("skill");
        fs::create_dir_all(&skill).unwrap();
        fs::write(skill.join("SKILL.md"), b"body").unwrap();
        assert!(content_hash(&skill).is_some());
        let fifo = skill.join("pipe");
        let created = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|status| status.success());
        if !created {
            // No `mkfifo` on this host: nothing is left to exercise.
            return;
        }

        // Opening a FIFO with no writer blocks, so the digest is taken on a
        // helper thread and awaited under a bound.
        let (sender, receiver) = std::sync::mpsc::channel();
        let probed = skill.clone();
        std::thread::spawn(move || {
            let _ = sender.send(content_hash(&probed));
        });
        let hashed = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("hashing a tree with a FIFO must not block");
        assert_eq!(hashed, None);

        fs::remove_file(&fifo).unwrap();
        assert!(content_hash(&skill).is_some());
    }

    #[test]
    fn every_lock_record_is_matched_so_a_later_row_never_hides_a_revoked_one() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let tree = home.join("skills");
        let skill_md = write_install(&tree, "hub/helper", "helper");
        let revoked = provenance_row("evil/pack");
        let clean = provenance_row("good/pack");
        let lock = tree.join(".hub/lock.json");
        // Both layouts name one skill: either order keeps both rows, and the
        // revoked provenance is matched whichever row comes last.
        for document in [
            serde_json::json!({"installed": {"helper": revoked}, "skills": {"helper": clean}}),
            serde_json::json!({"installed": {"helper": clean}, "skills": {"helper": revoked}}),
        ] {
            write_json(&lock, &document);
            let records = read_lock_records(&lock);
            assert_eq!(records.len(), 2, "both rows are kept");
            revoke_repo(&home, "evil/pack");
            let notice = InstalledRevocations::new(&home).notice(&skill_md);
            assert!(
                notice
                    .as_ref()
                    .is_some_and(|notice| notice.contains("fixture")),
                "a clean row must not hide the revoked one: {notice:?}"
            );
        }

        // The very same provenance read from both layouts is stored once.
        let same = serde_json::json!({
            "installed": {"helper": {
                "identifier": "good/pack/helper",
                "source": "github",
                "install_path": "hub/helper",
            }},
            "skills": {"helper": {
                "lock_identifier": "good/pack/helper",
                "source": "github",
                "installed_path": "hub/helper",
            }},
        });
        write_json(&lock, &same);
        assert_eq!(
            read_lock_records(&lock).len(),
            1,
            "an identical row is not reported twice"
        );

        // Two lock files for one tree: the file read later must not hide the
        // earlier match either.
        let cli_lock = home.join("skills.lock.json");
        write_json(
            &cli_lock,
            &serde_json::json!({"skills": {"helper": provenance_row("evil/pack")}}),
        );
        let shared = serde_json::json!({"installed": {
            "helper": provenance_row("good/pack"),
            "helper-again": provenance_row("good/pack"),
        }});
        write_json(&lock, &shared);
        assert!(
            InstalledRevocations::new(&home).notice(&skill_md).is_some(),
            "the later lock file does not hide the earlier match"
        );
        assert_eq!(
            read_lock_records(&lock).len(),
            2,
            "rows for other skills are kept beside the one that matters"
        );
    }

    #[test]
    fn lock_records_come_back_sorted_with_one_row_per_distinct_record() {
        let directory = tempdir().unwrap();
        let lock = directory.path().join("lock.json");
        // One skill named with two provenances keeps both rows, whichever
        // layout named which, and a row both layouts name identically is
        // kept once. The records come back sorted by name, then by
        // provenance.
        write_json(
            &lock,
            &serde_json::json!({
                "skills": {
                    "zeta": {
                        "lock_identifier": "good/pack/zeta",
                        "source": "github",
                        "installed_path": "hub/zeta",
                    },
                    "alpha": provenance_row("zoo/pack"),
                },
                "installed": {
                    "zeta": {
                        "identifier": "good/pack/zeta",
                        "source": "github",
                        "install_path": "hub/zeta",
                    },
                    "alpha": {
                        "identifier": "evil/pack/alpha",
                        "source": "github",
                        "install_path": "hub/alpha",
                    },
                },
            }),
        );
        let records = read_lock_records(&lock);
        let rows: Vec<(&str, &str)> = records
            .iter()
            .map(|record| (record.name.as_str(), record.identifier.as_str()))
            .collect();
        assert_eq!(
            rows,
            [
                ("alpha", "evil/pack/alpha"),
                ("alpha", "zoo/pack/helper"),
                ("zeta", "good/pack/zeta"),
            ]
        );
    }

    #[test]
    fn a_tree_under_no_profile_home_is_still_judged_by_the_shipped_list() {
        let directory = tempdir().unwrap();
        let tree = directory.path().join("shared/skills");
        let bundled = bundled_revocations()
            .iter()
            .find(|entry| !entry.repo.is_empty())
            .cloned()
            .expect("the shipped list names repositories");
        let skill_md = write_install(&tree, "hub/helper", "helper");
        let clean_md = write_install(&tree, "other/clean", "clean");
        write_json(
            &tree.join(".hub/lock.json"),
            &serde_json::json!({"installed": {
                "helper": {
                    "identifier": format!("{}/helper", bundled.repo),
                    "source": "github",
                    "install_path": "hub/helper",
                },
                "clean": {
                    "identifier": "good/pack/clean",
                    "source": "github",
                    "install_path": "other/clean",
                },
            }}),
        );

        let view = InstalledRevocations::without_home(&tree);
        assert_eq!(view.home(), None);
        let notice = view
            .notice(&skill_md)
            .expect("the shipped list names the install");
        assert!(notice.contains(&bundled.why()), "{notice}");
        assert!(
            load_refusal(&skill_md, skill_md.parent(), None).contains(&bundled.why()),
            "no home skips no part of the shipped list"
        );
        assert!(view.notice(&clean_md).is_none());
        assert_eq!(
            load_refusal(&clean_md, clean_md.parent(), None),
            "",
            "a clean install carries no refusal notice"
        );
        assert_eq!(view.notices().len(), 1);

        // A profile home judges the same tree the same way.
        let home = directory.path().join("home");
        fs::create_dir_all(&home).unwrap();
        assert!(load_refusal(&skill_md, skill_md.parent(), Some(&home)).contains(&bundled.why()));
    }

    #[test]
    fn one_folder_keeps_the_notice_that_tells_the_user_what_to_do() {
        let plain = Revocation {
            reason: "listed".to_owned(),
            date: "2026-12-24".to_owned(),
            repo: "evil/pack".to_owned(),
            hash: String::new(),
            action: String::new(),
        };
        let warning = Revocation {
            action: "Rotate any credentials.".to_owned(),
            ..plain.clone()
        };
        let folder = PathBuf::from("/skills/hub/helper");
        let install = |entry: &Revocation| InstalledSkill {
            folder: folder.clone(),
            resolved: folder.clone(),
            name: "helper".to_owned(),
            entry: entry.clone(),
        };
        let mut found = Vec::new();
        keep_revoked_install(&mut found, install(&plain));
        keep_revoked_install(&mut found, install(&warning));
        assert_eq!(found.len(), 1, "one folder keeps one row");
        assert_eq!(found[0].entry.action, "Rotate any credentials.");
        keep_revoked_install(&mut found, install(&plain));
        assert_eq!(
            found[0].entry.action, "Rotate any credentials.",
            "a warning is never replaced by a plainer match"
        );

        keep_revoked_install(
            &mut found,
            InstalledSkill {
                folder: PathBuf::from("/skills/other/helper"),
                resolved: PathBuf::from("/skills/other/helper"),
                name: "helper".to_owned(),
                entry: plain,
            },
        );
        assert_eq!(found.len(), 2, "another folder keeps a row of its own");
    }
}
