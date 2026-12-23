//! Refusal guard for disabling or removing a plugin that runs a profile elsewhere.
//!
//! A host-side plugin that runs a profile's whole backend elsewhere (for example inside a
//! sandbox) marks the profile with a marker file under `<hermes root>/profiles_run_elsewhere/`,
//! and only the plugin's own turn-off clears that marker. Disabling or removing the plugin
//! anyway used to leave the profile blocked on this host until someone deleted the marker by
//! hand, so every disable and remove path asks this guard first and refuses while a marker
//! names the plugin, listing the profiles to turn off first; `--force` / `force: true` goes
//! ahead anyway and returns a receipt.
//!
//! The guard reads only: it never loads or mutates a plugin, and looking a plugin up by its
//! recorded catalog name never rewrites the installer-owned install record. Every marker of a
//! profile's root is scanned - never only the first - so another plugin's marker, an unreadable
//! marker folder, an unreadable marker, or an oversized one can never hide an active marker.
//! An unreadable marker folder, or an unreadable or malformed marker, fails closed as a
//! [`MarkerScanIssue`] unless `force` is set: the guard cannot prove the plugin is not the one
//! running the profile, so it refuses.
//!
//! A marker matches the plugin's key, manifest name (including a project copy and an overridden
//! bundled copy), directory or folder name, link name, and recorded catalog name. Removing a
//! category folder, or a link, asks about every plugin it leads to - including plugins
//! symlinked into that category folder from elsewhere - with cycle protection and a bounded
//! fan-out.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::fmt;
use std::path::{Component, Path, PathBuf};

use hermes_core::{
    DEFAULT_PROFILE, HermesError, HermesResult, PROFILES_DIR_NAME, escape_terminal_text,
    reject_yaml_aliases, validate_profile_name,
};
use serde_json::{Map, Value};

use crate::plugins::{
    MAX_PLUGIN_MANIFEST_BYTES, PLUGIN_MANIFEST_JSON, PLUGIN_MANIFEST_YAML, PluginCatalogBlock,
    PluginInstallRecord,
};
use crate::support::{
    MAX_SLUG_LEN, read_file_bounded, read_to_string_bounded, validate_safe_relative_path,
};

// ── Bounds ─────────────────────────────────────────────────────────────────────────

/// Directory name of the marker folder beneath a Hermes root.
pub const RUN_ELSEWHERE_DIRNAME: &str = "profiles_run_elsewhere";

/// File-name suffix of one profile marker inside [`RUN_ELSEWHERE_DIRNAME`].
pub const MARKER_SUFFIX: &str = ".json";

/// Maximum byte length of one marker file read.
pub const MAX_MARKER_BYTES: usize = 16 * 1024;

/// Maximum marker directory entries enumerated for one marker folder.
///
/// A folder holding more marker files than this fails the scan closed instead of silently
/// checking only a prefix of the profiles.
pub const MAX_PROFILES_SCANNED: usize = 512;

/// Maximum marker files read while resolving one profile across its home's roots and
/// spellings.
pub const MAX_MARKERS_PER_PROFILE: usize = 32;

/// Maximum byte length of the installer-owned install-record file.
pub const MAX_INSTALL_RECORD_BYTES: usize = 256 * 1024;

/// Maximum install records parsed from one install-record file.
pub const MAX_INSTALL_RECORD_ENTRIES: usize = 1024;

/// Maximum plugins one removal expands to before the fan-out fails closed.
pub const MAX_EXPANSION_TARGETS: usize = 256;

/// Maximum directory entries enumerated across one plugins-root walk.
pub const MAX_EXPANSION_ENTRIES: usize = 8192;

/// Maximum directory depth walked beneath the plugins root.
pub const MAX_EXPANSION_DEPTH: usize = 16;

/// Maximum symlink hops followed while resolving one directory link.
pub const MAX_SYMLINK_DEPTH: usize = 8;

/// Maximum distinct spellings (paths through links) one directory is walked from.
pub const MAX_DIRECTORY_SPELLINGS: usize = 8;

/// Maximum profiles listed in one refusal, after sorting and deduplication.
pub const MAX_REFUSAL_PROFILES: usize = 64;

/// Maximum names kept in one [`PluginIdentitySet`].
pub const MAX_IDENTITY_NAMES: usize = 256;

/// Maximum byte length of one name kept in a [`PluginIdentitySet`].
pub const MAX_IDENTITY_NAME_BYTES: usize = 128;

/// File name of the installer-owned install-record map beneath the plugins root.
pub const INSTALL_RECORDS_FILENAME: &str = ".install-metadata.json";

// ── Markers ────────────────────────────────────────────────────────────────────────

/// One `profiles_run_elsewhere` marker: the profile it marks and the plugin that wrote it.
///
/// `plugin` is `None` when the marker names no plugin (its `plugin` field is not a non-empty
/// text string). The marker still marks the profile; it just cannot be attributed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileRunningMarker {
    /// Profile the marker marks (a validated profile id).
    pub profile: String,
    /// Plugin the marker names, trimmed, when it is a non-empty text string.
    pub plugin: Option<String>,
    /// Free-form `since` timestamp the marker carries, when it is a text string.
    pub since: Option<String>,
    /// Path of the marker file.
    pub path: PathBuf,
}

/// Kind of one marker-scan problem that blocks verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerIssueKind {
    /// The marker folder itself could not be read.
    FolderUnreadable,
    /// A marker file could not be read (I/O error, symlink, non-regular file).
    MarkerUnreadable,
    /// A marker file is not valid UTF-8 JSON holding an object.
    MarkerMalformed,
    /// A marker file exceeds [`MAX_MARKER_BYTES`].
    MarkerOversized,
    /// The marker folder holds more entries than [`MAX_PROFILES_SCANNED`], or a scan needs to
    /// read more markers than its budget allows.
    MarkerCountExceeded,
}

/// One marker-scan problem that blocks verification unless `force` is set.
///
/// The scan never stops at the first problem: every marker of the folder is still scanned, so
/// one unreadable marker can neither hide another plugin's marker nor silence its own refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerScanIssue {
    /// Kind of the problem.
    pub kind: MarkerIssueKind,
    /// Path the problem was found at (the marker file, or the marker folder).
    pub path: PathBuf,
    /// Human-readable detail; the path is escaped when the issue is rendered.
    pub message: String,
}

impl MarkerScanIssue {
    /// One-line rendering of the problem with the path escaped.
    #[must_use]
    pub fn warning_text(&self) -> String {
        format!(
            "profile marker '{}': {}",
            escape_terminal_text(&self.path.display().to_string()),
            self.message
        )
    }
}

/// One scan of a marker folder: every marker read, plus every problem found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MarkerScan {
    /// Every readable marker, sorted by profile name.
    pub markers: Vec<ProfileRunningMarker>,
    /// Every problem that blocks verification, in scan order.
    pub issues: Vec<MarkerScanIssue>,
}

impl MarkerScan {
    /// Whether the scan found any problem that blocks verification.
    #[must_use]
    pub fn is_blocked(&self) -> bool {
        !self.issues.is_empty()
    }
}

/// The marker folder beneath `root`.
#[must_use]
pub fn marker_folder(root: &Path) -> PathBuf {
    root.join(RUN_ELSEWHERE_DIRNAME)
}

/// Whether `stem` (a marker file name without [`MARKER_SUFFIX`]) can name a profile.
///
/// Profile ids are ASCII letters, digits, `-`, `_`, and `.`, at most [`MAX_SLUG_LEN`] bytes
/// and never empty or a `.`/`..` traversal component. Stems are matched against profile
/// names case-insensitively, so `Prod.json` marks the profile whose home is
/// `profiles/Prod` (or `profiles/prod`) and is never skipped for its uppercase letters.
fn is_profile_marker_stem(stem: &str) -> bool {
    if stem.is_empty() || stem == "." || stem == ".." || stem.len() > MAX_SLUG_LEN {
        return false;
    }
    stem.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// One listing of a marker folder: the profile ids it marks, and problems found.
struct MarkerFolderListing {
    names: Vec<String>,
    issues: Vec<MarkerScanIssue>,
}

/// List the marker folder beneath `root`, bounded and deterministic.
///
/// A missing folder marks nothing. A folder that cannot be opened - including one this
/// process has no permission to read - fails closed as a
/// [`MarkerIssueKind::FolderUnreadable`]: the guard cannot prove no marker names the
/// plugin, so `check_disable` and `check_remove` refuse unless `force` is set. Every
/// enumerated entry counts against [`MAX_PROFILES_SCANNED`], so junk files cannot push
/// real markers past the bound.
fn list_marker_folder(root: &Path) -> MarkerFolderListing {
    let folder = marker_folder(root);
    let mut listing = MarkerFolderListing {
        names: Vec::new(),
        issues: Vec::new(),
    };
    let entries = match std::fs::read_dir(&folder) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return listing,
        Err(err) => {
            listing.issues.push(MarkerScanIssue {
                kind: MarkerIssueKind::FolderUnreadable,
                path: folder,
                message: format!("cannot read the marker folder: {err}"),
            });
            return listing;
        }
    };
    let mut enumerated_entries = 0_usize;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => {
                listing.issues.push(MarkerScanIssue {
                    kind: MarkerIssueKind::FolderUnreadable,
                    path: folder.clone(),
                    message: format!("cannot read a marker folder entry: {err}"),
                });
                return listing;
            }
        };
        enumerated_entries += 1;
        if enumerated_entries > MAX_PROFILES_SCANNED {
            listing.issues.push(MarkerScanIssue {
                kind: MarkerIssueKind::MarkerCountExceeded,
                path: folder,
                message: format!(
                    "the marker folder holds more than {MAX_PROFILES_SCANNED} entries"
                ),
            });
            return listing;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue; // not a marker: writers stage under arbitrary dot-prefixed names
        };
        let Some(stem) = name.strip_suffix(MARKER_SUFFIX) else {
            continue;
        };
        if !is_profile_marker_stem(stem) {
            continue;
        }
        listing.names.push(stem.to_owned());
    }
    listing.names.sort();
    listing
}

/// Parse one marker file's bytes into a marker, or a fail-closed issue.
fn parse_marker(
    profile: &str,
    path: PathBuf,
    bytes: &[u8],
) -> Result<ProfileRunningMarker, MarkerScanIssue> {
    let malformed = |message: String| MarkerScanIssue {
        kind: MarkerIssueKind::MarkerMalformed,
        path: path.clone(),
        message,
    };
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF][..]).unwrap_or(bytes);
    let text = std::str::from_utf8(bytes)
        .map_err(|err| malformed(format!("the marker is not valid UTF-8: {err}")))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|err| malformed(format!("the marker is not valid JSON: {err}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| malformed("the marker is not a JSON object".to_owned()))?;
    let plugin = match object.get("plugin") {
        Some(Value::String(plugin)) => {
            let trimmed = plugin.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        _ => None,
    };
    let since = match object.get("since") {
        Some(Value::String(since)) => Some(since.clone()),
        _ => None,
    };
    Ok(ProfileRunningMarker {
        profile: profile.to_owned(),
        plugin,
        since,
        path,
    })
}

/// Read and parse one marker file once, recording a fail-closed issue when it cannot be verified.
///
/// Only the parent directory of the deduplication key is resolved: the leaf name stays as
/// written so a symlink marker has its own key and the regular-file reader still rejects it.
fn read_marker(
    profile: &str,
    path: PathBuf,
    markers: &mut Vec<ProfileRunningMarker>,
    issues: &mut Vec<MarkerScanIssue>,
    scanned_paths: &mut BTreeSet<PathBuf>,
) {
    let key = match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) => resolve_best_effort(parent).join(name),
        _ => path.clone(),
    };
    if !scanned_paths.insert(key) {
        return;
    }
    match read_file_bounded(&path, MAX_MARKER_BYTES, "profile marker") {
        Ok(bytes) => match parse_marker(profile, path, &bytes) {
            Ok(marker) => markers.push(marker),
            Err(issue) => issues.push(issue),
        },
        Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
            // The marker vanished after the listing: the profile is no longer marked.
        }
        Err(err) => {
            let kind = match &err {
                HermesError::Security(message) if message.contains("limit") => {
                    MarkerIssueKind::MarkerOversized
                }
                _ => MarkerIssueKind::MarkerUnreadable,
            };
            issues.push(MarkerScanIssue {
                kind,
                path,
                message: format!("cannot read the marker: {err}"),
            });
        }
    }
}

/// Every marker of one root's marker folder.
///
/// Every marker file is read - never only the first - and any unreadable or malformed marker
/// is returned as a fail-closed [`MarkerScanIssue`] instead of being silently ignored, so one
/// broken marker can neither hide another plugin's marker nor stop the scan.
pub fn scan_root_markers(root: &Path) -> MarkerScan {
    let listing = list_marker_folder(root);
    let mut scan = MarkerScan {
        markers: Vec::new(),
        issues: listing.issues,
    };
    let mut scanned_paths = BTreeSet::new();
    for profile in listing.names {
        let path = marker_folder(root).join(format!("{profile}{MARKER_SUFFIX}"));
        read_marker(
            &profile,
            path,
            &mut scan.markers,
            &mut scan.issues,
            &mut scanned_paths,
        );
    }
    scan.markers.sort_by(|a, b| a.profile.cmp(&b.profile));
    scan
}

/// The directory identity of `path` when it is a directory that can be stat'ed.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum DirectoryIdentity {
    #[cfg(unix)]
    Unix(u64, u64),
    #[cfg(not(unix))]
    Canonical(PathBuf),
}

impl DirectoryIdentity {
    fn of(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let meta = std::fs::metadata(path).ok()?;
            meta.is_dir().then(|| Self::Unix(meta.dev(), meta.ino()))
        }
        #[cfg(not(unix))]
        {
            let resolved = std::fs::canonicalize(path).ok()?;
            resolved.is_dir().then_some(Self::Canonical(resolved))
        }
    }
}

/// `(profile, root)` pairs `home` reads as, written and resolved, without repeats.
///
/// `<root>/profiles/<id>` is that named profile of `<root>`; any other home is the default
/// profile of the root it is. The profile name keeps the home directory's own case - it is
/// never lowercased - and marker stems match it case-insensitively, so a home spelled
/// `profiles/Prod` reads as the profile `Prod` and matches a `Prod.json` marker (or a
/// `prod.json` one) without dropping case.
fn home_readings(home: &Path) -> Vec<(String, PathBuf)> {
    let mut spellings: Vec<PathBuf> = vec![home.to_path_buf()];
    if let Ok(resolved) = std::fs::canonicalize(home)
        && resolved != *home
    {
        spellings.push(resolved);
    }
    let mut readings: Vec<(String, PathBuf)> = Vec::new();
    for path in spellings {
        let name = path
            .file_name()
            .and_then(|part| part.to_str())
            .map_or_else(String::new, str::to_owned);
        let named = path
            .parent()
            .and_then(|parent| parent.file_name())
            .and_then(|part| part.to_str())
            .is_some_and(|parent| parent == PROFILES_DIR_NAME)
            && !name.eq_ignore_ascii_case(DEFAULT_PROFILE)
            && validate_profile_name(&name).is_ok();
        let reading = match (named, path.parent().and_then(Path::parent)) {
            (true, Some(root)) => (name, root.to_path_buf()),
            _ => (DEFAULT_PROFILE.to_owned(), path.clone()),
        };
        if !readings.contains(&reading) {
            readings.push(reading);
        }
    }
    readings
}

/// The home directory a marked profile's marker covers.
fn profile_home(root: &Path, profile: &str) -> PathBuf {
    if profile == DEFAULT_PROFILE {
        return root.to_path_buf();
    }
    root.join(PROFILES_DIR_NAME).join(profile)
}

/// Every marker that covers the profile whose home is `home`.
///
/// With `whole_root`, or when `home` is the default profile's home (whose plugins the host
/// runs), every marker of the home's root is asked about: a marker does not say which
/// profile's copy of the plugin wrote it, so a remove - and a disable of a plugin the host
/// runs for every profile - is refused for any profile's marker wherever it is asked.
/// Otherwise the markers of the home's own readings are asked about, plus the marker of any
/// other profile of the same root whose home is the directory `home` is - a marked name that
/// is itself a link marks the directory it leads to, under that directory's own name too.
/// Every marker of the folder is still scanned, so one marker never hides another, and an
/// unreadable or malformed marker fails closed as a [`MarkerScanIssue`].
pub fn scan_profile_markers(home: &Path, whole_root: bool) -> MarkerScan {
    let readings = home_readings(home);
    let target = DirectoryIdentity::of(home);
    let whole_root_asked = whole_root || readings.iter().any(|(own, _root)| own == DEFAULT_PROFILE);
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut root_identities = BTreeSet::new();
    for (_profile, reading_root) in &readings {
        if root_identities.insert(resolve_best_effort(reading_root)) {
            roots.push(reading_root.clone());
        }
    }
    let mut scan = MarkerScan::default();
    let mut scanned_folders = BTreeSet::new();
    let mut scanned_paths = BTreeSet::new();
    let mut budget_exhausted = false;
    let mut budget = if whole_root_asked {
        MAX_PROFILES_SCANNED
    } else {
        MAX_MARKERS_PER_PROFILE
    };
    for root in &roots {
        if whole_root_asked {
            budget = MAX_PROFILES_SCANNED;
        }
        let first_folder_scan = scanned_folders.insert(resolve_best_effort(&marker_folder(root)));
        let root_identity = resolve_best_effort(root);
        let listing = list_marker_folder(root);
        if first_folder_scan {
            scan.issues.extend(listing.issues);
        }
        for profile in listing.names {
            let asked = whole_root_asked
                || readings.iter().any(|(own, reading_root)| {
                    own.eq_ignore_ascii_case(&profile)
                        && resolve_best_effort(reading_root) == root_identity
                })
                || target.as_ref().is_some_and(|target| {
                    let other = profile_home(root, &profile);
                    DirectoryIdentity::of(&other).is_some_and(|other| other == *target)
                });
            if !asked || budget_exhausted {
                continue;
            }
            if budget == 0 {
                budget_exhausted = true;
                scan.issues.push(MarkerScanIssue {
                    kind: MarkerIssueKind::MarkerCountExceeded,
                    path: marker_folder(root).join(format!("{profile}{MARKER_SUFFIX}")),
                    message: "more markers cover this profile than the scan budget allows"
                        .to_owned(),
                });
                continue;
            }
            budget -= 1;
            let path = marker_folder(root).join(format!("{profile}{MARKER_SUFFIX}"));
            read_marker(
                &profile,
                path,
                &mut scan.markers,
                &mut scan.issues,
                &mut scanned_paths,
            );
        }
    }
    scan.markers.sort_by(|a, b| a.profile.cmp(&b.profile));
    scan
}

// ── Install records ────────────────────────────────────────────────────────────────

/// Read-only source of the installer-owned install records, keyed by plugin folder name.
///
/// Implementations must never write: looking a plugin up by its recorded catalog name must not
/// migrate or otherwise rewrite the record.
pub trait InstallRecordSource {
    /// The installer-owned record for `plugin` (its folder name), read without writing.
    ///
    /// # Errors
    ///
    /// Returns an error when the records cannot be read; a missing record is `Ok(None)`.
    fn install_record(&self, plugin: &str) -> HermesResult<Option<PluginInstallRecord>>;

    /// Every recorded plugin key, in a deterministic order.
    ///
    /// # Errors
    ///
    /// Returns an error when the records cannot be read.
    fn recorded_plugins(&self) -> HermesResult<Vec<String>>;
}

impl InstallRecordSource for BTreeMap<String, PluginInstallRecord> {
    fn install_record(&self, plugin: &str) -> HermesResult<Option<PluginInstallRecord>> {
        Ok(self.get(plugin).cloned())
    }

    fn recorded_plugins(&self) -> HermesResult<Vec<String>> {
        Ok(self.keys().cloned().collect())
    }
}

/// Reads installer-owned install records from `<plugins_root>/.install-metadata.json`.
///
/// Every read opens the file fresh and never writes it: a lookup by recorded catalog name is
/// strictly read-only, so an older record is never migrated as a side effect of asking.
#[derive(Debug, Clone)]
pub struct InstallRecordFile {
    path: PathBuf,
}

impl InstallRecordFile {
    /// A source reading the record file at `path`.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// A source reading `<plugins_root>/.install-metadata.json`.
    #[must_use]
    pub fn from_plugins_root(plugins_root: &Path) -> Self {
        Self::new(plugins_root.join(INSTALL_RECORDS_FILENAME))
    }

    /// Read the whole record map without writing anything.
    ///
    /// # Errors
    ///
    /// Returns an error when the file exists but cannot be read or parsed.
    pub fn read_map(&self) -> HermesResult<BTreeMap<String, PluginInstallRecord>> {
        read_install_record_map(&self.path)
    }
}

impl InstallRecordSource for InstallRecordFile {
    fn install_record(&self, plugin: &str) -> HermesResult<Option<PluginInstallRecord>> {
        Ok(self.read_map()?.get(plugin).cloned())
    }

    fn recorded_plugins(&self) -> HermesResult<Vec<String>> {
        Ok(self.read_map()?.keys().cloned().collect())
    }
}

/// Read the installer-owned record map at `path`, failing closed on anything unreadable.
fn read_install_record_map(path: &Path) -> HermesResult<BTreeMap<String, PluginInstallRecord>> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(err) => return Err(err.into()),
    }
    let raw = read_to_string_bounded(path, MAX_INSTALL_RECORD_BYTES, "install records")?;
    let value: Value = serde_json::from_str(&raw).map_err(|err| {
        HermesError::Validation(format!(
            "install records '{}' are not valid JSON: {err}",
            path.display()
        ))
    })?;
    let object = value.as_object().ok_or_else(|| {
        HermesError::Validation(format!(
            "install records '{}' are not a JSON object",
            path.display()
        ))
    })?;
    if object.len() > MAX_INSTALL_RECORD_ENTRIES {
        return Err(HermesError::Security(format!(
            "install records '{}' hold more than {MAX_INSTALL_RECORD_ENTRIES} entries",
            path.display()
        )));
    }
    let mut records = BTreeMap::new();
    for (key, value) in object {
        if key.is_empty() || key.len() > MAX_IDENTITY_NAME_BYTES {
            return Err(HermesError::Validation(format!(
                "install records '{}' hold an invalid plugin key of {} bytes",
                path.display(),
                key.len()
            )));
        }
        records.insert(key.clone(), install_record_from_value(value));
    }
    Ok(records)
}

fn string_field(object: &Map<String, Value>, key: &str) -> String {
    object
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn optional_string_field(object: &Map<String, Value>, key: &str) -> Option<String> {
    object.get(key).and_then(Value::as_str).map(str::to_owned)
}

/// Build one typed install record from its raw JSON form.
///
/// A `catalog` member that is an object - even an empty one - is kept as the block, so a
/// strict catalog-name read never falls back to the older top-level field past it.
fn install_record_from_value(value: &Value) -> PluginInstallRecord {
    let empty = Map::new();
    let object = value.as_object().unwrap_or(&empty);
    let catalog = object
        .get("catalog")
        .and_then(Value::as_object)
        .map(|block| PluginCatalogBlock {
            name: string_field(block, "name"),
            repo: string_field(block, "repo"),
            tier: string_field(block, "tier"),
            pin: string_field(block, "pin"),
            sha: string_field(block, "sha"),
        });
    PluginInstallRecord {
        source: string_field(object, "source"),
        revision: string_field(object, "revision"),
        pinned: object
            .get("pinned")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        catalog,
        catalog_name: optional_string_field(object, "catalog_name"),
        catalog_tier: optional_string_field(object, "catalog_tier"),
        reviewed_pin: optional_string_field(object, "reviewed_pin"),
    }
}

fn non_empty_text(name: &str) -> Option<String> {
    let trimmed = name.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// The catalog entry name one typed install record holds, read strictly.
///
/// Only a non-empty text name counts. A record carrying a catalog block - even an empty one -
/// never falls back to the older top-level `catalog_name` field, and a name that is not text
/// names nothing.
#[must_use]
pub fn catalog_name_from_record(record: &PluginInstallRecord) -> Option<String> {
    match &record.catalog {
        Some(block) => non_empty_text(&block.name),
        None => record.catalog_name.as_deref().and_then(non_empty_text),
    }
}

/// The catalog entry name one raw install-record value holds, read strictly.
///
/// Only a non-empty JSON text string counts. A `catalog` object - even an empty one - outranks
/// the older top-level `catalog_name` field, and a name that is not a string names nothing.
#[must_use]
pub fn catalog_name_from_raw_record(record: &Value) -> Option<String> {
    let name = match record.get("catalog") {
        Some(block @ Value::Object(_)) => block.get("name"),
        _ => record.get("catalog_name"),
    };
    name.and_then(Value::as_str).and_then(non_empty_text)
}

/// The plugin folder whose installer-owned record names `catalog_name`, read strictly
/// read-only.
///
/// Only an installed folder claims the name, and only when exactly one does; a name two
/// folders claim names nothing. The records are read, never written.
///
/// # Errors
///
/// Returns an error when the records cannot be read.
pub fn plugin_with_catalog_name(
    records: &dyn InstallRecordSource,
    plugins_root: &Path,
    catalog_name: &str,
) -> HermesResult<Option<String>> {
    let mut hits: Vec<String> = Vec::new();
    for key in records.recorded_plugins()? {
        let Some(record) = records.install_record(&key)? else {
            continue;
        };
        if catalog_name_from_record(&record).as_deref() != Some(catalog_name) {
            continue;
        }
        match std::fs::symlink_metadata(plugins_root.join(&key)) {
            Ok(meta) if meta.is_dir() => hits.push(key),
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        if hits.len() > 1 {
            return Ok(None);
        }
    }
    Ok(hits.pop())
}

// ── Plugin identity ────────────────────────────────────────────────────────────────

/// Every name a marker may hold for one plugin.
///
/// Names are trimmed, bounded, and matched exactly, so a marker names the plugin when its
/// `plugin` field equals any candidate here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginIdentitySet {
    names: BTreeSet<String>,
}

impl PluginIdentitySet {
    /// An empty identity set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert one candidate name; returns whether it was kept.
    ///
    /// Empty names and names over [`MAX_IDENTITY_NAME_BYTES`] are dropped, and the set holds
    /// at most [`MAX_IDENTITY_NAMES`] names.
    pub fn insert(&mut self, name: &str) -> bool {
        let trimmed = name.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_IDENTITY_NAME_BYTES {
            return false;
        }
        if self.names.len() >= MAX_IDENTITY_NAMES && !self.names.contains(trimmed) {
            return false;
        }
        self.names.insert(trimmed.to_owned())
    }

    /// Insert every name of `names`.
    pub fn extend<'a>(&mut self, names: impl IntoIterator<Item = &'a str>) {
        for name in names {
            self.insert(name);
        }
    }

    /// Whether a marker naming `name` matches this set.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        let trimmed = name.trim();
        !trimmed.is_empty() && self.names.contains(trimmed)
    }

    /// Every candidate name, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.names.iter().map(String::as_str)
    }

    /// How many candidate names the set holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether the set holds no candidate name.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// Whether `dir` holds a plugin manifest file, refusing anything unreadable.
fn probe_manifest(dir: &Path, file_name: &str) -> HermesResult<bool> {
    match std::fs::symlink_metadata(dir.join(file_name)) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

/// Whether `dir` holds any plugin manifest file.
fn has_manifest_file(dir: &Path) -> HermesResult<bool> {
    Ok(probe_manifest(dir, PLUGIN_MANIFEST_JSON)? || probe_manifest(dir, PLUGIN_MANIFEST_YAML)?)
}

/// The `name` field of the active manifest in `dir`, read without loading the plugin.
///
/// Reads `plugin.json` or `plugin.yaml` (never both), bounded, with YAML aliases refused, and
/// returns the name only when it is a non-empty string. A manifest that cannot be read or
/// parsed fails closed.
fn manifest_name_in(dir: &Path) -> HermesResult<Option<String>> {
    let has_json = probe_manifest(dir, PLUGIN_MANIFEST_JSON)?;
    let has_yaml = probe_manifest(dir, PLUGIN_MANIFEST_YAML)?;
    let active = match (has_json, has_yaml) {
        (true, true) => {
            return Err(HermesError::Validation(format!(
                "plugin directory '{}' contains both {PLUGIN_MANIFEST_JSON} and \
                 {PLUGIN_MANIFEST_YAML}; refusing ambiguous manifest",
                dir.display()
            )));
        }
        (true, false) => PLUGIN_MANIFEST_JSON,
        (false, true) => PLUGIN_MANIFEST_YAML,
        (false, false) => return Ok(None),
    };
    let path = dir.join(active);
    let raw = match read_to_string_bounded(&path, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest") {
        Ok(raw) => raw,
        Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None); // the manifest vanished after the probe
        }
        Err(err) => return Err(err),
    };
    let name = if active == PLUGIN_MANIFEST_JSON {
        serde_json::from_str::<Value>(&raw)
            .map_err(|err| {
                HermesError::Validation(format!(
                    "plugin manifest '{}' is not valid JSON: {err}",
                    path.display()
                ))
            })?
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_owned)
    } else {
        reject_yaml_aliases(&raw)?;
        let parsed: serde_yaml_ng::Value = serde_yaml_ng::from_str(&raw).map_err(|err| {
            HermesError::Validation(format!(
                "plugin manifest '{}' is not valid YAML: {err}",
                path.display()
            ))
        })?;
        match &parsed {
            serde_yaml_ng::Value::Mapping(mapping) => mapping.iter().find_map(|(key, value)| {
                if key.as_str() == Some("name") {
                    value.as_str().map(str::to_owned)
                } else {
                    None
                }
            }),
            _ => None,
        }
    };
    Ok(name.and_then(|name| non_empty_text(&name)))
}

/// Every name a marker may hold for the plugin installed at `path` under `key`.
///
/// Collects the key, the folder and link names on the way (as written and resolved), the
/// manifest name of the installed copy and of every copy in `extra_copies` that shares the key
/// (a project copy, an overridden bundled copy), and the recorded catalog name - by the full
/// key and by the folder name. The records are read, never written.
///
/// # Errors
///
/// Returns an error when a manifest or the records cannot be read.
fn place_identities(
    key: &str,
    path: &Path,
    records: &dyn InstallRecordSource,
    extra_copies: &BTreeMap<String, Vec<PathBuf>>,
) -> HermesResult<PluginIdentitySet> {
    let mut identities = PluginIdentitySet::new();
    identities.insert(key);
    if let Some(name) = path.file_name() {
        identities.insert(&name.to_string_lossy());
    }
    if let Ok(resolved) = std::fs::canonicalize(path)
        && let Some(name) = resolved.file_name()
    {
        identities.insert(&name.to_string_lossy());
    }
    if let Some(manifest) = manifest_name_in(path)? {
        identities.insert(&manifest);
    }
    let mut record_keys = vec![key.to_owned()];
    if let Some(folder) = path.file_name().and_then(|name| name.to_str()) {
        record_keys.push(folder.to_owned());
    }
    for record_key in record_keys {
        if let Some(record) = records.install_record(&record_key)?
            && let Some(catalog) = catalog_name_from_record(&record)
        {
            identities.insert(&catalog);
        }
    }
    if let Some(copies) = extra_copies.get(key) {
        for copy in copies {
            if let Some(manifest) = manifest_name_in(copy)? {
                identities.insert(&manifest);
            }
            if let Some(name) = copy.file_name() {
                identities.insert(&name.to_string_lossy());
            }
            if let Some(folder) = copy.file_name().and_then(|name| name.to_str())
                && let Some(record) = records.install_record(folder)?
                && let Some(catalog) = catalog_name_from_record(&record)
            {
                identities.insert(&catalog);
            }
        }
    }
    Ok(identities)
}

/// Collect every name a marker may hold for the plugin installed under `key`.
///
/// See `place_identities` for what is collected. The plugin does not need to be installed:
/// a key and a recorded catalog name alone still match markers.
///
/// # Errors
///
/// Returns an error when a manifest or the records cannot be read.
pub fn collect_plugin_identities(
    plugins_root: &Path,
    key: &str,
    records: &dyn InstallRecordSource,
    extra_copies: &BTreeMap<String, Vec<PathBuf>>,
) -> HermesResult<PluginIdentitySet> {
    validate_safe_relative_path(key, "plugin key")?;
    place_identities(key, &plugins_root.join(key), records, extra_copies)
}

// ── Removal expansion ──────────────────────────────────────────────────────────────

/// One plugin the removal of a name would take away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovalTarget {
    /// Plugin key the removal takes away: the discovered path relative to the plugins root.
    pub key: String,
    /// Directory the plugin was found at, as reached through links.
    pub path: PathBuf,
}

/// Collapse `.` and `..` components without touching the filesystem.
fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if normalized
                    .file_name()
                    .is_some_and(|name| name != std::ffi::OsStr::new(".."))
                {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
            _ => normalized.push(component.as_os_str()),
        }
    }
    normalized
}

/// Resolve `path` when it exists, else normalize its components lexically.
fn resolve_best_effort(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical_path(path))
}

/// Whether deleting the tree at `removal` takes the plugin found at `found` away.
///
/// It does when the plugin is installed at or under `removal` (a link in a category leads out
/// of it), or when `removal` leads into the plugin's tree (a linked home, category or plugin
/// has two spellings).
fn deleted_with(found: &Path, removal: &Path) -> bool {
    if found.starts_with(removal) {
        return true;
    }
    let removal_resolved = resolve_best_effort(removal);
    let place = match (found.parent(), found.file_name()) {
        (Some(parent), Some(name)) => resolve_best_effort(parent).join(name),
        _ => found.to_path_buf(),
    };
    let found_resolved = resolve_best_effort(found);
    place.starts_with(&removal_resolved) || found_resolved.starts_with(&removal_resolved)
}

/// What resolving one directory symlink leads to.
enum LinkResolution {
    /// The chain ends at a directory.
    LeadsToDirectory,
    /// The chain ends at a missing path or a file.
    Dangling,
    /// The chain revisits itself or outgrows [`MAX_SYMLINK_DEPTH`].
    Loop,
}

/// Follow a directory symlink chain with cycle protection and a bounded depth.
///
/// The whole link path is resolved component by component, so links reached through other
/// links and `..` steps are followed explicitly. A chain that re-enters a directory it
/// already resolved - including one of the link's own ancestors, a `..`-style self-loop -
/// is [`LinkResolution::Loop`]; a chain that ends at a missing path or a file is
/// [`LinkResolution::Dangling`]; anything else ends at a directory.
fn resolve_directory_link(link: &Path) -> HermesResult<LinkResolution> {
    // Remaining path fragments to enter. A symlink splices its target in front of the
    // rest of its fragment; an absolute target restarts resolution from its own root.
    let mut stack: Vec<PathBuf> = vec![link.to_path_buf()];
    let mut current = PathBuf::new();
    let mut entered: BTreeSet<DirectoryIdentity> = BTreeSet::new();
    let mut current_entered = false;
    let mut hops = 0_usize;
    while let Some(fragment) = stack.pop() {
        let components: Vec<Component<'_>> = fragment.components().collect();
        for (index, component) in components.iter().enumerate() {
            match component {
                Component::RootDir | Component::Prefix(_) => {
                    current = PathBuf::from(component.as_os_str());
                    current_entered = false;
                }
                Component::CurDir => {}
                Component::ParentDir => {
                    current.pop();
                    current_entered = false;
                }
                Component::Normal(name) => {
                    current.push(name);
                    let meta = match std::fs::symlink_metadata(&current) {
                        Ok(meta) => meta,
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            return Ok(LinkResolution::Dangling);
                        }
                        Err(err) => return Err(err.into()),
                    };
                    if !meta.file_type().is_symlink() {
                        if !meta.is_dir() {
                            return Ok(LinkResolution::Dangling);
                        }
                        if let Some(identity) = DirectoryIdentity::of(&current)
                            && !entered.insert(identity)
                        {
                            return Ok(LinkResolution::Loop);
                        }
                        current_entered = true;
                        continue;
                    }
                    hops += 1;
                    if hops > MAX_SYMLINK_DEPTH {
                        return Ok(LinkResolution::Loop);
                    }
                    let target = std::fs::read_link(&current)?;
                    current.pop();
                    current_entered = false;
                    if target.is_absolute() {
                        // The chain restarts from the target's own root, so identities
                        // entered on the way to the link no longer count against it.
                        entered.clear();
                    }
                    let rest: PathBuf = components[index + 1..].iter().collect();
                    stack.push(rest);
                    stack.push(target);
                    break;
                }
            }
        }
    }
    let is_dir = std::fs::metadata(&current).is_ok_and(|meta| meta.is_dir());
    if !is_dir {
        return Ok(LinkResolution::Dangling);
    }
    // A chain rewritten by `..` steps or an absolute restart ends at a path no component
    // entered: it is a self-loop when that path was already resolved on the way.
    if !current_entered
        && let Some(identity) = DirectoryIdentity::of(&current)
        && !entered.insert(identity)
    {
        return Ok(LinkResolution::Loop);
    }
    Ok(LinkResolution::LeadsToDirectory)
}

/// The platform-independent plugin key for a path relative to the plugins root.
fn relative_plugin_key(relative: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_str()?),
            _ => return None,
        }
    }
    Some(parts.join("/"))
}

/// Every plugin directory beneath `plugins_root`, by every spelling that reaches one.
///
/// The walk follows directory symlinks (so a link into a category, and a category holding a
/// link out, are both seen), keeps every spelling that reaches a manifest directory, and is
/// bounded: entries, depth, symlink depth, and how many spellings one directory is walked
/// from. Exceeding a bound fails closed instead of returning an incomplete map, and
/// self-loops are dropped as [`LinkResolution::Loop`] instead of being walked again.
///
/// # Errors
///
/// Returns an error when the tree cannot be read or a bound is exceeded.
fn collect_plugin_places(plugins_root: &Path) -> HermesResult<BTreeMap<String, PathBuf>> {
    let mut places: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut queue: VecDeque<PathBuf> = VecDeque::new();
    queue.push_back(plugins_root.to_path_buf());
    let mut visits: BTreeMap<DirectoryIdentity, usize> = BTreeMap::new();
    let mut entries = 0_usize;
    while let Some(dir) = queue.pop_front() {
        let relative = dir
            .strip_prefix(plugins_root)
            .unwrap_or_else(|_| Path::new(""));
        let depth = relative.components().count();
        if depth >= 1
            && has_manifest_file(&dir)?
            && let Some(key) = relative_plugin_key(relative)
        {
            places.insert(key, dir.clone());
        }
        if let Some(identity) = DirectoryIdentity::of(&dir) {
            let count = visits.entry(identity).or_insert(0);
            *count += 1;
            if *count > MAX_DIRECTORY_SPELLINGS {
                return Err(HermesError::Security(format!(
                    "plugin tree '{}' is reached from too many spellings of the same \
                     directory (more than {MAX_DIRECTORY_SPELLINGS}); refusing an \
                     unbounded walk",
                    plugins_root.display()
                )));
            }
        }
        let mut children: Vec<(OsString, PathBuf)> = Vec::new();
        match std::fs::read_dir(&dir) {
            Ok(read) => {
                for entry in read {
                    let entry = entry?;
                    entries += 1;
                    if entries > MAX_EXPANSION_ENTRIES {
                        return Err(HermesError::Security(format!(
                            "plugin tree '{}' exceeds maximum walk entries \
                             ({MAX_EXPANSION_ENTRIES})",
                            plugins_root.display()
                        )));
                    }
                    children.push((entry.file_name(), entry.path()));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err.into()),
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));
        if depth >= MAX_EXPANSION_DEPTH {
            // Nothing beneath the depth bound may be skipped silently: a directory this
            // deep that still holds something to descend into means discovery would be
            // truncated, so the walk refuses instead of returning an incomplete map.
            for (_name, child) in &children {
                let meta = match std::fs::symlink_metadata(child) {
                    Ok(meta) => meta,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(err) => return Err(err.into()),
                };
                let descends = if meta.file_type().is_symlink() {
                    matches!(
                        resolve_directory_link(child)?,
                        LinkResolution::LeadsToDirectory
                    )
                } else {
                    meta.is_dir()
                };
                if descends {
                    return Err(HermesError::Security(format!(
                        "plugin tree '{}' is deeper than {MAX_EXPANSION_DEPTH} directories \
                         and still holds entries to descend into; refusing an incomplete walk",
                        plugins_root.display()
                    )));
                }
            }
            continue;
        }
        for (_name, child) in children {
            let meta = match std::fs::symlink_metadata(&child) {
                Ok(meta) => meta,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err.into()),
            };
            if meta.file_type().is_symlink() {
                if matches!(
                    resolve_directory_link(&child)?,
                    LinkResolution::LeadsToDirectory
                ) {
                    queue.push_back(child);
                }
            } else if meta.is_dir() {
                queue.push_back(child);
            }
        }
    }
    Ok(places)
}

/// Expand a removal to every plugin it takes away.
///
/// `name` may be a plugin folder, a category folder, or a link to either; the expansion asks
/// about every plugin the deleted tree leads to, including plugins symlinked into the category
/// from elsewhere, with cycle protection and a bounded fan-out.
///
/// # Errors
///
/// Returns an error when `name` is not a safe relative path, when the plugins tree cannot be
/// read, or when a bound is exceeded.
pub fn expand_removal_targets(plugins_root: &Path, name: &str) -> HermesResult<Vec<RemovalTarget>> {
    validate_safe_relative_path(name, "plugin removal target")?;
    let removal = plugins_root.join(name);
    let places = collect_plugin_places(plugins_root)?;
    let mut targets = Vec::new();
    for (key, path) in &places {
        if deleted_with(path, &removal) {
            targets.push(RemovalTarget {
                key: key.clone(),
                path: path.clone(),
            });
        }
    }
    if targets.len() > MAX_EXPANSION_TARGETS {
        return Err(HermesError::Security(format!(
            "removing '{name}' would take more than {MAX_EXPANSION_TARGETS} plugins away"
        )));
    }
    Ok(targets)
}

// ── The guard ──────────────────────────────────────────────────────────────────────

/// The action a guard check is asked to judge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardAction {
    /// The plugin is being turned off.
    Disable,
    /// The plugin (or a category folder or link holding it) is being removed.
    Remove,
}

impl GuardAction {
    /// The action's name in refusal messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disable => "disable",
            Self::Remove => "remove",
        }
    }
}

/// The structured refusal for a disable or remove that would strand a marked profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRunningElsewhereRefusal {
    /// The plugin the refusal names: the removal target, or the plugin inside it a marker
    /// named.
    pub plugin: String,
    /// The action that was refused.
    pub action: GuardAction,
    /// Profiles to turn the plugin off for first (sorted, deduplicated, bounded, sanitized).
    pub affected_profiles: Vec<String>,
    /// Marker problems that block verification.
    pub issues: Vec<MarkerScanIssue>,
}

impl PluginRunningElsewhereRefusal {
    /// The matching refusal error for callers that fail with [`HermesError`].
    pub fn to_error(&self) -> HermesError {
        HermesError::Security(self.to_string())
    }

    fn which(&self) -> String {
        profile_list(&self.affected_profiles)
    }
}

impl fmt::Display for PluginRunningElsewhereRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plugin = escape_terminal_text(&self.plugin);
        if self.affected_profiles.is_empty() {
            write!(
                f,
                "Cannot {} plugin '{plugin}' while its profile markers cannot be verified. \
                 Turn it off for every profile that may be marked first, or pass --force.",
                self.action.as_str()
            )?;
        } else {
            let which = self.which();
            write!(
                f,
                "Cannot {} plugin '{plugin}' while it is running {which} elsewhere. \
                 Turn it off for {which} first, or pass --force.",
                self.action.as_str()
            )?;
        }
        for issue in &self.issues {
            write!(f, " {}.", issue.warning_text())?;
        }
        Ok(())
    }
}

impl std::error::Error for PluginRunningElsewhereRefusal {}

fn profile_list(profiles: &[String]) -> String {
    let quoted: Vec<String> = profiles
        .iter()
        .map(|profile| format!("'{}'", escape_terminal_text(profile)))
        .collect();
    let noun = if profiles.len() == 1 {
        "profile"
    } else {
        "profiles"
    };
    format!("{noun} {}", quoted.join(", "))
}

/// What a disable or remove check answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardOutcome {
    /// No marker names the plugin and no marker blocks verification.
    Clear,
    /// The action is refused; turn the plugin off for the listed profiles first.
    Refused(PluginRunningElsewhereRefusal),
    /// `force` was set: the action proceeds, with a receipt of what was marked.
    Forced {
        /// Profiles whose marker names the plugin.
        affected_profiles: Vec<String>,
        /// Marker problems the forced action rode over.
        warnings: Vec<String>,
    },
}

/// Everything the guard needs to judge one disable or remove, gathered before the plugin
/// loads.
#[derive(Clone)]
pub struct GuardRequest<'a> {
    /// The plugin the caller acts on, as the caller names it: a plugin key, or - for a
    /// remove - also a category folder or link name.
    pub plugin: &'a str,
    /// Home of the profile this process serves.
    pub home: &'a Path,
    /// Plugins root the action targets.
    pub plugins_root: &'a Path,
    /// Installer-owned install records, read strictly read-only.
    pub records: &'a dyn InstallRecordSource,
    /// Manifest copies that share a key (a project copy, an overridden bundled copy), keyed by
    /// plugin key.
    pub extra_copies: &'a BTreeMap<String, Vec<PathBuf>>,
    /// Proceed even while the plugin runs a profile elsewhere.
    pub force: bool,
}

impl fmt::Debug for GuardRequest<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuardRequest")
            .field("plugin", &self.plugin)
            .field("home", &self.home)
            .field("plugins_root", &self.plugins_root)
            .field("force", &self.force)
            .finish_non_exhaustive()
    }
}

/// Refusal guard for disabling or removing a plugin that runs a profile elsewhere.
///
/// Every check reads only: a refused disable must not load the plugin first, so the guard
/// reads manifests, install records, and markers - never plugin code - and never writes.
#[derive(Debug, Clone, Copy, Default)]
pub struct PluginRunningGuard;

impl PluginRunningGuard {
    /// A guard ready to judge disable and remove requests.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Refuse a disable while a marker names the plugin.
    ///
    /// The identities are collected from the request before any plugin is loaded; the disable
    /// path calls this before touching the plugin's own state.
    ///
    /// # Errors
    ///
    /// Returns an error when a manifest or the records cannot be read.
    pub fn check_disable(&self, request: &GuardRequest<'_>) -> HermesResult<GuardOutcome> {
        let identities = collect_plugin_identities(
            request.plugins_root,
            request.plugin,
            request.records,
            request.extra_copies,
        )?;
        Ok(self.check_disable_with_identities(
            request.plugin,
            request.home,
            &identities,
            request.force,
        ))
    }

    /// Refuse a disable while a marker names any name of `identities`.
    ///
    /// Asks about the markers that cover `home`: the home's own readings, any other profile of
    /// the same root whose home is the same directory, and - when `home` is the default
    /// profile's home, whose plugins the host runs - every profile of the root.
    #[must_use]
    pub fn check_disable_with_identities(
        &self,
        plugin: &str,
        home: &Path,
        identities: &PluginIdentitySet,
        force: bool,
    ) -> GuardOutcome {
        let scan = scan_profile_markers(home, false);
        let affected = matched_profiles(&scan.markers, identities);
        build_outcome(GuardAction::Disable, plugin, scan.issues, affected, force)
    }

    /// Refuse a remove while a marker names the removal target or any plugin it takes away.
    ///
    /// Removing a category folder, or a link, is judged for every plugin it leads to. A remove
    /// asks about every marker of the home's root: a marker does not say which profile's copy
    /// of the plugin wrote it.
    ///
    /// # Errors
    ///
    /// Returns an error when a manifest, the records, or the plugins tree cannot be read.
    pub fn check_remove(&self, request: &GuardRequest<'_>) -> HermesResult<GuardOutcome> {
        let scan = scan_profile_markers(request.home, true);
        let mut affected: BTreeSet<String> = BTreeSet::new();
        let mut named: Option<String> = None;
        let path_identities = removal_path_identities(request)?;
        for marker in &scan.markers {
            if marker_matches(marker, &path_identities) {
                affected.insert(marker.profile.clone());
                named.get_or_insert_with(|| request.plugin.to_owned());
            }
        }
        for target in expand_removal_targets(request.plugins_root, request.plugin)? {
            let identities = place_identities(
                &target.key,
                &target.path,
                request.records,
                request.extra_copies,
            )?;
            for marker in &scan.markers {
                if marker_matches(marker, &identities) {
                    affected.insert(marker.profile.clone());
                    named.get_or_insert_with(|| target.key.clone());
                }
            }
        }
        Ok(build_outcome(
            GuardAction::Remove,
            named.as_deref().unwrap_or(request.plugin),
            scan.issues,
            affected,
            request.force,
        ))
    }
}

/// The names a marker may hold for the removal path itself: a plugin, a category folder, or a
/// link to either.
fn removal_path_identities(request: &GuardRequest<'_>) -> HermesResult<PluginIdentitySet> {
    validate_safe_relative_path(request.plugin, "plugin removal target")?;
    let path = request.plugins_root.join(request.plugin);
    let mut identities = PluginIdentitySet::new();
    identities.insert(request.plugin);
    if let Some(name) = path.file_name() {
        identities.insert(&name.to_string_lossy());
    }
    if let Ok(resolved) = std::fs::canonicalize(&path)
        && let Some(name) = resolved.file_name()
    {
        identities.insert(&name.to_string_lossy());
    }
    let mut record_keys = vec![request.plugin.to_owned()];
    if let Some(folder) = path.file_name().and_then(|name| name.to_str()) {
        record_keys.push(folder.to_owned());
    }
    for record_key in record_keys {
        if let Some(record) = request.records.install_record(&record_key)?
            && let Some(catalog) = catalog_name_from_record(&record)
        {
            identities.insert(&catalog);
        }
    }
    Ok(identities)
}

/// Whether `marker` names any name of `identities`.
fn marker_matches(marker: &ProfileRunningMarker, identities: &PluginIdentitySet) -> bool {
    marker
        .plugin
        .as_deref()
        .is_some_and(|plugin| identities.contains(plugin))
}

/// The profiles whose markers name any name of `identities`, sorted.
fn matched_profiles(
    markers: &[ProfileRunningMarker],
    identities: &PluginIdentitySet,
) -> BTreeSet<String> {
    markers
        .iter()
        .filter(|marker| marker_matches(marker, identities))
        .map(|marker| marker.profile.clone())
        .collect()
}

/// Build the outcome for one check from its matches and issues.
fn build_outcome(
    action: GuardAction,
    plugin: &str,
    issues: Vec<MarkerScanIssue>,
    affected: BTreeSet<String>,
    force: bool,
) -> GuardOutcome {
    let profiles: Vec<String> = affected.into_iter().take(MAX_REFUSAL_PROFILES).collect();
    if force {
        // A forced action always returns its explicit receipt, even when nothing was
        // marked and nothing blocked verification.
        return GuardOutcome::Forced {
            affected_profiles: profiles,
            warnings: issues.iter().map(MarkerScanIssue::warning_text).collect(),
        };
    }
    if profiles.is_empty() && issues.is_empty() {
        return GuardOutcome::Clear;
    }
    GuardOutcome::Refused(PluginRunningElsewhereRefusal {
        plugin: plugin.trim().to_owned(),
        action,
        affected_profiles: profiles,
        issues,
    })
}

// ── Safe cleanup retention ─────────────────────────────────────────────────────────

/// What removing one plugin forgets, and what it must preserve.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemovalCleanupPlan {
    /// Config keys forgotten with the removed plugin - its own key among them, even when a
    /// linked category also lists it.
    pub forgotten_keys: BTreeSet<String>,
    /// Names a surviving plugin also claims: the surviving plugin's config, MCP servers, and
    /// toolset are kept, so cleanup never strips a surviving sibling.
    pub preserved_shared_names: BTreeSet<String>,
}

/// Plan the config cleanup for removing `name` (a plugin folder, a category folder, or a
/// link).
///
/// Every name the removed plugins claim is forgotten, unless a plugin that stays installed
/// claims it too: a name shared with a surviving plugin is that plugin's entry, and its
/// config, MCP servers, and toolset survive. Removing a link keeps the tree it leads to, so
/// only the spellings that go away with the link are forgotten - the removal key itself,
/// its bare name, and every place key reached only through the link.
///
/// # Errors
///
/// Returns an error when `name` is not a safe relative path, when a manifest or the records
/// cannot be read, or when the plugins tree cannot be read.
pub fn plan_removal_cleanup(
    plugins_root: &Path,
    name: &str,
    records: &dyn InstallRecordSource,
) -> HermesResult<RemovalCleanupPlan> {
    validate_safe_relative_path(name, "plugin removal target")?;
    let removal = plugins_root.join(name);
    let is_link =
        std::fs::symlink_metadata(&removal).is_ok_and(|meta| meta.file_type().is_symlink());
    let places = collect_plugin_places(plugins_root)?;
    let no_copies = BTreeMap::new();
    let mut removed_keys: BTreeSet<String> = BTreeSet::new();
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    if is_link {
        // Only the link goes: the tree it leads to stays, so the tree's own names are
        // kept, while every spelling reached only through the link - the removal key,
        // its bare name, and the place keys below it - is forgotten.
        candidates.insert(name.to_owned());
        if let Some(link_name) = Path::new(name).file_name().and_then(|part| part.to_str()) {
            candidates.insert(link_name.to_owned());
        }
        for (key, path) in &places {
            if path.starts_with(&removal) {
                removed_keys.insert(key.clone());
                candidates.insert(key.clone());
            }
        }
    } else {
        for (key, path) in &places {
            if deleted_with(path, &removal) {
                removed_keys.insert(key.clone());
            }
        }
        for key in &removed_keys {
            let Some(path) = places.get(key) else {
                continue;
            };
            let identities = place_identities(key, path, records, &no_copies)?;
            candidates.extend(identities.names().map(str::to_owned));
        }
    }
    let mut surviving_names: BTreeSet<String> = BTreeSet::new();
    for (key, path) in &places {
        if removed_keys.contains(key) {
            continue;
        }
        let identities = place_identities(key, path, records, &no_copies)?;
        surviving_names.extend(identities.names().map(str::to_owned));
    }
    Ok(RemovalCleanupPlan {
        forgotten_keys: candidates.difference(&surviving_names).cloned().collect(),
        preserved_shared_names: candidates.intersection(&surviving_names).cloned().collect(),
    })
}

// ── Tests ──────────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use hermes_core::HermesError;
    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    /// An empty record map with a concrete type for `&dyn InstallRecordSource` coercion.
    fn no_records() -> BTreeMap<String, PluginInstallRecord> {
        BTreeMap::new()
    }

    fn write_plugin(dir: &Path, manifest_name: &str) -> PathBuf {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("plugin.json"),
            json!({
                "name": manifest_name,
                "version": "1.0.0",
                "description": "probe plugin",
                "entry": "main.wasm",
                "sha256": "a".repeat(64),
            })
            .to_string(),
        )
        .unwrap();
        dir.to_path_buf()
    }

    fn install_plugin(root: &Path, directory: &str, manifest_name: &str) -> PathBuf {
        write_plugin(&root.join("plugins").join(directory), manifest_name)
    }

    fn write_marker(root: &Path, profile: &str, plugin: &str) {
        let folder = marker_folder(root);
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join(format!("{profile}{MARKER_SUFFIX}")),
            json!({"plugin": plugin, "since": "2026-01-01T00:00:00Z"}).to_string(),
        )
        .unwrap();
    }

    fn write_raw_marker(root: &Path, profile: &str, body: &str) {
        let folder = marker_folder(root);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join(format!("{profile}{MARKER_SUFFIX}")), body).unwrap();
    }

    fn remove_marker(root: &Path, profile: &str) {
        fs::remove_file(marker_folder(root).join(format!("{profile}{MARKER_SUFFIX}"))).unwrap();
    }

    fn profile_home_dir(root: &Path, profile: &str) -> PathBuf {
        if profile == DEFAULT_PROFILE {
            root.to_path_buf()
        } else {
            root.join(PROFILES_DIR_NAME).join(profile)
        }
    }

    fn seed_profile(root: &Path, profile: &str) -> PathBuf {
        let home = profile_home_dir(root, profile);
        fs::create_dir_all(home.join("plugins")).unwrap();
        home
    }

    fn refused_profiles(outcome: &GuardOutcome) -> Vec<String> {
        match outcome {
            GuardOutcome::Refused(refusal) => refusal.affected_profiles.clone(),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn remove_request<'a>(
        plugin: &'a str,
        home: &'a Path,
        plugins_root: &'a Path,
        records: &'a dyn InstallRecordSource,
        extra_copies: &'a BTreeMap<String, Vec<PathBuf>>,
        force: bool,
    ) -> GuardRequest<'a> {
        GuardRequest {
            plugin,
            home,
            plugins_root,
            records,
            extra_copies,
            force,
        }
    }

    // ── Identity resolution ────────────────────────────────────────────────────────

    #[test]
    fn identity_sets_are_sanitized_and_bounded() {
        let mut set = PluginIdentitySet::new();
        assert!(set.insert("  openshell  "));
        assert!(set.contains("openshell"));
        assert!(set.contains(" openshell "));
        assert!(!set.insert("   "));
        assert!(!set.insert(&"x".repeat(MAX_IDENTITY_NAME_BYTES + 1)));
        assert!(!set.contains(""));
        assert!(!set.is_empty());
        let mut fill = 0;
        while set.len() < MAX_IDENTITY_NAMES {
            assert!(set.insert(&format!("name-{fill}")));
            fill += 1;
        }
        assert!(!set.insert("one-more"));
        assert_eq!(set.len(), MAX_IDENTITY_NAMES);
    }

    #[test]
    fn a_catalog_name_the_record_does_not_hold_matches_no_marker() {
        // Raw-record rules: text only, and a catalog block - even an empty one - outranks the
        // older field.
        assert_eq!(
            catalog_name_from_raw_record(&json!({"catalog": {"name": "entry"}})),
            Some("entry".to_owned())
        );
        assert_eq!(
            catalog_name_from_raw_record(&json!({"catalog": {}, "catalog_name": "legacy-entry"})),
            None
        );
        assert_eq!(
            catalog_name_from_raw_record(&json!({"catalog_name": "legacy-entry"})),
            Some("legacy-entry".to_owned())
        );
        assert_eq!(
            catalog_name_from_raw_record(&json!({"catalog": {"name": ["x"]}})),
            None
        );
        assert_eq!(
            catalog_name_from_raw_record(
                &json!({"catalog": "text", "catalog_name": "legacy-entry"})
            ),
            Some("legacy-entry".to_owned())
        );
        assert_eq!(
            catalog_name_from_raw_record(&json!({"catalog": {"name": "  "}})),
            None
        );

        // Typed-record rules agree.
        let typed =
            install_record_from_value(&json!({"catalog": {}, "catalog_name": "legacy-entry"}));
        assert_eq!(catalog_name_from_record(&typed), None);
        let typed = install_record_from_value(&json!({"catalog_name": "legacy-entry"}));
        assert_eq!(
            catalog_name_from_record(&typed),
            Some("legacy-entry".to_owned())
        );
        let typed = install_record_from_value(&json!({"catalog": {"name": "entry"}}));
        assert_eq!(catalog_name_from_record(&typed), Some("entry".to_owned()));

        // End to end: disabling and removing succeed although a marker names the legacy field.
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        install_plugin(root, "openshell", "openshell");
        let plugins = root.join("plugins");
        fs::write(
            plugins.join(INSTALL_RECORDS_FILENAME),
            json!({"openshell": {"catalog": {}, "catalog_name": "legacy-entry"}}).to_string(),
        )
        .unwrap();
        write_marker(root, "work", "legacy-entry");
        let records = InstallRecordFile::from_plugins_root(&plugins);
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        let request = GuardRequest {
            plugin: "openshell",
            home: &work,
            plugins_root: &plugins,
            records: &records,
            extra_copies: &no_copies,
            force: false,
        };
        let outcome = PluginRunningGuard::new().check_disable(&request).unwrap();
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");
    }

    #[test]
    fn install_record_files_read_strictly_and_fail_closed() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        fs::create_dir_all(&plugins).unwrap();
        let records = InstallRecordFile::from_plugins_root(&plugins);

        // A missing file holds no records and refuses nothing.
        assert_eq!(records.recorded_plugins().unwrap(), Vec::<String>::new());
        assert_eq!(records.install_record("openshell").unwrap(), None);

        fs::write(
            plugins.join(INSTALL_RECORDS_FILENAME),
            json!({
                "openshell": {
                    "source": "https://example.invalid/repo",
                    "revision": "c".repeat(40),
                    "pinned": true,
                    "catalog": {
                        "name": "catalog-entry",
                        "repo": "https://example.invalid/repo",
                        "tier": "official",
                        "pin": "",
                        "sha": "c".repeat(40),
                    },
                },
                "second": {"catalog_name": "legacy-entry"},
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            records.recorded_plugins().unwrap(),
            vec!["openshell".to_owned(), "second".to_owned()]
        );
        let record = records.install_record("openshell").unwrap().unwrap();
        assert_eq!(record.source, "https://example.invalid/repo");
        assert!(record.pinned);
        assert_eq!(
            catalog_name_from_record(&record),
            Some("catalog-entry".to_owned())
        );

        // A malformed file fails closed.
        fs::write(plugins.join(INSTALL_RECORDS_FILENAME), "{not json").unwrap();
        assert!(records.install_record("openshell").is_err());
        assert!(records.recorded_plugins().is_err());

        // A symlinked records file fails closed.
        #[cfg(unix)]
        {
            fs::write(dir.path().join("outside.json"), "{}").unwrap();
            let _ = fs::remove_file(plugins.join(INSTALL_RECORDS_FILENAME));
            std::os::unix::fs::symlink(
                dir.path().join("outside.json"),
                plugins.join(INSTALL_RECORDS_FILENAME),
            )
            .unwrap();
            assert!(matches!(
                records.install_record("openshell"),
                Err(HermesError::Security(_))
            ));
        }
    }

    #[test]
    fn catalog_lookup_never_rewrites_the_install_record() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        install_plugin(dir.path(), "openshell", "openshell");
        fs::write(
            plugins.join(INSTALL_RECORDS_FILENAME),
            json!({"openshell": {"catalog": {"name": "catalog-entry"}}}).to_string(),
        )
        .unwrap();
        let records_path = plugins.join(INSTALL_RECORDS_FILENAME);
        let before_bytes = fs::read(&records_path).unwrap();
        let before_mtime = fs::symlink_metadata(&records_path)
            .unwrap()
            .modified()
            .unwrap();

        let records = InstallRecordFile::from_plugins_root(&plugins);
        assert_eq!(
            plugin_with_catalog_name(&records, &plugins, "catalog-entry").unwrap(),
            Some("openshell".to_owned())
        );
        assert_eq!(
            plugin_with_catalog_name(&records, &plugins, "missing-entry").unwrap(),
            None
        );
        let identities =
            collect_plugin_identities(&plugins, "openshell", &records, &BTreeMap::new()).unwrap();
        assert!(identities.contains("catalog-entry"));

        assert_eq!(fs::read(&records_path).unwrap(), before_bytes);
        assert_eq!(
            fs::symlink_metadata(&records_path)
                .unwrap()
                .modified()
                .unwrap(),
            before_mtime
        );
    }

    #[test]
    fn a_catalog_name_two_plugins_claim_names_nothing() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        let records: BTreeMap<String, PluginInstallRecord> = BTreeMap::from([
            (
                "first".to_owned(),
                install_record_from_value(&json!({"catalog": {"name": "shared-entry"}})),
            ),
            (
                "second".to_owned(),
                install_record_from_value(&json!({"catalog": {"name": "shared-entry"}})),
            ),
        ]);
        install_plugin(dir.path(), "first", "first-plugin");

        // One installed claimant names that plugin.
        assert_eq!(
            plugin_with_catalog_name(&records, &plugins, "shared-entry").unwrap(),
            Some("first".to_owned())
        );
        // Two installed claimants name nothing.
        install_plugin(dir.path(), "second", "second-plugin");
        assert_eq!(
            plugin_with_catalog_name(&records, &plugins, "shared-entry").unwrap(),
            None
        );
    }

    #[test]
    fn manifest_names_read_from_json_and_yaml_and_fail_closed_on_aliases() {
        let dir = tempdir().unwrap();
        let json_dir = write_plugin(&dir.path().join("json-plugin"), "json-name");
        assert_eq!(
            manifest_name_in(&json_dir).unwrap(),
            Some("json-name".to_owned())
        );

        let yaml_dir = dir.path().join("yaml-plugin");
        fs::create_dir_all(&yaml_dir).unwrap();
        fs::write(
            yaml_dir.join("plugin.yaml"),
            "name: yaml-name\nversion: '1.0'\n",
        )
        .unwrap();
        assert_eq!(
            manifest_name_in(&yaml_dir).unwrap(),
            Some("yaml-name".to_owned())
        );

        let alias_dir = dir.path().join("alias-plugin");
        fs::create_dir_all(&alias_dir).unwrap();
        fs::write(
            alias_dir.join("plugin.yaml"),
            "name: &anchor yaml-name\nversion: *anchor\n",
        )
        .unwrap();
        assert!(manifest_name_in(&alias_dir).is_err());

        let both_dir = dir.path().join("both-plugin");
        fs::create_dir_all(&both_dir).unwrap();
        fs::write(both_dir.join("plugin.json"), "{}").unwrap();
        fs::write(both_dir.join("plugin.yaml"), "name: x\n").unwrap();
        assert!(manifest_name_in(&both_dir).is_err());
    }

    #[test]
    fn a_project_copy_and_an_overridden_bundled_copy_match_the_marker() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        install_plugin(root, "cat/alpha", "alpha-user");
        let copies = dir.path().join("copies");
        let project = write_plugin(&copies.join("project/cat/alpha"), "beta-project");
        let bundled = write_plugin(&copies.join("bundled/cat/alpha"), "alpha-bundled");
        let extra_copies = BTreeMap::from([("cat/alpha".to_owned(), vec![project, bundled])]);

        for marker_name in ["beta-project", "alpha-bundled"] {
            write_marker(root, "work", marker_name);
            let identities = collect_plugin_identities(
                &root.join("plugins"),
                "cat/alpha",
                &no_records(),
                &extra_copies,
            )
            .unwrap();
            let outcome = PluginRunningGuard::new().check_disable_with_identities(
                "cat/alpha",
                &work,
                &identities,
                false,
            );
            assert!(
                matches!(&outcome, GuardOutcome::Refused(_)),
                "marker '{marker_name}': {outcome:?}"
            );
            remove_marker(root, "work");
        }

        // Without the copies the bundled name is not this plugin's.
        write_marker(root, "work", "alpha-bundled");
        let identities = collect_plugin_identities(
            &root.join("plugins"),
            "cat/alpha",
            &no_records(),
            &BTreeMap::new(),
        )
        .unwrap();
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "cat/alpha",
            &work,
            &identities,
            false,
        );
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");
    }

    // ── Marker scanning ────────────────────────────────────────────────────────────

    #[test]
    fn disable_asks_about_the_home_profile_only_and_remove_about_the_whole_root() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        let dev = seed_profile(root, "dev");
        install_plugin(root, "openshell", "openshell");
        write_marker(root, "work", "other-plugin");
        write_marker(root, "dev", "openshell");
        let plugins = root.join("plugins");
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        let identities =
            collect_plugin_identities(&plugins, "openshell", &empty_records, &no_copies).unwrap();

        // Disabling from dev refuses for dev only.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), vec!["dev".to_owned()]);

        // Disabling from work: work's marker names another plugin, and dev's marker is another
        // directory's.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &work,
            &identities,
            false,
        );
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");

        // A remove asks the whole root: the marker does not say which copy wrote it.
        let request = remove_request(
            "openshell",
            &work,
            &plugins,
            &empty_records,
            &no_copies,
            false,
        );
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert_eq!(refused_profiles(&outcome), vec!["dev".to_owned()]);
    }

    #[test]
    fn disable_from_the_default_home_asks_about_every_profile_of_the_root() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        seed_profile(root, "work");
        install_plugin(root, "openshell", "openshell");
        write_marker(root, "work", "openshell");
        let plugins = root.join("plugins");
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        let identities =
            collect_plugin_identities(&plugins, "openshell", &empty_records, &no_copies).unwrap();

        // The default profile's plugins are the host's: any profile's marker refuses.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            root,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), vec!["work".to_owned()]);
    }

    #[test]
    fn every_marker_is_scanned_and_a_corrupt_marker_hides_nothing() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        seed_profile(root, "work");
        seed_profile(root, "dev");
        seed_profile(root, "alias");
        install_plugin(root, "openshell", "openshell");
        write_marker(root, "work", "other-plugin");
        write_raw_marker(root, "dev", "{not json");
        write_marker(root, "alias", "openshell");
        let plugins = root.join("plugins");

        let scan = scan_root_markers(root);
        assert_eq!(scan.markers.len(), 2, "{scan:?}");
        assert_eq!(scan.issues.len(), 1);
        assert_eq!(scan.issues[0].kind, MarkerIssueKind::MarkerMalformed);

        // The remove is refused for alias's marker, and the corrupt marker blocks too.
        let work_home = profile_home_dir(root, "work");
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        let request = remove_request(
            "openshell",
            &work_home,
            &plugins,
            &empty_records,
            &no_copies,
            false,
        );
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert_eq!(refused_profiles(&outcome), vec!["alias".to_owned()]);
        let GuardOutcome::Refused(refusal) = outcome else {
            panic!("expected a refusal");
        };
        assert_eq!(refusal.issues.len(), 1);
        assert!(refusal.to_string().contains("alias"));
    }

    #[test]
    fn aliased_marker_roots_scan_each_marker_only_once() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        seed_profile(root, "work");
        seed_profile(root, "dev");
        write_marker(root, "work", "openshell");
        write_raw_marker(root, "dev", "{not json");
        fs::create_dir_all(root.join("subdir")).unwrap();

        for aliased_home in [root.join("."), root.join("subdir").join("..")] {
            let scan = scan_profile_markers(&aliased_home, true);
            assert_eq!(
                scan.markers.len(),
                1,
                "{}: {scan:?}",
                aliased_home.display()
            );
            assert_eq!(scan.issues.len(), 1, "{}: {scan:?}", aliased_home.display());
            assert_eq!(
                scan.issues.first().map(|issue| issue.kind),
                Some(MarkerIssueKind::MarkerMalformed)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_leaf_marker_fails_closed_without_hiding_the_regular_marker() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write_marker(root, "a", "openshell");
        let linked = marker_folder(root).join(format!("z{MARKER_SUFFIX}"));
        std::os::unix::fs::symlink(format!("a{MARKER_SUFFIX}"), &linked).unwrap();

        let scan = scan_root_markers(root);
        assert_eq!(scan.markers.len(), 1, "{scan:?}");
        assert_eq!(scan.markers[0].profile, "a");
        assert_eq!(scan.issues.len(), 1, "{scan:?}");
        assert_eq!(scan.issues[0].kind, MarkerIssueKind::MarkerUnreadable);
        assert_eq!(scan.issues[0].path, linked);
    }

    #[cfg(unix)]
    #[test]
    fn a_shared_marker_folder_still_checks_each_roots_asked_profiles() {
        let dir = tempdir().unwrap();
        let root_a = dir.path().join("A");
        let root_b = dir.path().join("B");
        let work = seed_profile(&root_b, "work");
        let alias = root_a.join(PROFILES_DIR_NAME).join("alias");
        fs::create_dir_all(alias.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&work, &alias).unwrap();
        write_marker(&root_b, "work", "openshell");
        std::os::unix::fs::symlink(marker_folder(&root_b), marker_folder(&root_a)).unwrap();

        let scan = scan_profile_markers(&alias, false);
        assert!(scan.issues.is_empty(), "{scan:?}");
        assert_eq!(scan.markers.len(), 1, "{scan:?}");
        assert_eq!(scan.markers[0].profile, "work");

        let mut identities = PluginIdentitySet::new();
        identities.insert("openshell");
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &alias,
            &identities,
            false,
        );
        let GuardOutcome::Refused(refusal) = outcome else {
            panic!("expected a refusal, got {outcome:?}");
        };
        assert_eq!(refusal.affected_profiles, vec!["work".to_owned()]);
        assert!(refusal.issues.is_empty(), "{refusal:?}");
    }

    #[test]
    fn a_corrupt_marker_over_the_home_fails_closed_unless_forced() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let dev = seed_profile(root, "dev");
        install_plugin(root, "openshell", "openshell");
        write_raw_marker(root, "dev", "{not json");
        let plugins = root.join("plugins");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &no_records(), &BTreeMap::new())
                .unwrap();

        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), Vec::<String>::new());
        let GuardOutcome::Refused(refusal) = outcome else {
            panic!("expected a refusal");
        };
        assert_eq!(refusal.issues.len(), 1);
        assert!(refusal.to_string().contains("cannot be verified"));

        // Forcing proceeds with an explicit receipt.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            true,
        );
        let GuardOutcome::Forced {
            affected_profiles,
            warnings,
        } = outcome
        else {
            panic!("expected a forced receipt, got {outcome:?}");
        };
        assert_eq!(affected_profiles, Vec::<String>::new());
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn multiple_markers_are_all_reported_sorted_and_deduplicated() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        seed_profile(root, "work");
        seed_profile(root, "dev");
        seed_profile(root, "beta");
        install_plugin(root, "openshell", "openshell");
        write_marker(root, "dev", "openshell");
        write_marker(root, "work", "openshell");
        write_marker(root, "beta", "openshell");
        let plugins = root.join("plugins");
        let work_home = profile_home_dir(root, "work");
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        let request = remove_request(
            "openshell",
            &work_home,
            &plugins,
            &empty_records,
            &no_copies,
            false,
        );
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert_eq!(
            refused_profiles(&outcome),
            vec!["beta".to_owned(), "dev".to_owned(), "work".to_owned()]
        );
        let GuardOutcome::Refused(refusal) = outcome else {
            panic!("expected a refusal");
        };
        assert_eq!(
            refusal.to_string(),
            "Cannot remove plugin 'openshell' while it is running profiles 'beta', 'dev', \
             'work' elsewhere. Turn it off for profiles 'beta', 'dev', 'work' first, or pass \
             --force."
        );
    }

    #[test]
    fn an_oversized_marker_fails_closed() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let dev = seed_profile(root, "dev");
        install_plugin(root, "openshell", "openshell");
        write_raw_marker(
            root,
            "dev",
            &format!("\"{}\"", "a".repeat(MAX_MARKER_BYTES + 1)),
        );
        let plugins = root.join("plugins");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &no_records(), &BTreeMap::new())
                .unwrap();

        let scan = scan_root_markers(root);
        assert!(
            scan.issues
                .iter()
                .any(|issue| issue.kind == MarkerIssueKind::MarkerOversized),
            "{scan:?}"
        );

        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            false,
        );
        assert!(
            matches!(&outcome, GuardOutcome::Refused(r) if r.issues.len() == 1),
            "{outcome:?}"
        );
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            true,
        );
        assert!(
            matches!(&outcome, GuardOutcome::Forced { warnings, .. } if warnings.len() == 1),
            "{outcome:?}"
        );
    }

    #[test]
    fn the_marker_listing_bound_fails_closed() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let folder = marker_folder(root);
        fs::create_dir_all(&folder).unwrap();
        for index in 0..=MAX_PROFILES_SCANNED {
            fs::write(
                folder.join(format!("p{index:04}{MARKER_SUFFIX}")),
                json!({"plugin": "openshell"}).to_string(),
            )
            .unwrap();
        }
        let scan = scan_root_markers(root);
        assert!(
            scan.issues
                .iter()
                .any(|issue| issue.kind == MarkerIssueKind::MarkerCountExceeded),
            "{scan:?}"
        );
        assert_eq!(scan.markers.len(), MAX_PROFILES_SCANNED);
    }

    #[test]
    fn non_marker_entries_count_against_the_marker_folder_bound() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let folder = marker_folder(root);
        fs::create_dir_all(&folder).unwrap();
        for index in 0..MAX_PROFILES_SCANNED {
            fs::write(folder.join(format!("junk-{index:04}.txt")), "not a marker").unwrap();
        }
        // One entry beyond the bound: a real marker hidden behind the junk files.
        fs::write(
            folder.join(format!("dev{MARKER_SUFFIX}")),
            json!({"plugin": "openshell"}).to_string(),
        )
        .unwrap();
        let scan = scan_root_markers(root);
        assert!(
            scan.issues
                .iter()
                .any(|issue| issue.kind == MarkerIssueKind::MarkerCountExceeded),
            "junk files must not bypass the marker folder bound: {scan:?}"
        );
    }

    #[test]
    fn an_uppercase_profile_marker_is_caught_and_refused() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let prod = seed_profile(root, "Prod");
        install_plugin(root, "openshell", "openshell");
        let plugins = root.join("plugins");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &no_records(), &BTreeMap::new())
                .unwrap();

        // The marker stem is matched against the profile name case-insensitively and the
        // home keeps its own case, so `Prod.json` is asked about and refuses the disable.
        write_marker(root, "Prod", "openshell");
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &prod,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), vec!["Prod".to_owned()]);
        remove_marker(root, "Prod");

        // The same home is refused by a marker spelled in the other case too.
        write_marker(root, "prod", "openshell");
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &prod,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), vec!["prod".to_owned()]);
    }

    #[test]
    fn an_unreadable_marker_folder_entry_fails_closed() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        seed_profile(root, "dev");
        let folder = marker_folder(root);
        fs::create_dir_all(&folder).unwrap();
        // A directory where a marker file belongs cannot be read as one.
        fs::create_dir_all(folder.join(format!("dev{MARKER_SUFFIX}"))).unwrap();
        let scan = scan_root_markers(root);
        assert!(
            scan.issues
                .iter()
                .any(|issue| issue.kind == MarkerIssueKind::MarkerUnreadable),
            "{scan:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_marker_folder_fails_closed_unless_forced() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let root = dir.path();
        let dev = seed_profile(root, "dev");
        install_plugin(root, "openshell", "openshell");
        write_marker(root, "dev", "openshell");
        let folder = marker_folder(root);
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o000)).unwrap();
        // A privileged test process can still list a mode-000 folder, so the assertions
        // below only run when the folder is genuinely unreadable.
        if std::fs::read_dir(&folder).is_ok() {
            fs::set_permissions(&folder, fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }
        let plugins = root.join("plugins");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &no_records(), &BTreeMap::new())
                .unwrap();

        // Without force the guard refuses: it cannot prove no marker names the plugin.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            false,
        );
        let GuardOutcome::Refused(refusal) = outcome else {
            panic!("expected a refusal, got {outcome:?}");
        };
        assert_eq!(refusal.affected_profiles, Vec::<String>::new());
        assert_eq!(refusal.issues.len(), 1);
        assert_eq!(refusal.issues[0].kind, MarkerIssueKind::FolderUnreadable);

        // With force the action proceeds with an explicit receipt.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            true,
        );
        let GuardOutcome::Forced { warnings, .. } = outcome else {
            panic!("expected a forced receipt, got {outcome:?}");
        };
        assert_eq!(warnings.len(), 1);

        fs::set_permissions(&folder, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn a_forced_check_always_returns_an_explicit_receipt() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let dev = seed_profile(root, "dev");
        install_plugin(root, "openshell", "openshell");
        let plugins = root.join("plugins");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &no_records(), &BTreeMap::new())
                .unwrap();

        // A forced disable of an unmarked plugin still returns its receipt.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &dev,
            &identities,
            true,
        );
        assert_eq!(
            outcome,
            GuardOutcome::Forced {
                affected_profiles: Vec::new(),
                warnings: Vec::new(),
            }
        );

        // So does a forced remove of an unmarked plugin.
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        let request = remove_request(
            "openshell",
            &dev,
            &plugins,
            &empty_records,
            &no_copies,
            true,
        );
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert_eq!(
            outcome,
            GuardOutcome::Forced {
                affected_profiles: Vec::new(),
                warnings: Vec::new(),
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_home_is_asked_about_every_marker_over_it() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        let alias_home = root.join("profiles").join("alias");
        seed_profile(root, "dev");
        install_plugin(root, "openshell", "openshell");
        std::os::unix::fs::symlink(&work, &alias_home).unwrap();
        write_marker(root, "work", "other-plugin");
        write_marker(root, "alias", "openshell");
        write_marker(root, "dev", "openshell");
        let plugins = root.join("plugins");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &no_records(), &BTreeMap::new())
                .unwrap();

        // From work: alias covers the same directory, dev is another one.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &work,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), vec!["alias".to_owned()]);

        // From alias: both spellings are asked about, and neither hides the other.
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &alias_home,
            &identities,
            false,
        );
        assert_eq!(refused_profiles(&outcome), vec!["alias".to_owned()]);
    }

    // ── Disable and remove refusals ────────────────────────────────────────────────

    #[test]
    fn disable_refuses_on_the_key_manifest_and_catalog_names() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        install_plugin(root, "openshell", "openshell");
        let plugins = root.join("plugins");
        let records: BTreeMap<String, PluginInstallRecord> = BTreeMap::from([(
            "openshell".to_owned(),
            PluginInstallRecord {
                catalog: Some(PluginCatalogBlock {
                    name: "catalog-entry".to_owned(),
                    repo: "https://example.invalid/repo".to_owned(),
                    tier: "official".to_owned(),
                    pin: String::new(),
                    sha: String::new(),
                }),
                ..PluginInstallRecord::default()
            },
        )]);

        for marker_name in ["openshell", "catalog-entry"] {
            write_marker(root, "work", marker_name);
            let identities =
                collect_plugin_identities(&plugins, "openshell", &records, &BTreeMap::new())
                    .unwrap();
            let outcome = PluginRunningGuard::new().check_disable_with_identities(
                "openshell",
                &work,
                &identities,
                false,
            );
            assert_eq!(
                refused_profiles(&outcome),
                vec!["work".to_owned()],
                "marker '{marker_name}'"
            );
            remove_marker(root, "work");
        }

        // An unrelated marker refuses nothing.
        write_marker(root, "work", "unrelated-plugin");
        let identities =
            collect_plugin_identities(&plugins, "openshell", &records, &BTreeMap::new()).unwrap();
        let outcome = PluginRunningGuard::new().check_disable_with_identities(
            "openshell",
            &work,
            &identities,
            false,
        );
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");
    }

    #[cfg(unix)]
    #[test]
    fn disable_and_remove_refuse_on_symlink_target_and_catalog_names() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        let plugins = root.join("plugins");
        fs::create_dir_all(&plugins).unwrap();
        let source = plugins.join("sources").join("vendor").join("plugin");
        write_plugin(&source, "sandbox-plugin");
        std::os::unix::fs::symlink(&source, plugins.join("checkout")).unwrap();
        let records: BTreeMap<String, PluginInstallRecord> = BTreeMap::from([(
            "checkout".to_owned(),
            install_record_from_value(&json!({"catalog_name": "catalog-entry"})),
        )]);
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();

        for (key, marker_name) in [
            ("checkout", "checkout"),       // the link name
            ("checkout", "plugin"),         // the target folder name
            ("checkout", "sandbox-plugin"), // the linked tree's manifest name
            ("checkout", "catalog-entry"),  // the recorded catalog name
        ] {
            write_marker(root, "work", marker_name);
            let identities =
                collect_plugin_identities(&plugins, key, &records, &no_copies).unwrap();
            let outcome = PluginRunningGuard::new().check_disable_with_identities(
                key,
                &work,
                &identities,
                false,
            );
            assert_eq!(
                refused_profiles(&outcome),
                vec!["work".to_owned()],
                "marker '{marker_name}' for '{key}'"
            );
            let request = remove_request(key, &work, &plugins, &records, &no_copies, false);
            let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
            assert_eq!(
                refused_profiles(&outcome),
                vec!["work".to_owned()],
                "remove for marker '{marker_name}'"
            );
            remove_marker(root, "work");
        }

        // The key discovery spells the linked tree by also refuses.
        write_marker(root, "work", "sources/vendor/plugin");
        let request = remove_request("checkout", &work, &plugins, &records, &no_copies, false);
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert_eq!(refused_profiles(&outcome), vec!["work".to_owned()]);
        remove_marker(root, "work");

        // Nothing marked: clear, and the plugin tree is untouched.
        let manifest_bytes = fs::read(source.join("plugin.json")).unwrap();
        let request = remove_request("checkout", &work, &plugins, &records, &no_copies, false);
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");
        assert_eq!(
            fs::read(source.join("plugin.json")).unwrap(),
            manifest_bytes
        );
    }

    #[cfg(unix)]
    #[test]
    fn removing_a_category_catches_a_plugin_symlinked_into_it_and_resists_loops() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        let plugins = root.join("plugins");
        let outside = tempdir().unwrap();
        let checkout = outside.path().join("checkout");
        write_plugin(&checkout, "sandbox-plugin");
        install_plugin(root, "team/aside", "aside-plugin");
        std::os::unix::fs::symlink(&checkout, plugins.join("team").join("sandbox")).unwrap();
        std::os::unix::fs::symlink(plugins.join("team"), plugins.join("aaa")).unwrap();
        // A symlink loop inside the category: expansion must terminate.
        std::os::unix::fs::symlink("..", plugins.join("team").join("loop")).unwrap();
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();

        for written in ["team/sandbox", "sandbox-plugin", "aaa/sandbox"] {
            write_marker(root, "work", written);
            let request =
                remove_request("team", &work, &plugins, &empty_records, &no_copies, false);
            let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
            assert!(
                matches!(&outcome, GuardOutcome::Refused(r)
                    if r.affected_profiles == vec!["work".to_owned()]),
                "marker '{written}': {outcome:?}"
            );
            remove_marker(root, "work");
        }

        // The plugin beside the link is caught by its own manifest name, and the refusal names
        // the plugin inside the category (by either spelling that reaches it).
        write_marker(root, "work", "aside-plugin");
        let request = remove_request("team", &work, &plugins, &empty_records, &no_copies, false);
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        let GuardOutcome::Refused(refusal) = outcome else {
            panic!("expected a refusal");
        };
        assert!(refusal.plugin.ends_with("/aside"), "{refusal:?}");
        assert_eq!(refusal.affected_profiles, vec!["work".to_owned()]);
        remove_marker(root, "work");

        // An unrelated marker refuses nothing, and the loop did not wedge the expansion.
        write_marker(root, "work", "unrelated-plugin");
        let request = remove_request("team", &work, &plugins, &empty_records, &no_copies, false);
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert!(matches!(outcome, GuardOutcome::Clear), "{outcome:?}");
    }

    #[test]
    fn expansion_fails_closed_past_the_depth_bound() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        let mut deep = plugins.clone();
        for level in 0..=MAX_EXPANSION_DEPTH {
            deep.push(format!("level-{level:02}"));
        }
        fs::create_dir_all(&deep).unwrap();

        // The deepest directory still holds a child to descend into, so silently
        // stopping at the depth bound would truncate discovery.
        let error = expand_removal_targets(&plugins, "level-00").unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
    }

    #[test]
    fn expansion_fails_closed_past_the_depth_bound_only_when_something_remains() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        let mut deep = plugins.clone();
        for level in 0..MAX_EXPANSION_DEPTH {
            deep.push(format!("level-{level:02}"));
        }
        fs::create_dir_all(&deep).unwrap();

        // A directory at the bound holding no subdirectory has nothing left to
        // discover, so the walk completes instead of refusing.
        let targets = expand_removal_targets(&plugins, "level-00").unwrap();
        assert!(targets.is_empty(), "{targets:?}");
    }

    #[cfg(unix)]
    #[test]
    fn expansion_fails_closed_when_one_directory_is_walked_from_too_many_spellings() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        install_plugin(dir.path(), "team/sandbox", "sandbox-plugin");
        for index in 0..=MAX_DIRECTORY_SPELLINGS {
            std::os::unix::fs::symlink(
                plugins.join("team"),
                plugins.join(format!("link-{index:02}")),
            )
            .unwrap();
        }

        // More than MAX_DIRECTORY_SPELLINGS distinct spellings of one directory means
        // the walk would be truncated; it refuses instead.
        let error = expand_removal_targets(&plugins, "team").unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
    }

    #[cfg(unix)]
    #[test]
    fn removing_a_link_refuses_until_forced_and_the_plan_keeps_the_tree() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let work = seed_profile(root, "work");
        let plugins = root.join("plugins");
        fs::create_dir_all(&plugins).unwrap();
        let source = root.join("sources").join("vendor").join("plugin");
        write_plugin(&source, "sandbox-plugin");
        std::os::unix::fs::symlink(&source, plugins.join("checkout")).unwrap();
        write_marker(root, "work", "sandbox-plugin");
        let empty_records = no_records();
        let no_copies: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();

        let request = remove_request(
            "checkout",
            &work,
            &plugins,
            &empty_records,
            &no_copies,
            false,
        );
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        assert_eq!(refused_profiles(&outcome), vec!["work".to_owned()]);

        let request = remove_request(
            "checkout",
            &work,
            &plugins,
            &empty_records,
            &no_copies,
            true,
        );
        let outcome = PluginRunningGuard::new().check_remove(&request).unwrap();
        let GuardOutcome::Forced {
            affected_profiles,
            warnings,
        } = outcome
        else {
            panic!("expected a forced receipt, got {outcome:?}");
        };
        assert_eq!(affected_profiles, vec!["work".to_owned()]);
        assert_eq!(warnings, Vec::<String>::new());

        // The cleanup forgets only the link's own name; the tree it leads to stays.
        let plan = plan_removal_cleanup(&plugins, "checkout", &no_records()).unwrap();
        assert_eq!(plan.forgotten_keys, BTreeSet::from(["checkout".to_owned()]));
        assert!(plan.preserved_shared_names.is_empty());
        assert!(source.join("plugin.json").is_file());
    }

    #[test]
    fn removal_targets_reject_traversal_and_absolute_names() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        fs::create_dir_all(&plugins).unwrap();
        for name in ["../escape", "/absolute", "a\\b", ""] {
            assert!(expand_removal_targets(&plugins, name).is_err(), "{name}");
            assert!(
                plan_removal_cleanup(&plugins, name, &no_records()).is_err(),
                "{name}"
            );
        }
    }

    // ── Safe cleanup retention ─────────────────────────────────────────────────────

    #[test]
    fn relative_plugin_keys_use_forward_slashes_on_every_platform() {
        let native = Path::new("cat").join("zzshared");
        assert_eq!(
            relative_plugin_key(&native).as_deref(),
            Some("cat/zzshared")
        );

        #[cfg(windows)]
        assert_eq!(
            relative_plugin_key(Path::new(r"cat\zzshared")).as_deref(),
            Some("cat/zzshared")
        );
    }

    #[test]
    fn cleanup_forgets_the_removed_key_and_preserves_a_surviving_shared_name() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        install_plugin(dir.path(), "zzshared", "zzshared");
        install_plugin(dir.path(), "cat/zzshared", "zzshared");
        install_plugin(dir.path(), "other", "other-plugin");

        let plan = plan_removal_cleanup(&plugins, "cat/zzshared", &no_records()).unwrap();
        assert_eq!(
            plan.forgotten_keys,
            BTreeSet::from(["cat/zzshared".to_owned()])
        );
        assert_eq!(
            plan.preserved_shared_names,
            BTreeSet::from(["zzshared".to_owned()])
        );

        // Removing the survivor instead: the shared name stays with the nested copy, so
        // nothing is forgotten.
        let plan = plan_removal_cleanup(&plugins, "zzshared", &no_records()).unwrap();
        assert!(plan.forgotten_keys.is_empty(), "{plan:?}");
        assert_eq!(
            plan.preserved_shared_names,
            BTreeSet::from(["zzshared".to_owned()])
        );
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_forgets_the_own_key_of_a_plugin_a_linked_category_also_lists() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        install_plugin(dir.path(), "team/sandbox", "sandbox-plugin");
        install_plugin(dir.path(), "team/aside", "aside-plugin");
        std::os::unix::fs::symlink(plugins.join("team"), plugins.join("aaa")).unwrap();

        let plan = plan_removal_cleanup(&plugins, "team/sandbox", &no_records()).unwrap();
        assert!(
            plan.forgotten_keys.contains("team/sandbox"),
            "the removed plugin's own key is forgotten: {plan:?}"
        );
        assert!(plan.forgotten_keys.contains("aaa/sandbox"));
        assert!(plan.preserved_shared_names.is_empty());

        // Beside it, not in it: `team/aside` survives and keeps its names, while both
        // spellings of the removed plugin are forgotten.
        let plan = plan_removal_cleanup(&plugins, "team/aside", &no_records()).unwrap();
        assert_eq!(
            plan.forgotten_keys,
            BTreeSet::from([
                "team/aside".to_owned(),
                "aaa/aside".to_owned(),
                "aside".to_owned(),
                "aside-plugin".to_owned(),
            ])
        );
        assert!(plan.preserved_shared_names.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_nested_symlink_removal_forgets_its_removal_key() {
        let dir = tempdir().unwrap();
        let plugins = dir.path().join("plugins");
        fs::create_dir_all(&plugins).unwrap();
        let source = dir.path().join("sources").join("vendor").join("checkout");
        write_plugin(&source, "checkout-plugin");
        install_plugin(dir.path(), "team/aside", "aside-plugin");
        std::os::unix::fs::symlink(&source, plugins.join("team").join("checkout")).unwrap();

        // Removing the nested link forgets the normalized removal key and its bare
        // name, while the tree the link leads to keeps its own names.
        let plan = plan_removal_cleanup(&plugins, "team/checkout", &no_records()).unwrap();
        assert!(
            plan.forgotten_keys.contains("team/checkout"),
            "the removal key is forgotten: {plan:?}"
        );
        assert!(plan.forgotten_keys.contains("checkout"));
        assert!(!plan.forgotten_keys.contains("checkout-plugin"));
        assert!(plan.preserved_shared_names.is_empty());
        assert!(source.join("plugin.json").is_file());
    }
}
