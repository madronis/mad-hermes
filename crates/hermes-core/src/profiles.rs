//! Safe discovery of named profile homes beneath one Hermes root.
//!
//! Update, backup, and saved-state compatibility checks all enumerate the
//! profiles on an installation. A profile entry may be a symlink to a home on
//! another drive; when that drive is disconnected the link is dangling and
//! holds no saved state to protect. Such an entry is skipped and named in a
//! warning, while symlink loops, unreadable entries, and symlinks to
//! non-directory targets still fail closed.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::{HermesError, HermesResult};
use crate::paths::{DEFAULT_PROFILE, validate_profile_name};

/// Name of the directory that holds named profile homes beneath a Hermes root.
pub const PROFILES_DIR_NAME: &str = "profiles";

/// Maximum direct entries inspected in one profile directory.
///
/// A larger directory fails the strict scan closed instead of silently
/// checking only a prefix of the installation.
pub const MAX_PROFILE_SCAN_ENTRIES: usize = 10_000;

/// One existing named profile home.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileHome {
    /// Validated profile name (the directory entry name).
    pub name: String,
    /// Path to the profile home, unchanged from the directory entry.
    pub path: PathBuf,
}

impl ProfileHome {
    /// Return the profile name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the profile home path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// One profile entry whose symlink target does not exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DanglingProfileLink {
    /// Validated profile name (the directory entry name).
    pub name: String,
    /// Path to the dangling profile symlink itself.
    pub link: PathBuf,
    /// Raw symlink target as returned by `read_link`.
    pub target: PathBuf,
}

/// Descriptive alias for one dangling profile symlink.
pub type DanglingProfile = DanglingProfileLink;

impl DanglingProfileLink {
    /// Return the profile name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the dangling symlink path.
    #[must_use]
    pub fn link(&self) -> &Path {
        &self.link
    }

    /// Return the raw symlink target.
    #[must_use]
    pub fn target(&self) -> &Path {
        &self.target
    }

    /// Render the warning shown when a scan skips this entry.
    ///
    /// Both paths and the target are escaped before formatting so a crafted
    /// symlink target cannot inject terminal control sequences.
    #[must_use]
    pub fn warning(&self) -> String {
        let link = self.link.to_string_lossy();
        let target = self.target.to_string_lossy();
        format!(
            "Warning: Skipped profile {}: {} links to a folder that does not exist ({}). Reconnect its drive, or remove the link.",
            escape_terminal_text(&self.name),
            escape_terminal_text(link.as_ref()),
            escape_terminal_text(target.as_ref()),
        )
    }
}

/// Existing and dangling profile entries discovered in one scan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileScan {
    /// Existing named profile homes, sorted by profile name.
    pub homes: Vec<ProfileHome>,
    /// Dangling profile symlinks, sorted by profile name.
    pub dangling: Vec<DanglingProfileLink>,
}

impl ProfileScan {
    /// Return the warning text for every skipped dangling entry.
    #[must_use]
    pub fn warnings(&self) -> Vec<String> {
        self.dangling
            .iter()
            .map(DanglingProfileLink::warning)
            .collect()
    }

    /// Write every skipped-entry warning, ignoring writer failures.
    ///
    /// A warning is diagnostic only: an update or state check must never be
    /// aborted because its notice could not be written.
    pub fn emit_warnings(&self, writer: &mut dyn Write) {
        for link in &self.dangling {
            let _ = writeln!(writer, "{}", link.warning());
        }
    }

    /// Consume the scan and return `(name, path)` pairs for existing homes.
    #[must_use]
    pub fn into_homes(self) -> Vec<(String, PathBuf)> {
        self.homes
            .into_iter()
            .map(|home| (home.name, home.path))
            .collect()
    }

    /// Return existing profile homes.
    #[must_use]
    pub fn homes(&self) -> &[ProfileHome] {
        &self.homes
    }

    /// Return existing profile homes.
    #[must_use]
    pub fn profiles(&self) -> &[ProfileHome] {
        &self.homes
    }
}

/// Fail-closed profile-state compatibility report used by update preflights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileStateCompatReport {
    /// Whether the strict scan completed without an unreadable entry.
    pub compatible: bool,
    /// Existing profile homes when the scan completed.
    pub profiles: Vec<ProfileHome>,
    /// Dangling profile links skipped by the scan.
    pub dangling: Vec<DanglingProfileLink>,
    /// Failure detail when `compatible` is false.
    pub reason: Option<String>,
}

impl ProfileStateCompatReport {
    /// Return whether the strict profile scan completed.
    #[must_use]
    pub fn is_compatible(&self) -> bool {
        self.compatible
    }

    /// Return whether the strict profile scan completed.
    #[must_use]
    pub fn compatible(&self) -> bool {
        self.compatible
    }

    /// Return existing profile homes when the scan completed.
    #[must_use]
    pub fn profiles(&self) -> &[ProfileHome] {
        &self.profiles
    }

    /// Return dangling profile links skipped by the scan.
    #[must_use]
    pub fn dangling(&self) -> &[DanglingProfileLink] {
        &self.dangling
    }

    /// Return the failure detail when the scan did not complete.
    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Return the warning text for every skipped dangling entry.
    #[must_use]
    pub fn warnings(&self) -> Vec<String> {
        self.dangling
            .iter()
            .map(DanglingProfileLink::warning)
            .collect()
    }

    /// Write every skipped-entry warning, ignoring writer failures.
    pub fn emit_warnings(&self, writer: &mut dyn Write) {
        for link in &self.dangling {
            let _ = writeln!(writer, "{}", link.warning());
        }
    }
}

/// Strictly scan `<home_root>/profiles` for named profile homes.
///
/// A missing profiles directory is an empty inventory. A dangling profile
/// symlink is skipped and returned in [`ProfileScan::dangling`]; an unlistable
/// or dangling profiles directory, a symlink loop, an unreadable entry, and a
/// symlink to a non-directory target all fail closed.
pub fn scan_profile_homes(home_root: &Path) -> HermesResult<ProfileScan> {
    scan_profiles_dir(&home_root.join(PROFILES_DIR_NAME))
}

/// Best-effort variant of [`scan_profile_homes`] for snapshot callers.
///
/// Any strict-scan failure yields an empty inventory instead of an error;
/// dangling links are still skipped and reported by
/// [`dangling_profile_warnings`].
#[must_use]
pub fn scan_profile_homes_best_effort(home_root: &Path) -> ProfileScan {
    scan_profile_homes(home_root).unwrap_or_default()
}

/// Strictly scan one profiles directory for named profile homes.
///
/// See [`scan_profile_homes`] for the failure rules.
pub fn scan_profiles_dir(profiles_dir: &Path) -> HermesResult<ProfileScan> {
    let root_metadata = match fs::symlink_metadata(profiles_dir) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(ProfileScan::default());
        }
        Err(error) => return Err(scan_io_error("inspect profiles directory", &error)),
    };
    if root_metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "refusing symlink profiles directory".to_owned(),
        ));
    }
    if !root_metadata.is_dir() {
        return Err(HermesError::Validation(
            "profiles path is not a directory".to_owned(),
        ));
    }

    let entries = fs::read_dir(profiles_dir)
        .map_err(|error| scan_io_error("read profiles directory", &error))?;
    let mut scan = ProfileScan::default();
    for (index, entry_result) in entries.enumerate() {
        if index >= MAX_PROFILE_SCAN_ENTRIES {
            return Err(HermesError::Security(format!(
                "profile scan exceeds {MAX_PROFILE_SCAN_ENTRIES} entries"
            )));
        }
        let entry =
            entry_result.map_err(|error| scan_io_error("read profiles directory entry", &error))?;
        let file_name = entry.file_name();
        let Some(raw_name) = file_name.to_str() else {
            continue;
        };
        if raw_name == DEFAULT_PROFILE || validate_profile_name(raw_name).is_err() {
            continue;
        }
        let name = raw_name.to_owned();
        let path = entry.path();
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(scan_io_error(
                    &format!("inspect profile '{name}' entry"),
                    &error,
                ));
            }
        };
        if metadata.file_type().is_symlink() {
            match fs::metadata(&path) {
                Ok(target_metadata) => {
                    if !target_metadata.is_dir() {
                        return Err(HermesError::Validation(format!(
                            "profile '{name}' symlink target is not a directory"
                        )));
                    }
                    scan.homes.push(ProfileHome { name, path });
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    // A dead link holds no saved state. Record it only when
                    // its target can still be read for the warning; a link
                    // removed between the two calls is simply skipped.
                    if let Ok(target) = fs::read_link(&path) {
                        scan.dangling.push(DanglingProfileLink {
                            name,
                            link: path,
                            target,
                        });
                    }
                }
                Err(error) if is_symlink_loop(&error) => {
                    return Err(HermesError::Security(format!(
                        "profile '{name}' has a symlink loop"
                    )));
                }
                Err(error) => {
                    return Err(scan_io_error(
                        &format!("resolve profile '{name}' symlink"),
                        &error,
                    ));
                }
            }
        } else if metadata.is_dir() {
            scan.homes.push(ProfileHome { name, path });
        }
    }

    scan.homes.sort_by_key(|home| home.name.clone());
    scan.dangling.sort_by_key(|link| link.name.clone());
    Ok(scan)
}

/// Return every dangling named-profile symlink, ignoring all failures.
///
/// This warning-only pass mirrors [`scan_profile_homes`] but never returns an
/// error; a symlink loop or unreadable entry is left for the strict scan to
/// reject. A linked `default` entry is not a named profile and is ignored.
#[must_use]
pub fn dangling_profile_links(home_root: &Path) -> Vec<DanglingProfileLink> {
    dangling_profile_links_in_dir(&home_root.join(PROFILES_DIR_NAME))
}

/// Return every dangling named-profile symlink in one profiles directory.
///
/// Like [`dangling_profile_links`], this is warning-only and never errors.
#[must_use]
pub fn dangling_profile_links_in_dir(profiles_dir: &Path) -> Vec<DanglingProfileLink> {
    let Ok(root_metadata) = fs::symlink_metadata(profiles_dir) else {
        return Vec::new();
    };
    if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(profiles_dir) else {
        return Vec::new();
    };
    let mut links = Vec::new();
    for (index, entry_result) in entries.enumerate() {
        if index >= MAX_PROFILE_SCAN_ENTRIES {
            break;
        }
        let Ok(entry) = entry_result else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(raw_name) = file_name.to_str() else {
            continue;
        };
        if raw_name == DEFAULT_PROFILE || validate_profile_name(raw_name).is_err() {
            continue;
        }
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.file_type().is_symlink() {
            continue;
        }
        if let Err(error) = fs::metadata(&path)
            && error.kind() == io::ErrorKind::NotFound
            && let Ok(target) = fs::read_link(&path)
        {
            links.push(DanglingProfileLink {
                name: raw_name.to_owned(),
                link: path,
                target,
            });
        }
    }
    links.sort_by_key(|link| link.name.clone());
    links
}

/// Return the warning text for every dangling profile link.
#[must_use]
pub fn dangling_profile_warnings(home_root: &Path) -> Vec<String> {
    dangling_profile_links(home_root)
        .iter()
        .map(DanglingProfileLink::warning)
        .collect()
}

/// Write a warning for every dangling profile link.
///
/// Writer failures are ignored by design: a diagnostic warning must never
/// stop an update or state-compatibility check.
pub fn warn_dangling_profiles(home_root: &Path, writer: &mut dyn Write) {
    for link in dangling_profile_links(home_root) {
        let _ = writeln!(writer, "{}", link.warning());
    }
}

/// Run the fail-closed saved-state profile preflight for one Hermes root.
///
/// A successful scan is compatible even when it skipped dangling links; those
/// links are named through [`ProfileStateCompatReport::warnings`]. A symlink
/// loop, unreadable entry, or non-directory target instead returns
/// `compatible: false` with a reason.
#[must_use]
pub fn check_profile_state_compat(home_root: &Path) -> ProfileStateCompatReport {
    match scan_profile_homes(home_root) {
        Ok(scan) => ProfileStateCompatReport {
            compatible: true,
            profiles: scan.homes,
            dangling: scan.dangling,
            reason: None,
        },
        Err(error) => ProfileStateCompatReport {
            compatible: false,
            profiles: Vec::new(),
            dangling: dangling_profile_links(home_root),
            reason: Some(error.to_string()),
        },
    }
}

/// Descriptive alias for [`check_profile_state_compat`].
#[must_use]
pub fn check_state_compat_profiles(home_root: &Path) -> ProfileStateCompatReport {
    check_profile_state_compat(home_root)
}

/// Return every other profile home on the installation.
///
/// The invoking home's base root is inferred from
/// `<base>/profiles/<name>`; the default home is included when it is not the
/// invoking one. The invoking profile itself is excluded by canonical path.
/// Existing and dangling entries follow [`scan_profile_homes`] semantics.
pub fn scan_sibling_profile_homes(invoking_home: &Path) -> HermesResult<ProfileScan> {
    let base = hermes_base_root(invoking_home);
    let mut scan = scan_profile_homes(&base)?;
    let invoking_identity = path_identity(invoking_home);
    let base_identity = path_identity(&base);
    let mut homes = Vec::with_capacity(scan.homes.len().saturating_add(1));
    let mut seen = BTreeSet::new();
    if base_identity != invoking_identity
        && fs::metadata(&base).is_ok_and(|metadata| metadata.is_dir())
    {
        seen.insert(base_identity);
        homes.push(ProfileHome {
            name: DEFAULT_PROFILE.to_owned(),
            path: base,
        });
    }
    for home in scan.homes {
        let identity = path_identity(&home.path);
        if identity == invoking_identity || !seen.insert(identity) {
            continue;
        }
        homes.push(home);
    }
    scan.homes = homes;
    Ok(scan)
}

/// Return `(name, path)` for every other existing profile home.
///
/// This is the direct tuple form of [`scan_sibling_profile_homes`].
pub fn sibling_profile_homes(invoking_home: &Path) -> HermesResult<Vec<(String, PathBuf)>> {
    scan_sibling_profile_homes(invoking_home).map(ProfileScan::into_homes)
}

/// Best-effort variant of [`sibling_profile_homes`] for snapshot callers.
///
/// A strict-scan failure yields an empty inventory instead of an error.
#[must_use]
pub fn sibling_profile_homes_best_effort(invoking_home: &Path) -> Vec<(String, PathBuf)> {
    sibling_profile_homes(invoking_home).unwrap_or_default()
}

/// Name of the YAML file containing user-facing profile metadata.
pub const PROFILE_METADATA_FILE_NAME: &str = "profile.yaml";

const MAX_PROFILE_METADATA_BYTES: u64 = 1024 * 1024;

/// Result of writing a user-authored profile description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileDescriptionChange {
    /// A non-blank description was stored.
    Updated,
    /// An empty or whitespace-only description cleared the visible value.
    Cleared,
}

/// Read the stored description from a profile's metadata file.
///
/// Missing metadata or a missing description reads as an empty string.
pub fn read_profile_description(profile_home: &Path) -> HermesResult<String> {
    let metadata = read_profile_metadata(profile_home)?;
    match metadata.get(serde_yaml_ng::Value::String("description".to_owned())) {
        None | Some(serde_yaml_ng::Value::Null) => Ok(String::new()),
        Some(serde_yaml_ng::Value::String(description)) => Ok(description.trim().to_owned()),
        Some(_) => Err(HermesError::Config(
            "profile description must be a string".to_owned(),
        )),
    }
}

/// Store a user-authored description and mark it as not automatically generated.
///
/// Surrounding whitespace is removed. Empty and whitespace-only text is a real
/// write that removes the description key. Unrelated metadata is preserved.
pub fn write_profile_description(
    profile_home: &Path,
    description: &str,
) -> HermesResult<ProfileDescriptionChange> {
    let path = profile_home.join(PROFILE_METADATA_FILE_NAME);
    let mut metadata = read_profile_metadata(profile_home)?;
    let description = description.trim();
    let description_key = serde_yaml_ng::Value::String("description".to_owned());
    if description.is_empty() {
        metadata.remove(description_key);
    } else {
        metadata.insert(
            description_key,
            serde_yaml_ng::Value::String(description.to_owned()),
        );
    }
    metadata.insert(
        serde_yaml_ng::Value::String("description_auto".to_owned()),
        serde_yaml_ng::Value::Bool(false),
    );
    let serialized = serde_yaml_ng::to_string(&metadata)?;
    if serialized.len() as u64 > MAX_PROFILE_METADATA_BYTES {
        return Err(HermesError::Validation(
            "profile metadata exceeds the size limit".to_owned(),
        ));
    }
    let temporary = path.with_extension(format!("yaml.tmp.{}", uuid::Uuid::new_v4()));
    crate::paths::write_private_new(&temporary, serialized.as_bytes())?;
    let mut guard = crate::paths::TempFileGuard::new(&temporary);
    fs::rename(&temporary, &path)?;
    crate::paths::sync_parent_directory_best_effort(&path);
    guard.disarm();
    if description.is_empty() {
        Ok(ProfileDescriptionChange::Cleared)
    } else {
        Ok(ProfileDescriptionChange::Updated)
    }
}

fn read_profile_metadata(profile_home: &Path) -> HermesResult<serde_yaml_ng::Mapping> {
    let path = profile_home.join(PROFILE_METADATA_FILE_NAME);
    let Some((file, metadata)) =
        crate::paths::open_regular_nofollow(&path, "profile metadata", false)?
    else {
        return Ok(serde_yaml_ng::Mapping::new());
    };
    if metadata.len() > MAX_PROFILE_METADATA_BYTES {
        return Err(HermesError::Validation(
            "profile metadata exceeds the size limit".to_owned(),
        ));
    }
    let mut serialized = String::new();
    file.take(MAX_PROFILE_METADATA_BYTES.saturating_add(1))
        .read_to_string(&mut serialized)?;
    if serialized.len() as u64 > MAX_PROFILE_METADATA_BYTES {
        return Err(HermesError::Validation(
            "profile metadata exceeds the size limit".to_owned(),
        ));
    }
    crate::yaml::reject_yaml_aliases(&serialized)?;
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(&serialized)?;
    match value {
        serde_yaml_ng::Value::Null => Ok(serde_yaml_ng::Mapping::new()),
        serde_yaml_ng::Value::Mapping(mapping) => Ok(mapping),
        _ => Err(HermesError::Config(
            "profile metadata must be a YAML mapping".to_owned(),
        )),
    }
}

/// Escape backslashes, ANSI escape characters, and control or invisible
/// formatting characters so untrusted text stays on one terminal line.
///
/// The returned string never contains an ASCII or Unicode control character,
/// a line or paragraph separator, or a bidirectional formatting character.
#[must_use]
pub fn escape_terminal_text(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if is_unsafe_terminal_character(character) => {
                output.extend(character.escape_unicode());
            }
            character => output.push(character),
        }
    }
    output
}

fn is_unsafe_terminal_character(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{00ad}'
                | '\u{034f}'
                | '\u{061c}'
                | '\u{180e}'
                | '\u{200b}'..='\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{feff}'
                | '\u{e0000}'..='\u{e007f}'
        )
}

fn is_symlink_loop(error: &io::Error) -> bool {
    #[cfg(target_os = "linux")]
    const ELOOP: i32 = 40;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    const ELOOP: i32 = 62;
    #[cfg(unix)]
    {
        error.raw_os_error() == Some(ELOOP)
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

fn scan_io_error(context: &str, error: &io::Error) -> HermesError {
    HermesError::Io(io::Error::new(error.kind(), context.to_owned()))
}

fn path_identity(path: &Path) -> PathBuf {
    match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(_) => path.to_path_buf(),
    }
}

fn hermes_base_root(invoking_home: &Path) -> PathBuf {
    let Some(parent) = invoking_home.parent() else {
        return invoking_home.to_path_buf();
    };
    if parent.file_name() == Some(OsStr::new(PROFILES_DIR_NAME))
        && let Some(base) = parent.parent()
    {
        return base.to_path_buf();
    }
    invoking_home.to_path_buf()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn warning_escapes_ansi_and_control_characters() {
        let link = DanglingProfileLink {
            name: "ghost".to_owned(),
            link: PathBuf::from("/synthetic/profiles/ghost"),
            target: PathBuf::from("missing-\u{1b}[31m-red\u{202e}\u{0085}\r\n\t\u{200b}-target"),
        };

        let warning = link.warning();

        assert!(warning.contains("Skipped profile ghost"), "{warning}");
        assert!(warning.contains("missing-"), "{warning}");
        assert!(warning.contains("\\u{1b}"), "{warning}");
        assert!(warning.contains("\\r"), "{warning}");
        assert!(warning.contains("\\n"), "{warning}");
        assert!(warning.contains("\\t"), "{warning}");
        assert!(warning.contains("\\u{202e}"), "{warning}");
        assert!(warning.contains("\\u{85}"), "{warning}");
        assert!(warning.contains("\\u{200b}"), "{warning}");
        for forbidden in [
            '\u{1b}', '\r', '\n', '\t', '\u{202e}', '\u{0085}', '\u{200b}',
        ] {
            assert!(
                !warning.contains(forbidden),
                "warning retained U+{:04X}: {warning}",
                u32::from(forbidden)
            );
        }
        assert!(
            warning.chars().all(|character| !character.is_control()),
            "{warning}"
        );
    }

    #[test]
    fn escape_terminal_text_escapes_backslashes_and_bidi_controls() {
        assert_eq!(escape_terminal_text("plain café 北"), "plain café 北");
        assert_eq!(
            escape_terminal_text("a\\b\n\r\t\u{1b}\u{202e}"),
            "a\\\\b\\n\\r\\t\\u{1b}\\u{202e}"
        );
    }

    #[test]
    fn missing_profiles_directory_is_an_empty_compatible_scan() {
        let directory = tempfile::tempdir().unwrap();

        let scan = scan_profile_homes(directory.path()).unwrap();
        assert_eq!(scan, ProfileScan::default());
        let report = check_profile_state_compat(directory.path());
        assert!(report.compatible);
        assert_eq!(report.reason, None);
        assert_eq!(report.profiles.len(), 0);
        assert_eq!(report.dangling.len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn dangling_profile_symlink_is_skipped_and_warned() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(profiles.join("notes")).unwrap();
        let target = directory
            .path()
            .join("missing-\u{1b}[31m-drive\u{202e}\r\n\t-folder");
        symlink(&target, profiles.join("ghost")).unwrap();

        let scan = scan_profile_homes(directory.path()).unwrap();
        assert_eq!(scan.homes.len(), 1);
        assert_eq!(scan.homes[0].name, "notes");
        assert_eq!(scan.dangling.len(), 1);
        assert_eq!(scan.dangling[0].name, "ghost");
        assert_eq!(scan.dangling[0].target, target);

        let warnings = scan.warnings();
        assert_eq!(warnings.len(), 1);
        let warning = &warnings[0];
        assert!(warning.contains("Skipped profile ghost"), "{warning}");
        assert!(warning.contains("links to a folder that does not exist"));
        assert!(!warning.contains('\u{1b}'), "{warning}");
        assert!(!warning.contains('\r'), "{warning}");
        assert!(!warning.contains('\n'), "{warning}");
        assert!(!warning.contains('\t'), "{warning}");
        assert!(!warning.contains('\u{202e}'), "{warning}");

        let report = check_profile_state_compat(directory.path());
        assert!(report.compatible);
        assert_eq!(report.profiles.len(), 1);
        assert_eq!(report.dangling.len(), 1);
        assert_eq!(report.warnings(), warnings);

        let mut observed = Vec::new();
        warn_dangling_profiles(directory.path(), &mut observed);
        let observed = String::from_utf8(observed).unwrap();
        assert!(observed.contains("Skipped profile ghost"), "{observed}");
        assert!(!observed.contains('\u{1b}'), "{observed}");
        assert!(!observed.contains('\r'), "{observed}");
        assert!(!observed.contains('\t'), "{observed}");
    }

    #[cfg(unix)]
    #[test]
    fn existing_profile_symlink_to_directory_is_included() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(&profiles).unwrap();
        let target = directory.path().join("real-profile");
        std::fs::create_dir_all(&target).unwrap();
        let link = profiles.join("workspace");
        symlink(&target, &link).unwrap();

        let scan = scan_profile_homes(directory.path()).unwrap();
        assert_eq!(
            scan.homes,
            vec![ProfileHome {
                name: "workspace".to_owned(),
                path: link,
            }]
        );
        assert_eq!(scan.dangling.len(), 0);
        assert!(check_profile_state_compat(directory.path()).compatible);
    }

    #[cfg(unix)]
    #[test]
    fn dangling_default_entry_is_never_reported_as_a_profile() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(&profiles).unwrap();
        symlink(
            directory.path().join("missing-default"),
            profiles.join("default"),
        )
        .unwrap();

        let scan = scan_profile_homes(directory.path()).unwrap();
        assert_eq!(scan.homes.len(), 0);
        assert_eq!(scan.dangling.len(), 0);
        assert_eq!(dangling_profile_warnings(directory.path()).len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_loop_fails_closed() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(&profiles).unwrap();
        let loop_path = profiles.join("loop");
        symlink(&loop_path, &loop_path).unwrap();

        let error = scan_profile_homes(directory.path()).unwrap_err();
        assert!(error.to_string().contains("symlink loop"), "{error}");
        let report = check_profile_state_compat(directory.path());
        assert!(!report.compatible);
        assert!(
            report
                .reason
                .as_deref()
                .is_some_and(|reason| reason.contains("symlink loop")),
            "{report:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_non_directory_fails_closed() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(&profiles).unwrap();
        let target = directory.path().join("not-a-profile-directory.txt");
        std::fs::write(&target, "synthetic\n").unwrap();
        symlink(&target, profiles.join("file-profile")).unwrap();

        let error = scan_profile_homes(directory.path()).unwrap_err();
        assert!(error.to_string().contains("is not a directory"), "{error}");
        let report = check_profile_state_compat(directory.path());
        assert!(!report.compatible);
        assert!(
            report
                .reason
                .as_deref()
                .is_some_and(|reason| reason.contains("is not a directory")),
            "{report:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn dangling_profiles_root_fails_closed() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        symlink(
            directory.path().join("missing-profiles-root"),
            directory.path().join(PROFILES_DIR_NAME),
        )
        .unwrap();

        let error = scan_profile_homes(directory.path()).unwrap_err();
        assert!(
            error.to_string().contains("symlink profiles directory"),
            "{error}"
        );
        let report = check_profile_state_compat(directory.path());
        assert!(!report.compatible);
        assert_eq!(report.dangling.len(), 0);
    }

    #[test]
    fn non_directory_profiles_root_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join(PROFILES_DIR_NAME), "synthetic\n").unwrap();

        let error = scan_profile_homes(directory.path()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("profiles path is not a directory"),
            "{error}"
        );
        let report = check_profile_state_compat(directory.path());
        assert!(!report.compatible);
        assert_eq!(
            scan_profile_homes_best_effort(directory.path()),
            ProfileScan::default()
        );
        assert_eq!(sibling_profile_homes_best_effort(directory.path()).len(), 0);
    }

    #[test]
    fn ordinary_non_directory_entries_are_ignored() {
        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(&profiles).unwrap();
        std::fs::write(profiles.join("plain-file"), "synthetic\n").unwrap();

        let scan = scan_profile_homes(directory.path()).unwrap();
        assert_eq!(scan.homes.len(), 0);
        assert_eq!(scan.dangling.len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn sibling_scan_excludes_invoking_and_lists_default() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(profiles.join("notes")).unwrap();
        std::fs::create_dir_all(profiles.join("work")).unwrap();
        symlink(
            directory.path().join("missing-archive"),
            profiles.join("archive"),
        )
        .unwrap();

        let invoking = profiles.join("work");
        let homes = sibling_profile_homes(&invoking).unwrap();
        assert_eq!(
            homes,
            vec![
                ("default".to_owned(), directory.path().to_path_buf()),
                ("notes".to_owned(), profiles.join("notes")),
            ]
        );

        let scan = scan_sibling_profile_homes(&invoking).unwrap();
        assert_eq!(scan.dangling.len(), 1);
        assert_eq!(scan.dangling[0].name, "archive");
    }

    #[test]
    fn explicit_empty_and_whitespace_descriptions_clear_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let profile = directory.path();
        std::fs::write(
            profile.join(PROFILE_METADATA_FILE_NAME),
            "name: bot\ndescription: keep me\ndescription_auto: true\ncustom: retained\n",
        )
        .unwrap();

        for cleared in ["", " \t "] {
            let change = write_profile_description(profile, cleared).unwrap();
            assert_eq!(change, ProfileDescriptionChange::Cleared);
            assert_eq!(read_profile_description(profile).unwrap(), "");
            let metadata = read_profile_metadata(profile).unwrap();
            assert!(!metadata.contains_key(serde_yaml_ng::Value::String("description".to_owned())));
            assert_eq!(
                metadata.get(serde_yaml_ng::Value::String("custom".to_owned())),
                Some(&serde_yaml_ng::Value::String("retained".to_owned()))
            );
            assert_eq!(
                metadata.get(serde_yaml_ng::Value::String("description_auto".to_owned())),
                Some(&serde_yaml_ng::Value::Bool(false))
            );
        }

        std::fs::write(
            profile.join(PROFILE_METADATA_FILE_NAME),
            "description: ' \t '\n",
        )
        .unwrap();
        assert_eq!(read_profile_description(profile).unwrap(), "");
    }

    #[test]
    fn a_nonempty_description_is_written_without_dropping_other_metadata() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join(PROFILE_METADATA_FILE_NAME),
            "name: bot\ncustom: retained\n",
        )
        .unwrap();

        let change =
            write_profile_description(directory.path(), "  runs the kanban lane\t").unwrap();

        assert_eq!(change, ProfileDescriptionChange::Updated);
        assert_eq!(
            read_profile_description(directory.path()).unwrap(),
            "runs the kanban lane"
        );
        let serialized =
            std::fs::read_to_string(directory.path().join(PROFILE_METADATA_FILE_NAME)).unwrap();
        assert!(serialized.contains("custom: retained"));
        assert!(serialized.contains("description_auto: false"));
    }

    #[cfg(unix)]
    #[test]
    fn warning_writer_failure_never_aborts() {
        use std::io::{self, Write};
        use std::os::unix::fs::symlink;

        struct FailingWriter;

        impl Write for FailingWriter {
            fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("synthetic writer failure"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let profiles = directory.path().join(PROFILES_DIR_NAME);
        std::fs::create_dir_all(&profiles).unwrap();
        symlink(
            directory.path().join("missing-target"),
            profiles.join("ghost"),
        )
        .unwrap();

        let mut writer = FailingWriter;
        warn_dangling_profiles(directory.path(), &mut writer);
        let report = check_profile_state_compat(directory.path());
        assert!(report.compatible);
        assert_eq!(report.dangling.len(), 1);
    }
}
