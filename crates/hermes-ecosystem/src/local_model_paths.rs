//! Local model library: a model added by path keeps the dashboard's file limits.
//!
//! Port of upstream #174399 (`dba2780e7cc`, `70bfcfedf9e`, `2663c5077c0`, `21806be5195`).
//!
//! "Add model file" hardlinks the picked GGUF into the model library, or copies it where no link
//! can be made. The dashboard's file routes judge a path by where it resolves, so a file they
//! refuse in place (outside a locked files root, or a link to a credential store) would be served
//! once it had an entry of its own in the library. Such a file now gets a symbolic link, which the
//! file routes resolve and keep refusing, while the engine loads the model through it. Where a
//! symbolic link cannot be made the request fails with the reason instead of copying the file.
//!
//! Two adds of one model at once both succeed: the second finds the first one's entry instead of
//! copying the file onto itself. A stale link whose original was removed is replaced rather than
//! written through. A folder that holds a link leaving the locked root still lists its other
//! entries; the escaping link is left out and refused on its own path.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use hermes_security::{FileIdentity, file_identity};

#[cfg(unix)]
use crate::support::unix_nofollow_nonblock_flags;

/// Suffix of a model file the library accepts.
pub const GGUF_SUFFIX: &str = ".gguf";
/// Largest model file that may be added by path; no known GGUF is larger.
pub const DEFAULT_MAX_MODEL_BYTES: u64 = 1 << 40;

const PICK_GGUF_MESSAGE: &str = "Pick a .gguf model file";
const SENSITIVE_FILE_NAMES: [&str; 11] = [
    "auth.json",
    "auth.lock",
    "credentials",
    "config.yaml",
    ".netrc",
    ".npmrc",
    ".git-credentials",
    "vault.key",
    "vault.json.enc",
    ".anthropic_oauth.json",
    "google_token.json",
];
const SENSITIVE_DIR_NAMES: [&str; 6] = [".ssh", ".aws", ".gnupg", ".kube", "mcp-tokens", ".docker"];

/// The dashboard's file-route limits, which a model added by path must not widen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilesPolicy {
    /// Locked files root; `None` when the dashboard serves files from anywhere.
    pub locked_root: Option<PathBuf>,
    /// Resolved credential stores (for example `~/.ssh`) that the dashboard never serves.
    pub credential_stores: Vec<PathBuf>,
    /// Largest model file that may be added by path.
    pub max_model_bytes: u64,
}

impl Default for FilesPolicy {
    fn default() -> Self {
        Self {
            locked_root: None,
            credential_stores: Vec::new(),
            max_model_bytes: DEFAULT_MAX_MODEL_BYTES,
        }
    }
}

/// What the file routes say about a path, judged by where it resolves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileRouteVerdict {
    /// The dashboard would serve this file.
    Served {
        /// The path with every link resolved.
        real: PathBuf,
    },
    /// The file resolves outside the locked files root.
    OutsideLockedRoot {
        /// The path with every link resolved.
        real: PathBuf,
    },
    /// The file is, or resolves into, a credential store.
    Sensitive {
        /// The path with every link resolved.
        real: PathBuf,
    },
}

impl FileRouteVerdict {
    /// The path with every link resolved.
    #[must_use]
    pub fn real_path(&self) -> &Path {
        match self {
            Self::Served { real } | Self::OutsideLockedRoot { real } | Self::Sensitive { real } => {
                real
            }
        }
    }

    /// Whether the file routes refuse to serve this path.
    #[must_use]
    pub const fn is_refused(&self) -> bool {
        !matches!(self, Self::Served { .. })
    }
}

impl FilesPolicy {
    /// A policy that only serves files resolving under `root`.
    #[must_use]
    pub fn with_locked_root(root: impl Into<PathBuf>) -> Self {
        Self {
            locked_root: Some(root.into()),
            ..Self::default()
        }
    }

    /// Judge `path` by where it resolves, exactly as the file routes do.
    ///
    /// A path that cannot be resolved is an error: the routes never clear a file they cannot
    /// resolve.
    pub fn judge(&self, path: &Path) -> HermesResult<FileRouteVerdict> {
        let real = resolve(path)?;
        let stores = self.resolved_stores();
        if is_sensitive_path(&real, &stores) {
            return Ok(FileRouteVerdict::Sensitive { real });
        }
        if self.resolves_outside_root(&real)? {
            return Ok(FileRouteVerdict::OutsideLockedRoot { real });
        }
        Ok(FileRouteVerdict::Served { real })
    }

    /// Whether the file routes refuse a path that already resolved to `real`.
    fn refuses_resolved(&self, real: &Path) -> io::Result<bool> {
        if is_sensitive_path(real, &self.resolved_stores()) {
            return Ok(true);
        }
        self.resolves_outside_root(real)
    }

    fn resolves_outside_root(&self, real: &Path) -> io::Result<bool> {
        match &self.locked_root {
            None => Ok(false),
            Some(root) => Ok(!real.starts_with(&resolve(root)?)),
        }
    }

    fn resolved_stores(&self) -> Vec<PathBuf> {
        self.credential_stores
            .iter()
            .filter_map(|store| fs::canonicalize(store).ok())
            .collect()
    }
}

/// Filesystem operations that attach a model to the library.
///
/// The defaults are the platform's; a caller may supply its own to run without hard links or
/// symbolic links, as a cross-volume or unprivileged filesystem does.
#[derive(Debug, Clone, Copy)]
pub struct LinkOps {
    /// Creates a hard link from `source` at `entry`.
    pub hard_link: fn(source: &Path, entry: &Path) -> io::Result<()>,
    /// Creates a symbolic link named `link` that points at `target`.
    pub symlink: fn(target: &Path, link: &Path) -> io::Result<()>,
}

impl Default for LinkOps {
    fn default() -> Self {
        Self {
            hard_link: |source, entry| fs::hard_link(source, entry),
            symlink: platform_symlink,
        }
    }
}

#[cfg(unix)]
fn platform_symlink(target: &Path, link: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(windows)]
fn platform_symlink(target: &Path, link: &Path) -> io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

#[cfg(not(any(unix, windows)))]
fn platform_symlink(_target: &Path, _link: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "symbolic links are not supported on this platform",
    ))
}

/// How a model was attached to the library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibraryEntryKind {
    /// A hard link: instant, no extra disk.
    HardLink,
    /// A symbolic link to a file the dashboard's file routes refuse.
    SymbolicLink,
    /// A copy, where no link can be made.
    Copy,
}

/// A model the library holds after [`add_model_by_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedModel {
    /// Model id: the file name without its suffix.
    pub model_id: String,
    /// Path of the library entry.
    pub entry: PathBuf,
    /// How the model was attached; `None` when an entry was already present.
    pub kind: Option<LibraryEntryKind>,
}

impl AddedModel {
    /// Whether the library already held this model and nothing was attached.
    #[must_use]
    pub const fn already_present(&self) -> bool {
        self.kind.is_none()
    }
}

enum Attached {
    Fresh(LibraryEntryKind),
    Present,
}

impl Attached {
    fn kind(self) -> Option<LibraryEntryKind> {
        match self {
            Self::Fresh(kind) => Some(kind),
            Self::Present => None,
        }
    }
}

/// Adds the GGUF at `source` to the library below `library_dir`, keeping the file limits.
///
/// The entry is named after the file, so it stays inside the library. A file the file routes
/// serve is hardlinked, else symlinked across volumes, else copied. A file they refuse gets only a
/// symbolic link to where it resolves, so the routes keep refusing the entry while the engine
/// loads the model through it; when that link cannot be made the add fails with the reason and
/// never copies the file. A second add of the same file finds the first one's entry.
pub fn add_model_by_path(
    source: &Path,
    library_dir: &Path,
    policy: &FilesPolicy,
) -> HermesResult<AddedModel> {
    add_model_by_path_with(source, library_dir, policy, &LinkOps::default())
}

/// [`add_model_by_path`] with explicit filesystem operations.
pub fn add_model_by_path_with(
    source: &Path,
    library_dir: &Path,
    policy: &FilesPolicy,
    ops: &LinkOps,
) -> HermesResult<AddedModel> {
    let file_name = model_file_name(source)?;
    ensure_model_source(source)?;
    let verdict = policy.judge(source)?;
    let validated_path = verdict.real_path().to_path_buf();
    let (mut source_file, source_identity) =
        open_validated_source(&validated_path, file_name, policy)?;
    let entry = library_dir.join(file_name);
    let model_id = model_id_from(file_name);
    if entry.exists() {
        return Ok(AddedModel {
            model_id,
            entry,
            kind: None,
        });
    }
    remove_stale_link(&entry)?;
    fs::create_dir_all(library_dir)?;
    let context = AttachContext {
        validated_path: &validated_path,
        entry: &entry,
        file_name,
        policy,
        verdict: &verdict,
        source_identity,
    };
    let kind = match &verdict {
        FileRouteVerdict::Served { .. } => attach_served(&context, &mut source_file, ops)?,
        refused => attach_refused(&context, refused.real_path(), ops)?,
    };
    Ok(AddedModel {
        model_id,
        entry,
        kind,
    })
}

fn model_file_name(source: &Path) -> HermesResult<&str> {
    let name = source
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or_default();
    if name.len() > GGUF_SUFFIX.len() && name.to_ascii_lowercase().ends_with(GGUF_SUFFIX) {
        Ok(name)
    } else {
        Err(HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()))
    }
}

fn ensure_model_source(source: &Path) -> HermesResult<()> {
    let metadata =
        fs::metadata(source).map_err(|_| HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()))?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()));
    }
    Ok(())
}

fn open_validated_source(
    path: &Path,
    file_name: &str,
    policy: &FilesPolicy,
) -> HermesResult<(File, FileIdentity)> {
    let link_metadata = fs::symlink_metadata(path)
        .map_err(|_| HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()))?;
    if link_metadata.file_type().is_symlink() || !link_metadata.is_file() {
        return Err(HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()));
    }
    let file = open_readonly_nofollow(path)
        .map_err(|_| HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()))?;
    let metadata = file
        .metadata()
        .map_err(|_| HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()))?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(PICK_GGUF_MESSAGE.to_owned()));
    }
    if metadata.len() > policy.max_model_bytes {
        return Err(HermesError::Validation(format!(
            "Could not add {file_name}: the model is larger than the {}-byte limit \
             for a model added by path",
            policy.max_model_bytes
        )));
    }
    let identity = file_identity(&file).map_err(|error| {
        HermesError::Validation(format!(
            "Could not add {file_name}: cannot identify the model file ({error})"
        ))
    })?;
    Ok((file, identity))
}

fn open_readonly_nofollow(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(unix_nofollow_nonblock_flags());
    }
    options.open(path)
}

fn model_id_from(file_name: &str) -> String {
    let suffix_len = GGUF_SUFFIX.len();
    if file_name.len() > suffix_len {
        let split = file_name.len() - suffix_len;
        if file_name
            .get(split..)
            .is_some_and(|suffix| suffix.eq_ignore_ascii_case(GGUF_SUFFIX))
            && let Some(stem) = file_name.get(..split)
        {
            return stem.to_owned();
        }
    }
    file_name.to_owned()
}

struct AttachContext<'a> {
    validated_path: &'a Path,
    entry: &'a Path,
    file_name: &'a str,
    policy: &'a FilesPolicy,
    verdict: &'a FileRouteVerdict,
    source_identity: FileIdentity,
}

fn attach_served(
    context: &AttachContext<'_>,
    source_file: &mut File,
    ops: &LinkOps,
) -> HermesResult<Option<LibraryEntryKind>> {
    match attach_attempt(
        (ops.hard_link)(context.validated_path, context.entry),
        LibraryEntryKind::HardLink,
    ) {
        Ok(Attached::Fresh(kind)) => {
            verify_fresh_attachment(context, kind)?;
            return Ok(Some(kind));
        }
        Ok(Attached::Present) => return Ok(None),
        Err(_) => {}
    }
    match attach_attempt(
        (ops.symlink)(context.validated_path, context.entry),
        LibraryEntryKind::SymbolicLink,
    ) {
        Ok(Attached::Fresh(kind)) => {
            verify_fresh_attachment(context, kind)?;
            return Ok(Some(kind));
        }
        Ok(Attached::Present) => return Ok(None),
        Err(_) => {}
    }
    let attached = copy_file(source_file, context.entry, context.policy.max_model_bytes)?;
    match attached {
        Some(kind) => {
            verify_fresh_attachment(context, kind)?;
            Ok(Some(kind))
        }
        None => Ok(None),
    }
}

fn attach_refused(
    context: &AttachContext<'_>,
    real: &Path,
    ops: &LinkOps,
) -> HermesResult<Option<LibraryEntryKind>> {
    match attach_attempt(
        (ops.symlink)(real, context.entry),
        LibraryEntryKind::SymbolicLink,
    ) {
        Ok(Attached::Fresh(kind)) => {
            verify_fresh_attachment(context, kind)?;
            Ok(Some(kind))
        }
        Ok(Attached::Present) => Ok(None),
        Err(error) => Err(HermesError::Validation(format!(
            "Could not add {}: the dashboard's file limits allow only a symbolic link \
             to it, and creating one failed ({error})",
            context.file_name
        ))),
    }
}

fn verify_fresh_attachment(
    context: &AttachContext<'_>,
    kind: LibraryEntryKind,
) -> HermesResult<()> {
    if let Err(error) = verify_attached_entry(context, kind) {
        let _ = fs::remove_file(context.entry);
        return Err(HermesError::Security(format!(
            "Could not add {}: the attached model entry failed identity or policy verification \
             ({error})",
            context.file_name
        )));
    }
    Ok(())
}

fn verify_attached_entry(context: &AttachContext<'_>, kind: LibraryEntryKind) -> io::Result<()> {
    let link_metadata = fs::symlink_metadata(context.entry)?;
    match kind {
        LibraryEntryKind::HardLink => {
            if link_metadata.file_type().is_symlink() || !link_metadata.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "hard-link entry is not a regular file",
                ));
            }
            let entry_file = open_readonly_nofollow(context.entry)?;
            let entry_metadata = entry_file.metadata()?;
            if !entry_metadata.is_file() || entry_metadata.len() > context.policy.max_model_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "hard-link entry is not a bounded regular file",
                ));
            }
            if file_identity(&entry_file).map_err(io::Error::other)? != context.source_identity {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "hard-link entry identity does not match the validated source",
                ));
            }
        }
        LibraryEntryKind::SymbolicLink => {
            if !link_metadata.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "symbolic-link entry is not a link",
                ));
            }
            let entry_file = File::open(context.entry)?;
            let entry_metadata = entry_file.metadata()?;
            if !entry_metadata.is_file() || entry_metadata.len() > context.policy.max_model_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "symbolic-link target is not a bounded regular file",
                ));
            }
            if file_identity(&entry_file).map_err(io::Error::other)? != context.source_identity {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "symbolic-link target identity does not match the validated source",
                ));
            }
        }
        LibraryEntryKind::Copy => {
            if link_metadata.file_type().is_symlink() || !link_metadata.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "copied entry is not a regular file",
                ));
            }
            let entry_file = open_readonly_nofollow(context.entry)?;
            let entry_metadata = entry_file.metadata()?;
            if !entry_metadata.is_file() || entry_metadata.len() > context.policy.max_model_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "copied entry is not a bounded regular file",
                ));
            }
        }
    }
    let judged = context
        .policy
        .judge(context.entry)
        .map_err(|error| io::Error::other(error.to_string()))?;
    match context.verdict {
        FileRouteVerdict::Served { .. } => {
            if matches!(judged, FileRouteVerdict::Sensitive { .. }) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "attached entry resolves into a credential store",
                ));
            }
        }
        FileRouteVerdict::Sensitive { .. } | FileRouteVerdict::OutsideLockedRoot { .. } => {
            if !judged.is_refused() || judged.real_path() != context.validated_path {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "refused entry lost its refusal",
                ));
            }
        }
    }
    Ok(())
}

/// Folds one attach attempt: a fresh entry, or the entry a concurrent add created. The error is
/// the reason this way of attaching is unavailable.
fn attach_attempt(attempt: io::Result<()>, kind: LibraryEntryKind) -> Result<Attached, io::Error> {
    match attempt {
        Ok(()) => Ok(Attached::Fresh(kind)),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(Attached::Present),
        Err(error) => Err(error),
    }
}

fn copy_file(
    source: &mut File,
    entry: &Path,
    max_bytes: u64,
) -> io::Result<Option<LibraryEntryKind>> {
    let mut writer = match OpenOptions::new().write(true).create_new(true).open(entry) {
        Ok(writer) => writer,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Ok(None),
        Err(error) => return Err(error),
    };
    // One byte past the bound tells an oversized source apart without reading it whole.
    let mut reader = Read::take(&mut *source, max_bytes.saturating_add(1));
    let written = io::copy(&mut reader, &mut writer);
    match written {
        Ok(bytes) if bytes <= max_bytes => Ok(Some(LibraryEntryKind::Copy)),
        Ok(_) => {
            drop(writer);
            let _ = fs::remove_file(entry);
            Err(io::Error::other(
                "the model grew past the size limit while copying",
            ))
        }
        Err(error) => {
            drop(writer);
            let _ = fs::remove_file(entry);
            Err(error)
        }
    }
}

/// Removes a dangling link left by a removed model: a copy would otherwise be written to where
/// the link points, and a new link would fail with "file exists".
fn remove_stale_link(entry: &Path) -> io::Result<()> {
    match fs::symlink_metadata(entry) {
        Ok(metadata) if metadata.file_type().is_symlink() && !entry.exists() => {
            fs::remove_file(entry)
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// One entry of a library folder listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryEntry {
    /// Entry name.
    pub name: String,
    /// Whether the entry is a directory.
    pub is_directory: bool,
    /// File size in bytes; `None` for a directory or a link whose target is missing.
    pub size: Option<u64>,
    /// Whether the entry is a link whose target is missing.
    pub broken_link: bool,
}

/// A folder listing that stays whole even when an entry escapes the locked root.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LibraryListing {
    /// Entries the file routes describe.
    pub entries: Vec<LibraryEntry>,
    /// Names left out: each resolves outside the locked root (or cannot be resolved), and the
    /// file routes refuse it on its own path.
    pub refused: Vec<String>,
}

enum Description {
    Listed(LibraryEntry),
    Refused,
    Vanished,
}

/// Lists `folder` for the dashboard without following a link out of the locked root.
///
/// One entry that escapes the root, or that cannot be resolved, is left out and reported in
/// [`LibraryListing::refused`] instead of failing the whole listing; a file that vanished between
/// the listing and the description is skipped silently. Entries are sorted by name.
pub fn list_library(folder: &Path, policy: &FilesPolicy) -> HermesResult<LibraryListing> {
    let mut children: Vec<PathBuf> = fs::read_dir(folder)?
        .map(|entry| entry.map(std::fs::DirEntry::path))
        .collect::<io::Result<Vec<_>>>()?;
    children.sort();
    let mut listing = LibraryListing::default();
    for child in children {
        let name = file_name_of(&child);
        match describe_entry(&child, policy) {
            Ok(Description::Listed(entry)) => listing.entries.push(entry),
            Ok(Description::Refused) => listing.refused.push(name),
            Ok(Description::Vanished) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => listing.refused.push(name),
        }
    }
    Ok(listing)
}

fn describe_entry(child: &Path, policy: &FilesPolicy) -> io::Result<Description> {
    let Ok(link_metadata) = fs::symlink_metadata(child) else {
        return Ok(Description::Vanished);
    };
    let resolved = match fs::canonicalize(child) {
        Ok(resolved) => Some(resolved),
        Err(error) if error.kind() == io::ErrorKind::NotFound && link_metadata.is_symlink() => None,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(Description::Vanished);
        }
        Err(error) => return Err(error),
    };
    let Some(resolved) = resolved else {
        return describe_broken_link(child, policy).map(Description::Listed);
    };
    if policy.refuses_resolved(&resolved)? {
        return Ok(Description::Refused);
    }
    let metadata = fs::metadata(&resolved)?;
    let is_directory = metadata.is_dir();
    Ok(Description::Listed(LibraryEntry {
        name: file_name_of(child),
        is_directory,
        size: (!is_directory).then_some(metadata.len()),
        broken_link: false,
    }))
}

/// A dangling link is still a directory entry. It is described only when the link itself sits
/// inside the locked root, even when its missing destination is outside it.
fn describe_broken_link(child: &Path, policy: &FilesPolicy) -> io::Result<LibraryEntry> {
    let entry = LibraryEntry {
        name: file_name_of(child),
        is_directory: false,
        size: None,
        broken_link: true,
    };
    let Some(root) = &policy.locked_root else {
        return Ok(entry);
    };
    let parent = child.parent().unwrap_or(child);
    if resolve(parent)?
        .join(&entry.name)
        .starts_with(&resolve(root)?)
    {
        Ok(entry)
    } else {
        Err(io::Error::other("link outside managed files root"))
    }
}

fn resolve(path: &Path) -> io::Result<PathBuf> {
    fs::canonicalize(path)
}

fn file_name_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Whether a resolved path is credential material the dashboard never serves.
fn is_sensitive_path(path: &Path, stores: &[PathBuf]) -> bool {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name == ".env" || name.starts_with(".env.") || name == ".envrc" {
        return true;
    }
    if SENSITIVE_FILE_NAMES.contains(&name.as_str()) {
        return true;
    }
    let components: Vec<String> = path
        .components()
        .map(|component| component.as_os_str().to_string_lossy().to_lowercase())
        .collect();
    if components
        .iter()
        .any(|component| SENSITIVE_DIR_NAMES.contains(&component.as_str()))
    {
        return true;
    }
    if components
        .windows(2)
        .any(|pair| pair[0] == ".config" && pair[1] == "gh")
    {
        return true;
    }
    stores.iter().any(|store| path.starts_with(store))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_core::HermesError;
    use tempfile::TempDir;

    use super::{
        AddedModel, DEFAULT_MAX_MODEL_BYTES, FileRouteVerdict, FilesPolicy, GGUF_SUFFIX,
        LibraryEntry, LibraryEntryKind, LinkOps, add_model_by_path, add_model_by_path_with,
        list_library, model_id_from,
    };

    const NAME: &str = "Real-Q4_K_M.gguf";
    const INSIDE: &str = "Other-Q4_K_M.gguf";

    static HARD_LINKS: AtomicUsize = AtomicUsize::new(0);

    type Link = fn(&Path, &Path) -> std::io::Result<()>;

    fn model(path: &Path, size: usize) -> PathBuf {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(std::iter::repeat_n(0x5a, size));
        std::fs::write(path, bytes).unwrap();
        path.to_path_buf()
    }

    fn touch(path: &Path) -> PathBuf {
        model(path, 0)
    }

    fn locked(tmp: &TempDir) -> FilesPolicy {
        let root = tmp.path().join(".hermes");
        std::fs::create_dir_all(&root).unwrap();
        FilesPolicy::with_locked_root(root)
    }

    fn library_entry(name: &str, size: u64) -> LibraryEntry {
        LibraryEntry {
            name: name.to_owned(),
            is_directory: false,
            size: Some(size),
            broken_link: false,
        }
    }

    fn link_ops(hard_link: Link, symlink: Link) -> LinkOps {
        LinkOps { hard_link, symlink }
    }

    fn no_hard_link(_source: &Path, _entry: &Path) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::CrossesDevices,
            "Invalid cross-device link",
        ))
    }

    fn no_symlink(_target: &Path, _link: &Path) -> std::io::Result<()> {
        Err(std::io::Error::other(
            "A required privilege is not held by the client",
        ))
    }

    fn replace_source_and_hard_link(source: &Path, entry: &Path) -> std::io::Result<()> {
        let aside = source.with_extension("aside");
        std::fs::rename(source, &aside)?;
        std::fs::write(source, b"GGUFreplaced")?;
        std::fs::hard_link(source, entry)
    }

    fn grow_source_and_refuse_links(source: &Path, _entry: &Path) -> std::io::Result<()> {
        use std::io::Write as _;

        let mut file = std::fs::OpenOptions::new().append(true).open(source)?;
        file.write_all(b"grown-past-the-limit")?;
        Err(std::io::Error::other("no links"))
    }

    fn counting_hard_link(source: &Path, entry: &Path) -> std::io::Result<()> {
        HARD_LINKS.fetch_add(1, Ordering::SeqCst);
        std::fs::hard_link(source, entry)
    }

    fn canonical(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn a_model_outside_a_locked_root_is_usable_but_stays_refused() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let source = model(&tmp.path().join("mount").join(NAME), 64);
        assert_eq!(
            policy.judge(&source).unwrap(),
            FileRouteVerdict::OutsideLockedRoot {
                real: canonical(&source)
            }
        );
        let library = tmp.path().join("models");
        HARD_LINKS.store(0, Ordering::SeqCst);

        let added = add_model_by_path_with(
            &source,
            &library,
            &policy,
            &link_ops(counting_hard_link, LinkOps::default().symlink),
        )
        .unwrap();

        assert_eq!(added.kind, Some(LibraryEntryKind::SymbolicLink));
        assert!(!added.already_present());
        assert_eq!(added.model_id, "Real-Q4_K_M");
        assert_eq!(
            HARD_LINKS.load(Ordering::SeqCst),
            0,
            "a refused file must not be hardlinked"
        );
        let entry = added.entry;
        assert_eq!(
            policy.judge(&entry).unwrap(),
            FileRouteVerdict::OutsideLockedRoot {
                real: canonical(&source)
            }
        );
        assert_eq!(
            std::fs::read(&entry).unwrap(),
            std::fs::read(&source).unwrap()
        );
        assert!(source.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_refused_file_stays_refused() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let env_file = tmp.path().join(".hermes").join(".env");
        std::fs::create_dir_all(env_file.parent().unwrap()).unwrap();
        std::fs::write(&env_file, "DEMO=placeholder\n").unwrap();
        let alias = tmp.path().join("alias.gguf");
        std::os::unix::fs::symlink(&env_file, &alias).unwrap();
        assert_eq!(
            policy.judge(&alias).unwrap(),
            FileRouteVerdict::Sensitive {
                real: canonical(&env_file)
            }
        );
        let library = tmp.path().join("models");

        let added = add_model_by_path(&alias, &library, &policy).unwrap();

        let entry = added.entry;
        assert_eq!(
            policy.judge(&entry).unwrap(),
            FileRouteVerdict::Sensitive {
                real: canonical(&env_file)
            }
        );
        assert_eq!(std::fs::read_link(&entry).unwrap(), canonical(&env_file));
        assert_eq!(
            std::fs::read_to_string(&entry).unwrap(),
            "DEMO=placeholder\n"
        );
    }

    #[test]
    fn a_refused_file_is_not_copied_when_it_cannot_be_linked_by_name() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let source = model(&tmp.path().join("mount").join(NAME), 64);
        let library = tmp.path().join("models");
        let ops = link_ops(no_hard_link, no_symlink);

        let refused = add_model_by_path_with(&source, &library, &policy, &ops);

        let error = refused.unwrap_err().to_string();
        assert!(error.contains(NAME), "{error}");
        assert!(error.contains("symbolic link"), "{error}");
        assert!(!library.join(NAME).exists());
        assert!(std::fs::symlink_metadata(library.join(NAME)).is_err());
        assert_eq!(std::fs::read_dir(&library).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_model_the_file_routes_serve_is_still_hardlinked_or_copied() {
        use std::os::unix::fs::MetadataExt;

        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let library = tmp.path().join("models");
        let inside = model(&tmp.path().join(".hermes").join("downloads").join(NAME), 64);
        assert!(matches!(
            policy.judge(&inside).unwrap(),
            FileRouteVerdict::Served { .. }
        ));

        let linked = add_model_by_path(&inside, &library, &policy).unwrap();

        assert_eq!(linked.kind, Some(LibraryEntryKind::HardLink));
        assert!(
            !std::fs::symlink_metadata(&linked.entry)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::metadata(&linked.entry).unwrap().nlink(), 2);
        assert_eq!(
            std::fs::metadata(&linked.entry).unwrap().ino(),
            std::fs::metadata(&inside).unwrap().ino()
        );

        let other = model(
            &tmp.path().join(".hermes").join("downloads").join(INSIDE),
            64,
        );
        let ops = link_ops(
            |_, _| Err(std::io::Error::other("no hard links")),
            |_, _| Err(std::io::Error::other("no symbolic links")),
        );
        let copied = add_model_by_path_with(&other, &library, &policy, &ops).unwrap();

        assert_eq!(copied.kind, Some(LibraryEntryKind::Copy));
        assert_eq!(
            std::fs::read(&copied.entry).unwrap(),
            std::fs::read(&other).unwrap()
        );
        assert_ne!(
            std::fs::metadata(&copied.entry).unwrap().ino(),
            std::fs::metadata(&other).unwrap().ino()
        );
        assert_eq!(std::fs::metadata(&other).unwrap().nlink(), 1);
    }

    #[test]
    fn two_adds_of_one_model_at_once_both_succeed() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let source = model(&tmp.path().join("downloads").join(NAME), 64);
        let library = tmp.path().join("models");

        let barrier = std::sync::Barrier::new(2);
        let results: Vec<Result<AddedModel, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        add_model_by_path(&source, &library, &policy).map_err(|e| e.to_string())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });

        let added: Vec<AddedModel> = results.into_iter().map(|r| r.unwrap()).collect();
        assert_eq!(added.len(), 2);
        assert_eq!(
            added.iter().filter(|m| m.already_present()).count(),
            1,
            "exactly one add attaches the model: {added:?}"
        );
        assert!(added.iter().all(|m| m.entry == library.join(NAME)));
        assert_eq!(
            std::fs::read(library.join(NAME)).unwrap(),
            std::fs::read(&source).unwrap()
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_model_outside_a_locked_root_does_not_hide_the_rest_of_the_library() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let library = tmp.path().join("models");
        let inside = model(
            &tmp.path().join(".hermes").join("downloads").join(INSIDE),
            64,
        );
        let outside = model(&tmp.path().join("mount").join(NAME), 64);
        assert_eq!(
            add_model_by_path(&inside, &library, &policy).unwrap().kind,
            Some(LibraryEntryKind::HardLink)
        );
        assert_eq!(
            add_model_by_path(&outside, &library, &policy).unwrap().kind,
            Some(LibraryEntryKind::SymbolicLink)
        );

        let listing = list_library(&library, &policy).unwrap();

        assert_eq!(listing.entries, vec![library_entry(INSIDE, 68)]);
        assert_eq!(listing.refused, vec![NAME.to_owned()]);
        assert!(policy.judge(&library.join(NAME)).unwrap().is_refused());
        assert_eq!(std::fs::read(library.join(NAME)).unwrap().len(), 68);
    }

    #[cfg(unix)]
    #[test]
    fn adding_a_model_replaces_the_stale_link_of_a_removed_one() {
        use std::os::unix::fs::MetadataExt;

        for folder in [".hermes/downloads", "other-mount"] {
            let tmp = TempDir::new().unwrap();
            let policy = locked(&tmp);
            let library = tmp.path().join("models");
            let removed = model(&tmp.path().join("mount").join(NAME), 64);
            assert_eq!(
                add_model_by_path(&removed, &library, &policy).unwrap().kind,
                Some(LibraryEntryKind::SymbolicLink)
            );
            std::fs::remove_file(&removed).unwrap();
            assert!(
                std::fs::symlink_metadata(library.join(NAME))
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            let source = model(&tmp.path().join(folder).join(NAME), 32);

            let added = add_model_by_path(&source, &library, &policy).unwrap();

            assert!(!added.already_present(), "{folder}");
            assert!(added.kind.is_some(), "{folder}");
            let entry = added.entry;
            assert_eq!(canonical(&entry), canonical(&source), "{folder}");
            let entry_metadata = std::fs::metadata(&entry).unwrap();
            let source_metadata = std::fs::metadata(&source).unwrap();
            assert_eq!(entry_metadata.ino(), source_metadata.ino(), "{folder}");
            assert_eq!(entry_metadata.len(), source_metadata.len());
            assert_eq!(entry_metadata.len(), 36);
            assert!(
                !removed.exists(),
                "nothing was written through the old link"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_listing_describes_broken_links_and_folders_and_leaves_links_out_of_the_root() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let root = tmp.path().join(".hermes");
        let library = root.join("models");
        std::fs::create_dir_all(library.join("nested")).unwrap();
        model(&library.join(INSIDE), 8);
        std::os::unix::fs::symlink(root.join("missing.gguf"), library.join("dangling.gguf"))
            .unwrap();
        let outside = tmp.path().join("elsewhere");
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, library.join("escape")).unwrap();

        let listing = list_library(&library, &policy).unwrap();

        let names: Vec<&str> = listing.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec![INSIDE, "dangling.gguf", "nested"]);
        assert_eq!(listing.refused, vec!["escape"]);
        assert_eq!(listing.entries[0], library_entry(INSIDE, 12));
        assert_eq!(
            listing.entries[1],
            LibraryEntry {
                name: "dangling.gguf".to_owned(),
                is_directory: false,
                size: None,
                broken_link: true
            }
        );
        assert!(listing.entries[2].is_directory);
        assert_eq!(listing.entries[2].size, None);
        assert!(policy.judge(&library.join("escape")).unwrap().is_refused());
        assert!(!root.join("missing.gguf").exists());
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_dangling_link_is_described_whenever_the_link_itself_sits_inside_the_root() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let root = tmp.path().join(".hermes");
        let library = root.join("models");
        std::fs::create_dir_all(&library).unwrap();
        std::os::unix::fs::symlink(
            tmp.path().join("outside-root").join("target.gguf"),
            library.join("leaves.gguf"),
        )
        .unwrap();

        let listing = list_library(&library, &policy).unwrap();
        assert_eq!(listing.entries.len(), 1);
        assert!(listing.entries[0].broken_link);
        assert_eq!(listing.entries[0].name, "leaves.gguf");
        assert!(listing.refused.is_empty());

        let unrooted = list_library(&library, &FilesPolicy::default()).unwrap();
        assert_eq!(unrooted, listing);
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_outside_the_root_still_lists_and_all_of_its_entries_are_refused() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        std::fs::create_dir_all(tmp.path().join(".hermes")).unwrap();
        let outside = tmp.path().join("elsewhere");
        touch(&outside.join("kept"));
        std::os::unix::fs::symlink(tmp.path().join("nowhere"), outside.join("gone")).unwrap();

        let listing = list_library(&outside, &policy).unwrap();

        assert!(listing.entries.is_empty());
        assert_eq!(listing.refused, vec!["gone", "kept"]);
        assert!(outside.join("kept").is_file());
    }

    #[test]
    fn rejects_non_models_directories_and_oversized_models() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let library = tmp.path().join("models");
        let text = touch(&tmp.path().join("notes.txt"));
        let folder = tmp.path().join("folder.gguf");
        std::fs::create_dir(&folder).unwrap();
        let bare = touch(&tmp.path().join(".gguf"));
        let missing = tmp.path().join("missing.gguf");
        for bad in [&text, &folder, &bare, &missing] {
            let error = add_model_by_path(bad, &library, &policy).unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad:?}: {error}"
            );
        }
        assert!(!library.exists());

        let mut bounded = locked(&tmp);
        bounded.max_model_bytes = 8;
        let big = model(&tmp.path().join("downloads").join(NAME), 64);
        let error = add_model_by_path(&big, &library, &bounded).unwrap_err();
        assert!(error.to_string().contains(NAME), "{error}");
        assert!(!library.join(NAME).exists());

        let small = model(
            &tmp.path().join(".hermes").join("downloads").join(INSIDE),
            4,
        );
        let ops = link_ops(
            |_, _| Err(std::io::Error::other("no links")),
            |_, _| Err(std::io::Error::other("no links")),
        );
        assert_eq!(
            add_model_by_path_with(&small, &library, &bounded, &ops)
                .unwrap()
                .kind,
            Some(LibraryEntryKind::Copy)
        );
        assert_eq!(std::fs::metadata(library.join(INSIDE)).unwrap().len(), 8);
    }

    #[test]
    fn a_second_add_of_a_present_model_attaches_nothing() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let library = tmp.path().join("models");
        let source = model(&tmp.path().join(".hermes").join("downloads").join(NAME), 64);
        let first = add_model_by_path(&source, &library, &policy).unwrap();
        assert!(first.kind.is_some());

        let second = add_model_by_path(&source, &library, &policy).unwrap();

        assert!(second.already_present());
        assert_eq!(second.kind, None);
        assert_eq!(second.model_id, first.model_id);
        assert_eq!(second.entry, first.entry);
    }

    #[test]
    fn sensitive_names_and_credential_stores_are_refused_and_an_unrooted_policy_serves_everything()
    {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join(".hermes");
        let mut policy = FilesPolicy::with_locked_root(&root);
        policy.credential_stores.push(tmp.path().join("keys"));
        let cases = [
            (touch(&root.join(".env")), true),
            (touch(&root.join(".ENV.local")), true),
            (touch(&root.join("models").join(".env.gguf")), true),
            (touch(&root.join(".ssh").join("id_rsa")), true),
            (
                touch(&root.join(".config").join("gh").join("hosts.yml")),
                true,
            ),
            (touch(&root.join("mcp-tokens").join("a.json")), true),
            (touch(&root.join("auth.json")), true),
            (touch(&tmp.path().join("keys").join("id_ed25519")), true),
            (touch(&root.join("models").join(NAME)), false),
            (touch(&root.join(".config").join("gh2").join("x")), false),
            (model(&tmp.path().join("mount").join(NAME), 16), false),
        ];
        for (path, sensitive) in cases {
            let verdict = policy.judge(&path).unwrap();
            assert_eq!(
                matches!(verdict, FileRouteVerdict::Sensitive { .. }),
                sensitive,
                "{path:?}: {verdict:?}"
            );
            assert_eq!(
                verdict.is_refused(),
                !path.starts_with(&root) || sensitive,
                "{path:?}: {verdict:?}"
            );
            assert_eq!(verdict.real_path(), canonical(&path).as_path());
        }
        let source = tmp.path().join("mount").join(NAME);
        assert_eq!(
            add_model_by_path(&source, &tmp.path().join("models"), &FilesPolicy::default())
                .unwrap()
                .kind,
            Some(LibraryEntryKind::HardLink)
        );
        assert_eq!(GGUF_SUFFIX, ".gguf");
        assert_eq!(DEFAULT_MAX_MODEL_BYTES, 1 << 40);
        assert_eq!(
            FilesPolicy::default().max_model_bytes,
            DEFAULT_MAX_MODEL_BYTES
        );
    }

    #[test]
    fn a_missing_locked_root_or_unresolvable_path_fails_closed() {
        let tmp = TempDir::new().unwrap();
        let policy = FilesPolicy::with_locked_root(tmp.path().join("absent-root"));
        let source = model(&tmp.path().join("mount").join(NAME), 16);
        assert!(policy.judge(&source).is_err());
        assert!(add_model_by_path(&source, &tmp.path().join("models"), &policy).is_err());
        assert!(!tmp.path().join("models").exists());
        assert!(policy.judge(&tmp.path().join("nowhere.gguf")).is_err());
        assert!(list_library(&tmp.path().join("nowhere"), &policy).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn hard_link_attachment_rejects_a_source_replaced_after_validation() {
        let tmp = TempDir::new().unwrap();
        let policy = locked(&tmp);
        let source = model(&tmp.path().join(".hermes/downloads").join(NAME), 32);
        let library = tmp.path().join("models");
        let ops = link_ops(replace_source_and_hard_link, no_symlink);

        let result = add_model_by_path_with(&source, &library, &policy, &ops);

        assert!(result.is_err());
        assert!(!library.join(NAME).exists());
        assert!(std::fs::symlink_metadata(library.join(NAME)).is_err());
    }

    #[test]
    fn copy_fallback_rejects_a_source_that_grows_after_validation() {
        let tmp = TempDir::new().unwrap();
        let mut policy = locked(&tmp);
        policy.max_model_bytes = 8;
        let source = model(&tmp.path().join(".hermes/downloads").join(NAME), 4);
        let library = tmp.path().join("models");
        let ops = link_ops(grow_source_and_refuse_links, grow_source_and_refuse_links);

        let result = add_model_by_path_with(&source, &library, &policy, &ops);

        assert!(result.is_err());
        assert!(!library.join(NAME).exists());
        assert!(std::fs::symlink_metadata(library.join(NAME)).is_err());
    }

    #[test]
    fn model_id_strips_gguf_suffix_case_insensitively() {
        assert_eq!(model_id_from("Model.GGUF"), "Model");
        assert_eq!(model_id_from("Model.GgUf"), "Model");
        assert_eq!(model_id_from("Model.bin"), "Model.bin");

        let tmp = TempDir::new().unwrap();
        let source = model(&tmp.path().join("Model.GGUF"), 4);
        let added = add_model_by_path(&source, &tmp.path().join("models"), &FilesPolicy::default())
            .unwrap();

        assert_eq!(added.model_id, "Model");
        assert_eq!(added.entry, tmp.path().join("models").join("Model.GGUF"));
    }
}
