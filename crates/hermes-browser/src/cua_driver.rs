//! Runtime contract, code identity, and private daemon lifecycle for `cua-driver`.
//!
//! Every external command is executed directly from an argument vector with an
//! explicitly rebuilt environment. Portable policy decisions are separate from
//! the process runner so signatures, manifests, and lifecycle rules can be tested
//! without invoking a host driver.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use hermes_core::{HermesError, HermesResult};
use hermes_security::{is_dangerous_env_key, validate_env_entry};
use serde_json::{Map, Value};

/// The only application bundle identifier accepted on macOS.
pub const CUA_DRIVER_BUNDLE_ID: &str = "com.trycua.driver";
/// Signing teams accepted for official and re-signed application bundles.
pub const CUA_DRIVER_TEAM_IDS: [&str; 3] = ["4YEC26S9KF", "YCK386LBJ7", "763K57MW7Z"];
/// Oldest driver semantic version carrying the required runtime contract.
pub const CUA_DRIVER_MIN_VERSION: (u64, u64, u64) = (0, 20, 0);
/// Maximum daemon startup wait in seconds.
pub const CUA_DRIVER_START_TIMEOUT_SECS: u64 = 15;
/// Maximum daemon stop wait in seconds.
pub const CUA_DRIVER_STOP_TIMEOUT_SECS: u64 = 3;
/// Manifest command timeout on POSIX hosts in seconds.
pub const CUA_DRIVER_MANIFEST_TIMEOUT_POSIX_SECS: u64 = 5;
/// Manifest command timeout on Windows hosts in seconds.
pub const CUA_DRIVER_MANIFEST_TIMEOUT_WINDOWS_SECS: u64 = 15;
/// Time a missing socket may still bind after its owner marker was created.
pub const CUA_DRIVER_LATE_BIND_GRACE_SECS: u64 = 120;
/// Maximum accepted manifest payload in bytes.
pub const CUA_DRIVER_MAX_MANIFEST_BYTES: usize = 256 * 1024;
/// Maximum captured code-signature output per stream in bytes.
pub const CUA_DRIVER_MAX_CODESIGN_BYTES: usize = 64 * 1024;
/// Maximum readiness probes in one bounded lifecycle operation.
pub const CUA_DRIVER_MAX_PROBE_ATTEMPTS: u32 = 150;

const CUA_DRIVER_PROBE_INTERVAL: Duration = Duration::from_millis(100);
const PROCESS_POLL_INTERVAL: Duration = Duration::from_millis(10);
const PROCESS_OUTPUT_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);
const SOCKET_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const REQUIRED_SUBCOMMANDS: [(&str, &[&str]); 3] = [
    ("mcp", &["--grant", "--socket"]),
    (
        "serve",
        &[
            "--approve-capability-manifest",
            "--capability-manifest",
            "--embedded",
            "--permission-mode",
            "--socket",
        ],
    ),
    ("stop", &["--socket"]),
];

/// Accessibility-walk signal carried by one driver window-controls read.
///
/// The driver can stop its walk on its own time or size budget before the
/// requested limit, so neither the returned controls nor a saved element tree
/// can be assumed complete unless this signal says the walk finished.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CuaWalkSignal {
    /// Whether the driver stopped its accessibility walk before reading the window.
    pub truncated: bool,
    /// Largest element count the caller asked for, zero when unbounded or unknown.
    pub max_elements: usize,
}

impl CuaWalkSignal {
    /// Signal for one capture with a known truncation flag and requested limit.
    #[must_use]
    pub const fn new(truncated: bool, max_elements: usize) -> Self {
        Self {
            truncated,
            max_elements,
        }
    }

    /// Read the signal from one structured driver window read.
    ///
    /// A whole tool result is accepted too: when it carries a
    /// `structuredContent` object, the signal is read from that object. Only a
    /// literal JSON `true` means the driver stopped early, and only a
    /// non-negative integer limit is kept. A missing or malformed value never
    /// invents a truncation warning on its own.
    #[must_use]
    pub fn from_window_state(state: &Value) -> Self {
        let state = state.get("structuredContent").unwrap_or(state);
        let max_elements = state
            .get("max_elements")
            .and_then(Value::as_u64)
            .and_then(|limit| usize::try_from(limit).ok())
            .unwrap_or(0);
        Self {
            truncated: state.get("truncated").and_then(Value::as_bool) == Some(true),
            max_elements,
        }
    }

    /// Attach the element limit the caller requested for this capture.
    #[must_use]
    pub const fn with_max_elements(mut self, max_elements: usize) -> Self {
        self.max_elements = max_elements;
        self
    }

    /// Whether `carried` controls may be fewer than the window holds.
    #[must_use]
    pub const fn is_partial(self, carried: usize) -> bool {
        self.truncated || (self.max_elements > 0 && carried >= self.max_elements)
    }
}

/// Host family used to select manifest timing and macOS launch behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CuaDriverPlatform {
    /// Apple macOS, where the application bundle supplies code identity.
    MacOs,
    /// Microsoft Windows.
    Windows,
    /// Linux, including Windows Subsystem for Linux.
    Linux,
    /// Another POSIX-like host without application-bundle integration.
    Other,
}

impl CuaDriverPlatform {
    /// Detect the host running this process.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }

    const fn manifest_timeout(self) -> Duration {
        match self {
            Self::Windows => Duration::from_secs(CUA_DRIVER_MANIFEST_TIMEOUT_WINDOWS_SECS),
            _ => Duration::from_secs(CUA_DRIVER_MANIFEST_TIMEOUT_POSIX_SECS),
        }
    }
}

/// Parsed result of the driver's advertised runtime contract.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CuaDriverContractStatus {
    /// Whether every version, invocation, subcommand, and flag check passed.
    pub ready: bool,
    /// Version text from a syntactically valid manifest, when present.
    pub version: Option<String>,
    /// Path-bearing manifest command, after optional WSL translation.
    pub command: Option<PathBuf>,
    /// Argument vector advertised for the MCP stdio proxy.
    pub mcp_args: Vec<String>,
    /// Ordered missing `subcommand flag` diagnostics.
    pub missing_items: Vec<String>,
    /// Empty on success, otherwise the first contract failure.
    pub reason: Option<String>,
}

impl CuaDriverContractStatus {
    fn failed(reason: impl Into<String>) -> Self {
        Self {
            reason: Some(reason.into()),
            ..Self::default()
        }
    }
}

/// Validate a complete manifest payload against the required runtime contract.
///
/// Parsing is intentionally performed only after the byte cap is checked. A
/// path-bearing command is translated for WSL when requested; bare executable
/// names remain the caller's resolved fallback rather than trusted replacements.
#[must_use]
pub fn validate_cua_driver_manifest(payload: &[u8], is_wsl: bool) -> CuaDriverContractStatus {
    if payload.len() > CUA_DRIVER_MAX_MANIFEST_BYTES {
        return CuaDriverContractStatus::failed(format!(
            "driver manifest exceeds {CUA_DRIVER_MAX_MANIFEST_BYTES} bytes"
        ));
    }
    let Ok(Value::Object(manifest)) = serde_json::from_slice::<Value>(payload) else {
        return CuaDriverContractStatus::failed("driver manifest is missing or invalid");
    };
    let Some(raw_version) = manifest.get("binary_version").and_then(Value::as_str) else {
        return CuaDriverContractStatus::failed(
            "driver manifest does not report a semantic version",
        );
    };
    let Some(version) = parse_driver_semver(raw_version) else {
        return CuaDriverContractStatus::failed(
            "driver manifest does not report a semantic version",
        );
    };
    if !version.is_at_least(CUA_DRIVER_MIN_VERSION) {
        return CuaDriverContractStatus::failed("computer use requires cua-driver 0.20.0 or newer");
    }

    let Some(invocation) = manifest.get("mcp_invocation").and_then(Value::as_object) else {
        return CuaDriverContractStatus::failed(
            "driver manifest does not provide an MCP launch command",
        );
    };
    let Some(mcp_args) = invocation.get("args").and_then(valid_mcp_args) else {
        return CuaDriverContractStatus::failed(
            "driver manifest does not provide an MCP launch command",
        );
    };
    let command = if let Some(command) = invocation
        .get("command")
        .and_then(Value::as_str)
        .filter(|command| !command.is_empty() && has_path_separator(command))
    {
        let Some(command) = wsl_windows_path_to_posix(command, is_wsl) else {
            return CuaDriverContractStatus::failed(
                "driver manifest provides an unsafe MCP launch command",
            );
        };
        Some(PathBuf::from(command))
    } else {
        None
    };

    let advertised = advertised_subcommands(&manifest);
    let mut missing_items = Vec::new();
    for (subcommand, flags) in REQUIRED_SUBCOMMANDS {
        let advertised_flags = advertised.get(subcommand);
        for &flag in flags {
            if !advertised_flags.is_some_and(|values| values.contains(flag)) {
                missing_items.push(format!("{subcommand} {flag}"));
            }
        }
    }
    if !missing_items.is_empty() {
        return CuaDriverContractStatus {
            ready: false,
            version: Some(raw_version.to_owned()),
            command,
            mcp_args,
            reason: Some(format!(
                "driver manifest is missing: {}",
                missing_items.join(", ")
            )),
            missing_items,
        };
    }

    CuaDriverContractStatus {
        ready: true,
        version: Some(raw_version.to_owned()),
        command,
        mcp_args,
        missing_items,
        reason: None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DriverSemVer {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Vec<DriverPrereleaseIdentifier>,
}

impl DriverSemVer {
    fn is_at_least(&self, minimum: (u64, u64, u64)) -> bool {
        let minimum = Self {
            major: minimum.0,
            minor: minimum.1,
            patch: minimum.2,
            prerelease: Vec::new(),
        };
        self >= &minimum
    }
}

impl Ord for DriverSemVer {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let core = (self.major, self.minor, self.patch);
        let other_core = (other.major, other.minor, other.patch);
        core.cmp(&other_core).then_with(|| {
            match (self.prerelease.is_empty(), other.prerelease.is_empty()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => self.prerelease.cmp(&other.prerelease),
            }
        })
    }
}

impl PartialOrd for DriverSemVer {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DriverPrereleaseIdentifier {
    Numeric(String),
    Alphanumeric(String),
}

impl Ord for DriverPrereleaseIdentifier {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Numeric(left), Self::Numeric(right)) => {
                left.len().cmp(&right.len()).then_with(|| left.cmp(right))
            }
            (Self::Numeric(_), Self::Alphanumeric(_)) => std::cmp::Ordering::Less,
            (Self::Alphanumeric(_), Self::Numeric(_)) => std::cmp::Ordering::Greater,
            (Self::Alphanumeric(left), Self::Alphanumeric(right)) => left.cmp(right),
        }
    }
}

impl PartialOrd for DriverPrereleaseIdentifier {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_driver_semver(raw: &str) -> Option<DriverSemVer> {
    let without_prefix = raw.strip_prefix('v').unwrap_or(raw);
    let (without_build, build) = without_prefix
        .split_once('+')
        .map_or((without_prefix, None), |(base, build)| (base, Some(build)));
    if build.is_some_and(|build| !valid_build_metadata(build)) {
        return None;
    }
    let (core, prerelease) = without_build
        .split_once('-')
        .map_or((without_build, None), |(core, prerelease)| {
            (core, Some(prerelease))
        });
    let mut components = core.split('.');
    let major = parse_semver_numeric_component(components.next()?)?;
    let minor = parse_semver_numeric_component(components.next()?)?;
    let patch = parse_semver_numeric_component(components.next()?)?;
    if components.next().is_some() {
        return None;
    }
    let prerelease = prerelease.map_or_else(|| Some(Vec::new()), parse_prerelease)?;
    Some(DriverSemVer {
        major,
        minor,
        patch,
        prerelease,
    })
}

fn parse_semver_numeric_component(component: &str) -> Option<u64> {
    if !valid_semver_numeric_identifier(component) {
        return None;
    }
    component.parse().ok()
}

fn valid_semver_numeric_identifier(identifier: &str) -> bool {
    !identifier.is_empty()
        && identifier.bytes().all(|byte| byte.is_ascii_digit())
        && (identifier.len() == 1 || !identifier.starts_with('0'))
}

fn valid_semver_identifier(identifier: &str) -> bool {
    !identifier.is_empty()
        && identifier
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

fn parse_prerelease(raw: &str) -> Option<Vec<DriverPrereleaseIdentifier>> {
    raw.split('.')
        .map(|identifier| {
            if !valid_semver_identifier(identifier) {
                return None;
            }
            if identifier.bytes().all(|byte| byte.is_ascii_digit()) {
                if !valid_semver_numeric_identifier(identifier) {
                    return None;
                }
                Some(DriverPrereleaseIdentifier::Numeric(identifier.to_owned()))
            } else {
                Some(DriverPrereleaseIdentifier::Alphanumeric(
                    identifier.to_owned(),
                ))
            }
        })
        .collect()
}

fn valid_build_metadata(raw: &str) -> bool {
    !raw.is_empty() && raw.split('.').all(valid_semver_identifier)
}

fn valid_mcp_args(value: &Value) -> Option<Vec<String>> {
    let args = value.as_array()?;
    if args.is_empty() {
        return None;
    }
    args.iter()
        .map(|arg| {
            let arg = arg.as_str()?;
            if arg.trim().is_empty() {
                return None;
            }
            Some(arg.to_owned())
        })
        .collect()
}

fn advertised_subcommands(manifest: &Map<String, Value>) -> BTreeMap<String, BTreeSet<String>> {
    let mut advertised = BTreeMap::new();
    let Some(commands) = manifest.get("subcommands").and_then(Value::as_array) else {
        return advertised;
    };
    for command in commands {
        let Some(command) = command.as_object() else {
            continue;
        };
        let Some(name) = command.get("name").and_then(Value::as_str) else {
            continue;
        };
        let flags = command
            .get("args")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .filter_map(|arg| arg.get("name"))
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        advertised.insert(name.to_owned(), flags);
    }
    advertised
}

/// Translate an absolute Windows drive path to DrvFS form only on WSL.
///
/// Returns `None` when any `.` or `..` traversal segment is present.
#[must_use]
pub fn wsl_windows_path_to_posix(path: &str, is_wsl: bool) -> Option<String> {
    if path
        .split(['/', '\\'])
        .any(|component| matches!(component, "." | ".."))
    {
        return None;
    }
    if !is_wsl {
        return Some(path.to_owned());
    }
    let bytes = path.as_bytes();
    let valid_prefix = matches!(bytes.first(), Some(first) if first.is_ascii_alphabetic())
        && bytes.get(1) == Some(&b':')
        && matches!(bytes.get(2), Some(b'/' | b'\\'));
    if !valid_prefix {
        return Some(path.to_owned());
    }
    let drive = bytes.first().map_or_default(u8::to_ascii_lowercase);
    let drive = char::from(drive);
    let rest = path.get(3..).unwrap_or_default();
    let components = rest
        .split(['/', '\\'])
        .filter(|component| !component.is_empty())
        .collect::<Vec<_>>();
    if components.is_empty() {
        Some(format!("/mnt/{drive}"))
    } else {
        Some(format!("/mnt/{drive}/{}", components.join("/")))
    }
}

fn has_path_separator(value: &str) -> bool {
    value.contains(['/', '\\'])
}

/// Append the overlay suppression flag once when requested.
#[must_use]
pub fn build_mcp_invocation_args(args: &[String], no_overlay: bool) -> Vec<String> {
    let mut result = args.to_vec();
    if no_overlay && !contains_no_overlay_flag(&result) {
        result.push("--no-overlay".to_owned());
    }
    result
}

fn contains_no_overlay_flag(args: &[String]) -> bool {
    const OPTIONS_WITH_VALUES: &[&str] = &[
        "--capabilities",
        "--capability-manifest",
        "--grant",
        "--permission-mode",
        "--socket",
    ];

    let mut options_enabled = true;
    let mut expects_value = false;
    for argument in args {
        let argument = argument.as_str();
        if expects_value {
            expects_value = false;
            continue;
        }
        if options_enabled && argument == "--" {
            options_enabled = false;
            continue;
        }
        if options_enabled && argument == "--no-overlay" {
            return true;
        }
        if options_enabled && OPTIONS_WITH_VALUES.contains(&argument) {
            expects_value = true;
        }
    }
    false
}

/// Reject raw `.` and `..` path segments before structural normalization.
///
/// `Path::components()` normalizes some textual forms, so the raw separator
/// stream is inspected first and the caller's label is preserved in the error.
pub(crate) fn reject_raw_dot_segments(path: &Path, label: &str) -> HermesResult<()> {
    let raw = path.as_os_str().to_string_lossy();
    if raw
        .split(['/', '\\'])
        .any(|segment| matches!(segment, "." | ".."))
    {
        return Err(HermesError::Validation(format!(
            "{label} must not contain '.' or '..' path segments"
        )));
    }
    Ok(())
}

/// Marker for a POSIX macOS application bundle executable.
const POSIX_APP_BUNDLE_MARKER: &str = ".app/Contents/MacOS/";

/// Marker for a native Windows application bundle executable.
#[cfg(windows)]
const WINDOWS_APP_BUNDLE_MARKER: &str = ".app\\Contents\\MacOS\\";

fn cua_driver_path_not_absolute() -> HermesError {
    HermesError::Validation("CuaDriver executable path must be absolute and canonical".to_owned())
}

/// Select the bundle marker for an absolute driver path.
///
/// Unix accepts only native absolute POSIX paths. Windows accepts either a
/// canonical POSIX macOS absolute path or a native absolute Windows path that
/// uses one consistent separator.
fn cua_driver_bundle_marker(path: &Path, raw: &str) -> HermesResult<&'static str> {
    #[cfg(unix)]
    {
        let _ = raw;
        if path.is_absolute() {
            return Ok(POSIX_APP_BUNDLE_MARKER);
        }
    }
    #[cfg(windows)]
    {
        if raw.starts_with('/') {
            if raw.starts_with("//") || raw.contains('\\') {
                return Err(cua_driver_path_not_absolute());
            }
            return Ok(POSIX_APP_BUNDLE_MARKER);
        }
        if path.is_absolute() {
            let has_backslash = raw.contains('\\');
            let has_forward_slash = raw.contains('/');
            if has_backslash && has_forward_slash {
                return Err(cua_driver_path_not_absolute());
            }
            return Ok(if has_backslash {
                WINDOWS_APP_BUNDLE_MARKER
            } else {
                POSIX_APP_BUNDLE_MARKER
            });
        }
    }
    Err(cua_driver_path_not_absolute())
}

/// Derive the application bundle strictly from its canonical executable path.
///
/// No application-directory search or `/Applications` fallback is performed.
pub fn resolve_cua_driver_app_bundle_path(canonical_driver_path: &Path) -> HermesResult<PathBuf> {
    reject_raw_dot_segments(canonical_driver_path, "CuaDriver executable path")?;
    if canonical_driver_path.components().any(|component| {
        matches!(
            component,
            std::path::Component::CurDir | std::path::Component::ParentDir
        )
    }) {
        return Err(cua_driver_path_not_absolute());
    }
    let raw = canonical_driver_path.to_str().ok_or_else(|| {
        HermesError::Validation("CuaDriver executable path must be valid UTF-8".to_owned())
    })?;
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "CuaDriver executable path contains a control character".to_owned(),
        ));
    }
    let marker = cua_driver_bundle_marker(canonical_driver_path, raw)?;
    let marker_index = raw.find(marker).ok_or_else(|| {
        HermesError::Security(
            "CuaDriver executable is not inside a .app/Contents/MacOS bundle".to_owned(),
        )
    })?;
    let executable = raw
        .get(marker_index.saturating_add(marker.len())..)
        .unwrap_or_default();
    if executable.is_empty() {
        return Err(HermesError::Security(
            "CuaDriver bundle path has no executable component".to_owned(),
        ));
    }
    let bundle_end = marker_index.saturating_add(".app".len());
    let bundle = raw.get(..bundle_end).ok_or_else(|| {
        HermesError::Security("CuaDriver application bundle path is malformed".to_owned())
    })?;
    let bundle_name_terminator = raw
        .get(..marker_index)
        .and_then(|prefix| prefix.chars().next_back());
    if !matches!(bundle_name_terminator, Some(character) if character != '/' && character != '\\') {
        return Err(HermesError::Security(
            "CuaDriver application bundle path has no bundle name".to_owned(),
        ));
    }
    Ok(PathBuf::from(bundle))
}

/// Reject on-disk driver paths another account can redirect or modify.
///
/// Symbolic links are refused for the executable and the application bundle.
/// The executable, bundle, and their immediate parent directories must not be
/// group- or other-writable. Paths that do not exist are left to the code
/// signature and manifest checks so deterministic runners can exercise policy
/// without a real application bundle on disk.
#[cfg(unix)]
pub(crate) fn verify_cua_driver_path_security(
    driver_command: &Path,
    macos_bundle: Option<&Path>,
) -> HermesResult<()> {
    use std::os::unix::fs::PermissionsExt;

    fn reject_group_or_other_writable(label: &str, metadata: &fs::Metadata) -> HermesResult<()> {
        if metadata.permissions().mode() & 0o022 != 0 {
            return Err(HermesError::Security(format!(
                "{label} must not be group- or other-writable"
            )));
        }
        Ok(())
    }

    fn reject_symlink(path: &Path, label: &str) -> HermesResult<Option<fs::Metadata>> {
        match fs::symlink_metadata(path) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "{label} must not be a symbolic link"
                    )));
                }
                Ok(Some(metadata))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    fn reject_symlinked_directory(path: &Path, label: &str) -> HermesResult<()> {
        match fs::symlink_metadata(path) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "{label} must not be a symbolic link"
                    )));
                }
                if !metadata.is_dir() {
                    return Err(HermesError::Security(format!(
                        "{label} must be a directory"
                    )));
                }
                Ok(())
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    fn reject_writable_parent(path: &Path, label: &str) -> HermesResult<()> {
        let Some(parent) = path.parent() else {
            return Ok(());
        };
        match fs::symlink_metadata(parent) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "{label} must not be a symbolic link"
                    )));
                }
                if !metadata.is_dir() {
                    return Err(HermesError::Security(format!(
                        "{label} must be a directory"
                    )));
                }
                reject_group_or_other_writable(label, &metadata)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    if let Some(metadata) = reject_symlink(driver_command, "cua-driver executable")? {
        if !metadata.is_file() {
            return Err(HermesError::Security(
                "cua-driver executable must be a regular file".to_owned(),
            ));
        }
        reject_group_or_other_writable("cua-driver executable", &metadata)?;
        reject_writable_parent(driver_command, "cua-driver executable parent directory")?;
    }
    if let Some(bundle) = macos_bundle
        && let Some(metadata) = reject_symlink(bundle, "CuaDriver application bundle")?
    {
        if !metadata.is_dir() {
            return Err(HermesError::Security(
                "CuaDriver application bundle must be a directory".to_owned(),
            ));
        }
        reject_group_or_other_writable("CuaDriver application bundle", &metadata)?;
        reject_writable_parent(bundle, "CuaDriver application bundle parent directory")?;
        reject_symlinked_directory(
            &bundle.join("Contents"),
            "CuaDriver application bundle Contents directory",
        )?;
        reject_symlinked_directory(
            &bundle.join("Contents").join("MacOS"),
            "CuaDriver application bundle Contents/MacOS directory",
        )?;
    }
    Ok(())
}

/// Non-Unix hosts do not expose portable device and inode identity.
#[cfg(not(unix))]
pub(crate) fn verify_cua_driver_path_security(
    _driver_command: &Path,
    _macos_bundle: Option<&Path>,
) -> HermesResult<()> {
    Ok(())
}

/// On-disk identity of a driver executable captured before verification.
#[cfg(unix)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CuaDriverFingerprint {
    device: u64,
    inode: u64,
    length: u64,
    modified: SystemTime,
}

/// Capture the identity fields used to detect an executable replacement.
#[cfg(unix)]
pub(crate) fn capture_executable_fingerprint(
    path: &Path,
) -> HermesResult<Option<CuaDriverFingerprint>> {
    use std::os::unix::fs::MetadataExt;

    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(Some(CuaDriverFingerprint {
            device: metadata.dev(),
            inode: metadata.ino(),
            length: metadata.len(),
            modified: metadata.modified()?,
        })),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Re-verify a captured fingerprint and fail closed on any change.
#[cfg(unix)]
pub(crate) fn verify_executable_fingerprint(
    path: &Path,
    expected: Option<&CuaDriverFingerprint>,
    phase: &str,
) -> HermesResult<()> {
    match capture_executable_fingerprint(path) {
        Ok(current) if current.as_ref() == expected => Ok(()),
        Ok(_) => Err(HermesError::Security(format!(
            "cua-driver executable changed {phase}"
        ))),
        Err(error) => Err(HermesError::Security(format!(
            "cua-driver executable could not be re-verified {phase}: {error}"
        ))),
    }
}

/// The authoritative fields extracted from `codesign -dv` standard error.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CuaCodesignIdentity {
    /// Reported bundle identifier, or an empty string when absent.
    pub identifier: String,
    /// Reported signing team, or an empty string when absent.
    pub team_identifier: String,
    /// Reported bundle executable path, or an empty string when absent.
    pub executable: String,
}

/// Parse code-signature fields, rejecting malformed or ambiguous metadata.
pub fn parse_codesign_identity(stderr: &str) -> HermesResult<CuaCodesignIdentity> {
    if stderr
        .bytes()
        .any(|byte| byte.is_ascii_control() && byte != b'\n')
    {
        return Err(HermesError::Security(
            "CuaDriver.app signature metadata contains a prohibited control character".to_owned(),
        ));
    }
    let mut identity = CuaCodesignIdentity::default();
    let mut saw_identifier = false;
    let mut saw_team = false;
    let mut saw_executable = false;
    for line in stderr.split('\n') {
        let Some((key, raw_value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = raw_value.trim();
        let seen = match key {
            "Identifier" => &mut saw_identifier,
            "TeamIdentifier" => &mut saw_team,
            "Executable" => &mut saw_executable,
            _ => continue,
        };
        if *seen {
            return Err(HermesError::Security(format!(
                "CuaDriver.app signature metadata contains a duplicate {key} key"
            )));
        }
        *seen = true;
        match key {
            "Identifier" => value.clone_into(&mut identity.identifier),
            "TeamIdentifier" => value.clone_into(&mut identity.team_identifier),
            // The executable path is bound byte-for-byte; trimming it would
            // accept a padded path as if it were the selected executable.
            "Executable" => raw_value.clone_into(&mut identity.executable),
            _ => unreachable!("matched code-signature keys are exhaustive"),
        }
    }
    Ok(identity)
}

/// Enforce the exact bundle identifier and signing-team allowlist.
///
/// An ad-hoc signed local build with `TeamIdentifier=not set` requires an
/// explicit opt-in. Cryptographic integrity is checked separately, and the
/// opt-in never makes an unrecognized signing team acceptable.
pub fn verify_codesign_identity(stderr: &str, allow_unsigned_driver: bool) -> HermesResult<()> {
    let identity = parse_codesign_identity(stderr)?;
    verify_parsed_codesign_identity(&identity, allow_unsigned_driver)
}

fn verify_parsed_codesign_identity(
    identity: &CuaCodesignIdentity,
    allow_unsigned_driver: bool,
) -> HermesResult<()> {
    if identity.identifier != CUA_DRIVER_BUNDLE_ID {
        return Err(HermesError::Security(format!(
            "CuaDriver.app identifier '{}' does not match '{CUA_DRIVER_BUNDLE_ID}'",
            identity.identifier
        )));
    }
    if CUA_DRIVER_TEAM_IDS.contains(&identity.team_identifier.as_str()) {
        return Ok(());
    }
    if matches!(identity.team_identifier.as_str(), "" | "not set") {
        if allow_unsigned_driver {
            return Ok(());
        }
        return Err(HermesError::Security(
            "ad-hoc signed CuaDriver.app requires the local-signing opt-in".to_owned(),
        ));
    }
    Err(HermesError::Security(format!(
        "CuaDriver.app signing team '{}' is not recognized; the local-signing opt-in does not apply",
        identity.team_identifier
    )))
}

fn verify_codesign_executable(
    identity: &CuaCodesignIdentity,
    expected_executable: &Path,
) -> HermesResult<()> {
    if identity.executable.is_empty() || Path::new(&identity.executable) != expected_executable {
        return Err(HermesError::Security(
            "CuaDriver.app signature metadata does not match the selected bundle executable"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Permission profile for a private embedded daemon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddedCuaPermissionMode {
    /// Explicit approval-bypassed profile, optionally narrowed by a manifest.
    Unrestricted,
    /// Capability-bounded profile, which always requires a manifest.
    Bounded,
}

impl EmbeddedCuaPermissionMode {
    /// Driver command-line spelling of this profile.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unrestricted => "unrestricted",
            Self::Bounded => "bounded",
        }
    }
}

/// Validated launch configuration for one private embedded daemon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedCuaDaemonConfig {
    permission_mode: EmbeddedCuaPermissionMode,
    capability_manifest: Option<PathBuf>,
    no_overlay: bool,
}

impl EmbeddedCuaDaemonConfig {
    /// Validate a profile and its optional capability ceiling.
    pub fn new(
        permission_mode: EmbeddedCuaPermissionMode,
        capability_manifest: Option<PathBuf>,
        no_overlay: bool,
    ) -> HermesResult<Self> {
        if let Some(path) = capability_manifest.as_deref() {
            validate_capability_manifest_path(path)?;
        } else if permission_mode == EmbeddedCuaPermissionMode::Bounded {
            return Err(HermesError::Validation(
                "bounded permission mode requires a non-empty capability manifest path".to_owned(),
            ));
        }
        Ok(Self {
            permission_mode,
            capability_manifest,
            no_overlay,
        })
    }

    /// Return the validated permission profile.
    #[must_use]
    pub const fn permission_mode(&self) -> EmbeddedCuaPermissionMode {
        self.permission_mode
    }

    /// Return the optional capability ceiling.
    #[must_use]
    pub fn capability_manifest(&self) -> Option<&Path> {
        self.capability_manifest.as_deref()
    }

    /// Build the exact private-daemon serve arguments for one socket.
    #[must_use]
    pub fn serve_args(&self, socket_path: &Path) -> Vec<String> {
        let mut args = vec![
            "serve".to_owned(),
            "--embedded".to_owned(),
            "--socket".to_owned(),
            socket_path.to_string_lossy().into_owned(),
            "--no-permissions-gate".to_owned(),
            "--permission-mode".to_owned(),
            self.permission_mode.as_str().to_owned(),
        ];
        if self.permission_mode == EmbeddedCuaPermissionMode::Unrestricted {
            args.push("--dangerously-bypass-approvals".to_owned());
        }
        if let Some(manifest) = self.capability_manifest.as_deref() {
            args.push("--capability-manifest".to_owned());
            args.push(manifest.to_string_lossy().into_owned());
            args.push("--approve-capability-manifest".to_owned());
        }
        build_mcp_invocation_args(&args, self.no_overlay)
    }
}

fn validate_capability_manifest_path(path: &Path) -> HermesResult<()> {
    let raw = path.as_os_str().to_str().ok_or_else(|| {
        HermesError::Validation("capability manifest path must be valid UTF-8".to_owned())
    })?;
    if raw.trim().is_empty() {
        return Err(HermesError::Validation(
            "capability manifest path must not be empty".to_owned(),
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "capability manifest path must not contain control characters or NUL".to_owned(),
        ));
    }
    Ok(())
}

/// Explicit wall-clock and attempt limits for daemon lifecycle operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CuaDaemonProbeBudget {
    start_timeout: Duration,
    stop_timeout: Duration,
    max_probe_attempts: u32,
    poll_interval: Duration,
    late_bind_grace: Duration,
}

impl CuaDaemonProbeBudget {
    /// Construct a fully bounded lifecycle budget.
    ///
    /// Probe cadence is fixed at 100 ms. Late-bind grace may be shortened from
    /// 120 seconds, including to zero, but never extended.
    pub fn new(
        start_timeout: Duration,
        stop_timeout: Duration,
        max_probe_attempts: u32,
        poll_interval: Duration,
        late_bind_grace: Duration,
    ) -> HermesResult<Self> {
        if start_timeout < Duration::from_millis(1)
            || start_timeout > Duration::from_secs(CUA_DRIVER_START_TIMEOUT_SECS)
        {
            return Err(HermesError::Validation(format!(
                "daemon start timeout must be between 1 ms and {CUA_DRIVER_START_TIMEOUT_SECS} seconds"
            )));
        }
        if stop_timeout < Duration::from_millis(1)
            || stop_timeout > Duration::from_secs(CUA_DRIVER_STOP_TIMEOUT_SECS)
        {
            return Err(HermesError::Validation(format!(
                "daemon stop timeout must be between 1 ms and {CUA_DRIVER_STOP_TIMEOUT_SECS} seconds"
            )));
        }
        if !(1..=CUA_DRIVER_MAX_PROBE_ATTEMPTS).contains(&max_probe_attempts) {
            return Err(HermesError::Validation(format!(
                "daemon probe attempts must be between 1 and {CUA_DRIVER_MAX_PROBE_ATTEMPTS}"
            )));
        }
        if poll_interval != CUA_DRIVER_PROBE_INTERVAL {
            return Err(HermesError::Validation(
                "daemon probe interval must be exactly 100 ms".to_owned(),
            ));
        }
        if late_bind_grace > Duration::from_secs(CUA_DRIVER_LATE_BIND_GRACE_SECS) {
            return Err(HermesError::Validation(format!(
                "daemon late-bind grace must not exceed {CUA_DRIVER_LATE_BIND_GRACE_SECS} seconds"
            )));
        }
        Ok(Self {
            start_timeout,
            stop_timeout,
            max_probe_attempts,
            poll_interval,
            late_bind_grace,
        })
    }

    /// Maximum startup wait.
    #[must_use]
    pub const fn start_timeout(self) -> Duration {
        self.start_timeout
    }

    /// Maximum stop wait.
    #[must_use]
    pub const fn stop_timeout(self) -> Duration {
        self.stop_timeout
    }

    /// Maximum probes per operation.
    #[must_use]
    pub const fn max_probe_attempts(self) -> u32 {
        self.max_probe_attempts
    }

    /// Fixed delay between readiness attempts.
    #[must_use]
    pub const fn poll_interval(self) -> Duration {
        self.poll_interval
    }

    /// Grace period for an unbound socket belonging to a recent marker.
    #[must_use]
    pub const fn late_bind_grace_secs(self) -> u64 {
        self.late_bind_grace.as_secs()
    }

    const fn late_bind_grace(self) -> Duration {
        self.late_bind_grace
    }
}

impl Default for CuaDaemonProbeBudget {
    fn default() -> Self {
        Self {
            start_timeout: Duration::from_secs(CUA_DRIVER_START_TIMEOUT_SECS),
            stop_timeout: Duration::from_secs(CUA_DRIVER_STOP_TIMEOUT_SECS),
            max_probe_attempts: CUA_DRIVER_MAX_PROBE_ATTEMPTS,
            poll_interval: CUA_DRIVER_PROBE_INTERVAL,
            late_bind_grace: Duration::from_secs(CUA_DRIVER_LATE_BIND_GRACE_SECS),
        }
    }
}

/// Validate the lowercase hexadecimal token used in socket and marker names.
pub fn validate_daemon_token(token: &str) -> HermesResult<()> {
    if !(16..=32).contains(&token.len())
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(HermesError::Validation(
            "daemon token must contain 16 to 32 lowercase hexadecimal characters".to_owned(),
        ));
    }
    Ok(())
}

/// Derive the socket path after validating the daemon token.
pub fn cua_socket_path_for_token(base_dir: &Path, token: &str) -> HermesResult<PathBuf> {
    validate_daemon_token(token)?;
    Ok(base_dir.join(format!("hc-{token}.sock")))
}

/// Derive the owner-lock marker path after validating the daemon token.
pub fn cua_lock_path_for_token(base_dir: &Path, token: &str) -> HermesResult<PathBuf> {
    validate_daemon_token(token)?;
    Ok(base_dir.join(format!("{token}.lock")))
}

/// Rebuild the minimal child environment for the current host platform.
///
/// The explicit runtime allowlist is deliberately narrower than the generic
/// process denylist. Entries such as `PATH`, `HOME`, and Windows system roots
/// are required by the driver and are allowed here by exact name despite their
/// broader process-execution significance. Every other dangerous key is denied.
/// The search path keeps only host-native absolute entries: a relative entry
/// would be resolved from whatever directory the driver happens to be in, and
/// a drive-relative POSIX entry is not absolute on Windows.
#[must_use]
pub fn sanitize_cua_driver_env(source_env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    sanitize_cua_driver_env_for_platform(CuaDriverPlatform::current(), source_env)
}

/// Rebuild the minimal child environment for one explicit platform contract.
///
/// The key allowlist is identical on every host. `PATH` filtering follows the
/// selected platform's separator and absolute-path rules: POSIX `:`-separated
/// entries that start with `/` for macOS, Linux, and other POSIX hosts, and
/// native absolute entries for Windows. A fixed platform keeps golden contract
/// evaluation independent of the host running the tests.
#[must_use]
pub fn sanitize_cua_driver_env_for_platform(
    platform: CuaDriverPlatform,
    source_env: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    const SAFE_KEYS: [&str; 15] = [
        "PATH",
        "HOME",
        "USER",
        "TMPDIR",
        "LANG",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "TERM",
        "SYSTEMROOT",
        "COMSPEC",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
    ];
    const SAFE_LOCALE_KEYS: [&str; 13] = [
        "LC_ALL",
        "LC_CTYPE",
        "LC_COLLATE",
        "LC_MESSAGES",
        "LC_MONETARY",
        "LC_NUMERIC",
        "LC_TIME",
        "LC_PAPER",
        "LC_NAME",
        "LC_ADDRESS",
        "LC_TELEPHONE",
        "LC_MEASUREMENT",
        "LC_IDENTIFICATION",
    ];
    let mut sanitized = BTreeMap::new();
    for (key, value) in source_env {
        let normalized = key.to_ascii_uppercase();
        let explicitly_required = SAFE_KEYS.contains(&normalized.as_str());
        let safe = explicitly_required || SAFE_LOCALE_KEYS.contains(&normalized.as_str());
        if !safe
            || (is_dangerous_env_key(&normalized) && !explicitly_required)
            || validate_env_entry(&normalized, value).is_err()
        {
            continue;
        }
        sanitized.insert(normalized, value.clone());
    }
    // The search path decides where the driver finds every helper it starts,
    // so it keeps only absolute entries: a relative entry would be resolved
    // from whatever directory the driver happens to be in.
    if let Some(path) = sanitized.get("PATH").cloned() {
        match absolute_search_path(platform, OsStr::new(&path)) {
            Some(filtered) => {
                sanitized.insert("PATH".to_owned(), filtered.to_string_lossy().into_owned());
            }
            None => {
                sanitized.remove("PATH");
            }
        }
    }
    sanitized
}

/// Keep only the absolute entries of a `PATH`-style value for `platform`.
fn absolute_search_path(platform: CuaDriverPlatform, value: &OsStr) -> Option<OsString> {
    match platform {
        CuaDriverPlatform::Windows => windows_absolute_search_path(value),
        CuaDriverPlatform::MacOs | CuaDriverPlatform::Linux | CuaDriverPlatform::Other => {
            posix_absolute_search_path(value)
        }
    }
}

/// Keep only POSIX absolute entries of a `:`-separated `PATH` value.
fn posix_absolute_search_path(value: &OsStr) -> Option<OsString> {
    let value = value.to_str()?;
    let kept: Vec<&str> = value
        .split(':')
        .filter(|entry| entry.starts_with('/'))
        .collect();
    (!kept.is_empty()).then(|| OsString::from(kept.join(":")))
}

/// Keep only native absolute entries of a Windows `;`-separated `PATH` value.
///
/// On Windows, host path rules are authoritative so the sanitized value
/// matches what the child process observes.
#[cfg(windows)]
fn windows_absolute_search_path(value: &OsStr) -> Option<OsString> {
    let kept: Vec<PathBuf> = std::env::split_paths(value)
        .filter(|entry| entry.is_absolute())
        .collect();
    (!kept.is_empty())
        .then(|| std::env::join_paths(kept).ok())
        .flatten()
}

/// Keep only native absolute entries of a Windows `;`-separated `PATH` value.
///
/// Non-Windows hosts cannot use `Path::is_absolute` for Windows syntax, so the
/// drive-letter and UNC forms are validated directly for explicit contract
/// checks.
#[cfg(not(windows))]
fn windows_absolute_search_path(value: &OsStr) -> Option<OsString> {
    let value = value.to_str()?;
    let mut kept: Vec<&str> = Vec::new();
    for entry in value.split(';') {
        if windows_absolute_entry(entry) {
            kept.push(entry);
        }
    }
    (!kept.is_empty()).then(|| OsString::from(kept.join(";")))
}

/// Whether `entry` is an absolute Windows drive or UNC path.
#[cfg(not(windows))]
fn windows_absolute_entry(entry: &str) -> bool {
    let bytes = entry.as_bytes();
    let valid_prefix = matches!(bytes.first(), Some(first) if first.is_ascii_alphabetic())
        && bytes.get(1) == Some(&b':')
        && matches!(bytes.get(2), Some(b'/' | b'\\'));
    if valid_prefix {
        return true;
    }
    let Some(rest) = entry
        .strip_prefix(r"\\")
        .or_else(|| entry.strip_prefix("//"))
    else {
        return false;
    };
    rest.split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .count()
        >= 2
}

/// Bounded output from one finished direct-argv command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuaDriverRunOutput {
    /// Process exit code, absent when no exit status was observed.
    pub exit_code: Option<i32>,
    /// Bounded captured standard output.
    pub stdout: Vec<u8>,
    /// Bounded captured standard error.
    pub stderr: Vec<u8>,
    /// Whether output was capped, a reader failed to drain, or the process timed out.
    pub truncated: bool,
    /// Whether the command deadline was exhausted.
    pub timed_out: bool,
}

impl CuaDriverRunOutput {
    /// Whether the command completed successfully before its deadline.
    #[must_use]
    pub const fn success(&self) -> bool {
        !self.timed_out && matches!(self.exit_code, Some(0))
    }
}

/// Live child abstraction retained by the daemon controller.
pub trait CuaDriverChild: Send {
    /// Observe an exit code without blocking, or `None` while still running.
    fn try_exit_code(&mut self) -> HermesResult<Option<i32>>;
    /// Terminate and reap the direct child without invoking a shell.
    fn kill_and_wait(&mut self) -> HermesResult<()>;
}

/// Cross-platform process and socket operations used by the daemon controller.
pub trait CuaDriverProcessRunner: Send + Sync {
    /// Run one bounded argv-only command with a freshly sanitized environment.
    fn run_argv(
        &self,
        argv: &[OsString],
        source_env: &BTreeMap<String, String>,
        timeout: Duration,
        max_output_bytes: usize,
    ) -> HermesResult<CuaDriverRunOutput>;

    /// Start a retained daemon process without waiting for its normal exit.
    fn spawn_argv(
        &self,
        argv: &[OsString],
        source_env: &BTreeMap<String, String>,
    ) -> HermesResult<Box<dyn CuaDriverChild>>;

    /// Probe daemon readiness on its private socket within a bounded timeout.
    fn socket_listening(
        &self,
        driver_command: &Path,
        socket_path: &Path,
        source_env: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> HermesResult<bool>;

    /// Stop, verify, and retire a socket, optionally removing its owner marker.
    fn retire_socket_and_marker(
        &self,
        driver_command: &Path,
        socket_path: &Path,
        marker_path: &Path,
        source_env: &BTreeMap<String, String>,
        budget: &CuaDaemonProbeBudget,
        remove_marker: bool,
    ) -> HermesResult<bool> {
        retire_socket_and_marker_with(
            self,
            driver_command,
            socket_path,
            marker_path,
            source_env,
            budget,
            remove_marker,
        )
    }

    /// Wait between probes. Deterministic runners can account for time without sleeping.
    fn probe_sleep(&self, interval: Duration) {
        thread::sleep(interval);
    }
}

/// Real direct-argv process runner with no shell interpretation.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemCuaDriverRunner;

impl CuaDriverProcessRunner for SystemCuaDriverRunner {
    fn run_argv(
        &self,
        argv: &[OsString],
        source_env: &BTreeMap<String, String>,
        timeout: Duration,
        max_output_bytes: usize,
    ) -> HermesResult<CuaDriverRunOutput> {
        run_bounded_argv(argv, source_env, timeout, max_output_bytes)
    }

    fn spawn_argv(
        &self,
        argv: &[OsString],
        source_env: &BTreeMap<String, String>,
    ) -> HermesResult<Box<dyn CuaDriverChild>> {
        let (program, tail_args) = argv.split_first().ok_or_else(|| {
            HermesError::Validation("daemon launch argv must not be empty".to_owned())
        })?;
        let child = direct_command(program, tail_args, source_env)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| {
                HermesError::Tool(format!("failed to launch embedded cua-driver: {error}"))
            })?;
        Ok(Box::new(SystemCuaDriverChild { child: Some(child) }))
    }

    fn socket_listening(
        &self,
        driver_command: &Path,
        socket_path: &Path,
        source_env: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> HermesResult<bool> {
        let argv = vec![
            driver_command.as_os_str().to_owned(),
            OsString::from("status"),
            OsString::from("--socket"),
            socket_path.as_os_str().to_owned(),
        ];
        let output = self.run_argv(&argv, source_env, timeout, CUA_DRIVER_MAX_CODESIGN_BYTES)?;
        if output.success() {
            return Ok(true);
        }
        if !output.timed_out && !socket_exists(socket_path) {
            return Ok(false);
        }
        let mut diagnostic = output.stdout;
        diagnostic.extend_from_slice(&output.stderr);
        let diagnostic = String::from_utf8_lossy(&diagnostic).to_ascii_lowercase();
        if !output.timed_out && diagnostic.contains("not running") {
            return Ok(false);
        }
        Err(HermesError::Tool(
            "cua-driver socket probe did not establish a definitive inactive state".to_owned(),
        ))
    }
}

#[derive(Debug)]
struct SystemCuaDriverChild {
    child: Option<Child>,
}

impl CuaDriverChild for SystemCuaDriverChild {
    fn try_exit_code(&mut self) -> HermesResult<Option<i32>> {
        let Some(child) = self.child.as_mut() else {
            return Ok(Some(0));
        };
        match child.try_wait()? {
            Some(status) => {
                self.child = None;
                Ok(Some(exit_code(status)))
            }
            None => Ok(None),
        }
    }

    fn kill_and_wait(&mut self) -> HermesResult<()> {
        let Some(child) = self.child.as_mut() else {
            return Ok(());
        };
        if child.try_wait()?.is_none() {
            child.kill()?;
            child.wait()?;
        }
        self.child = None;
        Ok(())
    }
}

impl Drop for SystemCuaDriverChild {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut()
            && child.try_wait().ok().flatten().is_none()
        {
            let _kill_result = child.kill();
            let _wait_result = child.wait();
        }
        self.child = None;
    }
}

fn direct_command(
    program: &OsStr,
    args: &[OsString],
    source_env: &BTreeMap<String, String>,
) -> Command {
    let mut command = Command::new(program);
    command
        .args(args)
        .env_clear()
        .envs(sanitize_cua_driver_env(source_env))
        .stdin(Stdio::null());
    // A dedicated group lets a timed-out command be ended together with
    // every process it started.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
}

/// End a command and every process it started, then reap it and return the
/// status the command ended with.
fn terminate_command_tree(child: &mut Child) -> Option<ExitStatus> {
    #[cfg(unix)]
    {
        use rustix::process::{Pid, Signal};

        if let Some(group) = i32::try_from(child.id()).ok().and_then(Pid::from_raw) {
            let _ = rustix::process::kill_process_group(group, Signal::KILL);
        }
    }
    let _ = child.kill();
    child.wait().ok()
}

fn run_bounded_argv(
    argv: &[OsString],
    source_env: &BTreeMap<String, String>,
    timeout: Duration,
    max_output_bytes: usize,
) -> HermesResult<CuaDriverRunOutput> {
    if timeout.is_zero() {
        return Err(HermesError::Validation(
            "cua-driver command timeout must be positive".to_owned(),
        ));
    }
    let (program, tail_args) = argv.split_first().ok_or_else(|| {
        HermesError::Validation("cua-driver command argv must not be empty".to_owned())
    })?;
    let mut child = direct_command(program, tail_args, source_env)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| HermesError::Tool(format!("failed to run cua-driver command: {error}")))?;
    // From here on every early exit ends the command, so no path can leave
    // it running without a reader on its pipes.
    let pipes = child.stdout.take().zip(child.stderr.take());
    let Some((stdout, stderr)) = pipes else {
        terminate_command_tree(&mut child);
        return Err(HermesError::Tool(
            "cua-driver standard output pipes were unavailable".to_owned(),
        ));
    };
    let stdout_receiver = spawn_bounded_reader(stdout, max_output_bytes);
    let stderr_receiver = spawn_bounded_reader(stderr, max_output_bytes);
    let started = Instant::now();
    let mut timed_out = false;
    let outcome = loop {
        match child.try_wait() {
            Ok(Some(exit)) => break Ok(Some(exit)),
            Ok(None) => {}
            Err(error) => break Err(error),
        }
        if started.elapsed() >= timeout {
            timed_out = true;
            break Ok(None);
        }
        thread::sleep(PROCESS_POLL_INTERVAL.min(timeout.saturating_sub(started.elapsed())));
    };
    let status = match outcome {
        Ok(Some(exit)) => Some(exit),
        Ok(None) => terminate_command_tree(&mut child),
        Err(error) => {
            terminate_command_tree(&mut child);
            return Err(error.into());
        }
    };
    let (stdout, stdout_truncated) = receive_bounded_reader(&stdout_receiver)?;
    let (stderr, stderr_truncated) = receive_bounded_reader(&stderr_receiver)?;
    Ok(CuaDriverRunOutput {
        exit_code: status.map(exit_code),
        stdout,
        stderr,
        truncated: stdout_truncated || stderr_truncated || timed_out,
        timed_out,
    })
}

type BoundedReaderResult = std::io::Result<(Vec<u8>, bool)>;

fn spawn_bounded_reader<R>(mut reader: R, maximum: usize) -> mpsc::Receiver<BoundedReaderResult>
where
    R: Read + Send + 'static,
{
    let (sender, receiver) = mpsc::sync_channel(1);
    let _reader_thread = thread::Builder::new()
        .name("cua-driver-output".to_owned())
        .spawn(move || {
            let result = read_bounded(&mut reader, maximum);
            let _send_result = sender.send(result);
        });
    receiver
}

fn read_bounded(reader: &mut impl Read, maximum: usize) -> BoundedReaderResult {
    let limit = u64::try_from(maximum).unwrap_or(u64::MAX).saturating_add(1);
    let mut captured = Vec::with_capacity(maximum.min(4096));
    reader.take(limit).read_to_end(&mut captured)?;
    let truncated = captured.len() > maximum;
    captured.truncate(maximum);
    Ok((captured, truncated))
}

fn receive_bounded_reader(
    receiver: &mpsc::Receiver<BoundedReaderResult>,
) -> HermesResult<(Vec<u8>, bool)> {
    match receiver.recv_timeout(PROCESS_OUTPUT_DRAIN_TIMEOUT) {
        Ok(Ok((bytes, truncated))) => Ok((bytes, truncated)),
        Ok(Err(error)) => Err(error.into()),
        Err(_) => Ok((Vec::new(), true)),
    }
}

fn exit_code(status: ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

fn reject_hostile_socket_path(socket_path: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(socket_path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || metadata.is_dir() {
                Err(HermesError::Security(
                    "daemon socket path must not be a symbolic link or directory".to_owned(),
                ))
            } else {
                Ok(())
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn retire_socket_and_marker_with<R: CuaDriverProcessRunner + ?Sized>(
    runner: &R,
    driver_command: &Path,
    socket_path: &Path,
    marker_path: &Path,
    source_env: &BTreeMap<String, String>,
    budget: &CuaDaemonProbeBudget,
    remove_marker: bool,
) -> HermesResult<bool> {
    reject_hostile_socket_path(socket_path)?;
    let started = Instant::now();
    if socket_exists(socket_path)
        && runner.socket_listening(
            driver_command,
            socket_path,
            source_env,
            remaining_timeout(started, budget.stop_timeout),
        )?
    {
        let argv = vec![
            driver_command.as_os_str().to_owned(),
            OsString::from("stop"),
            OsString::from("--socket"),
            socket_path.as_os_str().to_owned(),
        ];
        let output = runner.run_argv(
            &argv,
            source_env,
            remaining_timeout(started, budget.stop_timeout),
            CUA_DRIVER_MAX_CODESIGN_BYTES,
        )?;
        if !output.success() {
            return Ok(false);
        }
        for attempt in 0..budget.max_probe_attempts {
            let remaining = remaining_timeout(started, budget.stop_timeout);
            if remaining.is_zero() {
                return Ok(false);
            }
            if !runner.socket_listening(
                driver_command,
                socket_path,
                source_env,
                remaining.min(SOCKET_PROBE_TIMEOUT),
            )? {
                break;
            }
            if attempt.saturating_add(1) == budget.max_probe_attempts {
                return Ok(false);
            }
            runner.probe_sleep(
                budget
                    .poll_interval
                    .min(remaining_timeout(started, budget.stop_timeout)),
            );
        }
        if started.elapsed() >= budget.stop_timeout && socket_exists(socket_path) {
            return Ok(false);
        }
    }
    if !remove_plain_entry(socket_path, false)? {
        return Ok(false);
    }
    if remove_marker && !remove_plain_entry(marker_path, true)? {
        return Ok(false);
    }
    Ok(true)
}

fn remaining_timeout(started: Instant, timeout: Duration) -> Duration {
    timeout.saturating_sub(started.elapsed())
}

fn socket_exists(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Ok(_) | Err(_) => true,
    }
}

fn remove_plain_entry(path: &Path, require_file: bool) -> HermesResult<bool> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(true),
        Err(error) => return Err(error.into()),
    };
    let file_type = metadata.file_type();
    if file_type.is_symlink() || metadata.is_dir() || (require_file && !metadata.is_file()) {
        return Ok(false);
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(error) => Err(error.into()),
    }
}

/// A running private daemon and its ownership marker.
pub struct EmbeddedCuaDaemon {
    token: String,
    socket_path: PathBuf,
    marker_path: PathBuf,
    driver_command: PathBuf,
    platform: CuaDriverPlatform,
    ever_ready: bool,
    socket_retired: bool,
    child: Option<Box<dyn CuaDriverChild>>,
    owner_lock: Option<fs::File>,
}

impl EmbeddedCuaDaemon {
    /// Return the validated token bound to this daemon.
    #[must_use]
    pub fn token(&self) -> &str {
        &self.token
    }

    /// Return the private socket path.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Return the owner-lock marker path.
    #[must_use]
    pub fn marker_path(&self) -> &Path {
        &self.marker_path
    }

    /// Return the verified driver executable bound to this daemon.
    #[must_use]
    pub fn driver_command(&self) -> &Path {
        &self.driver_command
    }
}

impl std::fmt::Debug for EmbeddedCuaDaemon {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EmbeddedCuaDaemon")
            .field("token", &"<redacted>")
            .field("socket_path", &"<redacted>")
            .field("marker_path", &"<redacted>")
            .field("driver_command", &self.driver_command)
            .field("platform", &self.platform)
            .field("ever_ready", &self.ever_ready)
            .field("socket_retired", &self.socket_retired)
            .finish_non_exhaustive()
    }
}

/// Deterministic summary of one orphan-reaper pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CuaOrphanReaperReport {
    /// Tokens whose socket and owner marker were fully retired.
    pub reaped: Vec<String>,
    /// Tokens kept because retirement failed or grace still applies.
    pub preserved: Vec<String>,
    /// Tokens with a live owner lock.
    pub active: Vec<String>,
    /// Sorted `.lock` filenames rejected before any path derivation.
    pub invalid_markers: Vec<String>,
}

/// Private daemon lifecycle controller over an injected process runner.
pub struct EmbeddedCuaDaemonController<R> {
    runner: R,
    budget: CuaDaemonProbeBudget,
    platform: CuaDriverPlatform,
    is_wsl: bool,
    environment: BTreeMap<String, String>,
}

impl<R: CuaDriverProcessRunner> EmbeddedCuaDaemonController<R> {
    /// Construct a controller with a validated budget and sanitized source environment.
    #[must_use]
    pub fn new(
        runner: R,
        budget: CuaDaemonProbeBudget,
        platform: CuaDriverPlatform,
        is_wsl: bool,
        source_env: &BTreeMap<String, String>,
    ) -> Self {
        Self {
            runner,
            budget,
            platform,
            is_wsl,
            environment: sanitize_cua_driver_env(source_env),
        }
    }

    /// Borrow the injected runner for lifecycle observation.
    #[must_use]
    pub const fn runner(&self) -> &R {
        &self.runner
    }

    /// Run and validate the driver's manifest under the platform-specific timeout.
    pub fn check_runtime_contract(&self, driver_command: &Path) -> CuaDriverContractStatus {
        let argv = vec![
            driver_command.as_os_str().to_owned(),
            OsString::from("manifest"),
        ];
        let output = match self.runner.run_argv(
            &argv,
            &self.environment,
            self.platform.manifest_timeout(),
            CUA_DRIVER_MAX_MANIFEST_BYTES,
        ) {
            Ok(output) => output,
            Err(error) => {
                return CuaDriverContractStatus::failed(format!("manifest check failed: {error}"));
            }
        };
        if output.timed_out {
            return CuaDriverContractStatus::failed("manifest check timed out");
        }
        if output.truncated {
            return CuaDriverContractStatus::failed(format!(
                "driver manifest exceeds {CUA_DRIVER_MAX_MANIFEST_BYTES} bytes"
            ));
        }
        if !output.success() {
            return CuaDriverContractStatus::failed("manifest command failed");
        }
        let mut status = validate_cua_driver_manifest(&output.stdout, self.is_wsl);
        if status.command.is_none() && status.ready {
            status.command = Some(driver_command.to_path_buf());
        }
        status
    }

    /// Cryptographically verify the exact bundle carrying the selected executable.
    ///
    /// The selected executable and resolved `.app` bundle must not be symbolic
    /// links, and neither they nor their immediate parent directories may be
    /// group- or other-writable. Verification runs `/usr/bin/codesign --verify
    /// --strict`; `--requirement` is included unless `allow_unsigned_driver`
    /// selects the local ad-hoc signing opt-in. Bundle identifier, signing team
    /// when a requirement is enforced, and the reported executable path remain
    /// mandatory in both modes.
    ///
    /// macOS LaunchServices is a same-owner boundary: `/usr/bin/open -a`
    /// resolves and launches the bundle through LaunchServices instead of
    /// executing this path directly. The signature, bundle containment,
    /// executable binding, and post-verification fingerprint re-check constrain
    /// the selected bundle, but another process owned by the same macOS user
    /// can still participate in that LaunchServices launch.
    pub fn verify_macos_app_bundle(
        &self,
        canonical_driver_path: &Path,
        allow_unsigned_driver: bool,
    ) -> HermesResult<PathBuf> {
        const REQUIREMENT: &str = r#"=anchor apple generic and identifier "com.trycua.driver" and (certificate leaf[subject.OU] = "4YEC26S9KF" or certificate leaf[subject.OU] = "YCK386LBJ7" or certificate leaf[subject.OU] = "763K57MW7Z")"#;

        let bundle = resolve_cua_driver_app_bundle_path(canonical_driver_path)?;
        verify_cua_driver_path_security(canonical_driver_path, Some(bundle.as_path()))?;
        let mut verify_argv = vec![
            OsString::from("/usr/bin/codesign"),
            OsString::from("--verify"),
            OsString::from("--strict"),
        ];
        if !allow_unsigned_driver {
            verify_argv.push(OsString::from("--requirement"));
            verify_argv.push(OsString::from(REQUIREMENT));
        }
        verify_argv.push(bundle.as_os_str().to_owned());
        let verification = self.runner.run_argv(
            &verify_argv,
            &self.environment,
            Duration::from_secs(CUA_DRIVER_START_TIMEOUT_SECS),
            CUA_DRIVER_MAX_CODESIGN_BYTES,
        )?;
        if verification.timed_out || verification.truncated {
            return Err(HermesError::Security(
                "CuaDriver.app code-signature verification output was incomplete".to_owned(),
            ));
        }
        if !verification.success() {
            return Err(HermesError::Security(
                "CuaDriver.app failed cryptographic code-signature verification".to_owned(),
            ));
        }

        let metadata_argv = vec![
            OsString::from("/usr/bin/codesign"),
            OsString::from("-dv"),
            bundle.as_os_str().to_owned(),
        ];
        let metadata = self.runner.run_argv(
            &metadata_argv,
            &self.environment,
            Duration::from_secs(CUA_DRIVER_START_TIMEOUT_SECS),
            CUA_DRIVER_MAX_CODESIGN_BYTES,
        )?;
        if metadata.timed_out || metadata.truncated {
            return Err(HermesError::Security(
                "CuaDriver.app code-signature metadata was incomplete".to_owned(),
            ));
        }
        if !metadata.success() {
            return Err(HermesError::Security(
                "CuaDriver.app code-signature metadata could not be verified".to_owned(),
            ));
        }
        let stderr = String::from_utf8(metadata.stderr).map_err(|_| {
            HermesError::Security("CuaDriver.app signature metadata is not UTF-8".to_owned())
        })?;
        let identity = parse_codesign_identity(&stderr)?;
        verify_parsed_codesign_identity(&identity, allow_unsigned_driver)?;
        verify_codesign_executable(&identity, canonical_driver_path)?;
        Ok(bundle)
    }

    /// Start a private daemon and stop at the first ready socket or the hard budget.
    pub fn start_embedded_daemon(
        &self,
        driver_command: &Path,
        base_dir: &Path,
        token: &str,
        config: &EmbeddedCuaDaemonConfig,
    ) -> HermesResult<EmbeddedCuaDaemon> {
        self.start_embedded_daemon_with_unsigned(driver_command, base_dir, token, config, false)
    }

    /// Start with an explicit ad-hoc signed local-build opt-in.
    ///
    /// Cryptographic bundle integrity, exact identity, and executable matching
    /// remain mandatory. This opt-in never accepts tampered or corrupt bundles.
    pub fn start_embedded_daemon_with_unsigned(
        &self,
        driver_command: &Path,
        base_dir: &Path,
        token: &str,
        config: &EmbeddedCuaDaemonConfig,
        allow_unsigned_driver: bool,
    ) -> HermesResult<EmbeddedCuaDaemon> {
        let socket_path = cua_socket_path_for_token(base_dir, token)?;
        let marker_path = cua_lock_path_for_token(base_dir, token)?;
        #[cfg(unix)]
        let fingerprint = capture_executable_fingerprint(driver_command)?;
        let macos_bundle = if self.platform == CuaDriverPlatform::MacOs {
            Some(self.verify_macos_app_bundle(driver_command, allow_unsigned_driver)?)
        } else {
            verify_cua_driver_path_security(driver_command, None)?;
            None
        };
        #[cfg(unix)]
        verify_executable_fingerprint(
            driver_command,
            fingerprint.as_ref(),
            "during code-signature verification",
        )?;
        let status = self.check_runtime_contract(driver_command);
        if !status.ready {
            return Err(HermesError::Security(status.reason.unwrap_or_else(|| {
                "cua-driver runtime contract is incomplete".to_owned()
            })));
        }
        verify_manifest_command(
            driver_command,
            status.command.as_deref(),
            macos_bundle.as_deref(),
        )?;
        let command = driver_command.to_path_buf();
        ensure_owner_directory(base_dir)?;
        reject_hostile_socket_path(&socket_path)?;
        let _reap_report = self.reap_orphaned_daemons(&command, base_dir, SystemTime::now())?;
        let serve_args = config.serve_args(&socket_path);
        let argv = if let Some(bundle) = macos_bundle {
            let mut argv = vec![
                OsString::from("/usr/bin/open"),
                OsString::from("-n"),
                OsString::from("-g"),
                OsString::from("-a"),
                bundle.as_os_str().to_owned(),
                OsString::from("--args"),
            ];
            argv.extend(serve_args.into_iter().map(OsString::from));
            argv
        } else {
            let mut argv = vec![command.as_os_str().to_owned()];
            argv.extend(serve_args.into_iter().map(OsString::from));
            argv
        };
        let owner_lock = create_owner_lock(&marker_path)?;
        #[cfg(unix)]
        if let Err(error) = verify_executable_fingerprint(
            driver_command,
            fingerprint.as_ref(),
            "between verification and launch",
        ) {
            drop(owner_lock);
            let _marker_removed = remove_plain_entry(&marker_path, true);
            return Err(error);
        }
        let child = match self.runner.spawn_argv(&argv, &self.environment) {
            Ok(child) => child,
            Err(error) => {
                drop(owner_lock);
                let _marker_removed = remove_plain_entry(&marker_path, true);
                return Err(error);
            }
        };
        let mut daemon = EmbeddedCuaDaemon {
            token: token.to_owned(),
            socket_path,
            marker_path,
            driver_command: command,
            platform: self.platform,
            ever_ready: false,
            socket_retired: false,
            child: Some(child),
            owner_lock: Some(owner_lock),
        };
        let started = Instant::now();
        for attempt in 0..self.budget.max_probe_attempts {
            let remaining = self.budget.start_timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break;
            }
            if let Some(child) = daemon.child.as_mut()
                && let Some(exit_code) = child.try_exit_code()?
                && (self.platform != CuaDriverPlatform::MacOs || exit_code != 0)
            {
                let failure = HermesError::Tool(format!(
                    "embedded cua-driver exited during startup with code {exit_code}"
                ));
                return Err(self.finish_failed_start(daemon, failure));
            }
            if let Err(error) = reject_hostile_socket_path(daemon.socket_path()) {
                return Err(self.finish_failed_start(daemon, error));
            }
            let listening = match self.runner.socket_listening(
                daemon.driver_command(),
                daemon.socket_path(),
                &self.environment,
                remaining.min(SOCKET_PROBE_TIMEOUT),
            ) {
                Ok(listening) => listening,
                Err(error @ HermesError::Security(_)) => {
                    return Err(self.finish_failed_start(daemon, error));
                }
                Err(_) => false,
            };
            if listening {
                daemon.ever_ready = true;
                return Ok(daemon);
            }
            if attempt.saturating_add(1) < self.budget.max_probe_attempts {
                self.runner.probe_sleep(
                    self.budget
                        .poll_interval
                        .min(self.budget.start_timeout.saturating_sub(started.elapsed())),
                );
            }
        }
        let failure = HermesError::Timeout(format!(
            "embedded cua-driver did not become ready after {} probe attempt(s) within {} second(s)",
            self.budget.max_probe_attempts,
            self.budget.start_timeout.as_secs()
        ));
        Err(self.finish_failed_start(daemon, failure))
    }

    fn finish_failed_start(
        &self,
        mut daemon: EmbeddedCuaDaemon,
        failure: HermesError,
    ) -> HermesError {
        let _retired = self.runner.retire_socket_and_marker(
            daemon.driver_command(),
            daemon.socket_path(),
            daemon.marker_path(),
            &self.environment,
            &self.budget,
            false,
        );
        if let Some(child) = daemon.child.as_mut() {
            let _kill_result = child.kill_and_wait();
        }
        daemon.child = None;
        daemon.owner_lock = None;
        failure
    }

    /// Stop a private daemon and remove its marker only after a verified retirement.
    pub fn stop_embedded_daemon(&self, daemon: &mut EmbeddedCuaDaemon) -> HermesResult<bool> {
        if daemon.ever_ready
            && daemon.platform == CuaDriverPlatform::MacOs
            && !daemon.socket_retired
            && !socket_exists(daemon.socket_path())
        {
            // A ready macOS daemon launched through LaunchServices may have
            // detached from the retained child while still owning the marker.
            // Removing the marker here would silently disown a live process.
            return Ok(false);
        }
        if !daemon.socket_retired {
            // The marker and owner lock survive until the retained child is
            // terminated, so a failed kill can be retried without disowning it.
            let retired = self.runner.retire_socket_and_marker(
                daemon.driver_command(),
                daemon.socket_path(),
                daemon.marker_path(),
                &self.environment,
                &self.budget,
                false,
            )?;
            if retired {
                daemon.socket_retired = true;
            }
        }
        let child_result = match daemon.child.as_mut() {
            Some(child) => child.kill_and_wait(),
            None => Ok(()),
        };
        if child_result.is_ok() {
            daemon.child = None;
        }
        if daemon.socket_retired && child_result.is_ok() {
            if daemon.ever_ready && !remove_plain_entry(&daemon.marker_path, true)? {
                return Ok(false);
            }
            daemon.owner_lock = None;
            daemon.ever_ready = false;
        }
        child_result.map(|()| daemon.socket_retired)
    }

    /// Reap unowned daemons without guessing socket paths or deleting live markers.
    pub fn reap_orphaned_daemons(
        &self,
        driver_command: &Path,
        base_dir: &Path,
        now: SystemTime,
    ) -> HermesResult<CuaOrphanReaperReport> {
        let mut report = CuaOrphanReaperReport::default();
        match fs::symlink_metadata(base_dir) {
            Ok(metadata) => validate_owner_directory(&metadata)?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(report),
            Err(error) => return Err(error.into()),
        }
        let mut entries = match fs::read_dir(base_dir) {
            Ok(entries) => entries.collect::<Result<Vec<_>, _>>()?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(report),
            Err(error) => return Err(error.into()),
        };
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let marker_name = entry.file_name().to_string_lossy().into_owned();
            let Some(token) = marker_name.strip_suffix(".lock") else {
                continue;
            };
            if validate_daemon_token(token).is_err() {
                report.invalid_markers.push(marker_name);
                continue;
            }
            let marker_path = entry.path();
            let Ok(metadata) = fs::symlink_metadata(&marker_path) else {
                report.preserved.push(token.to_owned());
                continue;
            };
            if !metadata.is_file() || metadata.file_type().is_symlink() {
                report.preserved.push(token.to_owned());
                continue;
            }
            let Ok(owner_lock) = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&marker_path)
            else {
                report.preserved.push(token.to_owned());
                continue;
            };
            match owner_lock.try_lock() {
                Ok(()) => {}
                Err(fs::TryLockError::WouldBlock) => {
                    report.active.push(token.to_owned());
                    continue;
                }
                Err(fs::TryLockError::Error(_)) => {
                    report.preserved.push(token.to_owned());
                    continue;
                }
            }
            let socket_path = cua_socket_path_for_token(base_dir, token)?;
            let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let age = now.duration_since(modified).unwrap_or(Duration::ZERO);
            if !socket_exists(&socket_path) && age < self.budget.late_bind_grace() {
                report.preserved.push(token.to_owned());
                continue;
            }
            let retired = self.runner.retire_socket_and_marker(
                driver_command,
                &socket_path,
                &marker_path,
                &self.environment,
                &self.budget,
                true,
            )?;
            if retired {
                report.reaped.push(token.to_owned());
            } else {
                report.preserved.push(token.to_owned());
            }
            drop(owner_lock);
        }
        Ok(report)
    }
}

pub(crate) fn verify_manifest_command(
    driver_command: &Path,
    advertised_command: Option<&Path>,
    macos_bundle: Option<&Path>,
) -> HermesResult<()> {
    let mismatch = || {
        HermesError::Security(
            "driver manifest command does not match the verified driver executable".to_owned(),
        )
    };
    let advertised_command = advertised_command.ok_or_else(mismatch)?;
    if advertised_command == driver_command {
        return Ok(());
    }
    let Ok(canonical_driver) = fs::canonicalize(driver_command) else {
        return Err(mismatch());
    };
    let Ok(canonical_advertised) = fs::canonicalize(advertised_command) else {
        return Err(mismatch());
    };
    if canonical_advertised != canonical_driver {
        return Err(mismatch());
    }
    if let Some(bundle) = macos_bundle {
        let canonical_bundle = fs::canonicalize(bundle).map_err(|_| mismatch())?;
        let executable_dir = canonical_bundle.join("Contents").join("MacOS");
        if !canonical_driver.starts_with(&executable_dir)
            || !canonical_advertised.starts_with(&executable_dir)
        {
            return Err(mismatch());
        }
    }
    Ok(())
}

fn ensure_owner_directory(base_dir: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(base_dir) {
        Ok(metadata) => validate_owner_directory(&metadata),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            builder.create(base_dir)?;
            let metadata = fs::symlink_metadata(base_dir)?;
            validate_owner_directory(&metadata)
        }
        Err(error) => Err(error.into()),
    }
}

fn validate_owner_directory(metadata: &fs::Metadata) -> HermesResult<()> {
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "daemon owner directory must be a real directory, not a symbolic link".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(HermesError::Security(
                "daemon owner directory must be accessible only by its owner".to_owned(),
            ));
        }
    }
    Ok(())
}

fn create_owner_lock(marker_path: &Path) -> HermesResult<fs::File> {
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(marker_path)?;
    if let Err(error) = lock.try_lock() {
        // The marker was created by this call, so a lock that does not hold
        // must not leave an orphan behind to block the next start.
        let _ = fs::remove_file(marker_path);
        return match error {
            fs::TryLockError::WouldBlock => Err(HermesError::Conflict(
                "daemon owner marker is already locked".to_owned(),
            )),
            fs::TryLockError::Error(error) => Err(error.into()),
        };
    }
    Ok(lock)
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::time::UNIX_EPOCH;

    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    const TOKEN: &str = "aaaa0000aaaa0000";
    const TEST_DRIVER: &str = "/opt/CuaDriver.app/Contents/MacOS/cua-driver";
    type TestResult = Result<(), Box<dyn Error>>;

    #[derive(Debug, Default)]
    struct MockState {
        manifest: Vec<u8>,
        codesign_stderr: String,
        codesign_success: bool,
        run_argvs: Vec<Vec<OsString>>,
        run_timeouts: Vec<Duration>,
        stop_run_timeouts: Vec<Duration>,
        spawn_argvs: Vec<Vec<OsString>>,
        probe_commands: Vec<PathBuf>,
        stop_commands: usize,
        stop_probes: usize,
        socket_probes: usize,
        listen_results: Vec<bool>,
        default_listening: bool,
        replace_driver_on_manifest: Option<PathBuf>,
        replace_driver_on_codesign: Option<PathBuf>,
        kill_failures: usize,
    }

    #[derive(Debug, Clone, Default)]
    struct MockRunner {
        state: Arc<Mutex<MockState>>,
    }

    impl MockRunner {
        fn lock(&self) -> HermesResult<MutexGuard<'_, MockState>> {
            self.state.lock().map_err(|_| {
                HermesError::Tool("deterministic runner state is unavailable".to_owned())
            })
        }

        fn ready_manifest(&self) -> TestResult {
            let mut state = self
                .state
                .lock()
                .map_err(|_| std::io::Error::other("mock lock"))?;
            state.manifest = manifest_bytes("0.20.0")?;
            state.codesign_success = true;
            state.codesign_stderr = format!(
                "Executable={TEST_DRIVER}\nIdentifier=com.trycua.driver\nTeamIdentifier=4YEC26S9KF\n"
            );
            Ok(())
        }

        fn set_manifest_command(&self, command: &str) -> TestResult {
            let mut manifest: Value = serde_json::from_slice(&manifest_bytes("0.20.0")?)?;
            manifest["mcp_invocation"]["command"] = json!(command);
            self.lock()?.manifest = serde_json::to_vec(&manifest)?;
            Ok(())
        }

        fn set_listening(&self, values: &[bool], default_listening: bool) -> TestResult {
            let mut state = self
                .state
                .lock()
                .map_err(|_| std::io::Error::other("mock lock"))?;
            state.socket_probes = 0;
            state.stop_probes = 0;
            state.listen_results = values.to_vec();
            state.default_listening = default_listening;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockChild {
        status: Arc<Mutex<Option<i32>>>,
        kill_attempts: Arc<Mutex<usize>>,
        kill_failures: usize,
    }

    impl CuaDriverChild for MockChild {
        fn try_exit_code(&mut self) -> HermesResult<Option<i32>> {
            self.status
                .lock()
                .map(|status| *status)
                .map_err(|_| HermesError::Tool("child state is unavailable".to_owned()))
        }

        fn kill_and_wait(&mut self) -> HermesResult<()> {
            let mut attempts = self
                .kill_attempts
                .lock()
                .map_err(|_| HermesError::Tool("child state is unavailable".to_owned()))?;
            *attempts = attempts.saturating_add(1);
            if *attempts <= self.kill_failures {
                return Err(HermesError::Tool(
                    "mock child termination failed".to_owned(),
                ));
            }
            *self
                .status
                .lock()
                .map_err(|_| HermesError::Tool("child state is unavailable".to_owned()))? = Some(0);
            Ok(())
        }
    }

    impl CuaDriverProcessRunner for MockRunner {
        fn run_argv(
            &self,
            argv: &[OsString],
            _source_env: &BTreeMap<String, String>,
            timeout: Duration,
            _max_output_bytes: usize,
        ) -> HermesResult<CuaDriverRunOutput> {
            let mut state = self.lock()?;
            state.run_argvs.push(argv.to_vec());
            state.run_timeouts.push(timeout);
            match argv.get(1).and_then(|arg| arg.to_str()) {
                Some("manifest") => {
                    if let Some(path) = state.replace_driver_on_manifest.take() {
                        fs::write(&path, b"replacement driver after verification")?;
                    }
                    Ok(CuaDriverRunOutput {
                        exit_code: Some(0),
                        stdout: state.manifest.clone(),
                        stderr: Vec::new(),
                        truncated: false,
                        timed_out: false,
                    })
                }
                Some("--verify") => {
                    if let Some(path) = state.replace_driver_on_codesign.take() {
                        fs::write(&path, b"replacement driver during codesign")?;
                    }
                    Ok(CuaDriverRunOutput {
                        exit_code: Some(i32::from(!state.codesign_success)),
                        stdout: Vec::new(),
                        stderr: Vec::new(),
                        truncated: false,
                        timed_out: false,
                    })
                }
                Some("-dv") => {
                    if let Some(path) = state.replace_driver_on_codesign.take() {
                        fs::write(&path, b"replacement driver during codesign")?;
                    }
                    Ok(CuaDriverRunOutput {
                        exit_code: Some(i32::from(!state.codesign_success)),
                        stdout: Vec::new(),
                        stderr: state.codesign_stderr.as_bytes().to_vec(),
                        truncated: false,
                        timed_out: false,
                    })
                }
                Some("stop") => {
                    state.stop_commands += 1;
                    state.stop_run_timeouts.push(timeout);
                    state.stop_probes = state.socket_probes;
                    Ok(CuaDriverRunOutput {
                        exit_code: Some(0),
                        stdout: Vec::new(),
                        stderr: Vec::new(),
                        truncated: false,
                        timed_out: false,
                    })
                }
                _ => Ok(CuaDriverRunOutput {
                    exit_code: Some(0),
                    stdout: Vec::new(),
                    stderr: Vec::new(),
                    truncated: false,
                    timed_out: false,
                }),
            }
        }

        fn spawn_argv(
            &self,
            argv: &[OsString],
            _source_env: &BTreeMap<String, String>,
        ) -> HermesResult<Box<dyn CuaDriverChild>> {
            let kill_failures = {
                let mut state = self.lock()?;
                state.spawn_argvs.push(argv.to_vec());
                state.kill_failures
            };
            Ok(Box::new(MockChild {
                status: Arc::new(Mutex::new(None)),
                kill_attempts: Arc::new(Mutex::new(0)),
                kill_failures,
            }))
        }

        fn socket_listening(
            &self,
            driver_command: &Path,
            _socket_path: &Path,
            _source_env: &BTreeMap<String, String>,
            _timeout: Duration,
        ) -> HermesResult<bool> {
            let mut state = self.lock()?;
            state.probe_commands.push(driver_command.to_path_buf());
            let index = state.socket_probes;
            state.socket_probes = state.socket_probes.saturating_add(1);
            Ok(state
                .listen_results
                .get(index)
                .copied()
                .unwrap_or(state.default_listening))
        }

        fn probe_sleep(&self, _interval: Duration) {}
    }

    fn manifest_bytes(version: &str) -> Result<Vec<u8>, Box<dyn Error>> {
        let required = |name: &str, flags: &[&str]| {
            json!({
                "name": name,
                "args": flags.iter().map(|flag| json!({"name": flag})).collect::<Vec<_>>(),
            })
        };
        Ok(serde_json::to_vec(&json!({
            "binary_version": version,
            "mcp_invocation": {
                "command": "/opt/cua-driver",
                "args": ["mcp"]
            },
            "subcommands": [
                required("mcp", &["--socket", "--grant"]),
                required("serve", &["--socket", "--permission-mode", "--capability-manifest", "--approve-capability-manifest", "--embedded"]),
                required("stop", &["--socket"]),
            ]
        }))?)
    }

    fn small_budget() -> Result<CuaDaemonProbeBudget, Box<dyn Error>> {
        Ok(CuaDaemonProbeBudget::new(
            Duration::from_secs(1),
            Duration::from_secs(1),
            2,
            Duration::from_millis(100),
            Duration::from_secs(120),
        )?)
    }

    fn controller(
        runner: MockRunner,
        platform: CuaDriverPlatform,
    ) -> Result<EmbeddedCuaDaemonController<MockRunner>, Box<dyn Error>> {
        Ok(EmbeddedCuaDaemonController::new(
            runner,
            small_budget()?,
            platform,
            false,
            &BTreeMap::new(),
        ))
    }

    /// Ensure `path` is a directory accessible only by its owner.
    ///
    /// Missing directories are created with mode `0o700`; existing ones have
    /// their mode tightened, because temp roots are created with umask
    /// defaults and the daemon contract rejects wider owner directories.
    fn create_private_test_dir(path: &Path) -> TestResult {
        match fs::symlink_metadata(path) {
            Ok(_) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    fs::DirBuilder::new().mode(0o700).create(path)?;
                }
                #[cfg(not(unix))]
                {
                    fs::create_dir(path)?;
                }
            }
            Err(error) => return Err(error.into()),
        }
        Ok(())
    }

    #[test]
    fn manifest_version_invocation_and_missing_item_diagnostics() -> TestResult {
        let status = validate_cua_driver_manifest(&manifest_bytes("v0.20.1-alpha+build")?, false);
        assert!(status.ready, "{status:?}");
        assert_eq!(status.version.as_deref(), Some("v0.20.1-alpha+build"));

        for version in ["0.20.0", "0.20.0+build.1", "0.20.1-rc.1", "1.0.0-0"] {
            let status = validate_cua_driver_manifest(&manifest_bytes(version)?, false);
            assert!(status.ready, "rejected version {version}");
        }
        for version in [
            "0.19.99",
            "0.20.0-rc.1",
            "00.20.0",
            "0.020.0",
            "0.20.00",
            "0.20.0-",
            "0.20.0+",
            "0.20.0-rc..1",
            "0.20.0+build..1",
            "0.20.0-01",
            "0.20.0-rc_1",
            "0.20",
            " 0.20.0",
            "0.20.0 ",
            "1.2.3.4",
            "V1.2.3",
            "not-semver",
        ] {
            let status = validate_cua_driver_manifest(&manifest_bytes(version)?, false);
            assert!(!status.ready, "accepted version {version}");
        }
        let minimum = parse_driver_semver("0.20.0").ok_or("missing release")?;
        let prerelease = parse_driver_semver("0.20.0-rc.1").ok_or("missing prerelease")?;
        let newer_prerelease = parse_driver_semver("0.20.1-rc.1").ok_or("missing newer")?;
        let build = parse_driver_semver("0.20.0+build.1").ok_or("missing build")?;
        assert!(prerelease < minimum);
        assert!(newer_prerelease > minimum);
        assert_eq!(build, minimum);
        let numeric_two = parse_driver_semver("0.20.1-alpha.2").ok_or("missing numeric")?;
        let numeric_ten = parse_driver_semver("0.20.1-alpha.10").ok_or("missing numeric")?;
        assert!(numeric_two < numeric_ten);

        for payload in [b"null".as_slice(), b"{}".as_slice(), b"not-json".as_slice()] {
            assert!(!validate_cua_driver_manifest(payload, false).ready);
        }
        assert!(
            !validate_cua_driver_manifest(
                &vec![b' '; CUA_DRIVER_MAX_MANIFEST_BYTES.saturating_add(1)],
                false,
            )
            .ready
        );

        for arguments in [
            json!([]),
            json!(["mcp", 7]),
            json!(["mcp", ""]),
            json!(["mcp", "   "]),
        ] {
            let mut value: Value = serde_json::from_slice(&manifest_bytes("0.20.0")?)?;
            value["mcp_invocation"]["args"] = arguments;
            assert!(!validate_cua_driver_manifest(&serde_json::to_vec(&value)?, false).ready);
        }

        let mut value: Value = serde_json::from_slice(&manifest_bytes("0.20.0")?)?;
        value["subcommands"] = json!([{"name": "mcp", "args": [{"name": "--socket"}]}]);
        let status = validate_cua_driver_manifest(&serde_json::to_vec(&value)?, false);
        assert_eq!(
            status.missing_items.first().map(String::as_str),
            Some("mcp --grant")
        );
        assert!(status.missing_items.contains(&"stop --socket".to_owned()));
        assert!(
            status
                .reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("driver manifest is missing: "))
        );
        Ok(())
    }

    #[test]
    fn wsl_translation_and_no_overlay_are_explicit_and_idempotent() {
        assert_eq!(
            wsl_windows_path_to_posix(r"C:\Program Files\Cua\cua-driver.exe", true),
            Some("/mnt/c/Program Files/Cua/cua-driver.exe".to_owned())
        );
        assert_eq!(
            wsl_windows_path_to_posix("D:/Drivers/cua-driver.exe", true),
            Some("/mnt/d/Drivers/cua-driver.exe".to_owned())
        );
        assert_eq!(
            wsl_windows_path_to_posix(r"C:\cua-driver.exe", false),
            Some(r"C:\cua-driver.exe".to_owned())
        );
        assert_eq!(
            wsl_windows_path_to_posix("/usr/bin/cua-driver", true),
            Some("/usr/bin/cua-driver".to_owned())
        );
        for path in [r"C:\..\..\tmp\evil.exe", r"C:/tools/./cua-driver.exe"] {
            assert_eq!(wsl_windows_path_to_posix(path, true), None);
            assert_eq!(wsl_windows_path_to_posix(path, false), None);
        }
        let args = vec!["mcp".to_owned()];
        assert_eq!(build_mcp_invocation_args(&args, false), args);
        let appended = build_mcp_invocation_args(&args, true);
        assert_eq!(appended, vec!["mcp", "--no-overlay"]);
        assert_eq!(build_mcp_invocation_args(&appended, true), appended);
        for option in ["--capabilities", "--socket"] {
            let args = vec![
                "mcp".to_owned(),
                option.to_owned(),
                "--no-overlay".to_owned(),
            ];
            assert!(!contains_no_overlay_flag(&args));
            let appended = build_mcp_invocation_args(&args, true);
            assert_eq!(appended.len(), 4);
            assert_eq!(appended.last().map(String::as_str), Some("--no-overlay"));
        }
        assert!(contains_no_overlay_flag(&appended));
    }

    #[test]
    fn bundle_resolution_never_falls_back_to_an_application_install() -> TestResult {
        assert_eq!(
            resolve_cua_driver_app_bundle_path(Path::new(
                "/opt/hermes/CuaDriver.app/Contents/MacOS/cua-driver"
            ))?,
            PathBuf::from("/opt/hermes/CuaDriver.app")
        );
        for invalid in [
            "/usr/local/bin/cua-driver",
            "relative/CuaDriver.app/Contents/MacOS/cua-driver",
            "/tmp/CuaDriver.app/Contents/MacOS/",
            "/tmp/./CuaDriver.app/Contents/MacOS/cua-driver",
            "/tmp/../CuaDriver.app/Contents/MacOS/cua-driver",
            "/.app/Contents/MacOS/cua-driver",
        ] {
            assert!(
                resolve_cua_driver_app_bundle_path(Path::new(invalid)).is_err(),
                "accepted {invalid}"
            );
        }
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn bundle_resolution_accepts_native_windows_paths_and_rejects_mixed_separators() -> TestResult {
        assert_eq!(
            resolve_cua_driver_app_bundle_path(Path::new(
                r"C:\tmp\CuaDriver.app\Contents\MacOS\cua-driver"
            ))?,
            PathBuf::from(r"C:\tmp\CuaDriver.app")
        );
        assert_eq!(
            resolve_cua_driver_app_bundle_path(Path::new(
                "/opt/hermes/CuaDriver.app/Contents/MacOS/cua-driver"
            ))?,
            PathBuf::from("/opt/hermes/CuaDriver.app")
        );
        for invalid in [
            r"C:\tmp\CuaDriver.app/Contents\MacOS\cua-driver",
            r"C:\tmp\./CuaDriver.app\Contents\MacOS\cua-driver",
            r"C:\.app\Contents\MacOS\cua-driver",
            "//opt/CuaDriver.app/Contents/MacOS/cua-driver",
            r"relative\CuaDriver.app\Contents\MacOS\cua-driver",
        ] {
            assert!(
                resolve_cua_driver_app_bundle_path(Path::new(invalid)).is_err(),
                "accepted {invalid}"
            );
        }
        Ok(())
    }

    #[test]
    fn codesign_rejects_duplicate_injected_and_control_character_metadata() -> TestResult {
        for team in CUA_DRIVER_TEAM_IDS {
            let stderr = format!("Identifier=com.trycua.driver\nTeamIdentifier={team}\n");
            verify_codesign_identity(&stderr, false)?;
        }
        let identity = parse_codesign_identity(&format!(
            "Executable={TEST_DRIVER}\nIdentifier=com.trycua.driver\nTeamIdentifier=4YEC26S9KF\n"
        ))?;
        assert_eq!(identity.executable, TEST_DRIVER);
        for duplicate in [
            "Identifier=com.trycua.driver\nIdentifier=com.other.driver\n",
            "TeamIdentifier=not set\nTeamIdentifier=4YEC26S9KF\n",
            "Executable=/opt/cua-driver\nExecutable=/tmp/evil\n",
        ] {
            assert!(parse_codesign_identity(duplicate).is_err());
            assert!(verify_codesign_identity(duplicate, true).is_err());
        }
        for control in ["\0", "\r", "\u{1}"] {
            let metadata =
                format!("Identifier=com.trycua.driver{control}\nTeamIdentifier=4YEC26S9KF\n");
            assert!(parse_codesign_identity(&metadata).is_err());
            assert!(verify_codesign_identity(&metadata, false).is_err());
        }
        assert!(
            verify_codesign_identity(
                "Identifier=com.trycua.driver\nTeamIdentifier=not set\n",
                true,
            )
            .is_ok()
        );
        assert!(
            verify_codesign_identity(
                "Identifier=com.trycua.driver\nTeamIdentifier=not set\n",
                false,
            )
            .is_err()
        );
        assert!(
            verify_codesign_identity("Identifier=other\nTeamIdentifier=4YEC26S9KF\n", false)
                .is_err()
        );
        assert!(verify_codesign_identity("Identifier=com.trycua.driver\n", false).is_err());
        Ok(())
    }

    #[test]
    fn driver_environment_keeps_only_absolute_search_path_entries() {
        #[cfg(windows)]
        let (first, second) = (Path::new(r"C:\Windows\System32"), Path::new(r"C:\Windows"));
        #[cfg(not(windows))]
        let (first, second) = (Path::new("/usr/bin"), Path::new("/bin"));
        let mixed =
            std::env::join_paths([first, Path::new("relative/bin"), Path::new("."), second])
                .unwrap_or_else(|error| panic!("join mixed PATH: {error}"));
        let sanitized = sanitize_cua_driver_env(&BTreeMap::from([(
            "PATH".to_owned(),
            mixed.to_string_lossy().into_owned(),
        )]));
        let expected = std::env::join_paths([first, second])
            .unwrap_or_else(|error| panic!("join expected PATH: {error}"))
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            sanitized.get("PATH").map(String::as_str),
            Some(expected.as_str())
        );
        // A search list with no absolute entry is removed rather than kept.
        let unusable_path = std::env::join_paths([Path::new("relative/bin"), Path::new(".")])
            .unwrap_or_else(|error| panic!("join relative PATH: {error}"));
        let unusable = sanitize_cua_driver_env(&BTreeMap::from([(
            "PATH".to_owned(),
            unusable_path.to_string_lossy().into_owned(),
        )]));
        assert!(!unusable.contains_key("PATH"));

        // Explicit platform contracts are identical regardless of the test host.
        let posix = sanitize_cua_driver_env_for_platform(
            CuaDriverPlatform::MacOs,
            &BTreeMap::from([("PATH".to_owned(), "/usr/bin:relative/bin:.:/bin".to_owned())]),
        );
        assert_eq!(posix.get("PATH").map(String::as_str), Some("/usr/bin:/bin"));
        let windows = sanitize_cua_driver_env_for_platform(
            CuaDriverPlatform::Windows,
            &BTreeMap::from([(
                "PATH".to_owned(),
                r"C:\Windows\System32;relative\bin;.;C:\Windows".to_owned(),
            )]),
        );
        assert_eq!(
            windows.get("PATH").map(String::as_str),
            Some(r"C:\Windows\System32;C:\Windows")
        );
    }

    #[cfg(unix)]
    #[test]
    fn system_runner_ends_a_command_that_outlives_its_deadline() {
        let runner = SystemCuaDriverRunner;
        let environment = BTreeMap::from([("PATH".to_owned(), "/usr/bin:/bin".to_owned())]);
        let shell = OsString::from("/bin/sh");
        if !Path::new(&shell).is_file() {
            return;
        }

        let finished = runner
            .run_argv(
                &[
                    shell.clone(),
                    OsString::from("-c"),
                    OsString::from("echo ok"),
                ],
                &environment,
                Duration::from_secs(10),
                4096,
            )
            .unwrap_or_else(|error| panic!("run echo ok: {error}"));
        assert!(finished.success());
        assert_eq!(String::from_utf8_lossy(&finished.stdout), "ok\n");

        // A command still running at its deadline is ended, with any process
        // it started, and the runner returns instead of waiting for it.
        let started = Instant::now();
        let stalled = runner
            .run_argv(
                &[shell, OsString::from("-c"), OsString::from("sleep 20")],
                &environment,
                Duration::from_millis(200),
                4096,
            )
            .unwrap_or_else(|error| panic!("run sleep 20: {error}"));
        assert!(stalled.timed_out);
        assert!(!stalled.success());
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "a stalled command was not ended: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn environment_and_permission_profiles_retain_only_explicit_contracts() -> TestResult {
        #[cfg(windows)]
        let expected_path = r"C:\Windows\System32";
        #[cfg(not(windows))]
        let expected_path = "/usr/bin";
        let source = BTreeMap::from([
            ("PATH".to_owned(), expected_path.to_owned()),
            ("HOME".to_owned(), "/sandbox/home/user".to_owned()),
            ("LC_ALL".to_owned(), "C".to_owned()),
            ("LC_TIME".to_owned(), "C".to_owned()),
            ("LC_TEST_TOKEN".to_owned(), "drop".to_owned()),
            ("LC_AUTH".to_owned(), "drop".to_owned()),
            ("LC_APIKEY".to_owned(), "drop".to_owned()),
            ("LC_CREDENTIALS".to_owned(), "drop".to_owned()),
            ("LC_PASSWD".to_owned(), "drop".to_owned()),
            ("OPENAI_API_KEY".to_owned(), "drop".to_owned()),
            ("LD_PRELOAD".to_owned(), "drop".to_owned()),
            ("RANDOM_VALUE".to_owned(), "drop".to_owned()),
            ("SYSTEMROOT".to_owned(), r"C:\Windows".to_owned()),
        ]);
        let sanitized = sanitize_cua_driver_env(&source);
        assert_eq!(sanitized.len(), 5);
        assert_eq!(
            sanitized.get("PATH").map(String::as_str),
            Some(expected_path)
        );
        assert!(sanitized.contains_key("HOME"));
        assert!(sanitized.contains_key("LC_ALL"));
        assert!(sanitized.contains_key("LC_TIME"));
        assert!(sanitized.contains_key("SYSTEMROOT"));
        for key in ["LC_AUTH", "LC_APIKEY", "LC_CREDENTIALS", "LC_PASSWD"] {
            assert!(!sanitized.contains_key(key));
        }

        let bounded = EmbeddedCuaDaemonConfig::new(
            EmbeddedCuaPermissionMode::Bounded,
            Some(PathBuf::from("/etc/cua/capabilities.json")),
            true,
        )?;
        let args = bounded.serve_args(Path::new("/tmp/hc-token.sock"));
        assert!(args.contains(&"--approve-capability-manifest".to_owned()));
        assert_eq!(args.last().map(String::as_str), Some("--no-overlay"));
        assert!(
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Bounded, None, false).is_err()
        );
        assert!(
            EmbeddedCuaDaemonConfig::new(
                EmbeddedCuaPermissionMode::Bounded,
                Some(PathBuf::from("bad\npath")),
                false,
            )
            .is_err()
        );
        let unrestricted =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        assert!(
            unrestricted
                .serve_args(Path::new("/tmp/socket"))
                .contains(&"--dangerously-bypass-approvals".to_owned())
        );
        Ok(())
    }

    #[test]
    fn tokens_and_probe_budgets_enforce_hard_bounds() -> TestResult {
        validate_daemon_token(TOKEN)?;
        validate_daemon_token("aaaa0000aaaa0000aaaa0000aaaa0000")?;
        for token in [
            "aaaa0000aaaa000",
            "aaaa0000aaaa000F",
            "../aaaa0000aaaa0000",
            "",
        ] {
            assert!(validate_daemon_token(token).is_err(), "accepted {token}");
            assert!(cua_socket_path_for_token(Path::new("/tmp"), token).is_err());
            assert!(cua_lock_path_for_token(Path::new("/tmp"), token).is_err());
        }
        assert_eq!(
            cua_socket_path_for_token(Path::new("/tmp"), TOKEN)?,
            PathBuf::from("/tmp/hc-aaaa0000aaaa0000.sock")
        );
        assert_eq!(
            cua_lock_path_for_token(Path::new("/tmp"), TOKEN)?,
            PathBuf::from("/tmp/aaaa0000aaaa0000.lock")
        );
        let defaults = CuaDaemonProbeBudget::default();
        assert_eq!(defaults.start_timeout(), Duration::from_secs(15));
        assert_eq!(defaults.stop_timeout(), Duration::from_secs(3));
        assert_eq!(defaults.max_probe_attempts(), 150);
        assert_eq!(defaults.poll_interval(), Duration::from_millis(100));
        assert_eq!(defaults.late_bind_grace_secs(), 120);
        assert!(
            CuaDaemonProbeBudget::new(
                Duration::from_millis(1),
                Duration::from_millis(1),
                1,
                Duration::from_millis(100),
                Duration::from_secs(120),
            )
            .is_ok()
        );
        for (start_timeout, stop_timeout) in [
            (Duration::from_nanos(1), Duration::from_secs(1)),
            (Duration::from_secs(1), Duration::from_nanos(1)),
        ] {
            assert!(
                CuaDaemonProbeBudget::new(
                    start_timeout,
                    stop_timeout,
                    1,
                    Duration::from_millis(100),
                    Duration::from_secs(120),
                )
                .is_err()
            );
        }
        assert!(
            CuaDaemonProbeBudget::new(
                Duration::from_secs(16),
                Duration::from_secs(3),
                1,
                Duration::from_millis(100),
                Duration::from_secs(120),
            )
            .is_err()
        );
        assert!(
            CuaDaemonProbeBudget::new(
                Duration::from_secs(15),
                Duration::from_secs(3),
                151,
                Duration::from_millis(100),
                Duration::from_secs(120),
            )
            .is_err()
        );
        assert!(
            CuaDaemonProbeBudget::new(
                Duration::from_secs(15),
                Duration::from_secs(3),
                1,
                Duration::from_millis(99),
                Duration::from_secs(120),
            )
            .is_err()
        );
        assert!(
            CuaDaemonProbeBudget::new(
                Duration::from_secs(15),
                Duration::from_secs(3),
                1,
                Duration::from_millis(100),
                Duration::from_secs(121),
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn manifest_runner_uses_platform_timeouts() -> TestResult {
        for (platform, expected) in [
            (CuaDriverPlatform::Linux, 5),
            (CuaDriverPlatform::MacOs, 5),
            (CuaDriverPlatform::Windows, 15),
        ] {
            let runner = MockRunner::default();
            runner.ready_manifest()?;
            let controller = controller(runner.clone(), platform)?;
            assert!(
                controller
                    .check_runtime_contract(Path::new("/opt/cua-driver"))
                    .ready
            );
            let state = runner.lock()?;
            assert_eq!(
                state.run_timeouts.first(),
                Some(&Duration::from_secs(expected))
            );
        }
        Ok(())
    }

    #[test]
    fn macos_launch_verifies_bundle_before_manifest_and_preserves_open_argv() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_manifest_command(TEST_DRIVER)?;
        runner.set_listening(&[true], false)?;
        let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let daemon = controller.start_embedded_daemon(
            Path::new(TEST_DRIVER),
            directory.path(),
            TOKEN,
            &config,
        )?;
        assert_eq!(daemon.driver_command(), Path::new(TEST_DRIVER));
        let state = runner.lock()?;
        assert_eq!(
            state.run_argvs.first().cloned(),
            Some(vec![
                OsString::from("/usr/bin/codesign"),
                OsString::from("--verify"),
                OsString::from("--strict"),
                OsString::from("--requirement"),
                OsString::from(
                    r#"=anchor apple generic and identifier "com.trycua.driver" and (certificate leaf[subject.OU] = "4YEC26S9KF" or certificate leaf[subject.OU] = "YCK386LBJ7" or certificate leaf[subject.OU] = "763K57MW7Z")"#,
                ),
                OsString::from("/opt/CuaDriver.app"),
            ])
        );
        assert_eq!(
            state.run_argvs.get(1).cloned(),
            Some(vec![
                OsString::from("/usr/bin/codesign"),
                OsString::from("-dv"),
                OsString::from("/opt/CuaDriver.app"),
            ])
        );
        assert_eq!(
            state.run_argvs.get(2).cloned(),
            Some(vec![
                OsString::from(TEST_DRIVER),
                OsString::from("manifest"),
            ])
        );
        assert_eq!(
            state.run_timeouts.get(..3),
            Some(
                [
                    Duration::from_secs(15),
                    Duration::from_secs(15),
                    Duration::from_secs(5),
                ]
                .as_slice()
            )
        );
        assert!(
            state
                .probe_commands
                .iter()
                .all(|path| path == Path::new(TEST_DRIVER))
        );
        let argv = state.spawn_argvs.first().ok_or("missing spawn argv")?;
        assert_eq!(
            argv.first().and_then(|arg| arg.to_str()),
            Some("/usr/bin/open")
        );
        assert!(argv.contains(&OsString::from("/opt/CuaDriver.app")));
        Ok(())
    }

    #[test]
    fn macos_ad_hoc_local_build_still_requires_strict_integrity_and_metadata() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.lock()?.codesign_stderr = format!(
            "Executable={TEST_DRIVER}\nIdentifier=com.trycua.driver\nTeamIdentifier=not set\n"
        );
        let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
        let bundle = controller.verify_macos_app_bundle(Path::new(TEST_DRIVER), true)?;
        assert_eq!(bundle, Path::new("/opt/CuaDriver.app"));
        let state = runner.lock()?;
        assert_eq!(
            state.run_argvs.first().cloned(),
            Some(vec![
                OsString::from("/usr/bin/codesign"),
                OsString::from("--verify"),
                OsString::from("--strict"),
                OsString::from("/opt/CuaDriver.app"),
            ])
        );
        assert!(
            state
                .run_argvs
                .iter()
                .any(|argv| { argv.get(1).and_then(|argument| argument.to_str()) == Some("-dv") })
        );
        Ok(())
    }

    #[test]
    fn macos_codesign_executable_mismatch_or_absence_is_rejected() -> TestResult {
        for metadata in [
            "Executable=/tmp/evil\nIdentifier=com.trycua.driver\nTeamIdentifier=4YEC26S9KF\n",
            "Identifier=com.trycua.driver\nTeamIdentifier=4YEC26S9KF\n",
        ] {
            let runner = MockRunner::default();
            runner.ready_manifest()?;
            runner.lock()?.codesign_stderr = metadata.to_owned();
            let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
            assert!(matches!(
                controller.verify_macos_app_bundle(Path::new(TEST_DRIVER), false),
                Err(HermesError::Security(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn macos_failed_cryptographic_verification_prevents_metadata_and_manifest() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.lock()?.codesign_success = false;
        let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let result = controller.start_embedded_daemon(
            Path::new(TEST_DRIVER),
            directory.path(),
            TOKEN,
            &config,
        );
        assert!(matches!(result, Err(HermesError::Security(_))));
        let state = runner.lock()?;
        assert_eq!(state.run_argvs.len(), 1);
        assert_eq!(state.spawn_argvs, Vec::<Vec<OsString>>::new());
        assert_eq!(state.probe_commands, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn manifest_command_mismatch_is_rejected_after_macos_verification() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_manifest_command("/tmp/evil")?;
        let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let result = controller.start_embedded_daemon(
            Path::new(TEST_DRIVER),
            directory.path(),
            TOKEN,
            &config,
        );
        assert!(matches!(result, Err(HermesError::Security(_))));
        let state = runner.lock()?;
        assert_eq!(state.run_argvs.len(), 3);
        assert_eq!(
            state.run_argvs.get(2).and_then(|argv| argv.get(1)),
            Some(&OsString::from("manifest"))
        );
        assert_eq!(state.spawn_argvs, Vec::<Vec<OsString>>::new());
        assert_eq!(state.probe_commands, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn manifest_command_mismatch_cannot_redirect_linux_launch_or_probes() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_manifest_command("/tmp/evil")?;
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let result = controller.start_embedded_daemon(
            Path::new("/opt/cua-driver"),
            directory.path(),
            TOKEN,
            &config,
        );
        assert!(matches!(result, Err(HermesError::Security(_))));
        let state = runner.lock()?;
        assert_eq!(state.spawn_argvs, Vec::<Vec<OsString>>::new());
        assert_eq!(state.probe_commands, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn start_probe_exhaustion_is_bounded_and_preserves_unready_marker() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_listening(&[], false)?;
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let error = controller.start_embedded_daemon(
            Path::new("/opt/cua-driver"),
            directory.path(),
            TOKEN,
            &config,
        );
        assert!(matches!(error, Err(HermesError::Timeout(_))));
        let state = runner.lock()?;
        assert_eq!(state.socket_probes, 2);
        assert_eq!(state.stop_commands, 0);
        assert!(cua_lock_path_for_token(directory.path(), TOKEN)?.exists());
        Ok(())
    }

    #[test]
    fn stop_probe_exhaustion_keeps_marker_until_successful_cleanup() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_listening(&[true, true, true, true, true], true)?;
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let socket = cua_socket_path_for_token(directory.path(), TOKEN)?;
        fs::write(&socket, b"mock socket")?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let mut daemon = controller.start_embedded_daemon(
            Path::new("/opt/cua-driver"),
            directory.path(),
            TOKEN,
            &config,
        )?;
        assert!(!controller.stop_embedded_daemon(&mut daemon)?);
        assert!(cua_lock_path_for_token(directory.path(), TOKEN)?.exists());
        assert!(socket.exists());
        let state = runner.lock()?;
        assert_eq!(state.stop_commands, 1);
        assert_eq!(state.socket_probes.saturating_sub(state.stop_probes), 2);
        Ok(())
    }

    #[test]
    fn successful_stop_removes_socket_and_marker_and_honors_stop_timeout() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_listening(&[true, true, false], false)?;
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let socket = cua_socket_path_for_token(directory.path(), TOKEN)?;
        fs::write(&socket, b"mock socket")?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let mut daemon = controller.start_embedded_daemon(
            Path::new("/opt/cua-driver"),
            directory.path(),
            TOKEN,
            &config,
        )?;
        assert!(controller.stop_embedded_daemon(&mut daemon)?);
        assert!(!socket.exists());
        assert!(!cua_lock_path_for_token(directory.path(), TOKEN)?.exists());
        let stop_budget = small_budget()?.stop_timeout();
        let state = runner.lock()?;
        let stop_run = state
            .stop_run_timeouts
            .first()
            .copied()
            .ok_or("missing stop command run timeout")?;
        assert!(
            !stop_run.is_zero(),
            "stop run timeout {stop_run:?} was zero"
        );
        assert!(
            stop_run <= stop_budget,
            "stop run timeout {stop_run:?} exceeded the {stop_budget:?} stop budget"
        );
        assert_eq!(state.stop_commands, 1);
        Ok(())
    }

    #[test]
    fn orphan_reaper_honors_grace_invalid_names_and_failed_retirement() -> TestResult {
        let runner = MockRunner::default();
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let marker = cua_lock_path_for_token(directory.path(), TOKEN)?;
        fs::write(&marker, b"owner")?;
        let modified = fs::metadata(&marker)?.modified()?;
        let recent = modified
            .checked_add(Duration::from_secs(1))
            .ok_or("time overflow")?;
        let report = controller.reap_orphaned_daemons(
            Path::new("/opt/cua-driver"),
            directory.path(),
            recent,
        )?;
        assert_eq!(report.preserved, vec![TOKEN]);
        assert!(!report.reaped.contains(&TOKEN.to_owned()));

        fs::write(directory.path().join("INVALID.lock"), b"bad")?;
        let socket = cua_socket_path_for_token(directory.path(), TOKEN)?;
        fs::write(&socket, b"mock socket")?;
        runner.set_listening(&[], true)?;
        let ancient = modified
            .checked_add(Duration::from_secs(121))
            .ok_or("time overflow")?;
        let report = controller.reap_orphaned_daemons(
            Path::new("/opt/cua-driver"),
            directory.path(),
            ancient,
        )?;
        assert_eq!(report.invalid_markers, vec!["INVALID.lock"]);
        assert_eq!(report.preserved, vec![TOKEN]);
        assert!(marker.exists());
        assert!(socket.exists());
        Ok(())
    }

    #[test]
    fn orphan_reaper_successfully_retires_stale_socket_and_marker() -> TestResult {
        let runner = MockRunner::default();
        runner.set_listening(&[], false)?;
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let marker = cua_lock_path_for_token(directory.path(), TOKEN)?;
        let socket = cua_socket_path_for_token(directory.path(), TOKEN)?;
        fs::write(&marker, b"owner")?;
        fs::write(&socket, b"mock socket")?;
        let now = fs::metadata(&marker)?
            .modified()?
            .checked_add(Duration::from_secs(121))
            .unwrap_or(UNIX_EPOCH);
        let report = controller.reap_orphaned_daemons(
            Path::new("/opt/cua-driver"),
            directory.path(),
            now,
        )?;
        assert_eq!(report.reaped, vec![TOKEN]);
        assert!(!marker.exists());
        assert!(!socket.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn orphan_reaper_rejects_symlinked_base_directory() -> TestResult {
        use std::os::unix::fs::symlink;

        let runner = MockRunner::default();
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let target = tempdir()?;
        let parent = tempdir()?;
        let linked = parent.path().join("linked");
        symlink(target.path(), &linked)?;
        let result = controller.reap_orphaned_daemons(
            Path::new("/opt/cua-driver"),
            &linked,
            SystemTime::now(),
        );
        assert!(matches!(result, Err(HermesError::Security(_))));
        assert_eq!(runner.lock()?.probe_commands, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn orphan_reaper_rejects_non_directory_base() -> TestResult {
        let runner = MockRunner::default();
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        let file = directory.path().join("not-a-directory");
        fs::write(&file, b"content")?;
        let result = controller.reap_orphaned_daemons(
            Path::new("/opt/cua-driver"),
            &file,
            SystemTime::now(),
        );
        assert!(matches!(result, Err(HermesError::Security(_))));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn owner_directory_is_private_and_rejects_group_or_other_writes() -> TestResult {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir()?;
        let private = directory.path().join("private");
        ensure_owner_directory(&private)?;
        let metadata = fs::symlink_metadata(&private)?;
        assert_eq!(metadata.permissions().mode() & 0o077, 0);

        fs::set_permissions(&private, fs::Permissions::from_mode(0o770))?;
        assert!(matches!(
            ensure_owner_directory(&private),
            Err(HermesError::Security(_))
        ));
        fs::set_permissions(&private, fs::Permissions::from_mode(0o702))?;
        assert!(matches!(
            ensure_owner_directory(&private),
            Err(HermesError::Security(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn manifest_command_matching_canonicalizes_existing_paths() -> TestResult {
        use std::os::unix::fs::symlink;

        let directory = tempdir()?;
        let driver = directory.path().join("cua-driver");
        let alias = directory.path().join("driver-alias");
        let other = directory.path().join("other-driver");
        fs::write(&driver, b"driver")?;
        fs::write(&other, b"other")?;
        symlink(&driver, &alias)?;
        verify_manifest_command(&driver, Some(&alias), None)?;
        assert!(matches!(
            verify_manifest_command(&driver, Some(&other), None),
            Err(HermesError::Security(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn on_disk_driver_contract_rejects_symlinks_and_writable_entries() -> TestResult {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let bundle = directory.path().join("CuaDriver.app");
        let macos = bundle.join("Contents").join("MacOS");
        fs::create_dir_all(&macos)?;
        let driver = macos.join("cua-driver");
        fs::write(&driver, b"driver")?;
        fs::set_permissions(&bundle, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(bundle.join("Contents"), fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&macos, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o644))?;
        verify_cua_driver_path_security(&driver, Some(bundle.as_path()))?;

        let first = capture_executable_fingerprint(&driver)?.ok_or("missing driver fingerprint")?;
        fs::write(&driver, b"replaced driver with different bytes")?;
        let second =
            capture_executable_fingerprint(&driver)?.ok_or("missing replacement fingerprint")?;
        assert_ne!(first, second);

        fs::set_permissions(&driver, fs::Permissions::from_mode(0o664))?;
        assert!(matches!(
            verify_cua_driver_path_security(&driver, Some(bundle.as_path())),
            Err(HermesError::Security(_))
        ));
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o644))?;

        let linked = macos.join("driver-link");
        symlink(&driver, &linked)?;
        assert!(matches!(
            verify_cua_driver_path_security(&linked, Some(bundle.as_path())),
            Err(HermesError::Security(_))
        ));

        let linked_bundle = directory.path().join("Linked.app");
        symlink(&bundle, &linked_bundle)?;
        assert!(matches!(
            verify_cua_driver_path_security(&driver, Some(linked_bundle.as_path())),
            Err(HermesError::Security(_))
        ));

        fs::set_permissions(&macos, fs::Permissions::from_mode(0o775))?;
        assert!(matches!(
            verify_cua_driver_path_security(&driver, Some(bundle.as_path())),
            Err(HermesError::Security(_))
        ));
        fs::set_permissions(&macos, fs::Permissions::from_mode(0o755))?;

        fs::set_permissions(&bundle, fs::Permissions::from_mode(0o775))?;
        assert!(matches!(
            verify_cua_driver_path_security(&driver, Some(bundle.as_path())),
            Err(HermesError::Security(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn path_security_rejects_symlinked_bundle_parent_and_contents_macos() -> TestResult {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let real_apps = directory.path().join("real-apps");
        let real_bundle = real_apps.join("CuaDriver.app");
        let real_macos = real_bundle.join("Contents").join("MacOS");
        fs::create_dir_all(&real_macos)?;
        let real_driver = real_macos.join("cua-driver");
        fs::write(&real_driver, b"driver")?;
        fs::set_permissions(&real_apps, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&real_bundle, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(
            real_bundle.join("Contents"),
            fs::Permissions::from_mode(0o755),
        )?;
        fs::set_permissions(&real_macos, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&real_driver, fs::Permissions::from_mode(0o644))?;
        let apps_link = directory.path().join("apps");
        symlink(&real_apps, &apps_link)?;
        let linked_bundle = apps_link.join("CuaDriver.app");
        let linked_driver = linked_bundle
            .join("Contents")
            .join("MacOS")
            .join("cua-driver");
        assert!(matches!(
            verify_cua_driver_path_security(&linked_driver, Some(linked_bundle.as_path())),
            Err(HermesError::Security(_))
        ));

        let bundle = directory.path().join("LinkedMacOs.app");
        let contents = bundle.join("Contents");
        let macos_target = contents.join("MacOS-target");
        fs::create_dir_all(&macos_target)?;
        let driver = contents.join("cua-driver");
        fs::write(&driver, b"driver")?;
        fs::set_permissions(&bundle, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&contents, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&macos_target, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o644))?;
        symlink(&macos_target, contents.join("MacOS"))?;
        assert!(matches!(
            verify_cua_driver_path_security(&driver, Some(bundle.as_path())),
            Err(HermesError::Security(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn start_refuses_executable_replaced_after_verification() -> TestResult {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let driver = directory.path().join("cua-driver");
        fs::write(&driver, b"driver")?;
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o644))?;
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_manifest_command(&driver.to_string_lossy())?;
        runner.lock()?.replace_driver_on_manifest = Some(driver.clone());
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;

        let started = controller.start_embedded_daemon(&driver, directory.path(), TOKEN, &config);
        let Err(HermesError::Security(message)) = &started else {
            panic!("driver replacement after verification must fail closed, got {started:?}");
        };
        assert!(
            message.contains("executable changed between verification and launch"),
            "unexpected security refusal: {message}"
        );
        assert_eq!(runner.lock()?.spawn_argvs, Vec::<Vec<OsString>>::new());
        assert!(!cua_lock_path_for_token(directory.path(), TOKEN)?.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn start_refuses_executable_replaced_during_codesign_before_manifest() -> TestResult {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let bundle = directory.path().join("CuaDriver.app");
        let macos = bundle.join("Contents").join("MacOS");
        fs::create_dir_all(&macos)?;
        let driver = macos.join("cua-driver");
        fs::write(&driver, b"driver")?;
        fs::set_permissions(&bundle, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(bundle.join("Contents"), fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&macos, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o644))?;
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_manifest_command(&driver.to_string_lossy())?;
        runner.lock()?.codesign_stderr = format!(
            "Executable={}\nIdentifier=com.trycua.driver\nTeamIdentifier=4YEC26S9KF\n",
            driver.to_string_lossy()
        );
        runner.lock()?.replace_driver_on_codesign = Some(driver.clone());
        let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;

        let started = controller.start_embedded_daemon(&driver, directory.path(), TOKEN, &config);
        let Err(HermesError::Security(message)) = &started else {
            panic!("driver replacement during codesign must fail closed, got {started:?}");
        };
        assert!(
            message.contains("changed during code-signature verification"),
            "unexpected security refusal: {message}"
        );
        let state = runner.lock()?;
        assert_eq!(state.run_argvs.len(), 2);
        assert_eq!(state.spawn_argvs, Vec::<Vec<OsString>>::new());
        assert_eq!(state.probe_commands, Vec::<PathBuf>::new());
        assert!(
            !state
                .run_argvs
                .iter()
                .any(|argv| argv.get(1).and_then(|arg| arg.to_str()) == Some("manifest")),
            "the manifest ran despite a changed executable"
        );
        drop(state);
        assert!(!cua_lock_path_for_token(directory.path(), TOKEN)?.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn start_refuses_hostile_socket_paths_before_spawn_and_probes() -> TestResult {
        use std::os::unix::fs::{PermissionsExt, symlink};

        for create_directory in [false, true] {
            let runner = MockRunner::default();
            runner.ready_manifest()?;
            let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
            let directory = tempdir()?;
            create_private_test_dir(directory.path())?;
            let socket = cua_socket_path_for_token(directory.path(), TOKEN)?;
            if create_directory {
                fs::create_dir(&socket)?;
            } else {
                let target = directory.path().join("socket-target");
                fs::write(&target, b"target")?;
                fs::set_permissions(&target, fs::Permissions::from_mode(0o600))?;
                symlink(&target, &socket)?;
            }
            let config =
                EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
            let started = controller.start_embedded_daemon(
                Path::new("/opt/cua-driver"),
                directory.path(),
                TOKEN,
                &config,
            );
            assert!(
                matches!(started, Err(HermesError::Security(_))),
                "accepted hostile socket directory={create_directory}"
            );
            let state = runner.lock()?;
            assert_eq!(state.spawn_argvs, Vec::<Vec<OsString>>::new());
            assert_eq!(state.probe_commands, Vec::<PathBuf>::new());
            assert_eq!(state.stop_commands, 0);
            drop(state);
            assert!(!cua_lock_path_for_token(directory.path(), TOKEN)?.exists());
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn owner_directory_requires_0700_for_start_and_direct_reaping() -> TestResult {
        use std::os::unix::fs::PermissionsExt;

        for mode in [0o755, 0o777] {
            let runner = MockRunner::default();
            runner.ready_manifest()?;
            let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
            let directory = tempdir()?;
            let owner = directory.path().join("daemon");
            fs::create_dir(&owner)?;
            fs::set_permissions(&owner, fs::Permissions::from_mode(mode))?;
            let config =
                EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;

            let started = controller.start_embedded_daemon(
                Path::new("/opt/cua-driver"),
                &owner,
                TOKEN,
                &config,
            );
            assert!(
                matches!(started, Err(HermesError::Security(_))),
                "accepted owner mode {mode:o}"
            );
            assert_eq!(runner.lock()?.spawn_argvs, Vec::<Vec<OsString>>::new());

            let reaped = controller.reap_orphaned_daemons(
                Path::new("/opt/cua-driver"),
                &owner,
                SystemTime::now(),
            );
            assert!(
                matches!(reaped, Err(HermesError::Security(_))),
                "reaper accepted owner mode {mode:o}"
            );
            assert_eq!(runner.lock()?.probe_commands, Vec::<PathBuf>::new());
        }
        Ok(())
    }

    #[test]
    fn stop_retains_child_and_owner_lock_until_termination_succeeds() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_listening(&[true], false)?;
        runner.lock()?.kill_failures = 1;
        let controller = controller(runner.clone(), CuaDriverPlatform::Linux)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let mut daemon = controller.start_embedded_daemon(
            Path::new("/opt/cua-driver"),
            directory.path(),
            TOKEN,
            &config,
        )?;
        assert!(daemon.child.is_some());
        assert!(daemon.owner_lock.is_some());

        let first = controller.stop_embedded_daemon(&mut daemon);
        assert!(matches!(&first, Err(HermesError::Tool(_))), "{first:?}");
        assert!(daemon.child.is_some());
        assert!(daemon.owner_lock.is_some());
        assert!(daemon.socket_retired);
        assert!(daemon.marker_path().exists(), "{daemon:?}");

        assert!(controller.stop_embedded_daemon(&mut daemon)?);
        assert!(daemon.child.is_none());
        assert!(daemon.owner_lock.is_none());
        assert!(!daemon.marker_path().exists(), "{daemon:?}");
        Ok(())
    }

    #[test]
    fn macos_stop_retries_after_socket_retirement_when_kill_fails() -> TestResult {
        let runner = MockRunner::default();
        runner.ready_manifest()?;
        runner.set_manifest_command(TEST_DRIVER)?;
        runner.set_listening(&[true, false], false)?;
        runner.lock()?.kill_failures = 1;
        let controller = controller(runner.clone(), CuaDriverPlatform::MacOs)?;
        let directory = tempdir()?;
        create_private_test_dir(directory.path())?;
        let socket = cua_socket_path_for_token(directory.path(), TOKEN)?;
        fs::write(&socket, b"mock socket")?;
        let config =
            EmbeddedCuaDaemonConfig::new(EmbeddedCuaPermissionMode::Unrestricted, None, false)?;
        let mut daemon = controller.start_embedded_daemon(
            Path::new(TEST_DRIVER),
            directory.path(),
            TOKEN,
            &config,
        )?;
        assert!(socket.exists());
        assert!(daemon.ever_ready);
        assert!(daemon.marker_path().exists());

        let first = controller.stop_embedded_daemon(&mut daemon);
        assert!(matches!(&first, Err(HermesError::Tool(_))), "{first:?}");
        assert!(daemon.socket_retired);
        assert!(daemon.child.is_some());
        assert!(daemon.owner_lock.is_some());
        assert!(daemon.marker_path().exists(), "{daemon:?}");
        assert!(!socket.exists());

        assert!(controller.stop_embedded_daemon(&mut daemon)?);
        assert!(daemon.child.is_none());
        assert!(daemon.owner_lock.is_none());
        assert!(!daemon.marker_path().exists(), "{daemon:?}");
        Ok(())
    }

    #[test]
    fn a_window_read_carries_the_driver_walk_signal() {
        let capped = CuaWalkSignal::from_window_state(&json!({
            "truncated": false,
            "max_elements": 125
        }));
        assert_eq!(capped, CuaWalkSignal::new(false, 125));
        assert!(!capped.is_partial(124));
        assert!(capped.is_partial(125));

        let stopped = CuaWalkSignal::from_window_state(&json!({"truncated": true}));
        assert_eq!(stopped, CuaWalkSignal::new(true, 0));
        assert!(stopped.is_partial(1));
        assert!(stopped.is_partial(0));

        let tool_result = CuaWalkSignal::from_window_state(&json!({
            "structuredContent": {"truncated": true, "max_elements": 40}
        }));
        assert_eq!(tool_result, CuaWalkSignal::new(true, 40));
        assert!(tool_result.is_partial(1));
    }

    #[test]
    fn malformed_walk_signals_never_invent_truncation() {
        for state in [
            json!({}),
            Value::Null,
            json!({"truncated": "yes"}),
            json!({"truncated": 1}),
            json!({"max_elements": -1}),
        ] {
            assert_eq!(
                CuaWalkSignal::from_window_state(&state),
                CuaWalkSignal::default()
            );
        }
        assert_eq!(
            CuaWalkSignal::new(false, 0).with_max_elements(80),
            CuaWalkSignal::new(false, 80)
        );
    }
}
