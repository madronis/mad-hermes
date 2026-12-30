//! Profile-aware path resolution for Hermes state directories.
//!
//! Never hardcode `~/.hermes` directly; every subsystem resolves paths through
//! [`HermesHome`] so multiple profiles can run concurrently inside one process
//! without cross-profile leakage.

use std::path::{Path, PathBuf};

use crate::error::{HermesError, HermesResult};

/// Default profile name when no explicit profile is selected.
pub const DEFAULT_PROFILE: &str = "default";

/// Resolved, profile-scoped Hermes home directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HermesHome {
    root: PathBuf,
    profile: String,
}

impl HermesHome {
    /// Construct a `HermesHome` pinned to an explicit directory and profile name.
    pub fn new(root: impl Into<PathBuf>, profile: impl Into<String>) -> HermesResult<Self> {
        let profile = validate_profile_name(&profile.into())?;
        Ok(Self {
            root: root.into(),
            profile,
        })
    }

    /// Resolve the active `HermesHome` from an optional explicit home override,
    /// optional profile name, `HERMES_HOME` env var, or `<HOME>/.hermes`.
    pub fn resolve(explicit_home: Option<&Path>, profile: Option<&str>) -> HermesResult<Self> {
        let profile_name = match profile {
            Some(p) if !p.trim().is_empty() => validate_profile_name(p.trim())?,
            _ => DEFAULT_PROFILE.to_owned(),
        };

        let base = if let Some(dir) = explicit_home {
            dir.to_path_buf()
        } else if let Ok(env_home) = std::env::var("HERMES_HOME")
            && !env_home.trim().is_empty()
        {
            PathBuf::from(env_home.trim())
        } else {
            user_home_dir()?.join(".hermes")
        };

        let root = if profile_name == DEFAULT_PROFILE {
            base
        } else {
            base.join("profiles").join(&profile_name)
        };

        Ok(Self {
            root,
            profile: profile_name,
        })
    }

    /// Profile name owning this home.
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Root directory of this profile home.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path to the configuration file.
    ///
    /// Honors a nonblank `HERMES_CONFIG_PATH` override only for the default profile
    /// so named profiles remain isolated to `<profile_root>/config.yaml`.
    pub fn config_file(&self) -> PathBuf {
        if self.profile == DEFAULT_PROFILE
            && let Ok(path) = std::env::var("HERMES_CONFIG_PATH")
        {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        self.root.join("config.yaml")
    }

    /// Path to the profile-scoped `.env` secrets file.
    pub fn env_file(&self) -> PathBuf {
        self.root.join(".env")
    }

    /// Path to the SQLite state database (`state.db`).
    pub fn db_file(&self) -> PathBuf {
        self.root.join("state.db")
    }

    /// Path to the user skills directory.
    pub fn skills_dir(&self) -> PathBuf {
        self.root.join("skills")
    }

    /// Path to user locale overlays (`locales/`).
    pub fn locales_dir(&self) -> PathBuf {
        self.root.join("locales")
    }

    /// Path to profile logs directory.
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }

    /// Path to trajectory / export archives.
    pub fn trajectories_dir(&self) -> PathBuf {
        self.root.join("trajectories")
    }

    /// Path to atomic backup snapshots.
    pub fn backups_dir(&self) -> PathBuf {
        self.root.join("backups")
    }

    /// Path to profile cache directory.
    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    /// Path to profile-level `SOUL.md` persona file.
    pub fn soul_file(&self) -> PathBuf {
        self.root.join("SOUL.md")
    }

    /// Human-readable display representation replacing the OS home prefix with `~`.
    pub fn display_path(&self) -> String {
        if let Ok(home) = user_home_dir()
            && let Ok(stripped) = self.root.strip_prefix(&home)
        {
            if stripped.as_os_str().is_empty() {
                return "~".to_owned();
            }
            return format!("~/{}", stripped.display());
        }
        self.root.display().to_string()
    }

    /// Ensure all standard subdirectories exist with private permissions (`0700` on Unix).
    pub fn ensure_layout(&self) -> HermesResult<()> {
        for dir in [
            self.root.clone(),
            self.skills_dir(),
            self.locales_dir(),
            self.logs_dir(),
            self.trajectories_dir(),
            self.backups_dir(),
            self.cache_dir(),
        ] {
            ensure_private_dir(&dir)?;
        }
        Ok(())
    }
}

/// Validate a profile name against traversal and shell metacharacters.
///
/// A profile name becomes a directory name below the Hermes home root, so it
/// must be a single portable path segment: `1..=64` ASCII characters from
/// `[A-Za-z0-9_-]` only (no dots, separators, whitespace, or control
/// characters), never a trailing dot or space, and never a Windows reserved
/// device name (see [`is_windows_reserved_device_name`]: `CON`, `PRN`,
/// `AUX`, `NUL`, `CLOCK$`, `CONIN$`, `CONOUT$`, and `COM0`..=`COM9` /
/// `LPT0`..=`LPT9`, in any casing and with or without an extension), so the
/// same name stays safe on every filesystem the home may live on or be
/// restored to (including Windows and FAT-family mounts).
pub fn validate_profile_name(name: &str) -> HermesResult<String> {
    if name.is_empty() || name.len() > 64 {
        return Err(HermesError::Validation(
            "profile name must be 1..=64 ASCII characters".to_owned(),
        ));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(HermesError::Validation(format!(
            "invalid profile name '{name}': only [A-Za-z0-9_-] allowed"
        )));
    }
    // Unreachable for the charset above (no dots or spaces can survive it);
    // kept as a defensive guarantee for future callers of the shared helper.
    if name.ends_with('.') || name.ends_with(' ') {
        return Err(HermesError::Validation(format!(
            "invalid profile name '{name}': trailing dots and spaces are not allowed"
        )));
    }
    if is_windows_reserved_device_name(name) {
        return Err(HermesError::Validation(format!(
            "invalid profile name '{name}': Windows reserved device names are not allowed"
        )));
    }
    Ok(name.to_owned())
}

/// Whether `name` matches a Windows reserved device name.
///
/// Matching is case-insensitive and applies both to the bare name and to
/// any extension (`CON`, `con`, `CON.txt`, and `con.foo` all match), after
/// Win32 trailing-dot/space stripping (`NUL.` and `NUL ` match too). The
/// stem is also taken before an NTFS alternate-data-stream colon, so
/// `CON:stream` and `NUL:ads` match like `CON` and `NUL`. The serial device
/// ranges cover `COM0`..=`COM9` and `LPT0`..=`LPT9`; wider spellings such as
/// `COM10` are ordinary names on Windows.
pub fn is_windows_reserved_device_name(name: &str) -> bool {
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

/// Resolve the OS user home directory without panicking.
pub fn user_home_dir() -> HermesResult<PathBuf> {
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Ok(PathBuf::from(home.trim()));
    }
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.trim().is_empty()
    {
        return Ok(PathBuf::from(profile.trim()));
    }
    Err(HermesError::Config(
        "cannot determine user home directory (HOME/USERPROFILE unset)".to_owned(),
    ))
}

/// Base directory, relative to the executable's own directory, holding
/// the runtime assets bundled in a release archive.
const INSTALLED_SHARE_DIR: &str = "share/hermes";

/// Resolve a runtime asset directory bundled under `share/hermes/` and
/// installed next to the release binary, e.g. `skills`, `optional-skills`,
/// or `locales`.
///
/// Release archives package the runtime assets under `share/hermes/` and
/// the installer unpacks them next to the `hermes` binary, so an
/// installed binary finds them without `HERMES_*` environment overrides.
/// Both install layouts are probed in order:
///
/// 1. `<exe_dir>/share/hermes/<asset>` - assets beside the binary, the
///    `../share/hermes` sibling of the executable itself;
/// 2. `<exe_dir>/../share/hermes/<asset>` - a `<prefix>/bin` executable
///    with a sibling `<prefix>/share/hermes` tree.
///
/// `asset` must be a single relative path component. Only an existing
/// directory reached without traversing a symlink resolves; every other
/// outcome returns `None` so callers fall back to their configured paths.
pub fn installed_share_asset_dir(asset: &str) -> Option<PathBuf> {
    let executable = std::env::current_exe().ok()?;
    installed_share_asset_dir_from(&executable, asset)
}

/// Pure variant of [`installed_share_asset_dir`] resolving around
/// `executable` instead of the current process executable.
fn installed_share_asset_dir_from(executable: &Path, asset: &str) -> Option<PathBuf> {
    use std::path::Component;

    let asset_path = Path::new(asset);
    let mut components = asset_path.components();
    if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some() {
        return None;
    }
    let executable_dir = executable.parent()?;
    let adjacent = executable_dir.join(INSTALLED_SHARE_DIR).join(asset_path);
    let sibling = executable_dir
        .parent()
        .map(|prefix| prefix.join(INSTALLED_SHARE_DIR).join(asset_path));
    [Some(adjacent), sibling]
        .into_iter()
        .flatten()
        .find(|candidate| is_real_directory(candidate))
}

/// Whether `path` names an existing directory reachable without
/// traversing a symlink: every component below the trusted OS prefix
/// anchor must be a plain directory.
fn is_real_directory(path: &Path) -> bool {
    use std::path::Component;

    if path.as_os_str().is_empty() {
        return false;
    }
    let (anchor, tail) = split_trusted_os_prefix(path);
    let mut current = anchor;
    let mut saw_component = false;
    for component in tail.components() {
        match component {
            Component::Normal(part) => {
                saw_component = true;
                current.push(part);
                if !std::fs::symlink_metadata(&current).is_ok_and(|metadata| metadata.is_dir()) {
                    return false;
                }
            }
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir | Component::ParentDir => return false,
        }
    }
    saw_component
}

/// Split `path` into a canonicalized trusted OS-level prefix anchor and the
/// remaining relative tail whose components must all be validated with
/// `O_NOFOLLOW` / `symlink_metadata`.
///
/// Only a fixed allowlist of standard OS directories (plus `std::env::temp_dir()`
/// when it itself traverses a symlink outside those prefixes) may be
/// canonicalized as the anchor. Every component beneath the anchor - including
/// symlinks created inside `/tmp/<dir>` or `/home/<user>` - remains in the
/// returned relative tail so callers reject them strictly.
pub fn split_trusted_os_prefix(path: &Path) -> (PathBuf, PathBuf) {
    use std::path::Component;

    if path.as_os_str().is_empty() {
        return (PathBuf::from("."), PathBuf::new());
    }
    #[cfg(unix)]
    if path.is_absolute() {
        const TRUSTED_OS_PREFIXES: &[&str] =
            &["/var/run", "/var/lock", "/var/tmp", "/tmp", "/var", "/home"];
        for raw_prefix in TRUSTED_OS_PREFIXES {
            let prefix = Path::new(raw_prefix);
            if let Ok(rest) = path.strip_prefix(prefix)
                && let Ok(canonical) = std::fs::canonicalize(prefix)
                && canonical.is_dir()
            {
                return (canonical, rest.to_path_buf());
            }
        }
        let env_tmp = std::env::temp_dir();
        if env_tmp.is_absolute()
            && env_tmp != Path::new("/")
            && !TRUSTED_OS_PREFIXES
                .iter()
                .any(|prefix| env_tmp.starts_with(prefix))
            && path_has_symlink_component(&env_tmp)
            && let Ok(rest) = path.strip_prefix(&env_tmp)
            && let Ok(canonical) = std::fs::canonicalize(&env_tmp)
            && canonical.is_dir()
        {
            return (canonical, rest.to_path_buf());
        }
        let rest = path
            .strip_prefix(Component::RootDir.as_os_str())
            .unwrap_or(path);
        return (PathBuf::from("/"), rest.to_path_buf());
    }
    #[cfg(not(unix))]
    if path.is_absolute() {
        let mut root = PathBuf::new();
        for component in path.components() {
            match component {
                Component::Prefix(prefix) => root.push(prefix.as_os_str()),
                Component::RootDir => root.push(Component::RootDir.as_os_str()),
                _ => break,
            }
        }
        let rest = path.strip_prefix(&root).unwrap_or(path);
        return (root, rest.to_path_buf());
    }
    let _ = Component::CurDir;
    (PathBuf::from("."), path.to_path_buf())
}

#[cfg(unix)]
fn path_has_symlink_component(path: &Path) -> bool {
    let mut cursor = PathBuf::new();
    for component in path.components() {
        cursor.push(component.as_os_str());
        if std::fs::symlink_metadata(&cursor).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return true;
        }
    }
    false
}

/// Create `dir` (and any missing parents) with owner-only `0700` permissions on
/// Unix, walking component by component and refusing symlinks and `..` segments.
pub fn ensure_private_dir(dir: &Path) -> HermesResult<()> {
    use std::path::Component;

    if dir.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "state directory path must not be empty".to_owned(),
        ));
    }

    let (anchor, tail) = split_trusted_os_prefix(dir);
    let mut current = anchor;
    let mut saw_normal = false;
    for component in tail.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(Component::RootDir.as_os_str()),
            Component::CurDir => {
                if current.as_os_str().is_empty() {
                    current.push(Component::CurDir.as_os_str());
                }
            }
            Component::ParentDir => {
                return Err(HermesError::Security(format!(
                    "refusing parent-directory traversal in state directory: {}",
                    dir.display()
                )));
            }
            Component::Normal(part) => {
                saw_normal = true;
                current.push(part);
                ensure_private_dir_component(&current)?;
            }
        }
    }
    if !saw_normal {
        if !current.is_dir() {
            return Err(HermesError::Validation(format!(
                "expected directory, found file: {}",
                dir.display()
            )));
        }
        return Ok(());
    }
    tighten_private_dir_leaf(&current)?;
    Ok(())
}

fn ensure_private_dir_component(path: &Path) -> HermesResult<()> {
    use std::io::ErrorKind;

    match std::fs::symlink_metadata(path) {
        Ok(meta) => validate_existing_dir(path, &meta),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    let meta = std::fs::symlink_metadata(path)?;
                    validate_existing_dir(path, &meta)
                }
                Err(error) => Err(error.into()),
            }
        }
        Err(error) => Err(error.into()),
    }
}

fn validate_existing_dir(path: &Path, meta: &std::fs::Metadata) -> HermesResult<()> {
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink state directory: {}",
            path.display()
        )));
    }
    if !meta.is_dir() {
        return Err(HermesError::Validation(format!(
            "expected directory, found file: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    validate_directory_ancestry(path, meta)?;
    Ok(())
}

/// Validate one directory component beneath the trusted OS prefix anchor.
///
/// The trusted anchor itself (for example `/tmp`, `/home`, or `/`) is not
/// checked because it is a shared operating-system directory with its own
/// sticky/ownership policy. Every component the caller owns or creates below
/// it must be controlled by the current effective user or root, and must not be
/// world-writable unless it is sticky (for example a shared scratch directory
/// that still prevents arbitrary unlink/rename). Group-writable directories are
/// left accepted because they are a normal shared-development layout; the leaf
/// private directory is separately tightened to `0700`.
#[cfg(unix)]
fn validate_directory_ancestry(path: &Path, meta: &std::fs::Metadata) -> HermesResult<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let Some(effective_uid) = current_effective_uid() else {
        return Err(HermesError::Security(format!(
            "cannot determine effective uid to validate state directory: {}",
            path.display()
        )));
    };
    let owner_uid = meta.uid();
    if owner_uid != effective_uid && owner_uid != 0 {
        return Err(HermesError::Security(format!(
            "state directory component is owned by uid {owner_uid}, expected effective uid {effective_uid} or root: {}",
            path.display()
        )));
    }
    let mode = meta.permissions().mode();
    if mode & 0o002 != 0 && mode & 0o1000 == 0 {
        return Err(HermesError::Security(format!(
            "refusing world-writable state directory component without the sticky bit: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Maximum byte length allowed when reading YAML configuration or locale files (1 MiB).
pub(crate) const MAX_YAML_FILE_BYTES: u64 = 1024 * 1024;

/// RAII guard that unlinks a temporary file on drop unless disarmed after a successful rename.
pub(crate) struct TempFileGuard<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> TempFileGuard<'a> {
    pub(crate) const fn new(path: &'a Path) -> Self {
        Self { path, armed: true }
    }

    pub(crate) const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

/// Create a brand-new file at `path` and write `bytes` into it with owner-only
/// `0600` permissions from the very first byte on Unix.
///
/// The file is created with [`std::fs::OpenOptions::create_new`], so callers get an
/// error instead of clobbering an existing file, and the mode is set at creation time
/// (eliminating the `0644 -> 0600` umask race of create-then-chmod). If writing fails
/// (e.g. `ENOSPC`), the newly created file is automatically unlinked.
#[cfg(unix)]
pub(crate) fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(unix_open_flag_values().0)
        .open(path)?;
    let mut guard = TempFileGuard::new(path);
    let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    write_result?;
    guard.disarm();
    Ok(())
}

/// Non-Unix fallback for [`write_private_new`] without owner-only mode support.
///
/// Windows has no `O_NOFOLLOW`, and `CREATE_NEW` alone follows a dangling link
/// and creates its missing target, so an existing path of any kind is refused
/// first: [`std::fs::symlink_metadata`] sees the link or junction itself
/// instead of its absent destination.
#[cfg(not(unix))]
pub(crate) fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;

    if std::fs::symlink_metadata(path).is_ok() {
        return Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists).into());
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    let mut guard = TempFileGuard::new(path);
    let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    write_result?;
    guard.disarm();
    Ok(())
}

/// Best-effort directory entry durability after an atomic rename.
///
/// Renaming a synced temporary file makes its contents durable, but the
/// directory entry itself lives in the parent directory. Syncing the parent is
/// best effort because some platforms and filesystems refuse to open or sync a
/// directory; a failed parent sync never turns a completed rename into an
/// error. Callers must invoke this only after the rename succeeds.
#[cfg(unix)]
pub(crate) fn sync_parent_directory_best_effort(path: &Path) {
    let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    else {
        return;
    };
    if let Ok(directory) = std::fs::File::open(parent) {
        let _ = directory.sync_all();
    }
}

/// Non-Unix fallback: directory handles are not syncable through `std`.
#[cfg(not(unix))]
pub(crate) const fn sync_parent_directory_best_effort(_path: &Path) {}

/// Return the exact `(O_NOFOLLOW, O_NONBLOCK)` values for the target ABI.
///
/// Linux does not share one `fcntl.h` flag layout across architectures:
/// `O_NOFOLLOW` is `0o0100000` on arm/aarch64 (and several other ABIs) but
/// `0o0400000` on x86/x86_64, riscv, s390x, and loongarch64. Unknown Unix
/// targets fail compilation instead of falling back to a possibly unsafe flag.
#[cfg(unix)]
const fn unix_open_flag_values() -> (i32, i32) {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const VALUES: (i32, i32) = (0o0400, 0o0004); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const VALUES: (i32, i32) = (0o0_100_000, 0o04000); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o04000); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o00200); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o40000); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o04000); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
            )
        ),
    )))]
    compile_error!("unsupported Unix target for O_NOFOLLOW | O_NONBLOCK");

    VALUES
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
    let (nofollow, nonblock) = unix_open_flag_values();
    nofollow | nonblock
}

#[cfg(unix)]
fn is_nofollow_errno(code: Option<i32>) -> bool {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "dragonfly",
        target_os = "openbsd",
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(target_os = "freebsd")]
    const CODES: &[i32] = &[62, 31]; // ELOOP, EMLINK

    #[cfg(target_os = "netbsd")]
    const CODES: &[i32] = &[62, 79]; // ELOOP, EFTYPE

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    const CODES: &[i32] = &[90]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        ))
    ))]
    const CODES: &[i32] = &[40]; // ELOOP

    code.is_some_and(|raw| CODES.contains(&raw))
}

/// Open `path` read-only without following a final symbolic link.
///
/// On Unix this is `O_NOFOLLOW | O_NONBLOCK`. On Windows the reparse point
/// itself is opened instead of being followed, so a caller judges the opened
/// handle rather than a lookup of the path made before the open.
pub(crate) fn open_readonly_nofollow(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_nofollow_nonblock_flags())
            .open(path)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        std::fs::File::open(path)
    }
}

/// Whether a Windows entry is a symbolic link or another reparse point.
///
/// Reparse points are refused as a class: the attribute is carried by the
/// handle that `open_readonly_nofollow` returns when the path names a link,
/// so it holds for the opened file itself and cannot be outraced by a later
/// lookup of the path.
#[cfg(windows)]
fn is_reparse_point(metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || metadata.file_type().is_symlink()
}

/// Open `path` as a regular file without following symlinks or blocking on FIFOs.
///
/// Returns `Ok(None)` when `path` does not exist, and `Err(HermesError::Security)` if
/// `path` is a symlink, non-regular file (unless `skip_dir` is true and it is a directory),
/// or swapped between `symlink_metadata` and `open`.
///
/// On Unix the swap is detected by comparing the device and inode of the opened
/// handle with the earlier lookup. On Windows the handle is the reparse point
/// itself when `path` names one, so the attributes of the opened handle settle
/// whether `path` is a link, whatever the path was when it was looked up.
pub fn open_regular_nofollow(
    path: &Path,
    label: &str,
    skip_dir: bool,
) -> HermesResult<Option<(std::fs::File, std::fs::Metadata)>> {
    use std::io::ErrorKind;

    let lmeta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    if lmeta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {label}: {}",
            path.display()
        )));
    }
    #[cfg(windows)]
    if is_reparse_point(&lmeta) {
        return Err(HermesError::Security(format!(
            "refusing symlink {label}: {}",
            path.display()
        )));
    }
    if lmeta.is_dir() && skip_dir {
        return Ok(None);
    }
    if !lmeta.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    let file = match open_readonly_nofollow(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        #[cfg(unix)]
        Err(err) if is_nofollow_errno(err.raw_os_error()) => {
            return Err(HermesError::Security(format!(
                "refusing symlink {label}: {}",
                path.display()
            )));
        }
        Err(err) => return Err(err.into()),
    };
    let fmeta = file.metadata()?;
    if !fmeta.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    #[cfg(windows)]
    if is_reparse_point(&fmeta) {
        return Err(HermesError::Security(format!(
            "refusing symlink {label}: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (fmeta.dev(), fmeta.ino()) != (lmeta.dev(), lmeta.ino()) {
            return Err(HermesError::Security(format!(
                "{label} changed while opening: {}",
                path.display()
            )));
        }
    }
    Ok(Some((file, fmeta)))
}

/// A directory descriptor opened without following a symbolic link.
///
/// Every child open, stat, directory listing, and unlink is performed relative
/// to this pinned descriptor with `openat` / `fstatat` / `unlinkat` and
/// `O_NOFOLLOW`, so a concurrently swapped path component can never redirect an
/// operation outside the opened directory.
#[cfg(unix)]
#[derive(Debug)]
pub struct PinnedDirectory {
    fd: rustix::fd::OwnedFd,
}

/// Monotonic sequence that keeps concurrent quarantine file names unique.
#[cfg(unix)]
static QUARANTINE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(unix)]
impl PinnedDirectory {
    /// Open `path` as a directory without following a final symbolic link.
    ///
    /// Returns `None` when the path is missing, a symbolic link, a
    /// non-directory, or unreadable. The open uses
    /// `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`, so symbolic links fail closed.
    #[must_use]
    pub fn open_nofollow(path: &Path) -> Option<Self> {
        use rustix::fs::{Mode, OFlags, open};

        let fd = open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()?;
        Some(Self { fd })
    }

    /// Open a single child directory relative to this pinned descriptor.
    ///
    /// Returns `None` when the child is missing, a symbolic link, a
    /// non-directory, or unreadable.
    #[must_use]
    pub fn open_subdirectory_nofollow(&self, name: &str) -> Option<Self> {
        use rustix::fs::{Mode, OFlags, openat};

        let fd = openat(
            &self.fd,
            name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()?;
        Some(Self { fd })
    }

    /// List up to `max_entries` UTF-8 entry names from the pinned directory.
    ///
    /// Scanning stops after `max_entries` non-dot entries are observed so a
    /// hostile directory can never force unbounded work. `.` and `..` are
    /// skipped, and non-UTF-8 names count toward the bound but are omitted from
    /// the returned list.
    #[must_use]
    pub fn entry_names_bounded(&self, max_entries: usize) -> Vec<String> {
        use std::os::fd::AsFd as _;

        use rustix::fs::{Dir, Mode, OFlags, openat};

        let Ok(scan_fd) = openat(
            &self.fd,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        ) else {
            return Vec::new();
        };
        let Ok(mut entries) = Dir::read_from(scan_fd.as_fd()) else {
            return Vec::new();
        };
        let mut names = Vec::new();
        let mut inspected = 0_usize;
        while inspected < max_entries {
            let Some(entry) = entries.read() else {
                break;
            };
            let Ok(entry) = entry else {
                break;
            };
            let bytes = entry.file_name().to_bytes();
            if bytes == b"." || bytes == b".." {
                continue;
            }
            inspected = inspected.saturating_add(1);
            if let Ok(name) = std::str::from_utf8(bytes) {
                names.push(name.to_owned());
            }
        }
        names
    }

    /// Whether `name` names a regular, non-symlink file in the pinned directory.
    ///
    /// The check uses `fstatat(..., AT_SYMLINK_NOFOLLOW)` through the pinned
    /// descriptor, so symbolic links, directories, and special files all report
    /// `false`.
    #[must_use]
    pub fn is_regular_file(&self, name: &str) -> bool {
        use rustix::fs::{AtFlags, FileType, statat};

        statat(&self.fd, name, AtFlags::SYMLINK_NOFOLLOW)
            .is_ok_and(|stat| FileType::from_raw_mode(stat.st_mode) == FileType::RegularFile)
    }

    /// Read a regular file relative to the pinned directory with a hard byte cap.
    ///
    /// The child is opened with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
    /// and its opened descriptor is verified to be a regular file, so a symbolic
    /// link, FIFO, device, or directory is refused without blocking. Returns
    /// `None` when the file is missing, not regular, or larger than `max_bytes`.
    #[must_use]
    pub fn read_regular_file_bounded(&self, name: &str, max_bytes: usize) -> Option<Vec<u8>> {
        use std::io::Read as _;

        use rustix::fs::{Mode, OFlags, openat};

        let fd = openat(
            &self.fd,
            name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()?;
        let file = std::fs::File::from(fd);
        let metadata = file.metadata().ok()?;
        if !metadata.file_type().is_file() {
            return None;
        }
        let declared_len = usize::try_from(metadata.len()).ok()?;
        if declared_len > max_bytes {
            return None;
        }
        let limit = u64::try_from(max_bytes)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let mut bytes = Vec::with_capacity(declared_len.min(1024));
        file.take(limit).read_to_end(&mut bytes).ok()?;
        if bytes.len() > max_bytes {
            return None;
        }
        Some(bytes)
    }

    /// Unlink a regular file relative to the pinned directory when its bytes match.
    ///
    /// When `expected_bytes` is `Some`, the entry is claimed atomically with
    /// `renameat(dir_fd, name, dir_fd, quarantine_name)` inside the same pinned
    /// directory, where `quarantine_name` is a unique dot-prefixed name that no
    /// record scan will ever match. Only after the entry has been claimed
    /// exclusively is the quarantine entry opened with
    /// `O_NOFOLLOW | O_NONBLOCK`, verified to be a regular file no larger than
    /// `max_bytes`, and compared byte-for-byte against `expected_bytes`. On a
    /// match the quarantine entry is unlinked. On a mismatch or a failed
    /// verification the entry is restored to `name` without clobbering a newer
    /// entry that may have taken its place, and `Ok(false)` is returned.
    /// Because the rename claim happens before the content comparison, a
    /// concurrent external writer that replaces `name` while the comparison
    /// runs lands on a free name and is preserved cleanly: only the exact
    /// reviewed entry is ever unlinked.
    ///
    /// Cleanup and restore failures are never swallowed: when the quarantine
    /// entry cannot be unlinked or restored, the corresponding
    /// [`std::io::Error`] is returned. A failed quarantine unlink first
    /// restores the entry to `name` so a pending record is never left hidden
    /// under a `.discard-*` name.
    ///
    /// When `expected_bytes` is `None`, the entry is verified through the pinned
    /// descriptor with `O_NOFOLLOW | O_NONBLOCK` and unlinked with
    /// `unlinkat(dir_fd, name, 0)` only when it is a regular non-symlink file.
    ///
    /// `name` must be a single file-name component inside the pinned directory.
    /// A missing entry, a symbolic link, a non-regular file, or a concurrently
    /// replaced record returns `Ok(false)` and leaves the current entry
    /// untouched.
    pub fn unlink_regular_file_matching(
        &self,
        name: &str,
        expected_bytes: Option<&[u8]>,
        max_bytes: u64,
    ) -> std::io::Result<bool> {
        use std::io::Read as _;

        use rustix::fs::{AtFlags, FileType, Mode, OFlags, openat, statat, unlinkat};
        use rustix::io::Errno;

        let Some(expected) = expected_bytes else {
            // No content pin: verify a regular non-symlink file and unlink it.
            let Ok(fd) = openat(
                &self.fd,
                name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            ) else {
                return Ok(false);
            };
            let file = std::fs::File::from(fd);
            let Ok(metadata) = file.metadata() else {
                return Ok(false);
            };
            if !metadata.file_type().is_file() {
                return Ok(false);
            }
            drop(file);
            return match unlinkat(&self.fd, name, AtFlags::empty()) {
                Ok(()) => Ok(true),
                Err(Errno::NOENT) => Ok(false),
                Err(err) => Err(err.into()),
            };
        };

        // Never claim a symbolic link, directory, or special file into quarantine.
        let Ok(stat) = statat(&self.fd, name, AtFlags::SYMLINK_NOFOLLOW) else {
            return Ok(false);
        };
        if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
            return Ok(false);
        }

        // Claim the entry atomically under a unique dot-prefixed quarantine name
        // inside the same pinned directory. The dot prefix keeps the claim
        // invisible to `<id>.json` scans, and the rename moves the exact entry
        // that passed the check above, so any concurrent replacement written to
        // `name` afterwards lands on a free name and is never unlinked.
        let quarantine_name = format!(
            ".discard-{}-{}-{name}",
            std::process::id(),
            QUARANTINE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        if rustix::fs::renameat(&self.fd, name, &self.fd, &quarantine_name).is_err() {
            return Ok(false);
        }

        // The quarantine entry is now exclusively owned by this call. Verify and
        // compare it through the pinned descriptor before deciding its fate.
        let matched = openat(
            &self.fd,
            &quarantine_name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()
        .and_then(|fd| {
            let file = std::fs::File::from(fd);
            let metadata = file.metadata().ok()?;
            if !metadata.file_type().is_file() || metadata.len() > max_bytes {
                return None;
            }
            let limit = u64::try_from(expected.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1);
            let mut current = Vec::with_capacity(expected.len().min(1024));
            (&file).take(limit).read_to_end(&mut current).ok()?;
            (current.as_slice() == expected).then_some(())
        })
        .is_some();

        if matched {
            return match unlinkat(&self.fd, &quarantine_name, AtFlags::empty()) {
                Ok(()) => Ok(true),
                // The quarantine entry vanished between the claim and the
                // unlink, so nothing was deleted: report `false` instead of a
                // successful removal.
                Err(Errno::NOENT) => Ok(false),
                Err(unlink_err) => {
                    // The unlink failed: restore the quarantined entry to
                    // `name` first so the pending record is never left hidden
                    // under a `.discard-*` name, then propagate the failure.
                    // If the restore fails too, report both failures so the
                    // caller never loses either error.
                    let unlink_io = std::io::Error::from(unlink_err);
                    if let Err(restore_err) = self.restore_quarantined_entry(&quarantine_name, name)
                    {
                        return Err(std::io::Error::new(
                            unlink_io.kind(),
                            format!(
                                "failed to unlink matched file ({unlink_io}); restore also failed ({restore_err})"
                            ),
                        ));
                    }
                    return Err(unlink_io);
                }
            };
        }

        // Mismatch or failed verification: restore the entry without
        // clobbering a newer file that may have taken `name` in the meantime,
        // and propagate any restore or cleanup failure instead of swallowing
        // it, so a pending record is never silently lost.
        self.restore_quarantined_entry(&quarantine_name, name)?;
        Ok(false)
    }

    /// Restore a quarantined entry back to `name` after a failed match.
    ///
    /// The restore never clobbers a newer entry that took `name` while the
    /// entry was quarantined, and a plain overwriting `renameat` is never used.
    /// On platforms with a non-clobbering atomic rename (`RENAME_NOREPLACE`,
    /// which Apple platforms implement as `RENAME_EXCL`) the entry is renamed
    /// back with `rustix::fs::RenameFlags::NOREPLACE`: the rename succeeds
    /// atomically only while `name` is free and leaves zero stray quarantine
    /// files behind. When `name` is occupied, the newer entry is left intact
    /// and only the quarantine copy is removed. Platforms without
    /// non-clobbering rename support fall back to a hard link
    /// (`linkat`), which fails with `EEXIST` when `name` is occupied. Cleanup
    /// failures (`Errno::NOENT` aside) are propagated instead of swallowed.
    fn restore_quarantined_entry(&self, quarantine_name: &str, name: &str) -> std::io::Result<()> {
        use rustix::fs::{AtFlags, linkat};
        use rustix::io::Errno;

        // Primary path: atomic non-clobbering rename where the platform
        // supports `RENAME_NOREPLACE`.
        #[cfg(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "redox"
        ))]
        {
            use rustix::fs::{RenameFlags, renameat_with};

            match renameat_with(
                &self.fd,
                quarantine_name,
                &self.fd,
                name,
                RenameFlags::NOREPLACE,
            ) {
                Ok(()) => return Ok(()),
                // A newer entry took `name`: leave it intact and drop the
                // quarantine copy.
                Err(Errno::EXIST) => return self.unlink_quarantine_entry(quarantine_name),
                // `Errno::NOSYS`, `Errno::INVAL`, and `Errno::OPNOTSUPP`
                // report a filesystem without non-clobbering rename support
                // (old macOS reports `NOSYS` when `renameatx_np` is
                // unavailable); any other unexpected error also falls through
                // so the hard-link path below gets a chance to restore the
                // entry and report its own error.
                Err(_) => {}
            }
        }

        // Fallback: hard-link the quarantine entry back to `name`. `linkat`
        // fails with `EEXIST` when `name` is occupied, so a newer entry is
        // never clobbered and a plain overwriting `renameat` is never
        // attempted.
        match linkat(&self.fd, quarantine_name, &self.fd, name, AtFlags::empty()) {
            // The hard link restored the entry, or a newer entry already took
            // `name`: in both cases the quarantine copy is dropped and the
            // visible entry is preserved.
            Ok(()) | Err(Errno::EXIST) => self.unlink_quarantine_entry(quarantine_name),
            Err(err) => Err(err.into()),
        }
    }

    /// Remove a quarantine entry once a restore has preserved the visible
    /// entry at `name`.
    ///
    /// `Errno::NOENT` (the quarantine entry is already gone) is treated as
    /// success; any other failure is propagated so the caller never silently
    /// leaves a stray `.discard-*` file behind.
    fn unlink_quarantine_entry(&self, quarantine_name: &str) -> std::io::Result<()> {
        use rustix::fs::{AtFlags, unlinkat};
        use rustix::io::Errno;

        match unlinkat(&self.fd, quarantine_name, AtFlags::empty()) {
            Ok(()) | Err(Errno::NOENT) => Ok(()),
            Err(err) => Err(err.into()),
        }
    }
}

/// Read up to `max_bytes` of UTF-8 text from a regular, non-symlink file.
pub(crate) fn read_regular_string_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> HermesResult<Option<String>> {
    use std::io::Read as _;

    let Some((file, _meta)) = open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > max_bytes {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {max_bytes}-byte limit: {}",
            path.display()
        )));
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!(
            "{label} must contain valid UTF-8: {}",
            path.display()
        ))
    })?;
    Ok(Some(text))
}

/// Effective Unix user ID of the current process, when the platform exposes one.
///
/// `rustix::process::geteuid` is a safe, cross-platform `geteuid(2)` binding and
/// is already a direct `hermes-core` dependency on Unix. Using it here covers
/// macOS and the BSDs, where `/proc/self/status` does not exist, without adding
/// a platform-specific file read or a new dependency. Non-Unix targets return
/// `None`; ownership checks that need an effective UID must treat `None` as a
/// fail-closed condition.
#[cfg(unix)]
#[must_use]
pub fn current_effective_uid() -> Option<u32> {
    Some(rustix::process::geteuid().as_raw())
}

/// Effective process user ID on platforms without Unix ownership semantics.
#[cfg(not(unix))]
#[must_use]
pub const fn current_effective_uid() -> Option<u32> {
    None
}

/// Validate ownership and mode of a private leaf directory.
///
/// Returns the mode to apply with `fchmod` when group/other permission bits are
/// present, or `Ok(None)` when the leaf already has no group/other bits.
///
/// Ownership handling is deliberately fail-closed for both non-root and root
/// processes:
/// - An unknown effective UID is a security error, even when the leaf already
///   has tight permissions.
/// - A non-root process cannot tighten a foreign-owned leaf, and even a leaf
///   already at `0o700` remains under the foreign owner's control (they can
///   tighten or loosen it at will).
/// - A root process can technically chmod any directory, but a foreign-owned
///   leaf is still controlled by another user who can replace its contents or
///   restore broad permissions, so it is not a trustworthy private state dir.
///   Only a root-owned leaf is accepted when `euid == 0`.
#[cfg(unix)]
fn validate_private_leaf_ownership_and_mode(
    uid: u32,
    euid: Option<u32>,
    mode: u32,
) -> HermesResult<Option<u32>> {
    let Some(euid) = euid else {
        return Err(HermesError::Security(format!(
            "cannot determine effective uid to validate private state directory owned by uid {uid}"
        )));
    };
    if uid != euid {
        return Err(HermesError::Security(format!(
            "private state directory owned by uid {uid}, expected effective uid {euid}"
        )));
    }
    let tightened = mode & 0o700;
    if tightened == mode {
        return Ok(None);
    }
    Ok(Some(0o700))
}

/// Map a failed `fchmod` on a leaf that still has group/other permission bits
/// to a fail-closed security error.
#[cfg(unix)]
fn map_private_leaf_tighten_error(path: &Path, err: std::io::Error) -> HermesError {
    use std::io::ErrorKind;

    const EROFS: i32 = 30;

    if err.kind() == ErrorKind::PermissionDenied || err.raw_os_error() == Some(EROFS) {
        HermesError::Security(format!(
            "cannot remove group/other permissions from private state directory: {}: {err}",
            path.display()
        ))
    } else {
        err.into()
    }
}

#[cfg(unix)]
fn tighten_private_dir_leaf(path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let file = match open_readonly_nofollow(path) {
        Ok(file) => file,
        Err(err) if is_nofollow_errno(err.raw_os_error()) => {
            return Err(HermesError::Security(format!(
                "refusing symlink state directory: {}",
                path.display()
            )));
        }
        Err(err) => return Err(err.into()),
    };
    let meta = file.metadata()?;
    if !meta.is_dir() {
        return Err(HermesError::Validation(format!(
            "expected directory, found file: {}",
            path.display()
        )));
    }
    let mode = meta.permissions().mode() & 0o777;
    let Some(tightened) =
        validate_private_leaf_ownership_and_mode(meta.uid(), current_effective_uid(), mode)?
    else {
        return Ok(());
    };
    file.set_permissions(std::fs::Permissions::from_mode(tightened))
        .map_err(|err| map_private_leaf_tighten_error(path, err))
}

#[cfg(not(unix))]
const fn tighten_private_dir_leaf(_path: &Path) -> HermesResult<()> {
    Ok(())
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::{ensure_private_dir, split_trusted_os_prefix};
    use crate::HermesError;

    #[test]
    fn split_trusted_os_prefix_allows_var_run_but_keeps_tempdir_symlinks_in_tail() {
        use std::path::Path;

        let (anchor, rel) = split_trusted_os_prefix(Path::new("/var/run/hermes/offset"));
        assert_eq!(rel, Path::new("hermes/offset"));
        if let Ok(canon) = std::fs::canonicalize("/var/run") {
            assert_eq!(anchor, canon);
            assert!(
                !std::fs::symlink_metadata(&anchor)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
        }

        // Prefix matching must be component-aware.
        let (other_anchor, other_rel) = split_trusted_os_prefix(Path::new("/var/runtime/x"));
        if let Ok(canon_var) = std::fs::canonicalize("/var") {
            assert_eq!(other_anchor, canon_var);
            assert_eq!(other_rel, Path::new("runtime/x"));
        }

        let root = tempfile::tempdir().unwrap();
        let evil = root.path().join("symlink_dir").join("sub");
        let (tmp_anchor, tmp_rel) = split_trusted_os_prefix(&evil);
        assert!(tmp_rel.ends_with("symlink_dir/sub"));
        assert_ne!(tmp_anchor, evil);
    }

    #[test]
    fn ensure_private_dir_sets_0700_on_intermediate_dirs_and_rejects_symlinks() {
        let root = tempfile::tempdir().unwrap();
        let nested = root.path().join("level1").join("level2").join("leaf");
        ensure_private_dir(&nested).unwrap();

        for dir in [
            root.path().join("level1"),
            root.path().join("level1").join("level2"),
            nested,
        ] {
            let mode = std::fs::symlink_metadata(&dir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700, "dir {} had mode {:o}", dir.display(), mode);
        }

        let target = root.path().join("real");
        let link = root.path().join("link");
        std::fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            ensure_private_dir(&link.join("child").join("grandchild")),
            Err(HermesError::Security(_))
        ));
        assert!(!target.join("child").exists());
        assert!(matches!(
            ensure_private_dir(&root.path().join("level1").join("..").join("escape")),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn current_effective_uid_is_available_on_unix() {
        let uid = super::current_effective_uid().expect("unix exposes an effective uid");
        #[cfg(target_os = "linux")]
        {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let proc_uid = status
                .lines()
                .find_map(|line| line.strip_prefix("Uid:"))
                .and_then(|value| value.split_whitespace().nth(1))
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap();
            assert_eq!(uid, proc_uid);
        }
    }

    #[test]
    fn ensure_private_dir_rejects_world_writable_non_sticky_ancestry() {
        let root = tempfile::tempdir().unwrap();
        let shared = root.path().join("shared");
        std::fs::create_dir(&shared).unwrap();
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(matches!(
            ensure_private_dir(&shared.join("leaf")),
            Err(HermesError::Security(_))
        ));
        assert!(!shared.join("leaf").exists());

        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o1777)).unwrap();
        ensure_private_dir(&shared.join("leaf")).unwrap();
        assert_eq!(
            std::fs::symlink_metadata(shared.join("leaf"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
    }

    #[test]
    fn private_leaf_rejects_mismatched_owner_fail_closed() {
        for mode in [0o777, 0o755, 0o700, 0o070, 0o007] {
            // Foreign UID for a non-root process, including root-owned leaves.
            for foreign_uid in [0, 2000] {
                assert!(
                    matches!(
                        super::validate_private_leaf_ownership_and_mode(
                            foreign_uid,
                            Some(1000),
                            mode
                        ),
                        Err(HermesError::Security(_))
                    ),
                    "mode {mode:o} owned by uid {foreign_uid} must fail closed"
                );
            }
            // Root also refuses a foreign-owned leaf: the other owner retains
            // control of contents and can restore broad permissions.
            assert!(matches!(
                super::validate_private_leaf_ownership_and_mode(1000, Some(0), mode),
                Err(HermesError::Security(_))
            ));
        }
    }

    #[test]
    fn private_leaf_accepts_tight_self_owned_and_tightens_loose_modes() {
        // Already tight self-owned 0o700 needs no fchmod.
        assert_eq!(
            super::validate_private_leaf_ownership_and_mode(1000, Some(1000), 0o700).ok(),
            Some(None)
        );
        // Root-owned 0o700 for root is also already tight.
        assert_eq!(
            super::validate_private_leaf_ownership_and_mode(0, Some(0), 0o700).ok(),
            Some(None)
        );
        // Group/other bits require tightening to 0o700.
        for mode in [0o777, 0o755, 0o770, 0o707, 0o077, 0o071] {
            assert_eq!(
                super::validate_private_leaf_ownership_and_mode(1000, Some(1000), mode).ok(),
                Some(Some(0o700)),
                "mode {mode:o} must be tightened"
            );
        }

        // When the effective UID is unavailable, validation fails closed even
        // for already-tight modes.
        for mode in [0o755, 0o700] {
            assert!(matches!(
                super::validate_private_leaf_ownership_and_mode(1000, None, mode),
                Err(HermesError::Security(_))
            ));
        }
    }

    #[test]
    fn private_leaf_tighten_errors_fail_closed_when_group_bits_remain() {
        let needs_tightening =
            super::validate_private_leaf_ownership_and_mode(1000, Some(1000), 0o777).ok();
        assert_eq!(needs_tightening, Some(Some(0o700)));
        let path = std::path::Path::new("private-leaf");

        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert!(matches!(
            super::map_private_leaf_tighten_error(path, denied),
            HermesError::Security(_)
        ));

        // EROFS is errno 30 on the supported Unix targets.
        let erofs = std::io::Error::from_raw_os_error(30);
        assert!(matches!(
            super::map_private_leaf_tighten_error(path, erofs),
            HermesError::Security(_)
        ));

        // Unrelated I/O failures propagate as I/O errors rather than succeeding.
        let other = std::io::Error::from_raw_os_error(5);
        assert!(matches!(
            super::map_private_leaf_tighten_error(path, other),
            HermesError::Io(_)
        ));
    }

    #[test]
    fn ensure_private_dir_accepts_already_tight_self_owned_leaf() {
        let root = tempfile::tempdir().unwrap();
        let leaf = root.path().join("tight-leaf");
        std::fs::create_dir(&leaf).unwrap();
        std::fs::set_permissions(&leaf, std::fs::Permissions::from_mode(0o700)).unwrap();

        ensure_private_dir(&leaf).unwrap();
        assert_eq!(
            std::fs::symlink_metadata(&leaf)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
    }

    #[test]
    fn open_regular_nofollow_opens_regular_files_and_refuses_links() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("state.json");
        std::fs::write(&file, b"{}").unwrap();
        let (opened, metadata) = super::open_regular_nofollow(&file, "test file", false)
            .unwrap()
            .unwrap();
        assert!(metadata.is_file());
        assert_eq!(opened.metadata().unwrap().len(), 2);
        assert!(
            super::open_regular_nofollow(&root.path().join("absent"), "absent file", false)
                .unwrap()
                .is_none()
        );

        let link = root.path().join("link.json");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(matches!(
            super::open_regular_nofollow(&link, "test file", false),
            Err(HermesError::Security(_))
        ));
        assert_eq!(std::fs::read(&file).unwrap(), b"{}");

        let directory = root.path().join("directory");
        std::fs::create_dir(&directory).unwrap();
        assert!(
            super::open_regular_nofollow(&directory, "test directory", true)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            super::open_regular_nofollow(&directory, "test directory", false),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn pinned_directory_helpers_refuse_symlinks_and_match_content_on_unlink() {
        let root = tempfile::tempdir().unwrap();
        let queue = root.path().join("queue");
        let child = queue.join("memory");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::write(child.join("aaaaaaaa.json"), b"reviewed").unwrap();
        std::fs::write(child.join("bbbbbbbb.json"), b"replacement").unwrap();

        let dir = super::PinnedDirectory::open_nofollow(&queue)
            .unwrap()
            .open_subdirectory_nofollow("memory")
            .unwrap();
        let names = dir.entry_names_bounded(16);
        assert!(names.contains(&"aaaaaaaa.json".to_owned()));
        assert_eq!(dir.entry_names_bounded(1).len(), 1);
        assert!(dir.is_regular_file("aaaaaaaa.json"));
        assert_eq!(
            dir.read_regular_file_bounded("aaaaaaaa.json", 64)
                .as_deref(),
            Some(b"reviewed".as_slice())
        );
        assert!(dir.read_regular_file_bounded("aaaaaaaa.json", 4).is_none());

        // A symlinked directory or missing child fails closed.
        let swap = root.path().join("swap");
        std::os::unix::fs::symlink(&child, &swap).unwrap();
        assert!(super::PinnedDirectory::open_nofollow(&swap).is_none());
        assert!(
            super::PinnedDirectory::open_nofollow(&queue)
                .unwrap()
                .open_subdirectory_nofollow("missing")
                .is_none()
        );

        // A symlinked record is neither readable nor unlinkable.
        std::os::unix::fs::symlink(child.join("bbbbbbbb.json"), child.join("cccccccc.json"))
            .unwrap();
        assert!(dir.read_regular_file_bounded("cccccccc.json", 64).is_none());
        assert!(
            !dir.unlink_regular_file_matching("cccccccc.json", None, u64::MAX)
                .unwrap()
        );
        assert!(!dir.is_regular_file("cccccccc.json"));

        // A non-regular entry (directory) is refused without unlinking.
        std::fs::create_dir(child.join("dddddddd.json")).unwrap();
        assert!(dir.read_regular_file_bounded("dddddddd.json", 64).is_none());
        assert!(
            !dir.unlink_regular_file_matching("dddddddd.json", None, u64::MAX)
                .unwrap()
        );
        assert!(child.join("dddddddd.json").is_dir());

        // Content mismatch preserves the record; exact match unlinks it.
        assert!(
            !dir.unlink_regular_file_matching("aaaaaaaa.json", Some(b"different"), u64::MAX)
                .unwrap()
        );
        assert_eq!(
            std::fs::read(child.join("aaaaaaaa.json")).unwrap(),
            b"reviewed"
        );

        // An entry larger than `max_bytes` is restored, not unlinked.
        std::fs::write(child.join("eeeeeeee.json"), b"oversized-content").unwrap();
        assert!(
            !dir.unlink_regular_file_matching("eeeeeeee.json", Some(b"oversized-content"), 4)
                .unwrap()
        );
        assert_eq!(
            std::fs::read(child.join("eeeeeeee.json")).unwrap(),
            b"oversized-content"
        );

        // Neither the mismatched nor the oversized attempt may leave a stray
        // quarantine file behind.
        let strays: Vec<String> = dir
            .entry_names_bounded(64)
            .into_iter()
            .filter(|name| name.starts_with(".discard-"))
            .collect();
        assert!(strays.is_empty(), "stray quarantine files: {strays:?}");

        assert!(
            dir.unlink_regular_file_matching("aaaaaaaa.json", Some(b"reviewed"), u64::MAX)
                .unwrap()
        );
        assert!(!child.join("aaaaaaaa.json").exists());
    }

    #[test]
    fn quarantine_restore_never_clobbers_newer_entry_and_leaves_no_strays() {
        let root = tempfile::tempdir().unwrap();
        let queue = root.path().join("queue");
        std::fs::create_dir_all(&queue).unwrap();
        let dir = super::PinnedDirectory::open_nofollow(&queue).unwrap();

        // A record hidden under a `.discard-*` quarantine name while a newer
        // entry took its visible name before the restore runs.
        let quarantine_name = format!(".discard-{}-1-aaaaaaaa.json", std::process::id());
        std::fs::write(queue.join(&quarantine_name), b"quarantined-bytes").unwrap();
        std::fs::write(queue.join("aaaaaaaa.json"), b"newer-bytes").unwrap();

        // The restore must never clobber the newer entry and must leave zero
        // stray `.discard-*` files behind.
        dir.restore_quarantined_entry(&quarantine_name, "aaaaaaaa.json")
            .unwrap();
        assert_eq!(
            std::fs::read(queue.join("aaaaaaaa.json")).unwrap(),
            b"newer-bytes"
        );
        assert!(!queue.join(&quarantine_name).exists());
        let strays: Vec<String> = dir
            .entry_names_bounded(16)
            .into_iter()
            .filter(|name| name.starts_with(".discard-"))
            .collect();
        assert!(strays.is_empty(), "stray quarantine files: {strays:?}");

        // The same guarantee holds through the full mismatched
        // `unlink_regular_file_matching` flow: the current entry is preserved
        // byte-for-byte and no quarantine stray survives.
        std::fs::write(queue.join("bbbbbbbb.json"), b"reviewed").unwrap();
        assert!(
            !dir.unlink_regular_file_matching("bbbbbbbb.json", Some(b"different"), u64::MAX)
                .unwrap()
        );
        assert_eq!(
            std::fs::read(queue.join("bbbbbbbb.json")).unwrap(),
            b"reviewed"
        );
        let strays: Vec<String> = dir
            .entry_names_bounded(16)
            .into_iter()
            .filter(|name| name.starts_with(".discard-"))
            .collect();
        assert!(strays.is_empty(), "stray quarantine files: {strays:?}");
    }

    #[test]
    fn ensure_private_dir_tightens_existing_leaf_without_touching_existing_parent() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("shared-parent");
        let leaf = parent.join("leaf");
        std::fs::create_dir(&parent).unwrap();
        std::fs::create_dir(&leaf).unwrap();
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&leaf, std::fs::Permissions::from_mode(0o755)).unwrap();

        ensure_private_dir(&leaf).unwrap();
        assert_eq!(
            std::fs::symlink_metadata(&parent)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        assert_eq!(
            std::fs::symlink_metadata(&leaf)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );

        // write_private_new refuses to clobber an existing file.
        let existing = leaf.join("keep");
        std::fs::write(&existing, b"orig").unwrap();
        assert!(super::write_private_new(&existing, b"new").is_err());
        assert_eq!(std::fs::read(&existing).unwrap(), b"orig");

        // TempFileGuard unlinks when armed and keeps when disarmed.
        let doomed = leaf.join("doomed");
        std::fs::write(&doomed, b"x").unwrap();
        {
            let _guard = super::TempFileGuard::new(&doomed);
        }
        assert!(!doomed.exists());
    }

    #[test]
    fn private_new_refuses_a_dangling_link_and_never_creates_its_target() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("does-not-exist");
        let link = root.path().join("spill.txt");
        std::os::unix::fs::symlink(&missing, &link).unwrap();

        // O_NOFOLLOW refuses the link itself; the missing target stays absent.
        assert!(super::write_private_new(&link, b"x").is_err());
        assert!(!missing.exists());
    }

    #[test]
    fn unix_open_flags_match_target_fcntl_values() {
        let (nofollow, nonblock) = super::unix_open_flag_values();

        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "tvos",
            target_os = "watchos",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
        ))]
        assert_eq!((nofollow, nonblock), (0o0400, 0o0004));

        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
            )
        ))]
        assert_eq!((nofollow, nonblock), (0o0100000, 0o04000));

        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
            )
        ))]
        assert_eq!((nofollow, nonblock), (0o0_400_000, 0o04000));

        #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
        assert_eq!((nofollow, nonblock), (0o0400000, 0o00200));

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "sparc", target_arch = "sparc64")
        ))]
        assert_eq!((nofollow, nonblock), (0o0400000, 0o40000));

        #[cfg(all(
            target_os = "android",
            any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
        ))]
        assert_eq!((nofollow, nonblock), (0o0_400_000, 0o04000));

        assert_eq!(super::unix_nofollow_nonblock_flags(), nofollow | nonblock);
    }

    #[test]
    fn installed_share_asset_dir_resolves_both_layouts_and_rejects_symlinks() {
        let root = tempfile::tempdir().unwrap();
        // Layout 1: assets beside the binary inside the executable directory.
        let adjacent = root.path().join("bin");
        std::fs::create_dir_all(adjacent.join("share/hermes/skills")).unwrap();
        let exe_adjacent = adjacent.join("hermes");
        std::fs::write(&exe_adjacent, b"binary").unwrap();
        assert_eq!(
            super::installed_share_asset_dir_from(&exe_adjacent, "skills"),
            Some(adjacent.join("share/hermes/skills"))
        );
        // A missing asset resolves to None.
        assert_eq!(
            super::installed_share_asset_dir_from(&exe_adjacent, "locales"),
            None
        );

        // Layout 2: a sibling share/hermes tree next to the bin directory.
        let prefix = root.path().join("fhs");
        std::fs::create_dir_all(prefix.join("bin")).unwrap();
        std::fs::create_dir_all(prefix.join("share/hermes/locales")).unwrap();
        let exe_fhs = prefix.join("bin").join("hermes");
        std::fs::write(&exe_fhs, b"binary").unwrap();
        assert_eq!(
            super::installed_share_asset_dir_from(&exe_fhs, "locales"),
            Some(prefix.join("share/hermes/locales"))
        );
        // The adjacent layout wins over the sibling layout.
        std::fs::create_dir_all(prefix.join("bin/share/hermes/locales")).unwrap();
        assert_eq!(
            super::installed_share_asset_dir_from(&exe_fhs, "locales"),
            Some(prefix.join("bin/share/hermes/locales"))
        );

        // A symlinked asset directory is rejected.
        let linked = prefix.join("bin/share/hermes/linked");
        std::os::unix::fs::symlink(prefix.join("share/hermes/locales"), &linked).unwrap();
        assert_eq!(
            super::installed_share_asset_dir_from(&exe_fhs, "linked"),
            None
        );

        // A symlinked intermediate component is rejected too.
        let swapped = root.path().join("swapped");
        std::fs::create_dir_all(swapped.join("bin")).unwrap();
        std::fs::create_dir_all(root.path().join("real-share/hermes/skills")).unwrap();
        std::os::unix::fs::symlink(root.path().join("real-share"), swapped.join("bin/share"))
            .unwrap();
        let exe_swapped = swapped.join("bin/hermes");
        std::fs::write(&exe_swapped, b"binary").unwrap();
        assert_eq!(
            super::installed_share_asset_dir_from(&exe_swapped, "skills"),
            None
        );
    }

    #[test]
    fn installed_share_asset_dir_rejects_unsafe_asset_names() {
        let root = tempfile::tempdir().unwrap();
        let exe = root.path().join("hermes");
        std::fs::write(&exe, b"binary").unwrap();
        for asset in ["", ".", "..", "a/b", "/abs", "a/../b"] {
            assert_eq!(
                super::installed_share_asset_dir_from(&exe, asset),
                None,
                "asset {asset:?} must not resolve"
            );
        }
    }

    #[test]
    fn hermes_config_path_applies_only_to_default_profile() {
        const CHILD: &str = "HERMES_CORE_TEST_CONFIG_PATH_PROFILE";
        if std::env::var_os(CHILD).is_some() {
            let base = std::path::Path::new("/tmp/hermes-profile-test-base");
            let override_path = std::env::var("HERMES_CONFIG_PATH").unwrap();
            let default_home = super::HermesHome::resolve(Some(base), None).unwrap();
            let named_home = super::HermesHome::resolve(Some(base), Some("work")).unwrap();
            assert_eq!(
                default_home.config_file(),
                std::path::PathBuf::from(override_path)
            );
            assert_eq!(
                named_home.config_file(),
                base.join("profiles").join("work").join("config.yaml")
            );
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("paths::tests::hermes_config_path_applies_only_to_default_profile")
            .arg("--exact")
            .env_clear()
            .env(CHILD, "1")
            .env("HERMES_CONFIG_PATH", "/etc/hermes/override.yaml")
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn windows_reserved_device_names_cover_ads_suffixes_and_clock_dollar() {
        for reserved in [
            "CON",
            "con",
            "CON.txt",
            "con.foo",
            "NUL ",
            "NUL.",
            // NTFS alternate data streams alias the bare device.
            "CON:stream",
            "NUL:data",
            "con:ads:$DATA",
            "COM1:port",
            "lpt9:.txt",
            // The DOS clock device is reserved with or without an extension.
            "CLOCK$",
            "clock$",
            "CLOCK$.sys",
            "clock$.txt",
        ] {
            assert!(
                super::is_windows_reserved_device_name(reserved),
                "{reserved:?} must be reserved"
            );
            assert!(
                matches!(
                    super::validate_profile_name(reserved),
                    Err(HermesError::Validation(_))
                ),
                "{reserved:?} must not validate as a profile name"
            );
        }
        for ordinary in [
            "console",
            "nullesque",
            "clock",
            "clocky",
            "COM10",
            "COM100",
            "CONSOLE:stream",
            "config",
        ] {
            assert!(
                !super::is_windows_reserved_device_name(ordinary),
                "{ordinary:?} must not be reserved"
            );
        }
    }
}

#[cfg(all(test, windows))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod windows_tests {
    use super::{
        is_reparse_point, open_readonly_nofollow, open_regular_nofollow, write_private_new,
    };
    use crate::HermesError;

    #[test]
    fn open_regular_nofollow_opens_regular_files_and_reports_missing_paths() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("state.json");
        std::fs::write(&file, b"{}").unwrap();
        let (opened, metadata) = open_regular_nofollow(&file, "test file", false)
            .unwrap()
            .unwrap();
        assert!(metadata.is_file());
        assert!(!is_reparse_point(&metadata));
        assert_eq!(opened.metadata().unwrap().len(), 2);
        assert!(
            open_regular_nofollow(&root.path().join("absent"), "absent file", false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn open_regular_nofollow_refuses_a_link_by_the_handle_it_opens() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("target.json");
        std::fs::write(&target, b"target").unwrap();
        let link = root.path().join("link.json");
        // Creating a file link needs a privilege that the test user may not hold.
        if let Err(error) = std::os::windows::fs::symlink_file(&target, &link) {
            eprintln!("not exercised: this user cannot create file links: {error}");
            return;
        }

        // The link itself is opened, never its target.
        let opened = open_readonly_nofollow(&link).unwrap();
        assert!(is_reparse_point(&opened.metadata().unwrap()));
        assert!(matches!(
            open_regular_nofollow(&link, "test file", false),
            Err(HermesError::Security(_))
        ));
        assert_eq!(std::fs::read(&target).unwrap(), b"target");
    }

    #[test]
    fn private_new_refuses_a_dangling_link_and_never_creates_its_target() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("does-not-exist");
        let link = root.path().join("spill.txt");
        // Creating a file link needs a privilege that the test user may not hold.
        if let Err(error) = std::os::windows::fs::symlink_file(&missing, &link) {
            eprintln!("not exercised: this user cannot create file links: {error}");
            return;
        }

        // CREATE_NEW alone would create the missing target of the link, so the
        // existing path of any kind is refused first and the target stays absent.
        assert!(write_private_new(&link, b"x").is_err());
        assert!(!missing.exists());
    }
}
