//! Isolated Git worktree lifecycle management via strict argv-only `git worktree` commands.
//!
//! `create`, `archive_diff`, and `remove` execute Git against a private `0700`
//! shadow `GIT_DIR` whose `config` and `info/` directory Hermes synthesized
//! itself, so the untrusted repository's `.git/config` and
//! `.git/info/attributes` are never opened by pathname at all: the concurrent
//! swap-and-restore window between the pre- and post-use audit cannot reach
//! Git. On Unix the shadow reaches repository data through pure-data symlinks;
//! everywhere else (and on Unix when requested) it copies bounded refs metadata
//! and points `GIT_OBJECT_DIRECTORY` at the real object store, so the same
//! isolation holds on platforms without symlinks. The audit and the
//! unconditional `-c`/environment pins remain as defense in depth.
//!
//! Installing linked worktree metadata, propagating created branch refs, and
//! removing worktree checkouts are confined to directory descriptors pinned
//! with `openat`/`renameat`/`unlinkat`. Platforms whose `std::fs` has no such
//! descriptor-relative primitives fail closed with a `Security` error instead
//! of mutating through (re-canonicalizable) pathnames a concurrent parent
//! swap could redirect.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs::File;
#[cfg(unix)]
use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime};

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{FileIdentity, PathPolicy, Redactor, file_identity};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _};

use uuid::Uuid;

#[cfg(unix)]
use crate::support::unix_nofollow_nonblock_flags;
use crate::support::{
    acquire_exclusive_lock, atomic_write_private, read_opened_regular_file_bounded,
    read_to_string_bounded, reject_symlink,
};

/// Registry filename stored inside the worktrees base directory.
pub const WORKTREE_REGISTRY_FILENAME: &str = ".hermes-worktrees.json";

/// Sibling advisory lockfile serializing `.hermes-worktrees.json` reads and writes.
const WORKTREE_REGISTRY_LOCK_FILENAME: &str = ".hermes-worktrees.lock";

/// Maximum accepted length for Git worktree names, branch names, and base refs.
pub const MAX_GIT_IDENTIFIER_LEN: usize = 128;

/// Default execution timeout for `git` worktree subprocesses in seconds.
pub const DEFAULT_GIT_TIMEOUT_SECS: u64 = 30;

/// Maximum bytes read from each `git` subprocess pipe (`stdout` and `stderr`, 2 MiB).
pub const MAX_GIT_OUTPUT_BYTES: usize = 2 * 1024 * 1024;

/// Maximum redacted `stderr` characters included in returned `git` errors.
const MAX_GIT_STDERR_CHARS: usize = 8_192;

/// Maximum allowed size of `.hermes-worktrees.json` on disk (2 MiB).
const MAX_WORKTREE_REGISTRY_BYTES: usize = 2 * 1024 * 1024;

/// Grace period for draining child stdout/stderr reader tasks once `git` exits.
const GIT_PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

// `NUL` is the Win32 null device in every working directory, including Git for
// Windows' MSYS2 build, which rejects the `\\.\NUL` spelling for these values.
#[cfg(windows)]
const GIT_CONFIG_GLOBAL_NULL: &str = "NUL";
#[cfg(not(windows))]
const GIT_CONFIG_GLOBAL_NULL: &str = "/dev/null";

#[cfg(windows)]
const GIT_HOOKS_PATH_NULL_ARG: &str = "core.hooksPath=NUL";
#[cfg(not(windows))]
const GIT_HOOKS_PATH_NULL_ARG: &str = "core.hooksPath=/dev/null";

#[cfg(windows)]
const GIT_ATTRIBUTES_FILE_NULL_ARG: &str = "core.attributesFile=NUL";
#[cfg(not(windows))]
const GIT_ATTRIBUTES_FILE_NULL_ARG: &str = "core.attributesFile=/dev/null";

/// Git's canonical empty tree object id for SHA-1 repositories, used as the
/// `attr.tree`/`GIT_ATTR_SOURCE` anchor so no tracked `.gitattributes` is ever read.
const GIT_EMPTY_TREE_SHA1: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Git's canonical empty tree object id for SHA-256 repositories (`extensions.objectformat = sha256`).
const GIT_EMPTY_TREE_SHA256: &str =
    "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321";

/// Minimal safe environment variable allowlist forwarded into `git` subprocesses.
const SAFE_GIT_ENV_KEYS: &[&str] = &["PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM"];

/// Conservative absolute `PATH` used when the inherited value has no absolute components.
#[cfg(windows)]
const SAFE_GIT_PATH_DEFAULT: &str = r"C:\Windows\System32;C:\Windows";
#[cfg(not(windows))]
const SAFE_GIT_PATH_DEFAULT: &str = "/usr/local/bin:/usr/bin:/bin";

const MAX_GIT_METADATA_BYTES: usize = 64 * 1024;
const MAX_GIT_CONFIG_BYTES: usize = 256 * 1024;
const MAX_GIT_CONFIG_NAME_LEN: usize = 128;
const MAX_SYMLINK_HOPS: usize = 40;

/// Upper bound on per-repository filter drivers neutralised with explicit `-c` pins.
const MAX_GIT_FILTER_NEUTRALIZERS: usize = 64;

/// Highest-precedence attributes override written into every shadow `info/` directory.
///
/// Unsetting the execution-capable `filter` attribute for every path makes it
/// win over tracked working-tree `.gitattributes` even on Git versions that
/// predate `attr.tree`/`GIT_ATTR_SOURCE`. External diff drivers remain disabled
/// with `--no-ext-diff --no-textconv`; clearing the `diff` attribute itself
/// would mark files binary and suppress the textual diffs Hermes must capture.
const GIT_SHADOW_ATTRIBUTES_OVERRIDE: &[u8] = b"* -filter\n";

/// Maximum directory depth inspected while proving a checkout has no
/// initialized submodule.
#[cfg(unix)]
const MAX_SUBMODULE_SCAN_DEPTH: usize = 64;

/// Maximum directory entries inspected while proving a checkout has no
/// initialized submodule.
#[cfg(unix)]
const MAX_SUBMODULE_SCAN_ENTRIES: usize = 100_000;

/// Arguments for the non-forced `git status` cleanliness probe.
///
/// `--ignore-submodules=all` is security-critical: `none` makes `git status`
/// descend into every initialized submodule and read its `.git/config` and
/// attributes, which can run an fsmonitor hook or filter driver. The probe
/// must only ever inspect the linked worktree's own index and tracked files.
const SHADOW_WORKTREE_CLEAN_STATUS_ARGS: &[&str] =
    &["status", "--porcelain", "--ignore-submodules=all"];

/// Maximum depth of a worktree metadata tree removed through pinned directory
/// descriptors.
#[cfg(unix)]
const MAX_METADATA_REMOVE_DEPTH: usize = 32;

/// Maximum directory entries removed from a worktree metadata tree through
/// pinned directory descriptors.
#[cfg(unix)]
const MAX_METADATA_REMOVE_ENTRIES: usize = 100_000;

/// Maximum depth of a worktree checkout removed through pinned directory
/// descriptors.
#[cfg(unix)]
const MAX_CHECKOUT_REMOVE_DEPTH: usize = 256;

/// Maximum directory entries removed from a worktree checkout through pinned
/// directory descriptors.
#[cfg(unix)]
const MAX_CHECKOUT_REMOVE_ENTRIES: usize = 2_000_000;

/// Git configuration keys that can execute an external command or driver.
const EXECUTION_CONFIG_KEYS: &[&str] = &[
    "clean", "smudge", "process", "command", "textconv", "driver", "external",
];

/// Repository-local `core` keys that can select an external program or hook.
const UNSAFE_CORE_CONFIG_KEYS: &[&str] = &[
    "fsmonitor",
    "askpass",
    "sshcommand",
    "pager",
    "editor",
    "hookspath",
    "gitproxy",
    "alternaterefscommand",
];

/// Repository-local remote keys that can configure lazy fetching or a transport helper.
const UNSAFE_REMOTE_CONFIG_KEYS: &[&str] = &[
    "promisor",
    "partialclonefilter",
    "uploadpack",
    "receivepack",
];

/// On Unix, only these trusted system binary directories may appear in `PATH` for Git.
#[cfg(unix)]
const TRUSTED_GIT_PATH_DIRS: &[&str] = &["/usr/local/bin", "/usr/bin", "/bin", "/opt/homebrew/bin"];

#[derive(Debug)]
enum PathStep {
    Prefix(OsString),
    RootDir,
    ParentDir,
    Normal(OsString),
}

fn path_steps(path: &Path) -> Vec<PathStep> {
    path.components()
        .filter_map(|component| match component {
            Component::Prefix(prefix) => Some(PathStep::Prefix(prefix.as_os_str().to_os_string())),
            Component::RootDir => Some(PathStep::RootDir),
            Component::CurDir => None,
            Component::ParentDir => Some(PathStep::ParentDir),
            Component::Normal(segment) => Some(PathStep::Normal(segment.to_os_string())),
        })
        .collect()
}

fn is_filesystem_root(path: &Path) -> bool {
    matches!(
        path.components().next_back(),
        None | Some(Component::RootDir | Component::Prefix(_))
    )
}

/// Strip the Windows extended-length (`\\?\`) prefix that `canonicalize` adds.
///
/// Git for Windows rejects verbatim paths passed to `git worktree add` with an
/// `Invalid argument` error, so drive paths are converted back to `X:\...` and
/// verbatim UNC paths (`\\?\UNC\server\share`) to `\\server\share`. Device paths
/// and any other verbatim form are left untouched.
fn strip_windows_verbatim_prefix(path: &Path) -> Cow<'_, Path> {
    let Some(raw) = path.to_str() else {
        return Cow::Borrowed(path);
    };
    let Some(rest) = raw.strip_prefix(r"\\?\") else {
        return Cow::Borrowed(path);
    };
    if let Some(unc) = rest.strip_prefix(r"UNC\") {
        return Cow::Owned(PathBuf::from(format!(r"\\{unc}")));
    }
    let bytes = rest.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        return Cow::Owned(PathBuf::from(rest));
    }
    Cow::Borrowed(path)
}

fn resolved_path(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    if let Ok(resolved) = std::fs::canonicalize(&absolute) {
        return Some(resolved);
    }

    let mut resolved = PathBuf::new();
    let mut pending: VecDeque<PathStep> = path_steps(&absolute).into();
    let mut missing_depth = 0_usize;
    let mut symlink_hops = 0_usize;

    while let Some(step) = pending.pop_front() {
        match step {
            PathStep::Prefix(prefix) => {
                resolved.push(prefix);
                missing_depth = 0;
            }
            PathStep::RootDir => {
                resolved.push(Component::RootDir.as_os_str());
                missing_depth = 0;
            }
            PathStep::ParentDir => {
                if missing_depth > 0 {
                    resolved.pop();
                    missing_depth -= 1;
                    if missing_depth == 0
                        && let Ok(canonical) = std::fs::canonicalize(&resolved)
                    {
                        resolved = canonical;
                    }
                } else if !is_filesystem_root(&resolved) {
                    resolved.pop();
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                    }
                }
            }
            PathStep::Normal(segment) => {
                resolved.push(segment);
                if missing_depth > 0 {
                    missing_depth = missing_depth.saturating_add(1);
                    continue;
                }
                if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                    resolved = canonical;
                    continue;
                }
                if let Ok(metadata) = std::fs::symlink_metadata(&resolved)
                    && metadata.file_type().is_symlink()
                {
                    symlink_hops = symlink_hops.saturating_add(1);
                    if symlink_hops > MAX_SYMLINK_HOPS {
                        return None;
                    }
                    let target = std::fs::read_link(&resolved).ok()?;
                    if target.as_os_str().is_empty() {
                        return None;
                    }
                    if target.is_absolute() {
                        resolved.clear();
                    } else {
                        resolved.pop();
                    }
                    for next_step in path_steps(&target).into_iter().rev() {
                        pending.push_front(next_step);
                    }
                    continue;
                }
                missing_depth = 1;
            }
        }
    }

    (!resolved.as_os_str().is_empty()).then_some(resolved)
}

/// Find the nearest canonical checkout root containing `path`, without spawning Git.
///
/// Existing paths are canonicalized directly. For a missing path, its nearest existing ancestor is
/// canonicalized and the missing suffix is retained. A checkout is recognized by a `.git` directory
/// or regular file, including the marker used by a linked worktree.
pub fn git_toplevel(path: &Path) -> Option<PathBuf> {
    let mut current = resolved_path(path)?;
    if !current.is_dir() {
        current = current.parent()?.to_path_buf();
    }
    loop {
        if std::fs::symlink_metadata(current.join(".git"))
            .is_ok_and(|metadata| metadata.is_dir() || metadata.is_file())
        {
            return Some(current);
        }
        if !current.pop() {
            return None;
        }
    }
}

fn checkout_git_dir(root: &Path) -> Option<PathBuf> {
    let marker = root.join(".git");
    let metadata = std::fs::symlink_metadata(&marker).ok()?;
    if metadata.is_dir() {
        return std::fs::canonicalize(marker).ok();
    }
    if !metadata.is_file() {
        return None;
    }

    let pointer = read_to_string_bounded(&marker, MAX_GIT_METADATA_BYTES, "gitdir pointer").ok()?;
    let pointer = pointer.strip_prefix('\u{feff}').unwrap_or(&pointer).trim();
    let raw_git_dir = pointer.strip_prefix("gitdir:")?.trim();
    if raw_git_dir.is_empty() {
        return None;
    }
    let git_dir = Path::new(raw_git_dir);
    let git_dir = if git_dir.is_absolute() {
        git_dir.to_path_buf()
    } else {
        root.join(git_dir)
    };
    std::fs::canonicalize(git_dir).ok()
}

/// Resolve the lexical (un-canonicalized) private Git directory named by the
/// checkout's `.git` pointer file.
///
/// Unlike [`checkout_git_dir`], this deliberately keeps the spelling from the
/// pointer, so `remove_worktree_on_disk` can pin each component with
/// `O_NOFOLLOW` and detect a `.git/worktrees` path swapped for a symlink
/// before any canonicalization could follow it.
#[cfg(unix)]
fn linked_worktree_git_dir_path(root: &Path) -> Option<PathBuf> {
    let marker = root.join(".git");
    let metadata = std::fs::symlink_metadata(&marker).ok()?;
    if !metadata.is_file() {
        return None;
    }
    let pointer = read_to_string_bounded(&marker, MAX_GIT_METADATA_BYTES, "gitdir pointer").ok()?;
    let pointer = pointer.strip_prefix('\u{feff}').unwrap_or(&pointer).trim();
    let raw_git_dir = pointer.strip_prefix("gitdir:")?.trim();
    if raw_git_dir.is_empty() {
        return None;
    }
    let git_dir = Path::new(raw_git_dir);
    Some(if git_dir.is_absolute() {
        git_dir.to_path_buf()
    } else {
        root.join(git_dir)
    })
}

fn common_git_dir(root: &Path) -> Option<PathBuf> {
    let marker = root.join(".git");
    if !std::fs::symlink_metadata(&marker)
        .ok()?
        .file_type()
        .is_file()
    {
        return None;
    }
    let canonical_marker = std::fs::canonicalize(&marker).ok()?;
    let git_dir = checkout_git_dir(root)?;
    let raw_common = read_to_string_bounded(
        &git_dir.join("commondir"),
        MAX_GIT_METADATA_BYTES,
        "git common directory pointer",
    )
    .ok()?;
    let raw_common = raw_common
        .strip_prefix('\u{feff}')
        .unwrap_or(&raw_common)
        .trim();
    if raw_common.is_empty() {
        return None;
    }
    let common_dir = std::fs::canonicalize(git_dir.join(raw_common)).ok()?;

    // Verify `git_dir` is a direct `<common_dir>/worktrees/<name>` directory whose `gitdir`
    // file points back to `root/.git`, blocking forged `.git` pointers from spoofing ownership.
    let worktrees_dir = common_dir.join("worktrees");
    if git_dir.parent() != Some(worktrees_dir.as_path()) {
        return None;
    }
    let raw_back_ref = read_to_string_bounded(
        &git_dir.join("gitdir"),
        MAX_GIT_METADATA_BYTES,
        "git worktree back-reference",
    )
    .ok()?;
    let raw_back_ref = raw_back_ref
        .strip_prefix('\u{feff}')
        .unwrap_or(&raw_back_ref)
        .trim();
    if raw_back_ref.is_empty() {
        return None;
    }
    let back_ref = Path::new(raw_back_ref);
    let back_ref = if back_ref.is_absolute() {
        back_ref.to_path_buf()
    } else {
        git_dir.join(back_ref)
    };
    let canonical_back_ref = std::fs::canonicalize(back_ref).ok()?;
    (canonical_back_ref == canonical_marker).then_some(common_dir)
}

#[derive(Debug)]
struct GitConfigSection {
    name: String,
    subsection: Option<String>,
}

/// The per-checkout and shared Git directories backing a repository root.
enum RepositoryGitDirs {
    /// No `.git` marker: a bare repository whose Git files live at the repository root.
    Bare(PathBuf),
    /// A standard or linked checkout with its private `git_dir` and shared `common_dir`.
    Checkout {
        git_dir: PathBuf,
        common_dir: PathBuf,
    },
}

fn git_repository_dirs(root: &Path) -> HermesResult<RepositoryGitDirs> {
    let marker = root.join(".git");
    let metadata = match std::fs::symlink_metadata(&marker) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(RepositoryGitDirs::Bare(root.to_path_buf()));
        }
        Err(error) => return Err(error.into()),
    };
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        return Err(HermesError::Security(format!(
            "repository Git metadata '{}' must not be a symlink",
            marker.display()
        )));
    }
    let git_dir = if file_type.is_dir() {
        std::fs::canonicalize(&marker)?
    } else if file_type.is_file() {
        checkout_git_dir(root).ok_or_else(|| {
            HermesError::Security(
                "repository Git metadata pointer could not be resolved".to_owned(),
            )
        })?
    } else {
        return Err(HermesError::Security(format!(
            "repository Git metadata '{}' is not a regular file or directory",
            marker.display()
        )));
    };
    let common_dir = common_dir_from_git_dir(&git_dir)?;
    Ok(RepositoryGitDirs::Checkout {
        git_dir,
        common_dir,
    })
}

/// Resolve every repository-local Git configuration file that Git may read.
///
/// A linked worktree stores its private configuration beside its own Git directory
/// and its shared configuration in the common Git directory, so both locations are
/// inspected before any command that could run a configured filter or diff driver.
/// Repositories without a `.git` marker fall back to the bare-repository `config`
/// path at the repository root.
fn git_config_paths_for_repository(root: &Path) -> HermesResult<Vec<PathBuf>> {
    match git_repository_dirs(root)? {
        RepositoryGitDirs::Bare(root) => Ok(vec![root.join("config")]),
        RepositoryGitDirs::Checkout {
            git_dir,
            common_dir,
        } => Ok(vec![
            common_dir.join("config"),
            git_dir.join("config.worktree"),
        ]),
    }
}

/// Resolve `$GIT_COMMON_DIR/info/attributes` for a repository root.
///
/// Git reads this file on every attribute lookup regardless of `attr.tree` or
/// `core.attributesFile` overrides, and resolves it against the common Git
/// directory for linked worktrees as well, so it must be audited explicitly.
fn git_info_attributes_path(root: &Path) -> HermesResult<PathBuf> {
    match git_repository_dirs(root)? {
        RepositoryGitDirs::Bare(root) => Ok(root.join("info/attributes")),
        RepositoryGitDirs::Checkout { common_dir, .. } => Ok(common_dir.join("info/attributes")),
    }
}

fn common_dir_from_git_dir(git_dir: &Path) -> HermesResult<PathBuf> {
    let marker = git_dir.join("commondir");
    let metadata = match std::fs::symlink_metadata(&marker) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(git_dir.to_path_buf()),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "Git common directory pointer '{}' must not be a symlink",
            marker.display()
        )));
    }
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "Git common directory pointer '{}' is not a regular file",
            marker.display()
        )));
    }
    let raw = read_to_string_bounded(
        &marker,
        MAX_GIT_METADATA_BYTES,
        "git common directory pointer",
    )?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw).trim();
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "Git common directory pointer is empty".to_owned(),
        ));
    }
    let common = Path::new(raw);
    let common = if common.is_absolute() {
        common.to_path_buf()
    } else {
        git_dir.join(common)
    };
    Ok(std::fs::canonicalize(&common)?)
}

/// Reject repository-local Git configuration and attributes that can execute external commands.
///
/// The checkout path is untrusted, so filters, external diff drivers, merge drivers,
/// shell aliases, lazy-fetch transports, hooks, pagers, editors, and configuration
/// includes are refused before `git worktree add`, `git worktree remove`, or `git diff`
/// can resolve them. Each inspected file is opened without following a final symlink,
/// held under a shared advisory lock, and tied to its `dev`/`ino`/length/mtime identity
/// plus a SHA-256 digest of its bytes for the duration of the Git invocation, so even an
/// in-place rewrite that restores the size and mtime is detected. `verify_unchanged`
/// re-opens the path after Git exits so a replacement is reported instead of silently
/// accepted.
///
/// Besides the configuration files themselves, `$GIT_COMMON_DIR/info/attributes` is
/// audited because Git reads it on every attribute lookup even when
/// [`build_git_command`] pins `attr.tree` and `core.attributesFile`, making it the one
/// attribute source the command-line overrides cannot neutralise.
///
/// This audit is deliberately paired with the unconditional `-c` overrides in
/// [`build_git_command`]: Git does not honour advisory locks when reading configuration,
/// so the CLI overrides are the final barrier for dangerous keys that have a safe
/// override, while this audit fails closed for local settings such as filters and
/// aliases that cannot be neutralised by a single `-c` value.
///
/// Because Git opens `.git/config` and `.git/info/attributes` by pathname
/// independently of this audit, a concurrent swap between the pre- and
/// post-check can still slip past it. `create`, `archive_diff`, and the
/// cleanliness half of `remove` therefore execute Git against a private
/// shadow `GIT_DIR` whose `config` and `info/` Hermes synthesized itself, so
/// those repository files are never opened at all; this audit (and the
/// post-checks) remain as defense in depth on every platform.
fn audit_repository_git_config(root: &Path) -> HermesResult<RepositoryGitConfigAudit> {
    let mut files = Vec::new();
    for path in git_config_paths_for_repository(root)? {
        files.push(audit_git_config_file(&path, GitConfigFileKind::Config)?);
    }
    files.push(audit_git_config_file(
        &git_info_attributes_path(root)?,
        GitConfigFileKind::Attributes,
    )?);
    Ok(RepositoryGitConfigAudit { files })
}

/// Which repository-local file a pinned audit guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GitConfigFileKind {
    /// `.git/config` or `.git/config.worktree`.
    Config,
    /// `$GIT_COMMON_DIR/info/attributes`.
    Attributes,
}

impl GitConfigFileKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Config => "git configuration",
            Self::Attributes => "git attributes",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GitConfigIdentity {
    stable: FileIdentity,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    byte_len: u64,
    modified: SystemTime,
    digest: [u8; 32],
}

#[derive(Debug)]
enum GitConfigFileAudit {
    Present {
        path: PathBuf,
        file: File,
        identity: GitConfigIdentity,
        kind: GitConfigFileKind,
    },
    Missing {
        path: PathBuf,
    },
}

impl GitConfigFileAudit {
    fn verify_unchanged(&self) -> HermesResult<()> {
        match self {
            Self::Present {
                path,
                file: _lock_guard,
                identity,
                kind,
            } => {
                let Some(file) = open_git_config_file(path, *kind)? else {
                    return Err(HermesError::Security(format!(
                        "{} '{}' disappeared after validation",
                        kind.label(),
                        path.display()
                    )));
                };
                let (current, _bytes) = read_git_config_snapshot(&file, path, *kind)?;
                if current != *identity {
                    return Err(HermesError::Security(format!(
                        "{} '{}' changed after validation",
                        kind.label(),
                        path.display()
                    )));
                }
                Ok(())
            }
            Self::Missing { path } => match std::fs::symlink_metadata(path) {
                Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
                Ok(_) => Err(HermesError::Security(format!(
                    "Git repository file '{}' appeared after validation",
                    path.display()
                ))),
                Err(error) => Err(error.into()),
            },
        }
    }
}

#[derive(Debug)]
struct RepositoryGitConfigAudit {
    files: Vec<GitConfigFileAudit>,
}

impl RepositoryGitConfigAudit {
    fn verify_unchanged(&self) -> HermesResult<()> {
        for file in &self.files {
            file.verify_unchanged()?;
        }
        Ok(())
    }
}

#[cfg(unix)]
fn open_git_config_readonly(path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
}

#[cfg(not(unix))]
fn open_git_config_readonly(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

fn open_git_config_file(path: &Path, kind: GitConfigFileKind) -> HermesResult<Option<File>> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "{} '{}' must not be a symlink",
                kind.label(),
                path.display()
            )));
        }
        Ok(metadata) if !metadata.is_file() => {
            return Err(HermesError::Security(format!(
                "{} '{}' is not a regular file",
                kind.label(),
                path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }

    match open_git_config_readonly(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == ErrorKind::NotFound => Err(HermesError::Security(format!(
            "{} '{}' disappeared while being opened",
            kind.label(),
            path.display()
        ))),
        Err(error) => {
            if std::fs::symlink_metadata(path)
                .is_ok_and(|metadata| metadata.file_type().is_symlink())
            {
                Err(HermesError::Security(format!(
                    "{} '{}' must not be a symlink",
                    kind.label(),
                    path.display()
                )))
            } else {
                Err(error.into())
            }
        }
    }
}

/// Read the bytes of an already-pinned Git metadata file together with its full identity.
///
/// The SHA-256 digest covers the exact bytes read, so `verify_unchanged` detects an
/// in-place same-length rewrite even when the modification time is restored to its
/// original value.
fn read_git_config_snapshot(
    file: &File,
    path: &Path,
    kind: GitConfigFileKind,
) -> HermesResult<(GitConfigIdentity, Vec<u8>)> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "{} '{}' is not a regular file",
            kind.label(),
            path.display()
        )));
    }
    let stable = file_identity(file).map_err(|error| {
        HermesError::Security(format!(
            "{} '{}' has no stable file identity: {error}",
            kind.label(),
            path.display()
        ))
    })?;
    let bytes = read_opened_regular_file_bounded(
        file.try_clone()?,
        MAX_GIT_CONFIG_BYTES,
        kind.label(),
        path,
    )?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    Ok((
        GitConfigIdentity {
            stable,
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
            byte_len: metadata.len(),
            modified: metadata.modified()?,
            digest,
        },
        bytes,
    ))
}

fn audit_git_config_file(path: &Path, kind: GitConfigFileKind) -> HermesResult<GitConfigFileAudit> {
    let Some(file) = open_git_config_file(path, kind)? else {
        let audit = GitConfigFileAudit::Missing {
            path: path.to_path_buf(),
        };
        audit.verify_unchanged()?;
        return Ok(audit);
    };
    file.lock_shared()?;
    let (identity, bytes) = read_git_config_snapshot(&file, path, kind)?;
    let raw = String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!(
            "{} '{}' is not valid UTF-8",
            kind.label(),
            path.display()
        ))
    })?;
    match kind {
        GitConfigFileKind::Config => audit_git_config_contents(&raw)?,
        GitConfigFileKind::Attributes => audit_git_attributes_contents(&raw)?,
    }
    let audit = GitConfigFileAudit::Present {
        path: path.to_path_buf(),
        file,
        identity,
        kind,
    };
    audit.verify_unchanged()?;
    Ok(audit)
}

fn audit_git_config_contents(raw: &str) -> HermesResult<()> {
    if raw.contains('\0') {
        return Err(HermesError::Security(
            "Git configuration must not contain NUL bytes".to_owned(),
        ));
    }
    let mut section: Option<GitConfigSection> = None;
    for line in raw.lines() {
        let line = line.strip_prefix('\u{feff}').unwrap_or(line).trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.ends_with('\\') {
            return Err(HermesError::Security(
                "Git configuration line continuations are not permitted".to_owned(),
            ));
        }
        if line.starts_with('[') {
            section = Some(parse_git_config_section(line)?);
            continue;
        }
        let Some(current) = section.as_ref() else {
            return Err(HermesError::Security(
                "Git configuration contains an entry outside a section".to_owned(),
            ));
        };
        audit_git_config_entry(current, line)?;
    }
    Ok(())
}

/// Reject repository-local `info/attributes` lines that can select an external driver.
///
/// Git reads this file on every attribute lookup independently of `attr.tree` and
/// `core.attributesFile`, so assignments of the `filter`, `diff`, and `merge` attributes
/// (which resolve their driver commands from concurrently swappable configuration) must
/// be refused here. Macro definitions are rejected wholesale because a macro can expand
/// to such an assignment.
fn audit_git_attributes_contents(raw: &str) -> HermesResult<()> {
    if raw.contains('\0') {
        return Err(HermesError::Security(
            "Git attributes must not contain NUL bytes".to_owned(),
        ));
    }
    for line in raw.lines() {
        let line = line.strip_prefix('\u{feff}').unwrap_or(line).trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with("[attr]") {
            return Err(HermesError::Security(
                "Git attributes macro definitions are not permitted in an untrusted repository"
                    .to_owned(),
            ));
        }
        // The first whitespace-separated token is the path pattern; the rest are attributes.
        for token in line.split_whitespace().skip(1) {
            if token.contains('"') {
                return Err(HermesError::Security(
                    "Git attributes use unsupported quoted attribute tokens".to_owned(),
                ));
            }
            let name = token
                .trim_start_matches(['-', '!'])
                .split('=')
                .next()
                .unwrap_or_default();
            if matches!(
                name.to_ascii_lowercase().as_str(),
                "filter" | "diff" | "merge"
            ) {
                return Err(HermesError::Security(format!(
                    "Git attributes assign execution-capable attribute '{name}'"
                )));
            }
        }
    }
    Ok(())
}

/// Parse a `[section]`, `[section.subsection]`, or `[section "subsection"]` header.
///
/// Git canonicalises the deprecated dotted subsection syntax to lowercase, so
/// `[filter.PWN]` addresses `filter.pwn.*`. Quoted subsections stay
/// case-sensitive, so `[filter "PWN"]` addresses `filter.PWN.*`. Mirror that
/// distinction exactly: generated `-c` overrides must name the keys Git will
/// actually resolve. Section names are case-insensitive, so callers compare
/// them with [`str::eq_ignore_ascii_case`].
fn parse_git_config_section(line: &str) -> HermesResult<GitConfigSection> {
    let Some(close) = line.find(']') else {
        return Err(HermesError::Security(
            "Git configuration contains an unterminated section header".to_owned(),
        ));
    };
    let trailing = line[close + 1..].trim();
    if !trailing.is_empty() && !trailing.starts_with('#') && !trailing.starts_with(';') {
        return Err(HermesError::Security(
            "Git configuration contains trailing data after a section header".to_owned(),
        ));
    }
    let inner = line[1..close].trim();
    if inner.is_empty() {
        return Err(HermesError::Security(
            "Git configuration section name must not be empty".to_owned(),
        ));
    }
    let (name, subsection) = match inner.find(char::is_whitespace) {
        Some(index) => {
            let name = inner[..index].trim();
            let remainder = inner[index..].trim();
            (
                name.to_owned(),
                Some(parse_quoted_config_subsection(remainder)?),
            )
        }
        None => match inner.split_once('.') {
            Some((name, subsection)) => (
                name.to_owned(),
                // Deprecated `[section.subsection]` syntax: Git lowercases the
                // subsection, so pin the canonical lowercase driver key.
                Some(subsection.to_ascii_lowercase()),
            ),
            None => (inner.to_owned(), None),
        },
    };
    if !is_safe_git_config_name(&name) {
        return Err(HermesError::Security(
            "Git configuration section name uses unsupported characters".to_owned(),
        ));
    }
    Ok(GitConfigSection { name, subsection })
}

fn parse_quoted_config_subsection(raw: &str) -> HermesResult<String> {
    let Some(body) = raw
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    else {
        return Err(HermesError::Security(
            "Git configuration subsection must be quoted".to_owned(),
        ));
    };
    let mut parsed = String::with_capacity(body.len());
    let mut characters = body.chars();
    while let Some(character) = characters.next() {
        match character {
            '\\' => match characters.next() {
                Some('\\') => parsed.push('\\'),
                Some('"') => parsed.push('"'),
                _ => {
                    return Err(HermesError::Security(
                        "Git configuration subsection uses an unsupported escape".to_owned(),
                    ));
                }
            },
            '"' => {
                return Err(HermesError::Security(
                    "Git configuration subsection contains an unescaped quote".to_owned(),
                ));
            }
            other => parsed.push(other),
        }
    }
    Ok(parsed)
}

fn audit_git_config_entry(section: &GitConfigSection, line: &str) -> HermesResult<()> {
    let (key, value) = match line.split_once('=') {
        Some((key, value)) => (key.trim(), Some(value.trim())),
        None => (line.trim(), None),
    };
    if !is_safe_git_config_name(key) {
        return Err(HermesError::Security(format!(
            "Git configuration key in section '{}' uses unsupported characters",
            section.name
        )));
    }
    let section_name = section.name.to_ascii_lowercase();
    match section_name.as_str() {
        "include" | "includeif" => Err(HermesError::Security(
            "Git configuration includes are not permitted in an untrusted repository".to_owned(),
        )),
        "extensions" => {
            if key.eq_ignore_ascii_case("partialclone") {
                return Err(HermesError::Security(
                    "Git configuration enables a partial-clone promisor extension".to_owned(),
                ));
            }
            Ok(())
        }
        "remote" => {
            if UNSAFE_REMOTE_CONFIG_KEYS
                .iter()
                .any(|candidate| key.eq_ignore_ascii_case(candidate))
            {
                return Err(HermesError::Security(format!(
                    "Git configuration remote section defines unsafe key '{key}'"
                )));
            }
            if key.eq_ignore_ascii_case("url") && value.is_some_and(value_uses_ext_transport) {
                return Err(HermesError::Security(
                    "Git configuration remote URL uses the ext transport".to_owned(),
                ));
            }
            Ok(())
        }
        "protocol" => {
            if key.eq_ignore_ascii_case("allow") {
                return Err(HermesError::Security(
                    "Git configuration overrides a protocol allow policy".to_owned(),
                ));
            }
            Ok(())
        }
        "core" => {
            if UNSAFE_CORE_CONFIG_KEYS
                .iter()
                .any(|candidate| key.eq_ignore_ascii_case(candidate))
            {
                return Err(HermesError::Security(format!(
                    "Git configuration core section defines unsafe key '{key}'"
                )));
            }
            Ok(())
        }
        "gpg" => {
            if key.eq_ignore_ascii_case("program") {
                return Err(HermesError::Security(
                    "Git configuration defines an external GPG program".to_owned(),
                ));
            }
            Ok(())
        }
        "filter" | "diff" | "merge" => {
            if let Some(subsection) = section.subsection.as_deref()
                && !is_safe_git_config_subsection(subsection)
            {
                return Err(HermesError::Security(format!(
                    "Git configuration section '{}' uses an unsupported subsection name",
                    section.name
                )));
            }
            if EXECUTION_CONFIG_KEYS
                .iter()
                .any(|candidate| key.eq_ignore_ascii_case(candidate))
            {
                return Err(HermesError::Security(format!(
                    "Git configuration section '{}' defines execution-capable key '{key}'",
                    section.name
                )));
            }
            Ok(())
        }
        "alias" => {
            if value.is_some_and(alias_value_is_executable) {
                return Err(HermesError::Security(
                    "Git configuration defines a shell-executing alias".to_owned(),
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Decode a Git configuration value using Git's mixed quoting grammar.
///
/// Git toggles an in-quote state at every double quote anywhere in the value, so
/// `e"xt::id`, `"e"xt::id`, and `"ext::id"` all decode to `ext::id`, and `""!id`
/// decodes to `!id`. Inside quotes and out, `\\t`, `\\b`, `\\n`, `\\\\`, and `\\"` are
/// escape sequences (any other escape makes Git reject the configuration outright).
/// Outside quotes `;` and `#` start a comment that ends the value. The decoded value
/// is trimmed so unquoted padding cannot hide a dangerous prefix from callers.
fn unquote_git_config_value(raw: &str) -> String {
    let mut decoded = String::with_capacity(raw.len());
    let mut in_quotes = false;
    let mut characters = raw.chars();
    while let Some(character) = characters.next() {
        match character {
            '"' => in_quotes = !in_quotes,
            '\\' => match characters.next() {
                Some('t') => decoded.push('\t'),
                Some('b') => decoded.push('\u{8}'),
                Some('n') => decoded.push('\n'),
                Some('\\') => decoded.push('\\'),
                Some('"') => decoded.push('"'),
                _ => {}
            },
            '#' | ';' if !in_quotes => break,
            other => decoded.push(other),
        }
    }
    decoded.trim().to_owned()
}

fn value_uses_ext_transport(value: &str) -> bool {
    unquote_git_config_value(value)
        .as_bytes()
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"ext::"))
}

fn alias_value_is_executable(value: &str) -> bool {
    unquote_git_config_value(value).starts_with('!')
}

fn is_safe_git_config_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_GIT_CONFIG_NAME_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn is_safe_git_config_subsection(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_GIT_CONFIG_NAME_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

/// Resolve `root` to its main checkout using only bounded reads of local Git metadata.
///
/// For separate Git directories, a registered checkout whose own `.git` file points directly to
/// the canonical common directory takes precedence over inferring a checkout from storage paths.
/// Invalid, non-regular, non-UTF-8, or oversized metadata falls back to the canonical/original root.
pub fn resolve_main_checkout(root: &Path, registered_folders: &[PathBuf]) -> PathBuf {
    if root.as_os_str().is_empty() {
        return PathBuf::new();
    }
    let resolved_root = resolved_path(root).unwrap_or_else(|| root.to_path_buf());
    let Some(common_dir) = common_git_dir(&resolved_root) else {
        return resolved_root;
    };

    for folder in registered_folders {
        let Some(top) = git_toplevel(folder) else {
            continue;
        };
        let marker = top.join(".git");
        if !std::fs::symlink_metadata(&marker).is_ok_and(|metadata| metadata.is_file()) {
            continue;
        }
        if checkout_git_dir(&top).as_deref() == Some(common_dir.as_path()) {
            return top;
        }
    }

    if common_dir.file_name() == Some(std::ffi::OsStr::new(".git"))
        && let Some(parent) = common_dir.parent()
    {
        return parent.to_path_buf();
    }
    resolved_root
}

fn deepest_owner<'a, T>(target: &Path, folders: &[(PathBuf, &'a T)]) -> Option<&'a T> {
    let mut best: Option<(usize, &'a T)> = None;
    for (folder, owner) in folders {
        if !target.starts_with(folder) {
            continue;
        }
        let depth = folder.components().count();
        if best.is_none_or(|(best_depth, _)| depth > best_depth) {
            best = Some((depth, *owner));
        }
    }
    best.map(|(_, owner)| owner)
}

fn relative_path_has_symlink(root: &Path, relative: &Path) -> bool {
    let mut current = root.to_path_buf();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(segment) => {
                current.push(segment);
                match std::fs::symlink_metadata(&current) {
                    Ok(metadata) if metadata.file_type().is_symlink() => return true,
                    Ok(_) => {}
                    Err(error) if error.kind() == ErrorKind::NotFound => {}
                    Err(_) => return true,
                }
            }
            _ => return true,
        }
    }
    false
}

/// Return the registered folder value owning `target`, without spawning Git.
///
/// Both containment and ranking use canonical paths. The deepest matching folder wins, and exact
/// depth ties retain the earliest registration. Direct matches take precedence. Otherwise, a linked
/// worktree is translated through its common Git directory into the main checkout and matched again
/// with the same canonical-path rules. Translation refuses any symlinked component in the main
/// checkout so a repository cannot redirect ownership outside the path it actually occupies.
pub fn resolve_folder_owner<'a, T>(target: &Path, folders: &'a [(PathBuf, T)]) -> Option<&'a T> {
    if target.as_os_str().is_empty() || folders.is_empty() {
        return None;
    }
    let resolved_target = resolved_path(target)?;
    let resolved_folders: Vec<(PathBuf, &T)> = folders
        .iter()
        .filter_map(|(folder, owner)| Some((resolved_path(folder)?, owner)))
        .collect();
    if let Some(owner) = deepest_owner(&resolved_target, &resolved_folders) {
        return Some(owner);
    }

    let top = git_toplevel(&resolved_target)?;
    let registered_folders: Vec<PathBuf> =
        folders.iter().map(|(folder, _)| folder.clone()).collect();
    let main_checkout = resolve_main_checkout(&top, &registered_folders);
    if main_checkout == top {
        return None;
    }
    let relative = resolved_target.strip_prefix(&top).ok()?;
    if relative_path_has_symlink(&main_checkout, relative) {
        return None;
    }
    let translated = resolved_path(&main_checkout.join(relative))?;
    deepest_owner(&translated, &resolved_folders)
}

/// Metadata describing an active Git worktree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeInfo {
    /// Logical worktree identifier (or directory basename for unmanaged worktrees).
    pub name: String,
    /// Checked-out branch name (empty if detached or bare).
    pub branch: String,
    /// Filesystem path of the worktree checkout.
    pub path: PathBuf,
    /// Resolved `HEAD` commit hash, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_commit: Option<String>,
    /// UTC timestamp when Hermes created/registered this worktree.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// Whether this entry represents the bare main repository.
    #[serde(default)]
    pub is_bare: bool,
    /// Whether `HEAD` is detached in this worktree.
    #[serde(default)]
    pub is_detached: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WorktreeRegistry {
    #[serde(default)]
    entries: BTreeMap<String, WorktreeInfo>,
}

impl WorktreeRegistry {
    fn load(path: &Path) -> HermesResult<Self> {
        reject_symlink(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = read_to_string_bounded(path, MAX_WORKTREE_REGISTRY_BYTES, "worktree registry")?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        atomic_write_private(path, &bytes)
    }
}

/// Strictly validate a Git branch name or ref.
///
/// Enforces:
/// - Non-empty and at most [`MAX_GIT_IDENTIFIER_LEN`] bytes
/// - Never starts with `-` (prevents Git CLI option injection)
/// - No empty `/`-separated components (leading/trailing slash or `//`)
/// - Never contains `..` or the `@{` sequence
/// - No `.` characters (also excludes `.lock` components)
/// - Only ASCII alphanumeric characters plus `-`, `_`, and `/`
pub fn validate_git_identifier(value: &str) -> HermesResult<()> {
    if value.is_empty() || value.len() > MAX_GIT_IDENTIFIER_LEN {
        return Err(HermesError::Validation(format!(
            "git identifier '{value}' must be 1..={MAX_GIT_IDENTIFIER_LEN} bytes"
        )));
    }
    if value.starts_with('-') {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' must not start with '-'"
        )));
    }
    if value.starts_with('/') || value.ends_with('/') || value.contains("//") {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' must not contain empty '/'-separated components"
        )));
    }
    if value.contains("..") {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' must not contain '..'"
        )));
    }
    if value.contains("@{") {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' must not contain '@{{'"
        )));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/'))
    {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' may only contain ASCII alphanumeric, '-', '_', or '/'"
        )));
    }
    Ok(())
}

/// Strictly validate a worktree directory name.
///
/// Worktree names become a single child directory under the worktrees base, so
/// they must satisfy [`validate_git_identifier`] and must not contain `/`.
pub fn validate_worktree_name(name: &str) -> HermesResult<()> {
    validate_git_identifier(name)?;
    if name.contains('/') {
        return Err(HermesError::Security(format!(
            "worktree name '{name}' must not contain '/'"
        )));
    }
    Ok(())
}

/// Reject symlinks anywhere between `root` and `target`, including a dangling
/// destination symlink whose `exists()` check would otherwise succeed falsely.
#[cfg(unix)]
fn reject_symlink_path(root: &Path, target: &Path) -> HermesResult<()> {
    let relative = target.strip_prefix(root).map_err(|_| {
        HermesError::Security(format!(
            "worktree target '{}' escapes the worktrees base directory",
            target.display()
        ))
    })?;
    let mut current = root.to_path_buf();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(segment) => {
                current.push(segment);
                match std::fs::symlink_metadata(&current) {
                    Ok(metadata) if metadata.file_type().is_symlink() => {
                        return Err(HermesError::Security(format!(
                            "refusing symlink in worktree path: {}",
                            current.display()
                        )));
                    }
                    Ok(metadata) if current.as_path() != target && !metadata.is_dir() => {
                        return Err(HermesError::Validation(format!(
                            "worktree parent is not a directory: {}",
                            current.display()
                        )));
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
            _ => {
                return Err(HermesError::Security(format!(
                    "worktree target '{}' contains an unsupported path component",
                    target.display()
                )));
            }
        }
    }
    Ok(())
}

fn canonical_or_original(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Match the registry row to the canonical path captured before removal.
///
/// A live entry must canonicalize exactly to `target_canonical`, so a row whose path
/// now resolves elsewhere (for example through a replaced symlink) is rejected. Only
/// after `git worktree remove` has deleted the directory may the raw spelling captured
/// under the registry lock be used, and only when the row still carries that exact
/// spelling. Legacy rows may contain `.` or symlink aliases that no longer canonicalize
/// once the directory is gone, so comparing only after removal can leave a stale row
/// behind.
fn registry_entry_matches_captured_path(
    entry: Option<&WorktreeInfo>,
    captured_raw: Option<&Path>,
    target_canonical: &Path,
) -> bool {
    entry.is_none_or(|entry| {
        if let Ok(canonical) = std::fs::canonicalize(&entry.path) {
            return canonical == target_canonical;
        }
        let missing = std::fs::symlink_metadata(&entry.path)
            .is_err_and(|error| error.kind() == ErrorKind::NotFound);
        missing && captured_raw.is_some_and(|captured| entry.path == captured)
    })
}

#[derive(Debug)]
struct ResolvedWorktree {
    path: PathBuf,
    registered_path: Option<PathBuf>,
}

const MAX_WORKTREE_INCLUDE_BYTES: usize = 64 * 1024;
const MAX_WORKTREE_INCLUDE_ENTRIES: usize = 512;

fn validate_worktree_include_relative(raw: &str) -> HermesResult<PathBuf> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.contains('\\') {
        return Err(HermesError::Security(
            "worktree include entries must be nonempty portable relative paths".to_owned(),
        ));
    }
    let relative = PathBuf::from(trimmed);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
    {
        return Err(HermesError::Security(format!(
            "worktree include entry '{trimmed}' escapes its checkout"
        )));
    }
    Ok(relative)
}

/// Resolve one include source through the launch checkout first, then the
/// main checkout. Both the source and a linked target must remain under one
/// canonical root; no other symlink destination is accepted.
#[must_use]
pub fn resolve_worktree_include_source(
    launch_checkout: &Path,
    main_checkout: &Path,
    relative: &Path,
) -> Option<PathBuf> {
    let relative = validate_worktree_include_relative(relative.to_str()?).ok()?;
    let launch = resolved_path(launch_checkout)?;
    let main = resolved_path(main_checkout)?;
    let launch_candidate = resolved_path(&launch.join(&relative));
    if let Some(source) = launch_candidate
        && (source.starts_with(&launch) || source.starts_with(&main))
        && std::fs::symlink_metadata(&source).is_ok()
    {
        return Some(source);
    }
    let source = resolved_path(&main.join(relative))?;
    (source.starts_with(&main) && std::fs::symlink_metadata(&source).is_ok()).then_some(source)
}

fn confined_include_destination(target: &Path, relative: &Path) -> HermesResult<PathBuf> {
    let target = resolved_path(target).ok_or_else(|| {
        HermesError::Security("worktree include target cannot be resolved".to_owned())
    })?;
    let destination = resolved_path(&target.join(relative)).ok_or_else(|| {
        HermesError::Security("worktree include destination cannot be resolved".to_owned())
    })?;
    if destination == target || !destination.starts_with(&target) {
        return Err(HermesError::Security(
            "worktree include destination escapes its checkout".to_owned(),
        ));
    }
    Ok(destination)
}

fn copy_one_worktree_include(source: &Path, target: &Path, relative: &Path) -> HermesResult<()> {
    let destination = confined_include_destination(target, relative)?;
    if std::fs::symlink_metadata(&destination).is_ok() {
        return Err(HermesError::Security(format!(
            "worktree include destination '{}' already exists",
            destination.display()
        )));
    }
    let metadata = std::fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "worktree include source changed into a symlink".to_owned(),
        ));
    }
    if metadata.is_file() {
        if let Some(parent) = destination.parent() {
            ensure_private_dir(parent)?;
        }
        std::fs::copy(source, destination)?;
        return Ok(());
    }
    if !metadata.is_dir() {
        return Err(HermesError::Security(
            "worktree include source is not a regular file or directory".to_owned(),
        ));
    }
    for entry in walkdir::WalkDir::new(source).follow_links(false) {
        let entry = entry.map_err(|error| HermesError::Tool(error.to_string()))?;
        let nested_relative = entry.path().strip_prefix(source).map_err(|_| {
            HermesError::Security("worktree include source left its canonical root".to_owned())
        })?;
        let nested_type = entry.file_type();
        if nested_type.is_symlink() || (!nested_type.is_dir() && !nested_type.is_file()) {
            tracing::debug!(
                path = %entry.path().display(),
                "skipping non-regular worktree include entry"
            );
            continue;
        }
        let nested_destination =
            confined_include_destination(target, &relative.join(nested_relative))?;
        if nested_type.is_dir() {
            ensure_private_dir(&nested_destination)?;
        } else {
            if let Some(parent) = nested_destination.parent() {
                ensure_private_dir(parent)?;
            }
            std::fs::copy(entry.path(), nested_destination)?;
        }
    }
    Ok(())
}

/// Copy `.worktreeinclude` entries from the launch checkout into a newly
/// created linked tree. Missing entries and non-regular nested entries are
/// skipped. A linked file or folder may resolve into the main checkout, but
/// traversal or a symlink escaping both roots fails closed.
pub fn copy_worktree_includes(
    launch_checkout: &Path,
    main_checkout: &Path,
    target: &Path,
) -> HermesResult<usize> {
    let config = launch_checkout.join(".worktreeinclude");
    let raw = match read_to_string_bounded(&config, MAX_WORKTREE_INCLUDE_BYTES, ".worktreeinclude")
    {
        Ok(raw) => raw,
        Err(HermesError::Io(error)) if error.kind() == ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut copied: usize = 0;
    for line in raw.lines() {
        let entry = line.trim();
        if entry.is_empty() || entry.starts_with('#') {
            continue;
        }
        copied = copied.saturating_add(1);
        if copied > MAX_WORKTREE_INCLUDE_ENTRIES {
            return Err(HermesError::Security(
                ".worktreeinclude exceeds its entry limit".to_owned(),
            ));
        }
        let relative = validate_worktree_include_relative(entry)?;
        let Some(source) =
            resolve_worktree_include_source(launch_checkout, main_checkout, &relative)
        else {
            let missing = [launch_checkout, main_checkout].into_iter().all(|root| {
                std::fs::symlink_metadata(root.join(&relative))
                    .is_err_and(|error| error.kind() == ErrorKind::NotFound)
            });
            if missing {
                tracing::debug!(path = entry, "skipping missing worktree include entry");
                continue;
            }
            return Err(HermesError::Security(format!(
                "worktree include entry '{entry}' escapes its checkout"
            )));
        };
        copy_one_worktree_include(&source, target, &relative)?;
    }
    Ok(copied)
}

/// Whether a removal candidate contains either the captured launch directory
/// or the process's current directory. Canonical containment also covers
/// children and aliases, never lexical `..` tricks.
#[must_use]
pub fn cwd_within_worktree(worktree: &Path, launch_dir: &Path, current_dir: &Path) -> bool {
    let Some(root) = resolved_path(worktree) else {
        return false;
    };
    [launch_dir, current_dir]
        .into_iter()
        .filter(|path| !path.as_os_str().is_empty())
        .filter_map(resolved_path)
        .any(|path| path.starts_with(&root))
}

/// Resume metadata retained independently of the short-lived worktree row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeResumeRecord {
    /// Main checkout owning `.worktrees/` and settings.
    pub repo_root: PathBuf,
    /// Launch checkout whose HEAD and includes should be reused.
    pub start: PathBuf,
    /// Branch to restore.
    pub branch: String,
    /// Canonical path at which to recreate the tree.
    pub path: PathBuf,
}

impl WorktreeResumeRecord {
    /// Return the launch checkout if it still exists, otherwise the main
    /// checkout. Settings always remain rooted at `repo_root`.
    #[must_use]
    pub fn launch_checkout(&self) -> PathBuf {
        if self.start.join(".git").exists() {
            self.start.clone()
        } else {
            self.repo_root.clone()
        }
    }
}

/// Manager for isolated Git worktrees backed by argv-only `git` subprocesses and an atomic registry.
#[derive(Debug, Clone)]
pub struct WorktreeManager {
    repo_root: PathBuf,
    worktrees_base: PathBuf,
    launch_checkout: PathBuf,
}

impl WorktreeManager {
    /// Construct a manager operating on `repo_root` and placing isolated worktrees under `worktrees_base`.
    pub fn new(
        repo_root: impl Into<PathBuf>,
        worktrees_base: impl Into<PathBuf>,
    ) -> HermesResult<Self> {
        let repo_raw = repo_root.into();
        let canonical_root = std::fs::canonicalize(&repo_raw).map_err(|err| {
            HermesError::Validation(format!(
                "git repository root '{}' cannot be resolved: {err}",
                repo_raw.display()
            ))
        })?;
        let canonical_root = strip_windows_verbatim_prefix(&canonical_root).into_owned();
        let repo_root =
            resolve_main_checkout(&canonical_root, std::slice::from_ref(&canonical_root));
        let repo_root = strip_windows_verbatim_prefix(&repo_root).into_owned();
        let base_raw = worktrees_base.into();
        ensure_private_dir(&base_raw)?;
        let worktrees_base = std::fs::canonicalize(&base_raw)?;
        let worktrees_base = strip_windows_verbatim_prefix(&worktrees_base).into_owned();
        Ok(Self {
            repo_root,
            worktrees_base,
            launch_checkout: canonical_root,
        })
    }

    /// Construct a manager from any directory inside a checkout. Discovery,
    /// creation, pruning, and registry settings use the main checkout's
    /// `.worktrees/` while the linked launch checkout remains the source of
    /// the current HEAD, includes, and resume metadata.
    pub fn from_checkout(path: &Path) -> HermesResult<Self> {
        let launch = git_toplevel(path).ok_or_else(|| {
            HermesError::Validation(format!("'{}' is not inside a Git checkout", path.display()))
        })?;
        let launch = strip_windows_verbatim_prefix(&launch).into_owned();
        let repo_root = resolve_main_checkout(&launch, std::slice::from_ref(&launch));
        let worktrees_base = repo_root.join(".worktrees");
        let mut manager = Self::new(&repo_root, worktrees_base)?;
        manager.launch_checkout = launch;
        Ok(manager)
    }

    /// Checkout from which this manager was launched.
    pub fn launch_checkout(&self) -> &Path {
        &self.launch_checkout
    }

    /// Canonical main Git repository root.
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    /// Canonical base directory where isolated worktrees are created.
    pub fn worktrees_base(&self) -> &Path {
        &self.worktrees_base
    }

    /// Path to the active worktree JSON registry.
    pub fn registry_path(&self) -> PathBuf {
        self.worktrees_base.join(WORKTREE_REGISTRY_FILENAME)
    }

    fn registry_lock_path(&self) -> PathBuf {
        self.worktrees_base.join(WORKTREE_REGISTRY_LOCK_FILENAME)
    }

    async fn load_registry_locked(&self) -> HermesResult<WorktreeRegistry> {
        let lock_path = self.registry_lock_path();
        let registry_path = self.registry_path();
        tokio::task::spawn_blocking(move || {
            let _guard = acquire_exclusive_lock(&lock_path, "worktree registry lock")?;
            WorktreeRegistry::load(&registry_path)
        })
        .await
        .map_err(|err| HermesError::Tool(format!("worktree registry lock task failed: {err}")))?
    }

    async fn update_registry_locked<F, R>(&self, mutate: F) -> HermesResult<R>
    where
        F: FnOnce(&mut WorktreeRegistry) -> (bool, R) + Send + 'static,
        R: Send + 'static,
    {
        let lock_path = self.registry_lock_path();
        let registry_path = self.registry_path();
        tokio::task::spawn_blocking(move || {
            let _guard = acquire_exclusive_lock(&lock_path, "worktree registry lock")?;
            let mut registry = WorktreeRegistry::load(&registry_path)?;
            let (dirty, output) = mutate(&mut registry);
            if dirty {
                registry.save_atomic(&registry_path)?;
            }
            Ok(output)
        })
        .await
        .map_err(|err| HermesError::Tool(format!("worktree registry lock task failed: {err}")))?
    }

    /// Return all worktrees currently recorded in the Hermes registry.
    pub fn registered_worktrees(&self) -> HermesResult<Vec<WorktreeInfo>> {
        let _guard = acquire_exclusive_lock(&self.registry_lock_path(), "worktree registry lock")?;
        let registry = WorktreeRegistry::load(&self.registry_path())?;
        Ok(registry.entries.into_values().collect())
    }

    /// Capture the launch-checkout metadata needed to recreate a recorded tree
    /// after it was removed. The main checkout remains the registry/settings root.
    pub fn resume_record(&self, name: &str) -> HermesResult<WorktreeResumeRecord> {
        validate_worktree_name(name)?;
        let registry = WorktreeRegistry::load(&self.registry_path())?;
        let info = registry
            .entries
            .get(name)
            .ok_or_else(|| HermesError::NotFound(format!("worktree '{name}' is not registered")))?;
        Ok(WorktreeResumeRecord {
            repo_root: self.repo_root.clone(),
            start: self.launch_checkout.clone(),
            branch: info.branch.clone(),
            path: info.path.clone(),
        })
    }

    /// Create a new isolated Git worktree at `<worktrees_base>/<name>` on new branch `branch`,
    /// optionally starting from `base_ref` (defaults to repository `HEAD`).
    ///
    /// The `git worktree add` invocation runs against a private `0700` shadow
    /// `GIT_DIR` whose `config` and `info/` directory Hermes synthesized
    /// itself, so Git never opens the repository's own `.git/config` or
    /// `.git/info/attributes` by pathname and a concurrent swap of those files
    /// cannot reach it. The pre/post audit and the unconditional `-c` pins
    /// remain as defense in depth; the linked metadata Git produces under the
    /// shadow is installed into the real common Git directory afterwards,
    /// leaving a fully native linked worktree. On platforms without Unix
    /// directory-descriptor confinement `create` refuses up front with a
    /// `Security` error, before the repository audit, the shadow `GIT_DIR`,
    /// or any `git worktree add` run: no checkout directory, branch, or
    /// worktree metadata is created at all.
    #[cfg_attr(
        not(unix),
        allow(clippy::unused_async, clippy::unused_async_trait_impl)
    )]
    pub async fn create(
        &self,
        name: &str,
        branch: &str,
        base_ref: Option<&str>,
    ) -> HermesResult<WorktreeInfo> {
        validate_worktree_name(name)?;
        validate_git_identifier(branch)?;
        if let Some(base) = base_ref {
            validate_git_identifier(base)?;
        }

        // Platforms without Unix directory-descriptor confinement cannot pin
        // the parents of the checkout creation, the metadata install, or the
        // branch-ref propagation, so refuse right here -- before the
        // repository audit, the shadow `GIT_DIR`, and any `git worktree add`
        // run -- leaving no checkout directory, branch, or metadata behind.
        // `ShadowGitDir::install_worktree` repeats the refusal as defense in
        // depth for direct callers.
        #[cfg(not(unix))]
        {
            let _ = (name, branch, base_ref);
            Err(worktree_fs_unsupported_platform_error())
        }

        #[cfg(unix)]
        {
            let repository_config_audit = audit_repository_git_config(&self.repo_root)?;

            let policy = PathPolicy::new(&self.worktrees_base)?;
            let target_path = policy.check_write(Path::new(name))?;
            reject_symlink_path(&self.worktrees_base, &target_path)?;
            match std::fs::symlink_metadata(&target_path) {
                Ok(_) => {
                    return Err(HermesError::Validation(format!(
                        "worktree target '{}' already exists",
                        target_path.display()
                    )));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            if let Some(parent) = target_path.parent()
                && parent != self.worktrees_base
            {
                ensure_private_dir(parent)?;
            }
            reject_symlink_path(&self.worktrees_base, &target_path)?;

            let target_for_git = strip_windows_verbatim_prefix(&target_path);
            let target_str = target_for_git.to_str().ok_or_else(|| {
                HermesError::Validation("worktree target path must be valid UTF-8".to_owned())
            })?;

            let launch_head = if base_ref.is_none() && self.launch_checkout != self.repo_root {
                let launch_audit = audit_repository_git_config(&self.launch_checkout)?;
                let result = run_git(&self.launch_checkout, &["rev-parse", "HEAD"]).await;
                launch_audit.verify_unchanged()?;
                let head = result?.trim().to_owned();
                validate_git_identifier(&head)?;
                Some(head)
            } else {
                None
            };
            let mut args: Vec<&str> = vec!["worktree", "add", "-b", branch, "--", target_str];
            if let Some(base) = base_ref {
                args.push(base);
            } else if let Some(head) = launch_head.as_deref() {
                args.push(head);
            }
            repository_config_audit.verify_unchanged()?;
            // The add runs against a private shadow `GIT_DIR` (synthesized clean
            // `config`, a non-executable `info/attributes` override, data-only
            // links or copied refs metadata) so Git never opens the repository's
            // `.git/config` or `.git/info/attributes` at all -- zero
            // time-of-check/time-of-use window. The audit and `-c` pins stay as
            // defense in depth.
            let shadow = ShadowGitDir::for_repository(&self.repo_root)?;
            let result = shadow.run(&args).await;
            repository_config_audit.verify_unchanged()?;
            drop(repository_config_audit);
            let _ = result?;
            let created: HermesResult<WorktreeInfo> = async {
                shadow.install_worktree(&self.repo_root, &target_for_git)?;

                let metadata = std::fs::symlink_metadata(&target_path)?;
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return Err(HermesError::Security(format!(
                        "worktree target '{}' is not a real directory",
                        target_path.display()
                    )));
                }
                let resolved_target = std::fs::canonicalize(&target_path)?;
                let canonical_target = strip_windows_verbatim_prefix(&resolved_target).into_owned();
                if canonical_target == self.worktrees_base
                    || !canonical_target.starts_with(&self.worktrees_base)
                {
                    return Err(HermesError::Security(format!(
                        "worktree target '{}' resolves outside the worktrees base directory",
                        target_path.display()
                    )));
                }
                copy_worktree_includes(&self.launch_checkout, &self.repo_root, &canonical_target)?;
                let worktree_config_audit = audit_repository_git_config(&canonical_target)?;
                let head_result = run_git(&canonical_target, &["rev-parse", "HEAD"]).await;
                worktree_config_audit.verify_unchanged()?;
                drop(worktree_config_audit);
                let head_commit = head_result
                    .ok()
                    .map(|sha| sha.trim().to_owned())
                    .filter(|sha| !sha.is_empty());

                let info = WorktreeInfo {
                    name: name.to_owned(),
                    branch: branch.to_owned(),
                    path: canonical_target,
                    head_commit,
                    created_at: OffsetDateTime::now_utc(),
                    is_bare: false,
                    is_detached: false,
                };

                let name_owned = name.to_owned();
                let info_clone = info.clone();
                self.update_registry_locked(move |registry| {
                    registry.entries.insert(name_owned, info_clone);
                    (true, ())
                })
                .await?;
                Ok(info)
            }
            .await;
            if created.is_err()
                && let Err(cleanup_error) = remove_worktree_on_disk(&target_path).await
            {
                tracing::warn!(
                    path = %target_path.display(),
                    error = %cleanup_error,
                    "failed to remove incomplete worktree after create error"
                );
            }
            created
        }
    }

    /// List all Git worktrees reported by `git worktree list --porcelain -z`, enriched with
    /// tracked Hermes registry metadata where available.
    pub async fn list(&self) -> HermesResult<Vec<WorktreeInfo>> {
        let stdout = run_git(&self.repo_root, &["worktree", "list", "--porcelain", "-z"]).await?;
        let registry = self.load_registry_locked().await?;
        let by_path: BTreeMap<PathBuf, &WorktreeInfo> = registry
            .entries
            .values()
            .map(|info| (canonical_or_original(&info.path), info))
            .collect();

        Ok(parse_porcelain_worktrees(&stdout, &by_path))
    }

    /// Capture the unified diff (`git diff HEAD`) inside worktree `name`, optionally writing
    /// the patch atomically to `output_path`.
    ///
    /// Caller path-trust contract: `name` must identify an existing worktree managed by this
    /// manager; it is resolved through the registry and [`PathPolicy`] rooted at the worktrees
    /// base, so repository content never selects the Git working directory. `output_path` is
    /// the caller's own trusted destination, never derived from the captured diff: the write
    /// refuses symlink targets and creates the parent as a private directory.
    ///
    /// The diff runs against a private shadow `GIT_DIR`/`GIT_WORK_TREE` pair
    /// whose `config` and `info/` directory Hermes synthesized itself, so Git
    /// never opens the repository's own `.git/config` or
    /// `.git/info/attributes` by pathname (zero time-of-check/time-of-use
    /// window); the pre/post audit and `-c` pins remain as defense in depth.
    pub async fn archive_diff(
        &self,
        name: &str,
        output_path: Option<&Path>,
    ) -> HermesResult<String> {
        validate_worktree_name(name)?;
        let wt_path = self.resolve_existing_worktree(name).await?;
        let config_audit = audit_repository_git_config(&wt_path)?;
        config_audit.verify_unchanged()?;
        let diff_result = run_shadow_diff(&wt_path).await;
        config_audit.verify_unchanged()?;
        drop(config_audit);
        let diff = diff_result?;
        if let Some(dest) = output_path {
            atomic_write_private(dest, diff.as_bytes())?;
        }
        Ok(diff)
    }

    /// Remove worktree `name` and drop it from the active registry.
    ///
    /// The non-forced cleanliness check runs inside the same private shadow
    /// `GIT_DIR` as `create`/`archive_diff` (synthesized clean `config` and
    /// non-executable attributes override), so proving a worktree clean never
    /// executes anything from the repository's own configuration. The probe
    /// also passes `--ignore-submodules=all`, so it never descends into or
    /// reads the configuration of an initialized submodule under any
    /// preflight/probe interleaving. A descriptor-pinned submodule refusal runs
    /// before that probe as a fast fail, and the authoritative
    /// descriptor-pinned refusal runs again immediately before deletion. A
    /// dirty worktree is rejected with the same message `git worktree remove`
    /// produces. Removal itself is pure
    /// filesystem work against the registry-resolved checkout path and its
    /// verified linked metadata, so no Git subprocess ever opens the real
    /// repository during removal. On platforms without Unix
    /// directory-descriptor confinement the removal fails closed with a
    /// `Security` error before the registry lookup or any Git subprocess runs,
    /// and before anything is deleted.
    #[cfg_attr(not(unix), allow(clippy::unused_async))]
    pub async fn remove(&self, name: &str, force: bool) -> HermesResult<()> {
        validate_worktree_name(name)?;

        #[cfg(not(unix))]
        {
            let _ = force;
            Err(worktree_fs_unsupported_platform_error())
        }

        #[cfg(unix)]
        {
            let resolved = self
                .resolve_existing_worktree_with_registration(name)
                .await?;
            let wt_path = resolved.path;
            let current_dir = std::env::current_dir().unwrap_or_default();
            if cwd_within_worktree(&wt_path, &self.launch_checkout, &current_dir) {
                return Err(HermesError::Security(
                    "refusing to remove the launch or current working tree".to_owned(),
                ));
            }
            let registered_path = resolved.registered_path;
            let expected_path = canonical_or_original(&wt_path);
            let wt_str = wt_path.to_str().ok_or_else(|| {
                HermesError::Validation("worktree path must be valid UTF-8".to_owned())
            })?;

            // Refuse an initialized submodule before the cleanliness probe, so
            // a pathname race cannot make the probe the first submodule-aware
            // step. The authoritative descriptor-pinned scan runs again inside
            // `remove_worktree_on_disk` immediately before anything is
            // deleted.
            refuse_initialized_submodule_preflight(&wt_path).await?;

            if !force {
                let clean = shadow_worktree_is_clean(&wt_path).await?;
                if !clean {
                    return Err(HermesError::Tool(format!(
                        "git worktree remove -- {wt_str} failed (exit Some(1)): fatal: '{wt_str}' contains modified or untracked files, use --force to delete it"
                    )));
                }
            }
            remove_worktree_on_disk(&wt_path).await?;

            let name_owned = name.to_owned();
            self.update_registry_locked(move |registry| {
                if !registry_entry_matches_captured_path(
                    registry.entries.get(&name_owned),
                    registered_path.as_deref(),
                    &expected_path,
                ) {
                    return (
                        false,
                        Err(HermesError::Security(format!(
                            "worktree registry entry for '{name_owned}' changed during removal"
                        ))),
                    );
                }
                let removed = registry.entries.remove(&name_owned).is_some();
                (removed, Ok(()))
            })
            .await??;
            Ok(())
        }
    }

    /// Prune stale worktree administrative files via `git worktree prune --verbose` and
    /// reconcile the Hermes registry by dropping vanished worktree paths.
    pub async fn prune(&self) -> HermesResult<String> {
        let output = run_git(&self.repo_root, &["worktree", "prune", "--verbose"]).await?;
        let launch = self.launch_checkout.clone();
        let current = std::env::current_dir().unwrap_or_default();
        self.update_registry_locked(move |registry| {
            let before = registry.entries.len();
            registry.entries.retain(|_, info| {
                cwd_within_worktree(&info.path, &launch, &current) || info.path.exists()
            });
            (registry.entries.len() != before, ())
        })
        .await?;
        Ok(output)
    }

    /// Alias for [`WorktreeManager::prune`] that cleans up stale Git worktrees and registry entries.
    pub async fn gc(&self) -> HermesResult<String> {
        self.prune().await
    }

    async fn resolve_existing_worktree(&self, name: &str) -> HermesResult<PathBuf> {
        Ok(self
            .resolve_existing_worktree_with_registration(name)
            .await?
            .path)
    }

    async fn resolve_existing_worktree_with_registration(
        &self,
        name: &str,
    ) -> HermesResult<ResolvedWorktree> {
        validate_worktree_name(name)?;
        let lock_path = self.registry_lock_path();
        let registry_path = self.registry_path();
        let base = self.worktrees_base.clone();
        let name_owned = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let _guard = acquire_exclusive_lock(&lock_path, "worktree registry lock")?;
            let registry = WorktreeRegistry::load(&registry_path)?;
            let policy = PathPolicy::new(&base)?;
            let (candidate, registered_path) =
                if let Some(entry) = registry.entries.get(&name_owned) {
                    if entry.path == base {
                        return Err(HermesError::Security(
                            "worktree registry entry must not point to worktrees base directory"
                                .to_owned(),
                        ));
                    }
                    (policy.check_read(&entry.path)?, Some(entry.path.clone()))
                } else {
                    (policy.check_read(Path::new(&name_owned))?, None)
                };
            if candidate == base || candidate == policy.root() {
                return Err(HermesError::Security(
                    "worktree path must not resolve to worktrees base directory".to_owned(),
                ));
            }
            Ok(ResolvedWorktree {
                path: candidate,
                registered_path,
            })
        })
        .await
        .map_err(|err| HermesError::Tool(format!("worktree registry lock task failed: {err}")))?
    }
}

/// Construct the minimal allowlisted environment passed to `git` after `env_clear()`.
///
/// Explicitly retains only `PATH`, `HOME`, `USER`, `LANG`, `LC_ALL`, and `TERM` from
/// `inherited`, pins `LC_ALL=C`, `GIT_OPTIONAL_LOCKS=0`, `GIT_TERMINAL_PROMPT=0`,
/// `GIT_CONFIG_NOSYSTEM=1`, and `GIT_ATTR_NOSYSTEM=1`, and strips dynamic-linker hooks (`LD_PRELOAD`), Git execution
/// hooks (`GIT_SSH_COMMAND`, `GIT_EXTERNAL_DIFF`, `GIT_EXEC_PATH`), and arbitrary ambient
/// secrets. On Unix, `PATH` is reduced to trusted system binary directories whose
/// canonical targets are owned by root or the effective user and are not group/world
/// writable, so repository-local, temporary, or attacker-writable directories cannot
/// shadow `git`. Windows keeps absolute entries because this ownership check is
/// Unix-specific.
pub(crate) fn build_safe_git_env<I, K, V>(inherited: I) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    let mut env = BTreeMap::new();
    for (key, value) in inherited {
        let key_str = key.as_ref();
        if key_str == "PATH" {
            env.insert("PATH".to_owned(), sanitize_git_path(value.as_ref()));
        } else if SAFE_GIT_ENV_KEYS.contains(&key_str) {
            env.insert(key_str.to_owned(), value.as_ref().to_owned());
        }
    }
    env.entry("PATH".to_owned())
        .or_insert_with(|| SAFE_GIT_PATH_DEFAULT.to_owned());
    env.insert("LC_ALL".to_owned(), "C".to_owned());
    env.insert("GIT_OPTIONAL_LOCKS".to_owned(), "0".to_owned());
    env.insert("GIT_TERMINAL_PROMPT".to_owned(), "0".to_owned());
    env.insert("GIT_CONFIG_NOSYSTEM".to_owned(), "1".to_owned());
    env.insert("GIT_ATTR_NOSYSTEM".to_owned(), "1".to_owned());
    env.insert(
        "GIT_CONFIG_GLOBAL".to_owned(),
        GIT_CONFIG_GLOBAL_NULL.to_owned(),
    );
    env
}

#[cfg(unix)]
fn trusted_git_path_component(component: &Path) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;

    if component.as_os_str().is_empty() || !component.is_absolute() {
        return None;
    }
    let canonical = std::fs::canonicalize(component).ok()?;
    if !TRUSTED_GIT_PATH_DIRS
        .iter()
        .any(|trusted| canonical.as_path() == Path::new(*trusted))
    {
        return None;
    }
    let metadata = std::fs::symlink_metadata(&canonical).ok()?;
    if !metadata.is_dir() || metadata.permissions().mode() & 0o022 != 0 {
        return None;
    }
    let owner = metadata.uid();
    let effective_uid = rustix::process::geteuid().as_raw();
    if owner != 0 && owner != effective_uid {
        return None;
    }
    // Keep a trusted spelling instead of substituting its canonical target: on
    // Debian-family systems `/bin` is a symlink to `/usr/bin`, and replacing it
    // would collapse the two distinct `PATH` entries into one.
    if TRUSTED_GIT_PATH_DIRS
        .iter()
        .any(|trusted| component == Path::new(*trusted))
    {
        Some(component.to_path_buf())
    } else {
        Some(canonical)
    }
}

#[cfg(not(unix))]
fn trusted_git_path_component(component: &Path) -> Option<PathBuf> {
    if component.is_absolute() {
        Some(component.to_path_buf())
    } else {
        None
    }
}

fn sanitize_git_path(raw: &str) -> String {
    let mut components: Vec<PathBuf> = Vec::new();
    for component in
        std::env::split_paths(raw).filter_map(|part| trusted_git_path_component(part.as_path()))
    {
        if !components.contains(&component) {
            components.push(component);
        }
    }
    if components.is_empty() {
        return SAFE_GIT_PATH_DEFAULT.to_owned();
    }
    std::env::join_paths(components).map_or_else(
        |_| SAFE_GIT_PATH_DEFAULT.to_owned(),
        |joined| joined.to_string_lossy().into_owned(),
    )
}

/// Resolve the empty-tree object id matching a repository's configured hash format.
///
/// The `attr.tree`/`GIT_ATTR_SOURCE` anchor must name a tree Git can resolve, and the
/// empty-tree id depends on the repository's object format (declared as
/// `extensions.objectformat` in the repository configuration). A SHA-1 id inside a
/// SHA-256 repository makes Git silently ignore the `attr.tree` override and read the
/// working tree's `.gitattributes` again, so the format is detected from the same
/// configuration files the audit pins. Any read or parse failure falls back to the
/// SHA-1 id; the paired `GIT_ATTR_SOURCE` environment variable then makes Git abort
/// with "bad --attr-source" rather than silently fall back whenever that default is
/// wrong for the repository.
fn repository_empty_tree_oid(root: &Path) -> &'static str {
    let mut empty_tree = GIT_EMPTY_TREE_SHA1;
    let Ok(configs) = git_config_paths_for_repository(root) else {
        return empty_tree;
    };
    for path in configs {
        let Ok(raw) = read_to_string_bounded(&path, MAX_GIT_CONFIG_BYTES, "git configuration")
        else {
            continue;
        };
        if let Some(declares_sha256) = git_config_object_format_is_sha256(&raw) {
            empty_tree = if declares_sha256 {
                GIT_EMPTY_TREE_SHA256
            } else {
                GIT_EMPTY_TREE_SHA1
            };
        }
    }
    empty_tree
}

/// Report whether a Git configuration body declares `extensions.objectformat`, and
/// whether it declares it as `sha256`. Returns `None` when the key is absent so
/// callers can keep the value from earlier configuration layers.
fn git_config_object_format_is_sha256(raw: &str) -> Option<bool> {
    git_config_extensions_value(raw, "objectformat")
        .map(|value| value.eq_ignore_ascii_case("sha256"))
}

/// Split one Git configuration entry line into its key and decoded value.
///
/// A bare key with no `=` (optionally followed only by a `#`/`;` comment) is
/// Git's valueless-boolean spelling and decodes to `true`. Both the `core` and
/// `extensions` readers use this helper so every boolean key follows the exact
/// same grammar, including a valueless `extensions.worktreeConfig`.
fn git_config_entry(line: &str) -> Option<(&str, String)> {
    let delimiter = line
        .char_indices()
        .find(|(_, character)| matches!(character, '=' | '#' | ';'));
    match delimiter {
        Some((index, '=')) => {
            let (key, value) = line.split_at(index);
            Some((key.trim(), unquote_git_config_value(&value[1..])))
        }
        Some((index, _)) => {
            let key = line[..index].trim();
            if key.is_empty() {
                return None;
            }
            Some((key, "true".to_owned()))
        }
        None => {
            let key = line.trim();
            if key.is_empty() {
                return None;
            }
            Some((key, "true".to_owned()))
        }
    }
}

/// Report the decoded value of the last `extensions.<key>` assignment in a Git
/// configuration body, or `None` when the key is absent.
///
/// Section membership follows the same relaxed line-oriented grammar as
/// [`git_config_object_format_is_sha256`], so quoted values are decoded with
/// [`unquote_git_config_value`] before comparison and a valueless key (as Git's
/// boolean grammar accepts, optionally followed by a `#`/`;` comment) decodes to
/// `true`. The last assignment in the body wins, matching Git's own within-file
/// precedence.
fn git_config_extensions_value(raw: &str, key: &str) -> Option<String> {
    let mut in_extensions = false;
    let mut declared = None;
    for line in raw.lines() {
        let line = line.strip_prefix('\u{feff}').unwrap_or(line).trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') || line.ends_with('\\')
        {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let Some(close) = rest.find(']') else {
                continue;
            };
            let name = rest[..close].split_whitespace().next().unwrap_or("");
            in_extensions = name.eq_ignore_ascii_case("extensions");
            continue;
        }
        if !in_extensions {
            continue;
        }
        let Some((entry_key, value)) = git_config_entry(line) else {
            continue;
        };
        if entry_key.eq_ignore_ascii_case(key) {
            declared = Some(value);
        }
    }
    declared
}

/// Report whether the repository backing `root` stores its refs in a `reftable`
/// (`extensions.refStorage = reftable`).
///
/// The synthesized shadow `config` must carry this extension over verbatim, or
/// Git would fall back to the `files` ref backend and fail to resolve any ref
/// through the shadowed `refs`/`reftable` links.
fn repository_uses_reftable(root: &Path) -> bool {
    let Ok(configs) = git_config_paths_for_repository(root) else {
        return false;
    };
    for path in configs {
        let Ok(raw) = read_to_string_bounded(&path, MAX_GIT_CONFIG_BYTES, "git configuration")
        else {
            continue;
        };
        if git_config_extensions_value(&raw, "refstorage")
            .is_some_and(|value| value.eq_ignore_ascii_case("reftable"))
        {
            return true;
        }
    }
    false
}

/// Inspect a repository-local boolean `core.<key>` without invoking anything.
///
/// Reads the same configuration files [`audit_repository_git_config`] pins and
/// decodes values with [`unquote_git_config_value`], so no hook, filter, or
/// include ever runs. Returns `None` when the key is absent so callers keep
/// the value from earlier configuration layers (the common `config` is read
/// before the per-worktree `config.worktree`, matching Git's precedence).
fn repository_core_bool(root: &Path, key: &str) -> Option<bool> {
    let configs = git_config_paths_for_repository(root).ok()?;
    // Git ignores a per-worktree `config.worktree` unless the repository
    // declares `extensions.worktreeConfig = true`; mirror that exactly so a
    // stale or ignored file cannot change the synthesized shadow config.
    let use_worktree_config = repository_uses_worktree_config(root);
    let mut declared = None;
    for path in configs {
        if !use_worktree_config && path.file_name() == Some(OsStr::new("config.worktree")) {
            continue;
        }
        let Ok(raw) = read_to_string_bounded(&path, MAX_GIT_CONFIG_BYTES, "git configuration")
        else {
            continue;
        };
        if let Some(value) = git_config_core_value(&raw, key) {
            declared = parse_git_bool(&value);
        }
    }
    declared
}

/// Report whether the repository backing `root` enables per-worktree
/// configuration (`extensions.worktreeConfig`).
///
/// Git reads this extension from the shared common configuration only, never
/// from `config.worktree` itself (which is the file the extension gates), so
/// only the first repository-local configuration path is inspected with the
/// same bounded, data-only reads as [`repository_core_bool`].
fn repository_uses_worktree_config(root: &Path) -> bool {
    let Ok(configs) = git_config_paths_for_repository(root) else {
        return false;
    };
    let Some(path) = configs.first() else {
        return false;
    };
    let Ok(raw) = read_to_string_bounded(path, MAX_GIT_CONFIG_BYTES, "git configuration") else {
        return false;
    };
    git_config_extensions_value(&raw, "worktreeconfig").and_then(|value| parse_git_bool(&value))
        == Some(true)
}

/// Report the decoded value of the last `core.<key>` assignment in a Git
/// configuration body, or `None` when the key is absent.
///
/// Uses the same relaxed line-oriented grammar and [`git_config_entry`]
/// valueless-boolean decoding as [`git_config_extensions_value`]: quoted values
/// are decoded with [`unquote_git_config_value`] before comparison, a bare key
/// with no `=` (optionally followed by a `#`/`;` comment) means `true` exactly
/// as Git's boolean grammar specifies, and the last assignment in the body
/// wins.
fn git_config_core_value(raw: &str, key: &str) -> Option<String> {
    let mut in_core = false;
    let mut declared = None;
    for line in raw.lines() {
        let line = line.strip_prefix('\u{feff}').unwrap_or(line).trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') || line.ends_with('\\')
        {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let Some(close) = rest.find(']') else {
                continue;
            };
            let name = rest[..close].split_whitespace().next().unwrap_or("");
            in_core = name.eq_ignore_ascii_case("core");
            continue;
        }
        if !in_core {
            continue;
        }
        let Some((entry_key, value)) = git_config_entry(line) else {
            continue;
        };
        if entry_key.eq_ignore_ascii_case(key) {
            declared = Some(value);
        }
    }
    declared
}

/// Decode a Git boolean configuration value, or `None` when it is not one of
/// the spellings Git accepts for `true`/`false`.
fn parse_git_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" | "" => Some(false),
        _ => None,
    }
}

/// Collect every repository-local filter driver so [`build_git_command`] can pin
/// its clean, smudge, and process commands to empty values.
///
/// `GIT_ATTR_SOURCE` arrived in Git 2.41 and `attr.tree` in 2.43, while macOS
/// can execute an older Apple Git. Explicit per-driver
/// `-c filter.<driver>.*=` overrides work on every Git
/// version, so they remain a second, version-independent barrier for callers
/// that do not run through the shadow directory. Dotted `[filter.NAME]`
/// subsections are canonicalised exactly as Git does (lowercased), while quoted
/// `[filter "NAME"]` subsections keep their case, so every generated pin names
/// the same configuration key Git resolves. Unsafe subsection names cannot
/// be represented unambiguously in a `-c` argument, and more than
/// [`MAX_GIT_FILTER_NEUTRALIZERS`] drivers cannot be bounded safely; both cases
/// are reported so the caller poisons the command rather than executing a
/// filter it could not neutralise.
fn repository_filter_neutralizers(root: &Path) -> (Vec<String>, bool) {
    let mut drivers = BTreeSet::new();
    let mut unsafe_config = false;
    let Ok(paths) = git_config_paths_for_repository(root) else {
        return (Vec::new(), true);
    };
    for path in paths {
        let raw = match read_to_string_bounded(&path, MAX_GIT_CONFIG_BYTES, "git configuration") {
            Ok(raw) => raw,
            Err(_)
                if std::fs::symlink_metadata(&path)
                    .is_err_and(|error| error.kind() == ErrorKind::NotFound) =>
            {
                continue;
            }
            Err(_) => {
                unsafe_config = true;
                continue;
            }
        };
        for line in raw.lines() {
            let line = line.strip_prefix('\u{feff}').unwrap_or(line).trim();
            if !line.starts_with('[') {
                continue;
            }
            match parse_git_config_section(line) {
                Ok(section) if section.name.eq_ignore_ascii_case("filter") => {
                    if let Some(driver) = section.subsection {
                        if is_safe_git_config_subsection(&driver) {
                            drivers.insert(driver);
                        } else {
                            unsafe_config = true;
                        }
                    }
                }
                Ok(section)
                    if section.name.eq_ignore_ascii_case("include")
                        || section.name.eq_ignore_ascii_case("includeif") =>
                {
                    // Included files can define filter drivers this bounded scan
                    // cannot see; the production audit already rejects them.
                    unsafe_config = true;
                }
                Ok(_) => {}
                Err(_) => unsafe_config = true,
            }
        }
    }
    if drivers.len() > MAX_GIT_FILTER_NEUTRALIZERS {
        unsafe_config = true;
        drivers.clear();
    }
    (drivers.into_iter().collect(), unsafe_config)
}

/// Build an argv-only `git` [`Command`] with a cleared, allowlisted environment and
/// unconditional `-c` neutralisers for protocols, hooks, fsmonitor, SSH, pager, editor,
/// GPG, alternate-ref commands, Git proxies, credential helpers, external diffs,
/// symlink checkout, submodule recursion, the origin promisor flag, and
/// auto-maintenance.
///
/// Auto-maintenance is off because `git maintenance run --auto --detach`
/// daemonizes out of the killable process group and, on Git builds whose
/// default strategy includes `worktree-prune`, deletes `.git/worktrees`
/// entries concurrently with the descriptor-pinned metadata install.
///
/// Attribute-driven execution is neutralised by pinning `attr.tree` to the
/// repository's empty tree and `core.attributesFile` to the platform null device, so
/// no tracked or global `.gitattributes` can select a `filter`, `diff`, or `merge`
/// driver during `git worktree add` or `git diff`. The matching `GIT_ATTR_SOURCE`
/// environment variable is set as a fail-closed backstop: Git silently ignores an
/// unresolvable `attr.tree` (which would re-enable working-tree `.gitattributes`), but
/// aborts outright when `GIT_ATTR_SOURCE` names a tree of the wrong hash length, so
/// a concurrent `extensions.objectformat` rewrite cannot silently drop the barrier.
/// Because those attribute controls are absent from older Git builds, every
/// repository-local filter driver is also pinned to empty clean/smudge/process
/// commands and `required=false`; a filter configuration that cannot be represented
/// safely poisons the command before Git executes anything. `GIT_ATTR_NOSYSTEM` and
/// `GIT_CONFIG_NOSYSTEM` keep system-wide attribute and configuration files out of
/// scope. The one attribute source these overrides cannot neutralise,
/// `$GIT_COMMON_DIR/info/attributes`, is pinned by
/// [`audit_repository_git_config`].
///
/// These overrides are applied before caller arguments on every invocation, so they
/// remain effective even if an untrusted repository rewrites its local configuration
/// after the pre-use audit. The audit still rejects configuration classes--such as
/// filters and aliases--that cannot be fully neutralised by these fixed overrides.
pub(crate) fn build_git_command(cwd: &Path, args: &[&str]) -> Command {
    let empty_tree = repository_empty_tree_oid(cwd);
    let attr_tree_arg = format!("attr.tree={empty_tree}");
    let (filter_drivers, unsafe_filter_config) = repository_filter_neutralizers(cwd);
    let mut cmd = Command::new("git");
    cmd.args([
        "--no-replace-objects",
        "-c",
        GIT_HOOKS_PATH_NULL_ARG,
        "-c",
        "protocol.allow=never",
        "-c",
        "protocol.ext.allow=never",
        "-c",
        "protocol.file.allow=never",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.askPass=false",
        "-c",
        "core.pager=cat",
        "-c",
        "core.editor=false",
        "-c",
        "gpg.program=false",
        "-c",
        "remote.origin.promisor=false",
        "-c",
        "core.sshCommand=false",
        "-c",
        "core.symlinks=false",
        "-c",
        "submodule.recurse=false",
        "-c",
        "diff.external=",
        "-c",
        "core.alternateRefsCommand=",
        "-c",
        "core.gitProxy=",
        "-c",
        "credential.helper=",
        "-c",
        "maintenance.auto=false",
        "-c",
        "gc.auto=0",
        "-c",
        attr_tree_arg.as_str(),
        "-c",
        GIT_ATTRIBUTES_FILE_NULL_ARG,
    ]);
    for driver in filter_drivers {
        for key in ["clean", "smudge", "process"] {
            cmd.arg("-c").arg(format!("filter.{driver}.{key}="));
        }
        cmd.arg("-c").arg(format!("filter.{driver}.required=false"));
    }
    if unsafe_filter_config {
        // An empty configuration key is rejected by every Git version before
        // any subcommand can run: fail closed instead of executing a filter
        // whose driver name cannot be safely represented in argv.
        cmd.args(["-c", ""]);
    }
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .envs(build_safe_git_env(std::env::vars()))
        .env("GIT_ATTR_SOURCE", empty_tree)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    cmd
}

#[cfg(unix)]
fn valid_process_group_id(pgid: u32) -> Option<i32> {
    i32::try_from(pgid).ok().filter(|&p| p > 1)
}

#[cfg(unix)]
fn kill_process_group_sync(pgid: u32) {
    use rustix::io::Errno;
    use rustix::process::{Pid, Signal, kill_process_group};

    let Some(pgid) = valid_process_group_id(pgid).and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pgid, Signal::KILL)
        && error != Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal git process group");
    }
}

#[cfg(not(unix))]
const fn kill_process_group_sync(_pgid: u32) {}

struct ProcessGroupGuard {
    pgid: Option<u32>,
    armed: bool,
}

impl ProcessGroupGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid, armed: true }
    }

    fn kill_now(&mut self) {
        if self.armed {
            if let Some(pgid) = self.pgid {
                kill_process_group_sync(pgid);
            }
            self.armed = false;
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if self.armed
            && let Some(pgid) = self.pgid
        {
            kill_process_group_sync(pgid);
        }
    }
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    const SUFFIX: &str = "... (truncated)";
    let count = input.chars().count();
    if count <= max_chars {
        return input.to_owned();
    }
    if max_chars <= SUFFIX.len() {
        return input.chars().take(max_chars).collect();
    }
    let keep = max_chars - SUFFIX.len();
    let mut out: String = input.chars().take(keep).collect();
    out.push_str(SUFFIX);
    out
}

async fn read_pipe_bounded<R>(pipe: R, max_bytes: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut limited = pipe.take(limit);
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).await?;
    let exceeded = buf.len() > max_bytes;
    if exceeded {
        buf.truncate(max_bytes);
    }
    Ok((buf, exceeded))
}

async fn run_git(cwd: &Path, args: &[&str]) -> HermesResult<String> {
    run_git_with_limits(
        cwd,
        args,
        Duration::from_secs(DEFAULT_GIT_TIMEOUT_SECS),
        MAX_GIT_OUTPUT_BYTES,
    )
    .await
}

pub(crate) async fn run_git_with_limits(
    cwd: &Path,
    args: &[&str],
    timeout: Duration,
    max_output_bytes: usize,
) -> HermesResult<String> {
    spawn_collect_git(
        build_git_command(cwd, args),
        args,
        timeout,
        max_output_bytes,
    )
    .await
}

/// Spawn an already-built `git` [`Command`], drain its pipes with bounds, and
/// return redacted stdout.
///
/// Shared by [`run_git_with_limits`] and the shadow-`GIT_DIR` runner, which
/// attach different `GIT_DIR`/`GIT_WORK_TREE` environment variables to the same
/// pinned base command.
async fn spawn_collect_git(
    mut command: Command,
    args: &[&str],
    timeout: Duration,
    max_output_bytes: usize,
) -> HermesResult<String> {
    let mut child = command
        .spawn()
        .map_err(|err| HermesError::Tool(format!("failed executing git command: {err}")))?;
    let mut pg_guard = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stdout pipe".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stderr pipe".to_owned()))?;

    let mut stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, max_output_bytes));
    let mut stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, max_output_bytes));

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => {
            pg_guard.disarm();
            status
        }
        Ok(Err(err)) => {
            pg_guard.kill_now();
            let _ = child.kill().await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Tool(format!(
                "failed waiting for git command: {err}"
            )));
        }
        Err(_) => {
            // Signal the entire process group before reaping `child` so the PGID cannot be reused.
            pg_guard.kill_now();
            let _ = child.kill().await;
            let _ = tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, child.wait()).await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Timeout(format!(
                "git {} timed out after {:?}",
                args.join(" "),
                timeout
            )));
        }
    };

    let (stdout_bytes, stdout_exceeded) =
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, &mut stdout_task).await {
            Ok(Ok(Ok(res))) => res,
            Ok(Ok(Err(err))) => {
                stderr_task.abort();
                return Err(HermesError::Tool(format!(
                    "failed reading git stdout: {err}"
                )));
            }
            Ok(Err(err)) => {
                stderr_task.abort();
                return Err(HermesError::Tool(format!(
                    "git stdout reader task failed: {err}"
                )));
            }
            Err(_) => {
                stdout_task.abort();
                stderr_task.abort();
                return Err(HermesError::Timeout(
                    "timed out draining git stdout pipe".to_owned(),
                ));
            }
        };

    let (stderr_bytes, _stderr_exceeded) =
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, &mut stderr_task).await {
            Ok(Ok(Ok(res))) => res,
            Ok(Ok(Err(err))) => {
                return Err(HermesError::Tool(format!(
                    "failed reading git stderr: {err}"
                )));
            }
            Ok(Err(err)) => {
                return Err(HermesError::Tool(format!(
                    "git stderr reader task failed: {err}"
                )));
            }
            Err(_) => {
                stderr_task.abort();
                return Err(HermesError::Timeout(
                    "timed out draining git stderr pipe".to_owned(),
                ));
            }
        };

    if stdout_exceeded {
        return Err(HermesError::Tool(format!(
            "git {} stdout exceeded limit ({max_output_bytes} bytes)",
            args.join(" ")
        )));
    }

    if !status.success() {
        let stderr_raw = String::from_utf8_lossy(&stderr_bytes);
        let stderr_redacted = Redactor::redact_text(stderr_raw.trim(), None);
        let stderr_clean = truncate_chars(&stderr_redacted, MAX_GIT_STDERR_CHARS);
        return Err(HermesError::Tool(format!(
            "git {} failed (exit {:?}): {stderr_clean}",
            args.join(" "),
            status.code()
        )));
    }

    Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
}

/// Maximum bytes copied for a worktree `index` file into a shadow Git directory.
const MAX_GIT_INDEX_BYTES: usize = 256 * 1024 * 1024;

/// Maximum bytes copied for `packed-refs`/`reftable` into a shadow Git directory.
const MAX_GIT_PACKED_REFS_BYTES: usize = 256 * 1024 * 1024;

/// Maximum loose ref files copied into a shadow Git directory.
const MAX_SHADOW_REF_FILES: usize = 16_384;

/// Maximum directory depth of a copied `refs/` tree.
const MAX_SHADOW_REF_DEPTH: usize = 16;

/// Bound on attempts to pick a non-colliding worktree metadata directory name.
#[cfg(unix)]
const MAX_WORKTREE_NAME_ATTEMPTS: usize = 64;

/// How a shadow Git directory reaches the repository's Git data.
///
/// Both layouts expose exactly the same isolation: the only `config` Git opens
/// is the one Hermes synthesized, and the only `info/` entries it sees are a
/// synthesized non-executable attributes override and a safely copied
/// `sparse-checkout`. They differ only in how repository *data* (objects and
/// refs) is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShadowLayout {
    /// Pure-data symlinks into the real common directory (Unix fast path).
    ///
    /// Off Unix this variant is only ever matched, never constructed: the
    /// platform default is `Copied`, and worktree creation refuses before a
    /// shadow exists. Its `build` arm stays compiled on every platform so both
    /// layouts remain type-checked there.
    #[cfg_attr(not(unix), allow(dead_code))]
    Symlinked,
    /// Bounded copies of the refs metadata plus `GIT_OBJECT_DIRECTORY` pointed
    /// at the real object store, requiring no symlink support at all.
    Copied,
}

impl ShadowLayout {
    /// The layout production code uses on the current platform.
    const fn platform_default() -> Self {
        #[cfg(unix)]
        {
            Self::Symlinked
        }
        #[cfg(not(unix))]
        {
            Self::Copied
        }
    }
}

/// Fail-closed refusal for isolated worktree filesystem operations on
/// platforms without Unix directory-descriptor confinement primitives.
///
/// Installing linked worktree metadata, propagating created branch refs, and
/// removing worktree checkouts must act through a parent directory pinned by
/// `openat`/`renameat`/`unlinkat`; Rust's `std::fs` offers no
/// descriptor-relative spelling of those operations (and `unsafe` code is
/// forbidden), so a pathname-based fallback could be redirected by a
/// concurrently swapped parent symlink or reparse point between any
/// canonical pre-check and the mutation itself. Mirrors
/// `hermes_terminal::local::pinned_cwd_unsupported_platform_error`: never
/// silently fall back to unpinned pathnames.
#[cfg(not(unix))]
fn worktree_fs_unsupported_platform_error() -> HermesError {
    HermesError::Security(
        "isolated worktree filesystem operations require Unix descriptor-relative confinement"
            .to_owned(),
    )
}

/// A private `0700` shadow Git directory tree under the system temporary
/// directory (never inside the untrusted repository).
///
/// `common` is a complete stand-in for the repository's common `GIT_DIR`:
///
/// - `HEAD` holds bytes copied from the repository's `HEAD` (opened read-only
///   with `O_NOFOLLOW | O_NONBLOCK` and verified to be a regular file on the
///   opened descriptor itself),
/// - `config` is a minimal clean configuration written by Hermes itself, never
///   copied from the repository, so Git cannot read any repository `[filter]`,
///   `[diff]`, `[merge]`, `[alias]`, `[core]`, or `[url]` setting at all; the
///   only repository keys it carries forward are the object-format/ref-backend
///   extensions the shadow must declare and, when the repository enables
///   sparse checkout, the two `core.sparseCheckout*` booleans,
/// - `info/` is a private directory containing Hermes' own `attributes`
///   override (which unsets `filter` for every path) and, when enabled, a
///   bounded copy of the repository's `info/sparse-checkout`; it never carries
///   the repository's `info/attributes`, `info/exclude`, or anything else,
/// - `objects`, `refs`, and `packed-refs`/`reftable`/`shallow` are either
///   symlinks to the canonical common-directory paths -- pure data, never
///   configuration or attributes -- or, on the copied layout, bounded copies
///   plus `GIT_OBJECT_DIRECTORY` in the command environment,
/// - `worktrees/` is a real private directory, never a symlink, because Git
///   resolves the linked metadata's `commondir` (`../..`) through the directory
///   it lives in.
///
/// Because the repository's `config` and `info/attributes` are never symlinked
/// or copied into the shadow, a concurrent local process that swaps hostile
/// versions in after the pre-check and restores benign ones before the
/// post-check cannot reach Git: the only `config` Git opens is the one Hermes
/// synthesized, and the only attributes file it sees is Hermes' own override.
/// The whole tree is removed recursively on drop.
struct ShadowGitDir {
    /// Private `0700` root under the system temporary directory.
    root: PathBuf,
    /// The shadow common `GIT_DIR` (`<root>/common`).
    common: PathBuf,
    /// How repository data is reached from the shadow.
    layout: ShadowLayout,
    /// Real object store announced via `GIT_OBJECT_DIRECTORY` (copied layout).
    objects_dir: Option<PathBuf>,
    /// Alternate object stores announced via `GIT_ALTERNATE_OBJECT_DIRECTORIES`
    /// (copied layout), already joined into a platform path list.
    alternates: Option<OsString>,
    /// Canonical real repository common Git directory this shadow was built for.
    #[cfg_attr(not(unix), allow(dead_code))]
    real_common: PathBuf,
    /// The real common directory, opened at creation with `O_DIRECTORY |
    /// O_NOFOLLOW` so install operations can be issued relative to this exact
    /// pinned descriptor instead of re-resolving the path.
    #[cfg_attr(not(unix), allow(dead_code))]
    real_common_fd: Option<File>,
    /// `(st_dev, st_ino)` of the open real common directory descriptor.
    #[cfg_attr(not(unix), allow(dead_code))]
    real_common_identity: Option<(u64, u64)>,
}

impl Drop for ShadowGitDir {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.root)
            && error.kind() != ErrorKind::NotFound
        {
            tracing::debug!(
                path = %self.root.display(),
                %error,
                "failed to remove shadow Git directory"
            );
        }
    }
}

impl ShadowGitDir {
    /// Build a shadow common `GIT_DIR` for the repository rooted at `repo_root`.
    ///
    /// Only reachable from tests on non-Unix platforms (`create` refuses
    /// there before any shadow is built), so the non-test build allows the
    /// helper to sit unused.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn for_repository(repo_root: &Path) -> HermesResult<Self> {
        Self::for_repository_with_layout(repo_root, ShadowLayout::platform_default())
    }

    /// Build a shadow for `repo_root` with an explicit data layout.
    ///
    /// Tests use this to exercise the portable copied layout on Unix, where it
    /// is otherwise not the platform default.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn for_repository_with_layout(repo_root: &Path, layout: ShadowLayout) -> HermesResult<Self> {
        let common_dir = repository_common_git_dir(repo_root)?;
        Self::build(&common_dir, repo_root, layout, None)
    }

    /// Build a shadow common `GIT_DIR` for the repository owning the worktree
    /// checked out at `wt_path`.
    fn for_worktree(wt_path: &Path) -> HermesResult<Self> {
        Self::for_worktree_with_layout(wt_path, ShadowLayout::platform_default())
    }

    /// Build a shadow for the worktree at `wt_path` with an explicit layout.
    fn for_worktree_with_layout(wt_path: &Path, layout: ShadowLayout) -> HermesResult<Self> {
        let git_dir = worktree_git_dir(wt_path)?;
        let common_dir = common_dir_from_git_dir(&git_dir)?;
        Self::build(&common_dir, wt_path, layout, Some(&git_dir))
    }

    /// Materialise the shadow common `GIT_DIR` for `common_dir`.
    ///
    /// `format_probe_root` names the checkout whose configuration is read to
    /// detect the object format, ref backend, and sparse-checkout state the
    /// synthesized `config` must declare (relaxed, data-only scans that never
    /// invoke anything). `linked_git_dir` is the private Git directory of the
    /// linked worktree whose shadow is being built, when there is one: its
    /// `info/sparse-checkout` takes precedence over the common one, exactly as
    /// Git resolves it for a linked worktree.
    fn build(
        common_dir: &Path,
        format_probe_root: &Path,
        layout: ShadowLayout,
        linked_git_dir: Option<&Path>,
    ) -> HermesResult<Self> {
        // Pin the real common directory once, at creation. Every install
        // operation reuses this descriptor (never a re-resolved path), so a
        // concurrent replacement of `<common>` cannot redirect writes.
        #[cfg(unix)]
        let (real_common_fd, real_common_identity) = {
            let (file, identity) = open_pinned_directory(common_dir, "Git common directory")?;
            (Some(file), Some(identity))
        };
        #[cfg(not(unix))]
        let (real_common_fd, real_common_identity): (Option<File>, Option<(u64, u64)>) =
            (None, None);

        let root = std::env::temp_dir().join(format!("hermes-gitdir-{}", Uuid::new_v4()));
        create_private_dir_new(&root)?;
        let common = root.join("common");
        create_private_dir_new(&common)?;

        copy_optional_file_private(
            &common_dir.join("HEAD"),
            &common.join("HEAD"),
            MAX_GIT_METADATA_BYTES,
            "repository HEAD",
        )?;

        let uses_sha256 = repository_empty_tree_oid(format_probe_root) == GIT_EMPTY_TREE_SHA256;
        let uses_reftable = repository_uses_reftable(format_probe_root);
        let repository_format_version = if uses_sha256 || uses_reftable {
            "1"
        } else {
            "0"
        };
        // Preserve a repository's safe sparse-checkout configuration: without
        // these two booleans (and the pattern file below) a shadowed
        // `worktree add` would silently materialise a full checkout instead of
        // the sparse one the repository asks for. Only these two boolean keys
        // are inspected, and only through bounded reads that never execute
        // anything.
        let sparse_checkout = repository_core_bool(format_probe_root, "sparsecheckout");
        let sparse_cone = repository_core_bool(format_probe_root, "sparsecheckoutcone");
        let mut config = format!(
            "[core]\n\trepositoryformatversion = {repository_format_version}\n\tfilemode = true\n\tbare = false\n"
        );
        if sparse_checkout == Some(true) {
            config.push_str("\tsparseCheckout = true\n");
            if sparse_cone == Some(true) {
                config.push_str("\tsparseCheckoutCone = true\n");
            }
        }
        if uses_sha256 || uses_reftable {
            config.push_str("[extensions]\n");
            if uses_sha256 {
                config.push_str("\tobjectformat = sha256\n");
            }
            if uses_reftable {
                config.push_str("\trefstorage = reftable\n");
            }
        }
        write_shadow_file(&common.join("config"), config.as_bytes())?;

        create_private_dir_new(&common.join("info"))?;
        // This is Hermes' own highest-precedence attributes file, never a copy
        // of the repository's. Unsetting `filter` for all paths keeps tracked
        // `.gitattributes` inert even when the local Git predates `attr.tree`
        // or `GIT_ATTR_SOURCE`.
        write_shadow_file(
            &common.join("info/attributes"),
            GIT_SHADOW_ATTRIBUTES_OVERRIDE,
        )?;
        if sparse_checkout == Some(true) {
            // Copy the pattern file itself, bounded and symlink-refusing; this
            // is the one other `info/` entry and it is data, never a driver source.
            // Git resolves a linked worktree's own `info/sparse-checkout`
            // before the common one, so prefer it exactly the same way.
            let patterns = match linked_git_dir {
                Some(git_dir) => {
                    let linked = git_dir.join("info/sparse-checkout");
                    match std::fs::symlink_metadata(&linked) {
                        Ok(_) => linked,
                        Err(error) if error.kind() == ErrorKind::NotFound => {
                            common_dir.join("info/sparse-checkout")
                        }
                        Err(error) => return Err(error.into()),
                    }
                }
                None => common_dir.join("info/sparse-checkout"),
            };
            copy_optional_file_private(
                &patterns,
                &common.join("info/sparse-checkout"),
                MAX_GIT_METADATA_BYTES,
                "repository sparse-checkout patterns",
            )?;
        }
        create_private_dir_new(&common.join("worktrees"))?;

        match layout {
            ShadowLayout::Symlinked => {
                symlink_shadow_entry(common_dir, "objects", &common)?;
                symlink_shadow_entry(common_dir, "refs", &common)?;
                for name in ["packed-refs", "reftable", "shallow"] {
                    if std::fs::symlink_metadata(common_dir.join(name)).is_ok() {
                        symlink_shadow_entry(common_dir, name, &common)?;
                    }
                }
                if std::fs::symlink_metadata(common_dir.join("logs"))
                    .is_ok_and(|metadata| metadata.is_dir())
                {
                    symlink_shadow_entry(common_dir, "logs", &common)?;
                }
                Ok(Self {
                    root,
                    common,
                    layout,
                    objects_dir: None,
                    alternates: None,
                    real_common: common_dir.to_path_buf(),
                    real_common_fd,
                    real_common_identity,
                })
            }
            ShadowLayout::Copied => {
                // Portable layout: copy only bounded refs metadata and reach
                // objects through the environment, so no symlink support is
                // required and nothing large is ever duplicated.
                if std::fs::symlink_metadata(common_dir.join("refs"))
                    .is_ok_and(|metadata| metadata.is_dir())
                {
                    copy_shadow_refs_tree(&common_dir.join("refs"), &common.join("refs"))?;
                }
                copy_optional_file_private(
                    &common_dir.join("packed-refs"),
                    &common.join("packed-refs"),
                    MAX_GIT_PACKED_REFS_BYTES,
                    "git packed-refs",
                )?;
                copy_optional_file_private(
                    &common_dir.join("reftable"),
                    &common.join("reftable"),
                    MAX_GIT_PACKED_REFS_BYTES,
                    "git reftable",
                )?;
                copy_optional_file_private(
                    &common_dir.join("shallow"),
                    &common.join("shallow"),
                    MAX_GIT_METADATA_BYTES,
                    "git shallow",
                )?;
                let objects_dir = common_dir.join("objects");
                let alternates = read_object_alternates(&objects_dir)?;
                Ok(Self {
                    root,
                    common,
                    layout,
                    objects_dir: Some(objects_dir),
                    alternates,
                    real_common: common_dir.to_path_buf(),
                    real_common_fd,
                    real_common_identity,
                })
            }
        }
    }

    /// Pin the shadow's data-reaching environment on `command`.
    ///
    /// The copied layout reaches repository objects through
    /// `GIT_OBJECT_DIRECTORY` (plus any alternates the repository declares)
    /// instead of symlinks, so the same isolation holds on platforms without
    /// symlink support. The symlinked layout needs no environment help.
    fn apply_data_env(&self, command: &mut Command) {
        if let Some(objects_dir) = &self.objects_dir {
            command.env("GIT_OBJECT_DIRECTORY", objects_dir);
        }
        if let Some(alternates) = &self.alternates {
            command.env("GIT_ALTERNATE_OBJECT_DIRECTORIES", alternates);
        }
    }

    /// Run `git` with `GIT_DIR` pinned to the shadow common directory.
    ///
    /// The working directory is the shadow common directory itself, so the
    /// `attr.tree`/`GIT_ATTR_SOURCE` anchor computed by [`build_git_command`]
    /// is derived from the shadow's own synthesized `config`, which by
    /// construction declares the same object format the shadow uses.
    ///
    /// [`build_git_command`] is left untouched for non-shadow callers; the
    /// shadow runners attach `GIT_DIR`/`GIT_WORK_TREE` (and the copied
    /// layout's object-store variables) on top of the exact same pinned base
    /// command (`attr.tree`, `core.attributesFile`, `GIT_ATTR_SOURCE`,
    /// `GIT_ATTR_NOSYSTEM`, `GIT_CONFIG_NOSYSTEM`, `GIT_CONFIG_GLOBAL`, hooks,
    /// protocols, and the execution-neutralising `-c` overrides), so the shadow
    /// adds isolation without weakening any existing barrier.
    ///
    /// Only `WorktreeManager::create` drives `git worktree add` through this
    /// entry, and `create` refuses before the shadow is ever built on
    /// platforms without Unix directory-descriptor confinement.
    #[cfg(unix)]
    async fn run(&self, args: &[&str]) -> HermesResult<String> {
        let mut command = build_git_command(&self.common, args);
        command.env("GIT_DIR", &self.common);
        self.apply_data_env(&mut command);
        spawn_collect_git(
            command,
            args,
            Duration::from_secs(DEFAULT_GIT_TIMEOUT_SECS),
            MAX_GIT_OUTPUT_BYTES,
        )
        .await
    }

    /// Run `git` with `GIT_DIR` pinned to a linked shadow for the worktree
    /// whose private Git directory is `real_wt_gitdir` and whose checkout is at
    /// `work_tree`.
    async fn run_linked(
        &self,
        real_wt_gitdir: &Path,
        work_tree: &Path,
        args: &[&str],
    ) -> HermesResult<String> {
        let linked = self.linked_git_dir(real_wt_gitdir)?;
        let mut command = build_git_command(&self.common, args);
        command.env("GIT_DIR", &linked);
        command.env("GIT_WORK_TREE", work_tree);
        self.apply_data_env(&mut command);
        spawn_collect_git(
            command,
            args,
            Duration::from_secs(DEFAULT_GIT_TIMEOUT_SECS),
            MAX_GIT_OUTPUT_BYTES,
        )
        .await
    }

    /// Build a linked shadow `GIT_DIR` for the worktree whose private Git
    /// directory is `real_wt_gitdir`.
    ///
    /// The linked shadow holds copies of the worktree's `HEAD` and `index`
    /// (both opened safely with `O_NOFOLLOW` and bounded reads) plus a
    /// `commondir` file pointing at the shadow common directory, so a
    /// `git diff` through it reads Git data without ever opening the
    /// repository's `config` or `info/attributes`.
    fn linked_git_dir(&self, real_wt_gitdir: &Path) -> HermesResult<PathBuf> {
        let linked = self.root.join("linked");
        create_private_dir_new(&linked)?;
        copy_optional_file_private(
            &real_wt_gitdir.join("HEAD"),
            &linked.join("HEAD"),
            MAX_GIT_METADATA_BYTES,
            "worktree HEAD",
        )?;
        copy_optional_file_private(
            &real_wt_gitdir.join("index"),
            &linked.join("index"),
            MAX_GIT_INDEX_BYTES,
            "worktree index",
        )?;
        let common_str = self.common.to_str().ok_or_else(|| {
            HermesError::Validation("shadow Git directory path must be valid UTF-8".to_owned())
        })?;
        write_shadow_file(
            &linked.join("commondir"),
            format!("{common_str}\n").as_bytes(),
        )?;
        Ok(linked)
    }

    /// Install the single worktree Git created under the shadow into the real
    /// repository's `worktrees/` directory and repoint the checkout's `.git`
    /// file at it.
    ///
    /// After this the checkout is a fully native linked worktree: the metadata
    /// lives at `<common_dir>/worktrees/<name>` with `commondir = ../..` and a
    /// `gitdir` back-reference to `<target>/.git`, and `<target>/.git` points
    /// back at the installed metadata. `git status`, `git worktree list`,
    /// `git worktree remove`, and `git worktree prune` all treat it exactly like
    /// a worktree Git created itself.
    ///
    /// On Unix the entry is placed through directory-descriptor-pinned
    /// operations (`openat`/`mkdirat`/`renameat` with `O_DIRECTORY |
    /// O_NOFOLLOW` on `<common>` and `<common>/worktrees`), so a concurrent
    /// swap of the `worktrees` path between the check and the move cannot
    /// redirect the install outside the pinned directory. On every other
    /// platform the install and the copied-layout branch-ref propagation fail
    /// closed with [`HermesError::Security`] before any pathname-based
    /// `rename`, `create_new`, or ref write: without descriptor-relative
    /// primitives a concurrent parent swap (symlink or reparse point) could
    /// redirect those mutations outside the repository no matter which
    /// canonical pre-checks precede them. [`WorktreeManager::create`]
    /// already refuses non-Unix callers before the shadow `GIT_DIR` or
    /// `git worktree add` is ever touched, so this refusal stands as defense
    /// in depth for direct callers.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn install_worktree(&self, repo_root: &Path, target: &Path) -> HermesResult<()> {
        // Reuse the common directory pinned when the shadow was built. This
        // both avoids re-resolving the trusted path and proves the path still
        // names the exact directory whose descriptor the shadow holds.
        #[cfg(unix)]
        self.verify_real_common_pin(repo_root)?;

        if self.layout == ShadowLayout::Copied && repository_uses_reftable(repo_root) {
            // A copied shadow receives new refs through its private copy of
            // the reftable, which cannot be reconciled back into the real
            // repository; refuse instead of silently losing the branch.
            return Err(HermesError::Validation(
                "reftable repositories need a symlink-backed shadow Git directory".to_owned(),
            ));
        }

        // Platforms without directory-descriptor primitives cannot confine
        // the metadata install or the branch-ref propagation to the pinned
        // real common directory, so fail closed before mutating anything.
        #[cfg(not(unix))]
        {
            let _ = target;
            Err(worktree_fs_unsupported_platform_error())
        }

        #[cfg(unix)]
        {
            let shadow_worktrees = self.common.join("worktrees");
            let mut created: Vec<OsString> = Vec::new();
            for entry in std::fs::read_dir(&shadow_worktrees)? {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    return Err(HermesError::Tool(
                        "git produced an unexpected non-directory entry in the shadow Git directory"
                            .to_owned(),
                    ));
                }
                created.push(entry.file_name());
            }
            if created.len() != 1 {
                return Err(HermesError::Tool(format!(
                    "git worktree add produced {} worktree metadata entries in the shadow Git directory",
                    created.len()
                )));
            }
            let created_name = created.swap_remove(0);
            let created_str = created_name.to_str().ok_or_else(|| {
                HermesError::Security(
                    "worktree metadata directory name is not valid UTF-8".to_owned(),
                )
            })?;

            // With copied refs metadata, Git wrote the new branch into the
            // shadow's private copy: install it into the real repository before
            // the shadow is dropped, or the installed worktree's `HEAD` would
            // dangle.
            if self.layout == ShadowLayout::Copied {
                self.propagate_created_branch_ref_pinned(&created_name)?;
            }

            self.install_created_entry_pinned(&created_name, created_str, target)?;
            Ok(())
        }
    }

    /// Prove the real common directory still resolves to the exact
    /// `(st_dev, st_ino)` identity pinned by [`Self::build`].
    ///
    /// The pinned descriptor itself is re-`fstat`ed, then the current path is
    /// opened with `O_DIRECTORY | O_NOFOLLOW` and compared. The repository's
    /// common directory is also re-resolved from `repo_root` for verification
    /// only; writes always use the original descriptor. A path swapped for a
    /// symlink, a different directory, or a different mount fails closed
    /// before any ref or metadata write.
    #[cfg(unix)]
    fn verify_real_common_pin(&self, repo_root: &Path) -> HermesResult<()> {
        let expected = self.real_common_identity.ok_or_else(|| {
            HermesError::Security(
                "Git common directory identity was not pinned when the shadow was built".to_owned(),
            )
        })?;
        let pinned = self.real_common_fd.as_ref().ok_or_else(|| {
            HermesError::Security(
                "Git common directory descriptor was not pinned when the shadow was built"
                    .to_owned(),
            )
        })?;
        let pinned_metadata = pinned.metadata().map_err(HermesError::Io)?;
        let pinned_identity = (pinned_metadata.dev(), pinned_metadata.ino());
        if pinned_identity != expected {
            return Err(HermesError::Security(format!(
                "Git common directory '{}' changed while the worktree was being created",
                self.real_common.display()
            )));
        }
        let (current, identity) = open_pinned_directory(&self.real_common, "Git common directory")?;
        drop(current);
        if identity != expected {
            return Err(HermesError::Security(format!(
                "Git common directory '{}' changed while the worktree was being created",
                self.real_common.display()
            )));
        }
        let resolved = repository_common_git_dir(repo_root)?;
        if resolved != self.real_common {
            return Err(HermesError::Security(format!(
                "repository common Git directory changed from '{}' to '{}' while the worktree was being created",
                self.real_common.display(),
                resolved.display()
            )));
        }
        let (resolved_dir, resolved_identity) =
            open_pinned_directory(&resolved, "Git common directory")?;
        drop(resolved_dir);
        if resolved_identity != expected {
            return Err(HermesError::Security(format!(
                "Git common directory '{}' changed while the worktree was being created",
                resolved.display()
            )));
        }
        Ok(())
    }

    /// Read the loose branch ref Git created inside the shadow, returning its
    /// repository-relative path and the exact bytes to install.
    ///
    /// A detached `HEAD` returns `None` (no branch ref was created), and any
    /// ref payload that is not a plain object id fails closed.
    #[cfg(unix)]
    fn created_branch_ref(&self, created_name: &OsStr) -> HermesResult<Option<(String, Vec<u8>)>> {
        let head = read_to_string_bounded(
            &self
                .common
                .join("worktrees")
                .join(created_name)
                .join("HEAD"),
            MAX_GIT_METADATA_BYTES,
            "worktree HEAD",
        )?;
        let raw = head.strip_prefix('\u{feff}').unwrap_or(&head).trim();
        let Some(branch) = raw.strip_prefix("ref: refs/heads/") else {
            // Detached `HEAD`: no branch ref was created, nothing to install.
            return Ok(None);
        };
        let branch = branch.trim();
        validate_git_identifier(branch).map_err(|error| {
            HermesError::Security(format!(
                "created worktree HEAD names an unsupported branch: {error}"
            ))
        })?;
        let ref_rel = format!("refs/heads/{branch}");
        let sha_line = read_to_string_bounded(
            &self.common.join(&ref_rel),
            MAX_GIT_METADATA_BYTES,
            "created branch ref",
        )?;
        let sha = sha_line.trim();
        if !is_valid_object_id(sha) {
            return Err(HermesError::Security(
                "created branch ref is not a plain object id".to_owned(),
            ));
        }
        Ok(Some((ref_rel, format!("{sha}\n").into_bytes())))
    }

    /// Propagate the created branch ref through the pinned real-common
    /// descriptor, so a `refs` or `refs/heads` swapped for a symlink fails
    /// closed instead of writing outside the repository.
    #[cfg(unix)]
    fn propagate_created_branch_ref_pinned(&self, created_name: &OsStr) -> HermesResult<()> {
        use rustix::fs::{AtFlags, statat};
        use rustix::io::Errno;

        let Some((ref_rel, bytes)) = self.created_branch_ref(created_name)? else {
            return Ok(());
        };
        let common_fd = self.real_common_fd.as_ref().ok_or_else(|| {
            HermesError::Security(
                "Git common directory descriptor was not pinned when the shadow was built"
                    .to_owned(),
            )
        })?;
        match statat(common_fd, ref_rel.as_str(), AtFlags::SYMLINK_NOFOLLOW) {
            Err(error) if error == Errno::NOENT => {}
            Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
            Ok(_) => {
                return Err(HermesError::Security(format!(
                    "branch '{ref_rel}' appeared in the repository while its worktree was being created"
                )));
            }
        }
        if packed_refs_contains_at(common_fd, &self.real_common, &ref_rel)? {
            return Err(HermesError::Security(format!(
                "branch '{ref_rel}' appeared in the repository while its worktree was being created"
            )));
        }
        write_created_ref_file_at(common_fd, &self.real_common, &ref_rel, &bytes)
    }

    /// Place the staged entry using directory-descriptor-pinned operations and
    /// finalize it.
    ///
    /// `<common>` is the descriptor pinned when the shadow was built (never a
    /// freshly re-resolved path), and `<common>/worktrees` is pinned under it
    /// with `O_DIRECTORY | O_NOFOLLOW` (creating `worktrees` via `mkdirat` when
    /// absent). The name is reserved atomically with `mkdirat` against the
    /// pinned descriptor, and the move itself is a `renameat` between pinned
    /// descriptors (or a bounded copy into the reservation when rename cannot
    /// replace it). The post-move verification and `commondir` fix-up also run
    /// relative to the pinned descriptors, so a concurrent replacement of
    /// either path cannot redirect any read or write of the installed entry.
    #[cfg(unix)]
    fn install_created_entry_pinned(
        &self,
        created_name: &OsStr,
        created_str: &str,
        target: &Path,
    ) -> HermesResult<()> {
        use rustix::fs::{Mode, OFlags, mkdirat, open, openat, renameat};
        use rustix::io::Errno;

        let common_fd = self.real_common_fd.as_ref().ok_or_else(|| {
            HermesError::Security(
                "Git common directory descriptor was not pinned when the shadow was built"
                    .to_owned(),
            )
        })?;
        let worktrees_path = self.real_common.join("worktrees");
        let worktrees_fd = open_or_create_worktrees_dir(common_fd, &worktrees_path)?;
        // The shadow tree is Hermes' own private `0700` staging area.
        let shadow_fd = open(
            self.common.join("worktrees"),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            HermesError::Tool(format!(
                "failed to open the shadow worktree staging directory: {error}"
            ))
        })?;

        // Reserve the destination with `mkdirat` instead of first probing with
        // `statat`: creation is atomic against a concurrent writer, and the
        // empty reservation can be atomically replaced by `renameat` or used
        // directly as the copy-fallback destination. Existing entries (even
        // dangling symlinks) fail with `EEXIST` and are never overwritten.
        let mut install_name = created_str.to_owned();
        let mut attempt = 0usize;
        loop {
            match mkdirat(&worktrees_fd, install_name.as_str(), Mode::RWXU) {
                Ok(()) => break,
                Err(error) if error == Errno::EXIST => {
                    attempt += 1;
                    if attempt > MAX_WORKTREE_NAME_ATTEMPTS {
                        return Err(HermesError::Validation(
                            "unable to select a unique worktree metadata directory name".to_owned(),
                        ));
                    }
                    install_name = format!("{created_str}-{attempt}");
                }
                Err(error) => {
                    return Err(HermesError::Io(std::io::Error::from(error)));
                }
            }
        }

        let installed = worktrees_path.join(&install_name);
        let reserved_fd = openat(
            &worktrees_fd,
            install_name.as_str(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            map_pinned_dir_error(error, &installed, "reserved worktree metadata directory")
        })?;
        if let Err(error) = renameat(
            &shadow_fd,
            created_name,
            &worktrees_fd,
            install_name.as_str(),
        ) {
            // Cross-device rename (or a platform that refuses to replace the
            // empty reservation): fall back to a bounded copy that writes every
            // destination entry relative to the pinned reservation descriptor.
            copy_tree_contents_at(
                &self.common.join("worktrees").join(created_name),
                &reserved_fd,
            )
            .inspect_err(|_| {
                tracing::debug!(%error, "shadow worktree rename failed, copy fallback used");
            })?;
        }
        drop(reserved_fd);

        let installed_fd = openat(
            &worktrees_fd,
            install_name.as_str(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            map_pinned_dir_error(error, &installed, "installed worktree metadata directory")
        })?;

        // Verify the back-reference before touching anything, reading it
        // relative to the pinned descriptor.
        let raw_gitdir = read_file_at(
            &installed_fd,
            "gitdir",
            &installed,
            MAX_GIT_METADATA_BYTES,
            "worktree back-reference",
        )?;
        if !worktree_backref_matches_target(raw_gitdir.trim(), target) {
            return Err(HermesError::Security(format!(
                "worktree metadata back-reference '{}' does not point at the created worktree",
                raw_gitdir.trim()
            )));
        }

        let raw_commondir = read_file_at(
            &installed_fd,
            "commondir",
            &installed,
            MAX_GIT_METADATA_BYTES,
            "worktree common directory pointer",
        )?;
        if raw_commondir.trim() != "../.." {
            write_file_at_rename(&installed_fd, "commondir", b"../..\n")?;
        }

        write_worktree_gitdir_pointer(target, &installed)?;
        Ok(())
    }
}

/// Prove a Git-written `gitdir` back-reference names `target/.git`.
///
/// Git may canonicalise the target through an OS-level symlink (notably macOS
/// `/var` -> `/private/var`), while `target` still carries the trusted spelling
/// supplied by the caller. Canonicalise both existing parent directories, but
/// keep the final `.git` component separate and require it to be a non-symlink
/// regular file so a symlinked leaf can never satisfy the check.
#[cfg(unix)]
fn worktree_backref_matches_target(raw: &str, target: &Path) -> bool {
    let backref = Path::new(raw);
    if !backref.is_absolute() || backref.file_name() != Some(OsStr::new(".git")) {
        return false;
    }
    let Ok(target_metadata) = std::fs::symlink_metadata(target) else {
        return false;
    };
    if target_metadata.file_type().is_symlink() || !target_metadata.is_dir() {
        return false;
    }
    let Some(backref_parent) = backref.parent() else {
        return false;
    };
    let Ok(backref_parent) = std::fs::canonicalize(backref_parent) else {
        return false;
    };
    let Ok(target) = std::fs::canonicalize(target) else {
        return false;
    };
    if backref_parent != target {
        return false;
    }
    let expected = target.join(".git");
    std::fs::symlink_metadata(&expected).is_ok_and(|metadata| metadata.is_file())
        && std::fs::symlink_metadata(backref).is_ok_and(|metadata| metadata.is_file())
}

/// Write the checkout's `.git` pointer at the installed metadata path.
#[cfg(unix)]
fn write_worktree_gitdir_pointer(target: &Path, installed: &Path) -> HermesResult<()> {
    let installed_str = installed.to_str().ok_or_else(|| {
        HermesError::Validation("worktree metadata path must be valid UTF-8".to_owned())
    })?;
    atomic_write_private(
        &target.join(".git"),
        format!("gitdir: {installed_str}\n").as_bytes(),
    )
}

/// Report whether `value` is a plain hex object id (SHA-1 or SHA-256 length).
#[cfg(unix)]
fn is_valid_object_id(value: &str) -> bool {
    (value.len() == 40 || value.len() == 64) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Report whether a `packed-refs` body already contains `ref_rel`.
#[cfg(unix)]
fn packed_refs_text_contains(raw: &str, ref_rel: &str) -> bool {
    raw.lines().any(|line| {
        let line = line.strip_prefix('\u{feff}').unwrap_or(line);
        (!line.starts_with('#') && !line.starts_with('^'))
            && line
                .split_once(' ')
                .is_some_and(|(_, name)| name.trim() == ref_rel)
    })
}

/// Report whether `packed-refs` already contains `ref_rel`, reading it
/// relative to the pinned common descriptor and refusing a symlinked file.
#[cfg(unix)]
fn packed_refs_contains_at(
    common_fd: &File,
    common_dir: &Path,
    ref_rel: &str,
) -> HermesResult<bool> {
    use rustix::fs::{Mode, OFlags, openat};
    use rustix::io::Errno;

    let path = common_dir.join("packed-refs");
    let file_fd = match openat(
        common_fd,
        "packed-refs",
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => fd,
        Err(error) if error == Errno::NOENT => return Ok(false),
        Err(error) if error == Errno::LOOP => {
            return Err(HermesError::Security(format!(
                "git packed-refs '{}' must not be a symlink",
                path.display()
            )));
        }
        Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
    };
    let bytes = read_opened_regular_file_bounded(
        File::from(file_fd),
        MAX_GIT_PACKED_REFS_BYTES,
        "git packed-refs",
        &path,
    )?;
    let raw = String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!(
            "git packed-refs '{}' is not valid UTF-8",
            path.display()
        ))
    })?;
    Ok(packed_refs_text_contains(&raw, ref_rel))
}

#[cfg(unix)]
fn write_created_ref_file_at(
    common_fd: &File,
    common_dir: &Path,
    ref_rel: &str,
    bytes: &[u8],
) -> HermesResult<()> {
    use std::io::Write as _;

    use rustix::fs::{FileType, Mode, OFlags, mkdirat, openat, statat};
    use rustix::io::{Errno, dup};

    let components: Vec<&str> = ref_rel.split('/').collect();
    let Some((leaf, parents)) = components.split_last() else {
        return Err(HermesError::Validation(
            "git ref path must have at least one component".to_owned(),
        ));
    };
    let mut current =
        dup(common_fd).map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
    let mut directory = common_dir.to_path_buf();
    for component in parents {
        directory.push(*component);
        match mkdirat(&current, *component, Mode::RWXU) {
            Ok(()) | Err(Errno::EXIST) => {}
            Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
        }
        let next = match openat(
            &current,
            *component,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => fd,
            Err(error) => {
                let symlink = error == Errno::LOOP
                    || (error == Errno::NOTDIR
                        && statat(&current, *component, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
                            .is_ok_and(|stat| {
                                FileType::from_raw_mode(stat.st_mode) == FileType::Symlink
                            }));
                if symlink {
                    return Err(HermesError::Security(format!(
                        "git ref parent '{}' must not be a symlink",
                        directory.display()
                    )));
                }
                if error == Errno::NOTDIR {
                    return Err(HermesError::Validation(format!(
                        "git ref parent '{}' is not a directory",
                        directory.display()
                    )));
                }
                return Err(HermesError::Io(std::io::Error::from(error)));
            }
        };
        current = next;
    }

    directory.push(*leaf);
    let file_fd = openat(
        &current,
        *leaf,
        OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )
    .map_err(|error| match error {
        Errno::EXIST => HermesError::Security(format!(
            "git ref '{}' appeared in the repository while it was being installed",
            directory.display()
        )),
        Errno::LOOP => HermesError::Security(format!(
            "git ref '{}' must not be a symlink",
            directory.display()
        )),
        error => HermesError::Io(std::io::Error::from(error)),
    })?;
    let mut file = File::from(file_fd);
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(unix)]
fn open_pinned_directory(path: &Path, kind: &str) -> HermesResult<(File, (u64, u64))> {
    use rustix::fs::{Mode, OFlags, open};

    let fd = open(
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| map_pinned_dir_error(error, path, kind))?;
    let file = File::from(fd);
    let metadata = file.metadata().map_err(HermesError::Io)?;
    Ok((file, (metadata.dev(), metadata.ino())))
}

#[cfg(unix)]
fn map_pinned_dir_error(error: rustix::io::Errno, path: &Path, kind: &str) -> HermesError {
    use rustix::io::Errno;

    if error == Errno::LOOP
        || (error == Errno::NOTDIR
            && std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()))
    {
        HermesError::Security(format!("{kind} '{}' must not be a symlink", path.display()))
    } else if error == Errno::NOTDIR {
        HermesError::Validation(format!("{kind} '{}' is not a directory", path.display()))
    } else {
        HermesError::Io(std::io::Error::from(error))
    }
}

/// Open (creating if absent) the real `worktrees/` directory pinned under
/// `common_fd` and return its descriptor.
///
/// The directory is opened with `O_DIRECTORY | O_NOFOLLOW`, created with
/// `mkdirat` when absent, and a concurrent creator is tolerated by reopening.
#[cfg(unix)]
fn open_or_create_worktrees_dir<Fd: rustix::fd::AsFd + ?Sized>(
    common_fd: &Fd,
    worktrees_path: &Path,
) -> HermesResult<rustix::fd::OwnedFd> {
    use rustix::fs::{AtFlags, FileType, Mode, OFlags, mkdirat, openat, statat};
    use rustix::io::Errno;

    const KIND: &str = "Git worktrees directory";
    const NAME: &str = "worktrees";
    for _ in 0..3 {
        match openat(
            common_fd,
            NAME,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => return Ok(fd),
            Err(error) if error == Errno::LOOP => {
                return Err(HermesError::Security(format!(
                    "{KIND} '{}' must not be a symlink",
                    worktrees_path.display()
                )));
            }
            Err(error) if error == Errno::NOTDIR => {
                // On Linux `openat(..., O_DIRECTORY | O_NOFOLLOW)` returns
                // `ENOTDIR` for a symlink; inspect the pinned entry via
                // `statat(..., SYMLINK_NOFOLLOW)` to classify symlinks as
                // security errors without re-traversing paths.
                if statat(common_fd, NAME, AtFlags::SYMLINK_NOFOLLOW)
                    .is_ok_and(|st| FileType::from_raw_mode(st.st_mode) == FileType::Symlink)
                {
                    return Err(HermesError::Security(format!(
                        "{KIND} '{}' must not be a symlink",
                        worktrees_path.display()
                    )));
                }
                return Err(HermesError::Validation(format!(
                    "{KIND} '{}' is not a directory",
                    worktrees_path.display()
                )));
            }
            Err(error) if error == Errno::NOENT => {
                match mkdirat(common_fd, NAME, Mode::RWXU) {
                    // Created now, or a concurrent creator won the race: the
                    // next iteration reopens and pins whichever directory is
                    // actually there.
                    Ok(()) => {}
                    Err(error) if error == Errno::EXIST => {}
                    Err(error) => {
                        return Err(HermesError::Io(std::io::Error::from(error)));
                    }
                }
            }
            Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
        }
    }
    Err(HermesError::Tool(
        "unable to open the Git worktrees directory".to_owned(),
    ))
}

/// Read a small regular file relative to a pinned directory descriptor,
/// refusing symlinks and enforcing a strict byte cap.
#[cfg(unix)]
fn read_file_at<Fd: rustix::fd::AsFd + ?Sized>(
    dir_fd: &Fd,
    name: &str,
    display_dir: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<String> {
    use rustix::fs::{Mode, OFlags, openat};

    let display = display_dir.join(name);
    let file_fd = openat(
        dir_fd,
        name,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| {
        if error == rustix::io::Errno::LOOP {
            HermesError::Security(format!(
                "{kind} '{}' must not be a symlink",
                display.display()
            ))
        } else {
            HermesError::Io(std::io::Error::from(error))
        }
    })?;
    let bytes = read_opened_regular_file_bounded(File::from(file_fd), max_bytes, kind, &display)?;
    String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!("{kind} '{}' is not valid UTF-8", display.display()))
    })
}

/// Atomically write `bytes` to `name` inside a pinned directory descriptor via
/// a temporary file and a `renameat` within the same directory.
#[cfg(unix)]
fn write_file_at_rename<Fd: rustix::fd::AsFd + ?Sized>(
    dir_fd: &Fd,
    name: &str,
    bytes: &[u8],
) -> HermesResult<()> {
    use std::io::Write as _;

    use rustix::fs::{Mode, OFlags, openat, renameat};

    let tmp_name = format!("{name}.hermes-tmp");
    let tmp_fd = openat(
        dir_fd,
        tmp_name.as_str(),
        OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )
    .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
    let mut file = File::from(tmp_fd);
    file.write_all(bytes).and_then(|()| file.sync_all())?;
    renameat(dir_fd, tmp_name.as_str(), dir_fd, name)
        .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
    Ok(())
}

/// Recursively copy `source_dir` (trusted shadow staging) into `dest_fd`,
/// refusing symlinks and bounding every file copy.
#[cfg(unix)]
fn copy_tree_contents_at(source_dir: &Path, dest_fd: &rustix::fd::OwnedFd) -> HermesResult<()> {
    use rustix::fs::{Mode, OFlags, mkdirat, openat};

    for entry in std::fs::read_dir(source_dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let name = entry.file_name();
        let entry_source = source_dir.join(&name);
        if file_type.is_symlink() {
            return Err(HermesError::Security(format!(
                "worktree metadata '{}' must not be a symlink",
                entry_source.display()
            )));
        }
        if file_type.is_dir() {
            mkdirat(dest_fd, &name, Mode::RWXU)
                .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
            let sub_fd = openat(
                dest_fd,
                &name,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
            copy_tree_contents_at(&entry_source, &sub_fd)?;
        } else if file_type.is_file() {
            let max_bytes = if name == "index" {
                MAX_GIT_INDEX_BYTES
            } else {
                MAX_GIT_METADATA_BYTES
            };
            copy_file_into_at(&entry_source, dest_fd, &name, max_bytes)?;
        } else {
            return Err(HermesError::Validation(format!(
                "worktree metadata '{}' is not a regular file or directory",
                entry_source.display()
            )));
        }
    }
    Ok(())
}

/// Stream one bounded file from the trusted shadow staging tree into a
/// freshly created entry relative to `dest_fd`.
#[cfg(unix)]
fn copy_file_into_at(
    source: &Path,
    dest_fd: &rustix::fd::OwnedFd,
    name: &OsStr,
    max_bytes: usize,
) -> HermesResult<()> {
    use std::io::{Read, Write};

    use rustix::fs::{Mode, OFlags, openat};

    if let Ok(metadata) = std::fs::symlink_metadata(source)
        && metadata.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "worktree metadata '{}' must not be a symlink",
            source.display()
        )));
    }
    let mut input = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(source)?;
    let metadata = input.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(format!(
            "worktree metadata '{}' is not a regular file",
            source.display()
        )));
    }
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(HermesError::Security(format!(
            "worktree metadata '{}' size ({} bytes) exceeds the {max_bytes}-byte limit",
            source.display(),
            metadata.len()
        )));
    }
    let output_fd = openat(
        dest_fd,
        name,
        OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )
    .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
    let mut output = File::from(output_fd);
    let mut transferred = 0usize;
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        transferred = transferred.saturating_add(read);
        if transferred > max_bytes {
            return Err(HermesError::Security(format!(
                "worktree metadata '{}' exceeded the {max_bytes}-byte limit while being copied",
                source.display()
            )));
        }
        output.write_all(&buffer[..read])?;
    }
    output.sync_all()?;
    Ok(())
}

/// Read the repository's `objects/info/alternates` list, resolved against the
/// real object store and joined into a platform path list.
fn read_object_alternates(objects_dir: &Path) -> HermesResult<Option<OsString>> {
    let raw = match read_to_string_bounded(
        &objects_dir.join("info/alternates"),
        MAX_GIT_METADATA_BYTES,
        "git object alternates",
    ) {
        Ok(raw) => raw,
        Err(HermesError::Io(ref err)) if err.kind() == ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let mut entries: Vec<PathBuf> = Vec::new();
    for line in raw.lines() {
        let line = line.strip_prefix('\u{feff}').unwrap_or(line).trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let path = Path::new(line);
        entries.push(if path.is_absolute() {
            path.to_path_buf()
        } else {
            objects_dir.join(path)
        });
    }
    if entries.is_empty() {
        return Ok(None);
    }
    std::env::join_paths(entries).map(Some).map_err(|_| {
        HermesError::Validation(
            "git object alternates are not representable in a path list".to_owned(),
        )
    })
}

/// Copy a repository `refs/` tree into the shadow with strict bounds.
///
/// Every entry must be a bounded regular file (or a real directory up to
/// [`MAX_SHADOW_REF_DEPTH`]); symlinks and other types fail closed, and the
/// total number of copied files is capped at [`MAX_SHADOW_REF_FILES`].
/// Transient `*.lock` files are skipped: they are never ref data.
fn copy_shadow_refs_tree(source: &Path, destination: &Path) -> HermesResult<()> {
    let mut copied = 0usize;
    copy_shadow_refs_inner(source, destination, 0, &mut copied)
}

fn copy_shadow_refs_inner(
    source: &Path,
    destination: &Path,
    depth: usize,
    copied: &mut usize,
) -> HermesResult<()> {
    if depth > MAX_SHADOW_REF_DEPTH {
        return Err(HermesError::Security(
            "git refs tree is nested too deeply".to_owned(),
        ));
    }
    create_private_dir_new(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let name = entry.file_name();
        let entry_source = source.join(&name);
        if file_type.is_symlink() {
            return Err(HermesError::Security(format!(
                "git ref '{}' must not be a symlink",
                entry_source.display()
            )));
        }
        if file_type.is_dir() {
            copy_shadow_refs_inner(&entry_source, &destination.join(&name), depth + 1, copied)?;
        } else if file_type.is_file() {
            if name.to_string_lossy().ends_with(".lock") {
                continue;
            }
            *copied += 1;
            if *copied > MAX_SHADOW_REF_FILES {
                return Err(HermesError::Security(format!(
                    "git refs tree exceeds the {MAX_SHADOW_REF_FILES}-file limit"
                )));
            }
            copy_file_private_bounded(
                &entry_source,
                &destination.join(&name),
                MAX_GIT_METADATA_BYTES,
                "git ref",
            )?;
        } else {
            return Err(HermesError::Validation(format!(
                "git ref '{}' is not a regular file or directory",
                entry_source.display()
            )));
        }
    }
    Ok(())
}

/// Capture `git diff --no-ext-diff --no-textconv HEAD --` for the worktree at
/// `wt_path` through a private shadow `GIT_DIR`/`GIT_WORK_TREE` pair.
///
/// Git reads the copied `HEAD`/`index` of the linked worktree, object data
/// through the shadow's data links (or `GIT_OBJECT_DIRECTORY` on the copied
/// layout), the shadow's synthesized clean `config`, and its own non-executable
/// attributes override -- zero reads of the repository's `.git/config` or
/// `.git/info/attributes`, closing the concurrent-swap window of the pre/post
/// audit.
async fn run_shadow_diff(wt_path: &Path) -> HermesResult<String> {
    let git_dir = worktree_git_dir(wt_path)?;
    let shadow = ShadowGitDir::for_worktree(wt_path)?;
    shadow
        .run_linked(
            &git_dir,
            wt_path,
            &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
        )
        .await
}

/// Prove the worktree at `wt_path` is clean through the shadow `GIT_DIR`.
///
/// `git status --porcelain --ignore-submodules=all` runs with `GIT_DIR`
/// pinned to a linked shadow and `GIT_WORK_TREE` at the checkout, so deciding
/// whether a worktree is clean never opens the repository's own `config` or
/// `info/attributes`, and never descends into a submodule's. `all` is
/// deliberately stronger than `none`: a submodule can be initialized between a
/// pathname preflight and this probe, and `none` would make Git read that
/// submodule's `.git/config`, where an fsmonitor hook or filter driver can
/// execute. Any Git failure propagates: if cleanliness cannot be proven,
/// removal must not proceed.
async fn shadow_worktree_is_clean(wt_path: &Path) -> HermesResult<bool> {
    let git_dir = worktree_git_dir(wt_path)?;
    let shadow = ShadowGitDir::for_worktree(wt_path)?;
    let status = shadow
        .run_linked(&git_dir, wt_path, SHADOW_WORKTREE_CLEAN_STATUS_ARGS)
        .await?;
    Ok(status.trim().is_empty())
}

/// Refuse an initialized submodule before the non-forced cleanliness probe.
///
/// This is a fast-fail preflight: it opens the checkout with `O_DIRECTORY |
/// O_NOFOLLOW` and walks it through descriptor-relative `openat`/`statat`
/// calls, so the decision is pinned to directory identities rather than
/// re-traversed pathnames. It is not the security boundary by itself, because
/// a submodule can be initialized immediately afterwards; the authoritative
/// descriptor-pinned scan runs again inside [`remove_linked_worktree_pinned`]
/// right before deletion, and the status probe cannot read submodule
/// configuration because it passes `--ignore-submodules=all`.
#[cfg(unix)]
async fn refuse_initialized_submodule_preflight(wt_path: &Path) -> HermesResult<()> {
    let wt_path = wt_path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        if checkout_contains_initialized_submodule(&wt_path)? {
            Err(submodule_worktree_error(&wt_path))
        } else {
            Ok(())
        }
    })
    .await
    .map_err(|error| {
        HermesError::Tool(format!("worktree submodule preflight task failed: {error}"))
    })?
}

/// Remove the worktree checkout and its linked Git metadata without Git.
///
/// The metadata location is resolved through the checkout's own `.git`
/// pointer, its `commondir`, and the `gitdir` back-reference (which must point
/// back at this checkout's `.git`), so a forged pointer cannot make this
/// delete anything but this worktree's own metadata. Before anything is
/// deleted, a metadata `locked` marker and any initialized submodule inside
/// the checkout are refused, matching native `git worktree remove`. On
/// platforms without Unix directory-descriptor confinement the removal fails
/// closed with a `Security` error before anything is deleted.
async fn remove_worktree_on_disk(wt_path: &Path) -> HermesResult<()> {
    let wt_path = wt_path.to_path_buf();
    tokio::task::spawn_blocking(move || remove_worktree_on_disk_blocking(&wt_path))
        .await
        .map_err(|err| HermesError::Tool(format!("worktree removal task failed: {err}")))?
}

/// Perform the synchronous validation and deletion for
/// [`remove_worktree_on_disk`].
fn remove_worktree_on_disk_blocking(wt_path: &Path) -> HermesResult<()> {
    let checkout_metadata = match std::fs::symlink_metadata(wt_path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "worktree '{}' must not be a symlink",
                wt_path.display()
            )));
        }
        Ok(metadata) if !metadata.is_dir() => {
            return Err(HermesError::Validation(format!(
                "worktree '{}' is not a directory",
                wt_path.display()
            )));
        }
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Err(HermesError::Tool(format!(
                "git worktree remove failed: validation failed, cannot remove working tree: '{}' does not exist",
                wt_path.display()
            )));
        }
        Err(error) => return Err(error.into()),
    };
    let git_dir = worktree_git_dir(wt_path)?;
    let common_dir = common_git_dir(wt_path).ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' Git metadata could not be validated",
            wt_path.display()
        ))
    })?;
    let worktrees = common_dir.join("worktrees");
    if git_dir.parent() != Some(worktrees.as_path()) {
        return Err(HermesError::Security(format!(
            "worktree '{}' Git metadata '{}' is not a linked worktree entry",
            wt_path.display(),
            git_dir.display()
        )));
    }

    #[cfg(unix)]
    {
        let checkout_identity = (checkout_metadata.dev(), checkout_metadata.ino());
        remove_linked_worktree_pinned(wt_path, &git_dir, &common_dir, checkout_identity)
    }
    #[cfg(not(unix))]
    {
        // Platforms without directory-descriptor primitives cannot pin the
        // validated checkout and metadata parents: `std::fs` removals act on
        // pathnames a concurrent parent swap (symlink or reparse point) could
        // redirect between validation and deletion. Fail closed before
        // anything is deleted; the checkout, its metadata, and the registry
        // entry are all left untouched.
        let _ = &checkout_metadata;
        Err(worktree_fs_unsupported_platform_error())
    }
}

/// Remove a linked worktree through directory descriptors pinned from the
/// checkout's own `.git` pointer.
///
/// The checkout's parent is opened with `O_DIRECTORY | O_NOFOLLOW` and the
/// checkout itself is opened under that pinned descriptor with
/// `O_DIRECTORY | O_NOFOLLOW`, then compared with the `(dev, ino)` identity
/// validated by the caller: a parent or checkout path swapped for a symlink (or
/// for a different directory) fails closed before anything is deleted. The
/// checkout contents are removed recursively with `unlinkat` relative to the
/// pinned checkout descriptor, never following a symlink, and the checkout
/// directory itself is unlinked only after the entry is re-opened and its
/// identity re-checked.
///
/// The lexical metadata pointer path is kept intact (never canonicalized) so
/// each component is opened with `O_DIRECTORY | O_NOFOLLOW`: a
/// `.git/worktrees` swapped for a symlink after the path validation above
/// fails closed rather than redirecting the deletion. The opened metadata
/// directory is also compared with the identity of the already-validated
/// metadata directory, and its contents are removed recursively with
/// `unlinkat` relative to pinned descriptors.
#[cfg(unix)]
#[allow(clippy::too_many_lines)]
fn remove_linked_worktree_pinned(
    wt_path: &Path,
    git_dir: &Path,
    common_dir: &Path,
    checkout_identity: (u64, u64),
) -> HermesResult<()> {
    use rustix::fs::{AtFlags, Mode, OFlags, openat, unlinkat};
    use rustix::io::Errno;

    let checkout_name = wt_path.file_name().ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' has no final path component",
            wt_path.display()
        ))
    })?;
    let checkout_parent = wt_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| {
            HermesError::Security(format!(
                "worktree '{}' has no parent directory",
                wt_path.display()
            ))
        })?;
    let (checkout_parent_fd, _) =
        open_pinned_directory(checkout_parent, "worktree parent directory")?;
    let checkout_fd = File::from(
        openat(
            &checkout_parent_fd,
            checkout_name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| map_pinned_dir_error(error, wt_path, "worktree checkout directory"))?,
    );
    let opened_checkout = checkout_fd.metadata().map_err(HermesError::Io)?;
    if (opened_checkout.dev(), opened_checkout.ino()) != checkout_identity {
        return Err(HermesError::Security(format!(
            "worktree '{}' directory changed during removal",
            wt_path.display()
        )));
    }

    let lexical_git_dir = linked_worktree_git_dir_path(wt_path).ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' Git metadata pointer could not be resolved",
            wt_path.display()
        ))
    })?;
    let metadata_name = lexical_git_dir.file_name().ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' Git metadata path has no final component",
            wt_path.display()
        ))
    })?;
    let lexical_worktrees = lexical_git_dir.parent().ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' Git metadata path has no parent",
            wt_path.display()
        ))
    })?;
    let lexical_common = lexical_worktrees.parent().ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' Git metadata path has no common directory",
            wt_path.display()
        ))
    })?;

    // A path that resolved through a swapped `worktrees` symlink would name a
    // different common directory than the lexical pointer; refuse before any
    // descriptor is opened.
    let resolved_common = std::fs::canonicalize(lexical_common)?;
    if resolved_common != common_dir {
        return Err(HermesError::Security(format!(
            "worktree '{}' common Git directory changed during removal",
            wt_path.display()
        )));
    }

    let validated_metadata = std::fs::metadata(git_dir)?;
    let expected_identity = (validated_metadata.dev(), validated_metadata.ino());

    let (common_fd, _) = open_pinned_directory(lexical_common, "Git common directory")?;
    let worktrees_fd = openat(
        &common_fd,
        "worktrees",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| map_pinned_dir_error(error, lexical_worktrees, "Git worktrees directory"))?;
    let metadata_fd = File::from(
        openat(
            &worktrees_fd,
            metadata_name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            map_pinned_dir_error(error, &lexical_git_dir, "worktree metadata directory")
        })?,
    );
    let opened = metadata_fd.metadata().map_err(HermesError::Io)?;
    let opened_identity = (opened.dev(), opened.ino());
    if opened_identity != expected_identity {
        return Err(HermesError::Security(format!(
            "worktree '{}' metadata directory changed during removal",
            wt_path.display()
        )));
    }

    // Native `git worktree remove` refuses locked metadata even with a single
    // `--force`; do the same before deleting anything.
    if worktree_metadata_is_locked_at(&metadata_fd)? {
        return Err(locked_worktree_error(wt_path));
    }
    if checkout_contains_initialized_submodule_at(&checkout_fd, wt_path)? {
        return Err(submodule_worktree_error(wt_path));
    }

    // Remove the checkout through the descriptor pinned above. Contents are
    // unlinked relative to it without following any symlink; the directory
    // itself is only unlinked after re-opening the entry under the pinned
    // parent confirms the name still names the validated checkout inode.
    let mut removed = 0usize;
    remove_directory_contents_at(
        &checkout_fd,
        wt_path,
        "worktree checkout",
        MAX_CHECKOUT_REMOVE_DEPTH,
        MAX_CHECKOUT_REMOVE_ENTRIES,
        0,
        &mut removed,
    )?;
    match openat(
        &checkout_parent_fd,
        checkout_name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(entry_fd) => {
            let entry = File::from(entry_fd).metadata().map_err(HermesError::Io)?;
            if (entry.dev(), entry.ino()) != checkout_identity {
                return Err(HermesError::Security(format!(
                    "worktree '{}' directory changed during removal",
                    wt_path.display()
                )));
            }
        }
        Err(error) if error == Errno::NOENT => {}
        Err(error) if error == Errno::LOOP || error == Errno::NOTDIR => {
            return Err(HermesError::Security(format!(
                "worktree '{}' directory was replaced by a symlink during removal",
                wt_path.display()
            )));
        }
        Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
    }
    match unlinkat(&checkout_parent_fd, checkout_name, AtFlags::REMOVEDIR) {
        Ok(()) => {}
        Err(error) if error == Errno::NOENT => {}
        Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
    }

    let mut removed = 0usize;
    remove_directory_contents_at(
        &metadata_fd,
        git_dir,
        "worktree metadata",
        MAX_METADATA_REMOVE_DEPTH,
        MAX_METADATA_REMOVE_ENTRIES,
        0,
        &mut removed,
    )?;
    match unlinkat(&worktrees_fd, metadata_name, AtFlags::REMOVEDIR) {
        Ok(()) => Ok(()),
        Err(error) if error == Errno::NOENT => Ok(()),
        Err(error) => Err(HermesError::Io(std::io::Error::from(error))),
    }
}

/// Refuse a worktree whose pinned metadata contains a `locked` marker.
#[cfg(unix)]
fn worktree_metadata_is_locked_at<Fd: rustix::fd::AsFd + ?Sized>(
    metadata_fd: &Fd,
) -> HermesResult<bool> {
    use rustix::fs::{AtFlags, statat};
    use rustix::io::Errno;

    match statat(metadata_fd, "locked", AtFlags::SYMLINK_NOFOLLOW) {
        Ok(_) => Ok(true),
        Err(error) if error == Errno::NOENT => Ok(false),
        Err(error) => Err(HermesError::Io(std::io::Error::from(error))),
    }
}

#[cfg(unix)]
fn locked_worktree_error(wt_path: &Path) -> HermesError {
    HermesError::Tool(format!(
        "git worktree remove -- {0} failed: fatal: '{0}' is a locked working tree; unlock it before removal",
        wt_path.display()
    ))
}

#[cfg(unix)]
fn submodule_worktree_error(wt_path: &Path) -> HermesError {
    HermesError::Security(format!(
        "git worktree remove -- {0} failed: fatal: '{0}' contains an initialized submodule; remove the submodule first",
        wt_path.display()
    ))
}

/// Report whether any nested directory in the checkout carries a `.git` entry,
/// which marks an initialized submodule.
///
/// The checkout is opened with `O_DIRECTORY | O_NOFOLLOW` and the walk uses
/// descriptor-relative `openat`/`statat` calls only, so a concurrent swap of a
/// traversed directory fails closed instead of redirecting the scan through a
/// pathname. The walk is bounded in both depth and entry count and fails closed
/// when either bound is exceeded.
#[cfg(unix)]
fn checkout_contains_initialized_submodule(root: &Path) -> HermesResult<bool> {
    let (root_fd, _) = open_pinned_directory(root, "worktree checkout directory")?;
    checkout_contains_initialized_submodule_at(&root_fd, root)
}

/// Descriptor-pinned implementation of
/// [`checkout_contains_initialized_submodule`].
///
/// `root_fd` must already be pinned to the checkout root. Every directory is
/// opened beneath that descriptor with `O_DIRECTORY | O_NOFOLLOW`, and each
/// candidate's `.git` marker is inspected with `statat(...,
/// SYMLINK_NOFOLLOW)`, so no part of the scan follows a symlink or re-resolves
/// a pathname the caller validated.
#[cfg(unix)]
fn checkout_contains_initialized_submodule_at(root_fd: &File, root: &Path) -> HermesResult<bool> {
    let mut inspected = 0usize;
    scan_submodule_directories_at(root_fd, root, root, 0, &mut inspected)
}

/// Recursively inspect one pinned directory for an initialized submodule.
///
/// Descent is depth-first so the number of open descriptors stays proportional
/// to the checkout depth, not the number of sibling directories. Every child is
/// opened relative to its pinned parent with `O_DIRECTORY | O_NOFOLLOW`; a
/// directory swapped for a symlink or regular file fails closed.
#[cfg(unix)]
fn scan_submodule_directories_at<Fd: rustix::fd::AsFd + ?Sized>(
    directory_fd: &Fd,
    root: &Path,
    directory: &Path,
    depth: usize,
    inspected: &mut usize,
) -> HermesResult<bool> {
    use rustix::fs::{AtFlags, Dir, FileType, Mode, OFlags, openat, statat};
    use rustix::io::Errno;

    if depth > MAX_SUBMODULE_SCAN_DEPTH {
        return Err(HermesError::Security(format!(
            "worktree '{}' is nested too deeply to verify that it has no submodules",
            root.display()
        )));
    }
    let mut entries = Dir::read_from(directory_fd)
        .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
    while let Some(entry) = entries.read() {
        let entry = entry.map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
        let name = entry.file_name();
        if name.to_bytes() == b".".as_slice() || name.to_bytes() == b"..".as_slice() {
            continue;
        }
        *inspected = inspected.saturating_add(1);
        if *inspected > MAX_SUBMODULE_SCAN_ENTRIES {
            return Err(HermesError::Security(format!(
                "worktree '{}' has too many entries to verify that it has no submodules",
                root.display()
            )));
        }
        let file_type = match entry.file_type() {
            FileType::Unknown => statat(directory_fd, name, AtFlags::SYMLINK_NOFOLLOW)
                .map(|stat| FileType::from_raw_mode(stat.st_mode))
                .map_err(|error| HermesError::Io(std::io::Error::from(error)))?,
            file_type => file_type,
        };
        if file_type != FileType::Directory {
            continue;
        }
        let entry_name = name.to_string_lossy();
        let entry_display = directory.join(&*entry_name);
        let child = File::from(
            openat(
                directory_fd,
                name,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|error| {
                if error == Errno::LOOP || error == Errno::NOTDIR {
                    HermesError::Security(format!(
                        "worktree '{}' entry '{}' changed into a non-directory while checking for submodules",
                        root.display(),
                        entry_display.display()
                    ))
                } else {
                    HermesError::Io(std::io::Error::from(error))
                }
            })?,
        );
        match statat(&child, ".git", AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => return Ok(true),
            Err(error) if error == Errno::NOENT => {}
            Err(error) => return Err(HermesError::Io(std::io::Error::from(error))),
        }
        if scan_submodule_directories_at(
            &child,
            root,
            &entry_display,
            depth.saturating_add(1),
            inspected,
        )? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Remove every entry in the pinned directory `dir_fd`, without following any
/// symlink.
///
/// `kind` labels the tree in errors; `display` is its pathname. Files and
/// symlinks are unlinked with `AtFlags::empty()`, real subdirectories are
/// opened with `O_DIRECTORY | O_NOFOLLOW`, cleared recursively, and then
/// unlinked with `AtFlags::REMOVEDIR`. The caller-provided `max_depth` and
/// `max_entries` bounds are enforced and fail closed when exceeded. The same
/// helper removes both a worktree checkout and its linked metadata.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn remove_directory_contents_at<Fd: rustix::fd::AsFd + ?Sized>(
    dir_fd: &Fd,
    display: &Path,
    kind: &str,
    max_depth: usize,
    max_entries: usize,
    depth: usize,
    removed: &mut usize,
) -> HermesResult<()> {
    use rustix::fs::{AtFlags, Dir, FileType, Mode, OFlags, openat, statat, unlinkat};
    use rustix::io::Errno;

    if depth > max_depth {
        return Err(HermesError::Security(format!(
            "{kind} '{}' is nested too deeply to remove",
            display.display()
        )));
    }
    let mut entries =
        Dir::read_from(dir_fd).map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
    while let Some(entry) = entries.read() {
        let entry = entry.map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
        let name = entry.file_name();
        if name.to_bytes() == b".".as_slice() || name.to_bytes() == b"..".as_slice() {
            continue;
        }
        *removed = removed.saturating_add(1);
        if *removed > max_entries {
            return Err(HermesError::Security(format!(
                "{kind} '{}' has too many entries to remove",
                display.display()
            )));
        }
        let entry_name = name.to_string_lossy();
        let entry_display = display.join(&*entry_name);
        let file_type = match entry.file_type() {
            FileType::Unknown => statat(dir_fd, name, AtFlags::SYMLINK_NOFOLLOW)
                .map(|stat| FileType::from_raw_mode(stat.st_mode))
                .map_err(|error| HermesError::Io(std::io::Error::from(error)))?,
            file_type => file_type,
        };
        if file_type == FileType::Directory {
            let child = openat(
                dir_fd,
                name,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|error| {
                if error == Errno::LOOP || error == Errno::NOTDIR {
                    HermesError::Security(format!(
                        "{kind} entry '{}' must not be a symlink",
                        entry_display.display()
                    ))
                } else {
                    HermesError::Io(std::io::Error::from(error))
                }
            })?;
            remove_directory_contents_at(
                &child,
                &entry_display,
                kind,
                max_depth,
                max_entries,
                depth.saturating_add(1),
                removed,
            )?;
            unlinkat(dir_fd, name, AtFlags::REMOVEDIR)
                .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
        } else {
            unlinkat(dir_fd, name, AtFlags::empty())
                .map_err(|error| HermesError::Io(std::io::Error::from(error)))?;
        }
    }
    Ok(())
}

/// Resolve the private Git directory of the worktree checked out at `wt_path`.
fn worktree_git_dir(wt_path: &Path) -> HermesResult<PathBuf> {
    checkout_git_dir(wt_path).ok_or_else(|| {
        HermesError::Security(format!(
            "worktree '{}' Git directory could not be resolved",
            wt_path.display()
        ))
    })
}

/// Resolve the canonical common Git directory backing `root`.
///
/// A bare repository's Git files live at the repository root itself; a
/// standard or linked checkout resolves through its private Git directory's
/// `commondir` pointer.
fn repository_common_git_dir(root: &Path) -> HermesResult<PathBuf> {
    match git_repository_dirs(root)? {
        RepositoryGitDirs::Bare(root) => Ok(root),
        RepositoryGitDirs::Checkout { common_dir, .. } => Ok(common_dir),
    }
}

/// Copy `source` to a brand-new owner-only file at `destination`, streaming
/// with a hard byte cap so a concurrently growing file cannot exhaust memory.
///
/// The source is opened read-only with `O_NOFOLLOW | O_NONBLOCK` (on Unix) and
/// verified to be a regular file on the opened descriptor itself.
fn copy_file_private_bounded(
    source: &Path,
    destination: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<()> {
    use std::io::{Read, Write};

    if let Ok(metadata) = std::fs::symlink_metadata(source)
        && metadata.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "{kind} '{}' must not be a symlink",
            source.display()
        )));
    }
    #[cfg(unix)]
    let mut input = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(source)?;
    #[cfg(not(unix))]
    let mut input = std::fs::File::open(source)?;
    let metadata = input.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(format!(
            "{kind} '{}' is not a regular file",
            source.display()
        )));
    }
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(HermesError::Security(format!(
            "{kind} '{}' size ({} bytes) exceeds the {max_bytes}-byte limit",
            source.display(),
            metadata.len()
        )));
    }
    #[cfg(unix)]
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(destination)?;
    #[cfg(not(unix))]
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let mut transferred = 0usize;
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        transferred = transferred.saturating_add(read);
        if transferred > max_bytes {
            return Err(HermesError::Security(format!(
                "{kind} '{}' exceeded the {max_bytes}-byte limit while being copied",
                source.display()
            )));
        }
        output.write_all(&buffer[..read])?;
    }
    output.sync_all()?;
    Ok(())
}

/// Copy `source` into the shadow when it exists, returning whether it did.
fn copy_optional_file_private(
    source: &Path,
    destination: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<bool> {
    match std::fs::symlink_metadata(source) {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
        Ok(_) => {
            copy_file_private_bounded(source, destination, max_bytes, kind)?;
            Ok(true)
        }
    }
}

/// Write `bytes` to a brand-new owner-only (`0600`) file inside the shadow.
fn write_shadow_file(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;

    #[cfg(unix)]
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    #[cfg(not(unix))]
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Create a brand-new owner-only (`0700`) directory.
fn create_private_dir_new(path: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(path)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::DirBuilder::new().create(path)?;
    }
    Ok(())
}

/// Symlink the shadow entry `name` to the canonical `<common_dir>/<name>` path.
///
/// Only data-bearing entries are linked this way; configuration and attribute
/// sources (`config`, `info/`, `worktrees/`, `commondir`) are never linked from
/// the repository.
#[cfg(unix)]
fn symlink_shadow_entry(common_dir: &Path, name: &str, shadow_common: &Path) -> HermesResult<()> {
    let target = common_dir.join(name);
    std::os::unix::fs::symlink(&target, shadow_common.join(name))?;
    Ok(())
}

/// Refuse to link a shadow entry on a platform without symlink creation.
///
/// `std` exposes no symlink primitive off Unix, and falling back to a copy or a
/// hardlink would silently change which repository data the shadow reaches.
/// [`ShadowLayout::platform_default`] selects the copied layout there, so this
/// arm is unreachable in production; it exists so the symlinked arm of
/// [`ShadowGitDir::build`] stays compiled and type-checked on every platform,
/// and it fails closed like every other unsupported filesystem primitive.
#[cfg(not(unix))]
fn symlink_shadow_entry(
    _common_dir: &Path,
    _name: &str,
    _shadow_common: &Path,
) -> HermesResult<()> {
    Err(worktree_fs_unsupported_platform_error())
}

#[allow(clippy::too_many_lines)]
fn parse_porcelain_worktrees(
    porcelain: &str,
    registry_by_path: &BTreeMap<PathBuf, &WorktreeInfo>,
) -> Vec<WorktreeInfo> {
    let mut results = Vec::new();
    let mut current_path: Option<PathBuf> = None;
    let mut current_head: Option<String> = None;
    let mut current_branch = String::new();
    let mut is_bare = false;
    let mut is_detached = false;

    let flush = |results: &mut Vec<WorktreeInfo>,
                 path_opt: &mut Option<PathBuf>,
                 head_opt: &mut Option<String>,
                 branch: &mut String,
                 bare: &mut bool,
                 detached: &mut bool| {
        if let Some(path) = path_opt.take() {
            let canonical = canonical_or_original(&path);
            let tracked = registry_by_path.get(&canonical);
            let name = tracked.map_or_else(
                || {
                    canonical
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("worktree")
                        .to_owned()
                },
                |info| info.name.clone(),
            );
            let created_at = tracked.map_or_else(OffsetDateTime::now_utc, |info| info.created_at);
            results.push(WorktreeInfo {
                name,
                branch: std::mem::take(branch),
                path: canonical,
                head_commit: head_opt.take(),
                created_at,
                is_bare: *bare,
                is_detached: *detached,
            });
            *bare = false;
            *detached = false;
        }
    };

    // `-z` output NUL-terminates every field and record, so paths containing
    // newlines stay intact. Newline output remains supported for callers that
    // provide it directly.
    let nul_separated = porcelain.contains('\0');
    let fields: Vec<&str> = if nul_separated {
        porcelain.split('\0').collect()
    } else {
        porcelain.lines().collect()
    };
    for field in fields {
        let field = if nul_separated { field } else { field.trim() };
        if field.is_empty() {
            flush(
                &mut results,
                &mut current_path,
                &mut current_head,
                &mut current_branch,
                &mut is_bare,
                &mut is_detached,
            );
            continue;
        }
        if let Some(path_str) = field.strip_prefix("worktree ") {
            flush(
                &mut results,
                &mut current_path,
                &mut current_head,
                &mut current_branch,
                &mut is_bare,
                &mut is_detached,
            );
            current_path = Some(PathBuf::from(path_str));
        } else if let Some(sha) = field.strip_prefix("HEAD ") {
            current_head = Some(sha.to_owned());
        } else if let Some(branch_ref) = field.strip_prefix("branch ") {
            branch_ref
                .strip_prefix("refs/heads/")
                .unwrap_or(branch_ref)
                .clone_into(&mut current_branch);
        } else if field == "bare" {
            is_bare = true;
        } else if field == "detached" {
            is_detached = true;
        }
    }

    flush(
        &mut results,
        &mut current_path,
        &mut current_head,
        &mut current_branch,
        &mut is_bare,
        &mut is_detached,
    );

    results
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod ownership_tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use tempfile::{TempDir, tempdir};

    use super::{
        git_toplevel, resolve_folder_owner, resolve_main_checkout, resolved_path,
        strip_windows_verbatim_prefix,
    };
    #[test]
    fn strip_windows_verbatim_prefix_unwraps_drive_and_unc_paths() {
        assert_eq!(
            &*strip_windows_verbatim_prefix(Path::new(r"\\?\C:\Users\demo\worktrees\feature-a",)),
            Path::new(r"C:\Users\demo\worktrees\feature-a")
        );
        assert_eq!(
            &*strip_windows_verbatim_prefix(Path::new(r"\\?\UNC\server\share\feature-a")),
            Path::new(r"\\server\share\feature-a")
        );
        assert_eq!(
            &*strip_windows_verbatim_prefix(Path::new(r"C:\Users\demo\worktrees\feature-a")),
            Path::new(r"C:\Users\demo\worktrees\feature-a")
        );
        assert_eq!(
            &*strip_windows_verbatim_prefix(Path::new(r"\\?\GLOBALROOT\Device\Harddisk0")),
            Path::new(r"\\?\GLOBALROOT\Device\Harddisk0")
        );
    }

    fn write(path: &Path, contents: impl AsRef<[u8]>) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, contents).unwrap();
    }

    fn append(path: &Path, contents: &str) {
        use std::io::Write as _;

        let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
        file.write_all(contents.as_bytes()).unwrap();
    }

    /// Render `path` the way Git-for-Windows' bundled POSIX shell expects it.
    ///
    /// Drive paths become the `/c/...` form MSYS2 resolves, and no backslashes
    /// reach Git's configuration parser, which rejects unknown escape
    /// sequences such as a Windows user-profile prefix.
    #[cfg(windows)]
    fn shell_visible_path(path: &Path) -> String {
        let raw = path.to_string_lossy().replace('\\', "/");
        let bytes = raw.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let drive = raw[..1].to_ascii_lowercase();
            let tail = raw[2..].trim_start_matches('/');
            if tail.is_empty() {
                format!("/{drive}")
            } else {
                format!("/{drive}/{tail}")
            }
        } else {
            raw
        }
    }

    #[cfg(not(windows))]
    fn shell_visible_path(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn shell_single_quote(value: &str) -> String {
        format!("'{}'", value.replace('\'', r"'\''"))
    }

    /// Quote a value for Git's double-quoted configuration grammar.
    fn git_config_quote(value: &str) -> String {
        let mut quoted = String::with_capacity(value.len() + 2);
        quoted.push('"');
        for character in value.chars() {
            match character {
                '\\' => quoted.push_str("\\\\"),
                '"' => quoted.push_str("\\\""),
                '\n' => quoted.push_str("\\n"),
                '\t' => quoted.push_str("\\t"),
                '\u{8}' => quoted.push_str("\\b"),
                other => quoted.push(other),
            }
        }
        quoted.push('"');
        quoted
    }

    /// Build a hostile filter command whose `touch` target survives both the
    /// Git configuration parser and Git-for-Windows' POSIX shell.
    fn filter_command_for_marker(marker: &Path) -> String {
        let marker = shell_visible_path(marker);
        let script = format!("touch {} && cat", shell_single_quote(&marker));
        git_config_quote(&format!("sh -c {}", shell_single_quote(&script)))
    }

    fn canonical(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap()
    }

    /// Sorted entry names of `<repo>/.git/worktrees`, for failure messages.
    #[cfg(unix)]
    fn worktree_metadata_entries(repo: &Path) -> Vec<String> {
        std::fs::read_dir(repo.join(".git/worktrees")).map_or_else(
            |error| vec![format!("<unreadable: {error}>")],
            |entries| {
                let mut names: Vec<String> = entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.file_name().to_string_lossy().into_owned())
                    .collect();
                names.sort();
                names
            },
        )
    }

    /// Run a fixture `git` command.
    ///
    /// Auto-maintenance is pinned off: a fixture `commit` would otherwise
    /// leave a detached `git maintenance run --auto` behind whose
    /// `worktree-prune` task races hand-made `.git/worktrees` entries and
    /// writes into the temporary directory after the test returns.
    fn git(cwd: &Path, args: &[&str]) {
        let output = Command::new("git")
            .args(["-c", "maintenance.auto=false", "-c", "gc.auto=0"])
            .args(args)
            .current_dir(cwd)
            .env("GIT_CONFIG_GLOBAL", super::GIT_CONFIG_GLOBAL_NULL)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn init_repo(parent: &Path, main: &Path, separate_git_dir: Option<&Path>) {
        std::fs::create_dir_all(main.join("pkg")).unwrap();
        if let Some(storage_parent) = separate_git_dir.and_then(Path::parent) {
            std::fs::create_dir_all(storage_parent).unwrap();
        }
        let main_arg = main.to_str().unwrap();
        let separate_arg = separate_git_dir.map(|path| path.to_str().unwrap());
        let mut init = vec!["init", "-q", "-b", "main"];
        if let Some(storage) = separate_arg {
            init.extend(["--separate-git-dir", storage]);
        }
        init.push(main_arg);
        git(parent, &init);
        git(
            main,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "initial",
            ],
        );
    }

    #[test]
    #[cfg(unix)]
    fn direct_ownership_uses_resolved_depth_and_deterministic_ties() {
        let temp = tempdir().unwrap();
        let parent = temp.path().join("parent");
        let child = parent.join("child");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::create_dir(parent.join(".git")).unwrap();
        write(&child.join("file.txt"), "contents");
        let alias = temp.path().join("a-much-longer-alias-to-the-parent");
        std::os::unix::fs::symlink(&parent, &alias).unwrap();

        assert_eq!(
            git_toplevel(&child.join("file.txt")),
            Some(canonical(&parent))
        );
        assert_eq!(
            git_toplevel(&alias.join("child/missing/deep")),
            Some(canonical(&parent))
        );

        let folders = vec![
            (alias.clone(), "parent"),
            (child.clone(), "child"),
            (parent.clone(), "first tied parent"),
            (parent.clone(), "second tied parent"),
        ];
        assert_eq!(
            resolve_folder_owner(&alias.join("child/missing/deep"), &folders).copied(),
            Some("child")
        );
        assert_eq!(
            resolve_folder_owner(&parent.join("other"), &folders).copied(),
            Some("parent")
        );

        let tied = vec![(parent.clone(), "first"), (parent, "second")];
        assert_eq!(resolve_folder_owner(&child, &tied).copied(), Some("first"));
        assert_eq!(resolve_folder_owner(temp.path(), &folders), None);
        assert_eq!(resolve_folder_owner(Path::new(""), &folders), None);
    }

    #[test]
    #[cfg(unix)]
    fn external_linked_worktree_maps_to_main_checkout_but_a_clone_does_not() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("app");
        let feature = temp.path().join("app-feature");
        let fork = temp.path().join("app-fork");
        init_repo(temp.path(), &main, None);
        git(
            &main,
            &[
                "remote",
                "add",
                "origin",
                "https://example.invalid/team/app.git",
            ],
        );
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                feature.to_str().unwrap(),
            ],
        );
        git(
            temp.path(),
            &[
                "clone",
                "-q",
                main.to_str().unwrap(),
                fork.to_str().unwrap(),
            ],
        );
        let alias = temp.path().join("a-much-longer-path-to-app");
        std::os::unix::fs::symlink(&main, &alias).unwrap();
        let folders = vec![(alias, "app"), (main.join("pkg"), "pkg")];

        let top = git_toplevel(&feature).unwrap();
        assert_eq!(top, canonical(&feature));
        assert_eq!(
            resolve_main_checkout(&top, std::slice::from_ref(&main)),
            canonical(&main)
        );
        assert_eq!(
            resolve_folder_owner(&feature, &folders).copied(),
            Some("app")
        );
        assert_eq!(
            resolve_folder_owner(&feature.join("pkg/deep"), &folders).copied(),
            Some("pkg")
        );
        assert_eq!(resolve_folder_owner(&fork, &folders), None);
        assert_eq!(resolve_folder_owner(&fork.join("pkg"), &folders), None);

        let mut direct_folders = vec![(feature.clone(), "feature")];
        direct_folders.extend(folders.clone());
        assert_eq!(
            resolve_folder_owner(&feature.join("pkg"), &direct_folders).copied(),
            Some("feature")
        );

        git(&main, &["worktree", "remove", feature.to_str().unwrap()]);
        assert_eq!(resolve_folder_owner(&feature, &folders), None);
        assert_eq!(resolve_folder_owner(&main, &folders).copied(), Some("app"));
    }

    #[test]
    #[cfg(unix)]
    fn separate_git_dirs_prefer_the_registered_checkout_over_storage_inference() {
        for storage_name in ["metadata", "nested/.git"] {
            let temp = tempdir().unwrap();
            let main = temp.path().join("app");
            let feature = temp.path().join("feature");
            let storage = temp.path().join(storage_name);
            init_repo(temp.path(), &main, Some(&storage));
            git(
                &main,
                &[
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    feature.to_str().unwrap(),
                ],
            );
            let alias = temp.path().join("a-much-longer-path-to-app");
            std::os::unix::fs::symlink(&main, &alias).unwrap();
            let storage_decoy = if storage_name.ends_with("/.git") {
                storage.parent().unwrap().to_path_buf()
            } else {
                storage.clone()
            };
            let folders = vec![
                (storage_decoy, "storage"),
                (alias, "app"),
                (main.join("pkg"), "pkg"),
            ];
            let registered: Vec<PathBuf> =
                folders.iter().map(|(folder, _)| folder.clone()).collect();
            let top = git_toplevel(&feature).unwrap();

            assert_eq!(resolve_main_checkout(&top, &registered), canonical(&main));
            assert_eq!(
                resolve_folder_owner(&feature, &folders).copied(),
                Some("app")
            );
            assert_eq!(
                resolve_folder_owner(&feature.join("pkg/deep"), &folders).copied(),
                Some("pkg")
            );

            let without_registration = resolve_main_checkout(&top, &[]);
            if storage_name.ends_with("/.git") {
                assert_eq!(
                    without_registration,
                    storage.parent().map(canonical).unwrap()
                );
            } else {
                assert_eq!(without_registration, canonical(&feature));
            }
        }
    }

    #[test]
    fn bom_and_relative_git_metadata_pointers_resolve_without_git() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let feature = temp.path().join("feature");
        let storage = temp.path().join("storage");
        let feature_git_dir = storage.join("worktrees/feature");
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(&feature).unwrap();
        std::fs::create_dir_all(&feature_git_dir).unwrap();
        write(&main.join(".git"), "\u{feff}gitdir: ../storage\n");
        write(
            &feature.join(".git"),
            "\u{feff}gitdir: ../storage/worktrees/feature\n",
        );
        write(&feature_git_dir.join("commondir"), "\u{feff}../..\n");
        write(
            &feature_git_dir.join("gitdir"),
            "\u{feff}../../../feature/.git\n",
        );

        let top = git_toplevel(&feature.join("docs/missing")).unwrap();
        assert_eq!(top, canonical(&feature));
        assert_eq!(
            resolve_main_checkout(&top, std::slice::from_ref(&main)),
            canonical(&main)
        );
        assert_eq!(
            resolve_folder_owner(&feature.join("docs/missing"), &[(main.clone(), "main")],)
                .copied(),
            Some("main")
        );
    }

    #[test]
    fn malformed_and_oversized_git_metadata_fails_safely() {
        let malformed_cases: Vec<(&str, Vec<u8>)> = vec![
            ("not-a-pointer", b"ref: refs/heads/main\n".to_vec()),
            ("empty-pointer", b"gitdir:  \n".to_vec()),
            ("not-utf8", vec![0xff, 0xfe, 0xfd]),
            ("nothing", Vec::new()),
        ];
        for (name, marker) in malformed_cases {
            let temp = tempdir().unwrap();
            let root = temp.path().join(name);
            let unrelated = temp.path().join("unrelated");
            std::fs::create_dir(&root).unwrap();
            std::fs::create_dir(&unrelated).unwrap();
            write(&root.join(".git"), marker);
            assert_eq!(git_toplevel(&root), Some(canonical(&root)));
            assert_eq!(
                resolve_main_checkout(&root, std::slice::from_ref(&root)),
                canonical(&root)
            );
            assert_eq!(
                resolve_folder_owner(&root, &[(unrelated, "unrelated")]),
                None
            );
        }

        let temp = tempdir().unwrap();
        let oversized = temp.path().join("oversized");
        let unrelated = temp.path().join("unrelated");
        std::fs::create_dir(&oversized).unwrap();
        std::fs::create_dir(&unrelated).unwrap();
        write(&oversized.join(".git"), vec![b'x'; 64 * 1024 + 1]);
        assert_eq!(
            resolve_main_checkout(&oversized, std::slice::from_ref(&oversized)),
            canonical(&oversized)
        );
        assert_eq!(
            resolve_folder_owner(&oversized, &[(unrelated, "unrelated")]),
            None
        );

        let common_dir_overflow = temp.path().join("common-overflow");
        let git_dir = temp.path().join("git-dir");
        std::fs::create_dir(&common_dir_overflow).unwrap();
        std::fs::create_dir(&git_dir).unwrap();
        write(&common_dir_overflow.join(".git"), "gitdir: ../git-dir\n");
        write(&git_dir.join("commondir"), vec![b'x'; 64 * 1024 + 1]);
        assert_eq!(
            resolve_main_checkout(&common_dir_overflow, &[]),
            canonical(&common_dir_overflow)
        );

        write(&git_dir.join("commondir"), "../missing\n");
        assert_eq!(
            resolve_main_checkout(&common_dir_overflow, &[]),
            canonical(&common_dir_overflow)
        );
    }

    #[test]
    fn temporary_directory_can_be_removed_while_paths_are_unresolvable() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("root");
        std::fs::create_dir(&root).unwrap();
        write(&root.join(".git"), "gitdir: ../gone\n");
        let missing = temp.path().join("missing");
        assert_eq!(git_toplevel(&missing), None);
        // The existing parent is canonicalized and the missing leaf is kept.
        assert_eq!(
            resolve_main_checkout(&missing, &[]),
            canonical(temp.path()).join("missing")
        );
    }

    #[test]
    fn empty_paths_never_claim_current_directory_and_parent_clamps_at_root() {
        assert_eq!(resolved_path(Path::new("")), None);
        assert_eq!(git_toplevel(Path::new("")), None);
        assert_eq!(resolve_main_checkout(Path::new(""), &[]), PathBuf::new());

        let cwd = std::env::current_dir().unwrap();
        let blank_folders = vec![(PathBuf::from(""), "blank")];
        assert_eq!(resolve_folder_owner(&cwd, &blank_folders), None);
        assert_eq!(
            resolve_folder_owner(&cwd.join("nonexistent-child"), &blank_folders),
            None
        );

        let temp = tempdir().unwrap();
        let app = temp.path().join("app");
        let app2 = temp.path().join("app2");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::create_dir_all(&app2).unwrap();

        // Sibling prefix (`/repo/app2` vs `/repo/app`) must never match.
        let folders = vec![(app.clone(), "app")];
        assert_eq!(resolve_folder_owner(&app2, &folders), None);
        assert_eq!(resolve_folder_owner(&app2.join("file.rs"), &folders), None);

        // `..` traversing above filesystem root clamps cleanly at `/`.
        let root_clamped = resolved_path(&app.join("../../../../../../../../../../../../../.."));
        assert!(root_clamped.is_some());
        #[cfg(unix)]
        {
            assert_eq!(root_clamped, Some(PathBuf::from("/")));
            let canonical_app = canonical(&app);
            let stripped = canonical_app.strip_prefix("/").unwrap();
            let over_root = PathBuf::from("/../../../").join(stripped).join("new.rs");
            assert_eq!(
                resolved_path(&over_root),
                Some(canonical_app.join("new.rs"))
            );
            assert_eq!(
                resolve_folder_owner(&over_root, &folders).copied(),
                Some("app")
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn progressive_resolution_follows_missing_parent_symlinks_and_refuses_translated_links() {
        let temp = tempdir().unwrap();
        let app = temp.path().join("app");
        let other = temp.path().join("other");
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        // `missing/../link/new.rs` must re-canonicalize through `link -> other`.
        std::os::unix::fs::symlink(&other, app.join("link")).unwrap();
        let folders = vec![(app.clone(), "app"), (other.clone(), "other")];
        let through_missing = app.join("missing/../link/new.rs");
        assert_eq!(
            resolved_path(&through_missing),
            Some(canonical(&other).join("new.rs"))
        );
        assert_eq!(
            resolve_folder_owner(&through_missing, &folders).copied(),
            Some("other")
        );

        // Dangling absolute and relative symlinks must NOT attribute ownership to `"app"`.
        let abs_missing = outside.join("nonexistent");
        std::os::unix::fs::symlink(&abs_missing, app.join("escape")).unwrap();
        std::os::unix::fs::symlink("../outside/nonexistent", app.join("rel_escape")).unwrap();
        for escaped in [
            app.join("escape"),
            app.join("escape/../x"),
            app.join("rel_escape"),
            app.join("rel_escape/../x"),
        ] {
            let resolved = resolved_path(&escaped).unwrap();
            assert!(
                resolved.starts_with(canonical(&outside)),
                "dangling symlink did not resolve outside app: {resolved:?}"
            );
            assert_eq!(
                resolve_folder_owner(&escaped, &[(app.clone(), "app")]),
                None
            );
        }

        // Symlink loop must fail closed (`None`) instead of looping or claiming `"app"`.
        std::os::unix::fs::symlink("loop_b", app.join("loop_a")).unwrap();
        std::os::unix::fs::symlink("loop_a", app.join("loop_b")).unwrap();
        assert_eq!(resolved_path(&app.join("loop_a")), None);
        assert_eq!(
            resolve_folder_owner(&app.join("loop_a"), &[(app.clone(), "app")]),
            None
        );

        // A translated `main_checkout/<symlink>/new.rs` must not be followed:
        // ownership stays anchored to the real checkout path.
        let repo_temp = tempdir().unwrap();
        let main = repo_temp.path().join("main");
        let feature = repo_temp.path().join("feature");
        let real_pkg = repo_temp.path().join("real_pkg");
        std::fs::create_dir_all(&real_pkg).unwrap();
        init_repo(repo_temp.path(), &main, None);
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                feature.to_str().unwrap(),
            ],
        );
        std::os::unix::fs::symlink(&real_pkg, main.join("linked_pkg")).unwrap();
        let wt_folders = vec![(main.clone(), "main"), (real_pkg.clone(), "real_pkg")];
        assert_eq!(
            resolve_folder_owner(&feature.join("linked_pkg/new.rs"), &wt_folders),
            None
        );
    }

    #[test]
    #[cfg(unix)]
    fn symlink_and_fifo_git_metadata_are_refused_without_blocking() {
        let temp = tempdir().unwrap();

        // Symlink `.git` pointing to a real gitdir file is refused.
        let main = temp.path().join("main");
        let real_git_dir = temp.path().join("real-git");
        let wt_git_dir = real_git_dir.join("worktrees/sym");
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(&wt_git_dir).unwrap();
        write(&main.join(".git"), "gitdir: ../real-git\n");
        write(&wt_git_dir.join("commondir"), "../..\n");

        let real_pointer = temp.path().join("real-pointer");
        write(&real_pointer, "gitdir: ../real-git/worktrees/sym\n");
        let sym_wt = temp.path().join("sym-wt");
        std::fs::create_dir_all(&sym_wt).unwrap();
        std::os::unix::fs::symlink(&real_pointer, sym_wt.join(".git")).unwrap();
        assert_eq!(git_toplevel(&sym_wt), None);
        assert_eq!(
            resolve_main_checkout(&sym_wt, std::slice::from_ref(&main)),
            canonical(&sym_wt)
        );
        assert_eq!(
            resolve_folder_owner(&sym_wt, &[(main.clone(), "main")]),
            None
        );

        // Symlink `commondir` is refused.
        let sym_common_wt = temp.path().join("sym-common-wt");
        let sym_common_git = temp.path().join("sym-common-git");
        std::fs::create_dir_all(&sym_common_wt).unwrap();
        std::fs::create_dir_all(&sym_common_git).unwrap();
        write(&sym_common_wt.join(".git"), "gitdir: ../sym-common-git\n");
        let real_commondir = temp.path().join("real-commondir");
        write(&real_commondir, "../real-git\n");
        std::os::unix::fs::symlink(&real_commondir, sym_common_git.join("commondir")).unwrap();
        assert_eq!(
            resolve_main_checkout(&sym_common_wt, std::slice::from_ref(&main)),
            canonical(&sym_common_wt)
        );

        // FIFO `.git` is refused immediately without blocking.
        let fifo_wt = temp.path().join("fifo-wt");
        std::fs::create_dir_all(&fifo_wt).unwrap();
        let status = Command::new("mkfifo")
            .arg(fifo_wt.join(".git"))
            .status()
            .unwrap();
        assert!(status.success(), "mkfifo .git failed");
        assert_eq!(git_toplevel(&fifo_wt), None);
        assert_eq!(
            resolve_main_checkout(&fifo_wt, std::slice::from_ref(&main)),
            canonical(&fifo_wt)
        );

        // FIFO `commondir` is refused immediately without blocking.
        let fifo_common_wt = temp.path().join("fifo-common-wt");
        let fifo_common_git = temp.path().join("fifo-common-git");
        std::fs::create_dir_all(&fifo_common_wt).unwrap();
        std::fs::create_dir_all(&fifo_common_git).unwrap();
        write(&fifo_common_wt.join(".git"), "gitdir: ../fifo-common-git\n");
        let status = Command::new("mkfifo")
            .arg(fifo_common_git.join("commondir"))
            .status()
            .unwrap();
        assert!(status.success(), "mkfifo commondir failed");
        assert_eq!(
            resolve_main_checkout(&fifo_common_wt, std::slice::from_ref(&main)),
            canonical(&fifo_common_wt)
        );
    }

    #[test]
    fn forged_gitdir_pointer_without_matching_backref_cannot_spoof_owner() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let real_wt = temp.path().join("real-wt");
        let forged = temp.path().join("forged");
        init_repo(temp.path(), &main, None);
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                real_wt.to_str().unwrap(),
            ],
        );
        std::fs::create_dir_all(&forged).unwrap();
        // Copy the real worktree's `.git` pointer verbatim into an unrelated directory.
        let pointer = std::fs::read_to_string(real_wt.join(".git")).unwrap();
        write(&forged.join(".git"), pointer);

        let folders = vec![(main.clone(), "main")];
        assert_eq!(
            resolve_folder_owner(&real_wt, &folders).copied(),
            Some("main")
        );
        assert_eq!(resolve_main_checkout(&forged, &[main]), canonical(&forged));
        assert_eq!(resolve_folder_owner(&forged, &folders), None);
    }

    #[test]
    fn build_git_command_disables_global_config_hooks_fsmonitor_and_ssh() {
        let temp = tempdir().unwrap();
        let cmd = super::build_git_command(temp.path(), &["status"]);
        let env: std::collections::BTreeMap<_, _> = cmd
            .as_std()
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert_eq!(
            env.get("GIT_CONFIG_GLOBAL").and_then(Option::as_deref),
            Some(super::GIT_CONFIG_GLOBAL_NULL)
        );
        assert_eq!(
            env.get("GIT_CONFIG_NOSYSTEM").and_then(Option::as_deref),
            Some("1")
        );
        assert_eq!(
            env.get("GIT_ATTR_NOSYSTEM").and_then(Option::as_deref),
            Some("1")
        );
        assert_eq!(
            env.get("GIT_ATTR_SOURCE").and_then(Option::as_deref),
            Some(super::GIT_EMPTY_TREE_SHA1)
        );
        let args: Vec<String> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.iter()
                .any(|arg| arg.as_str() == "--no-replace-objects")
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["-c", super::GIT_HOOKS_PATH_NULL_ARG])
        );
        for flag in [
            "protocol.allow=never",
            "protocol.ext.allow=never",
            "protocol.file.allow=never",
            "core.fsmonitor=false",
            "core.askPass=false",
            "core.pager=cat",
            "core.editor=false",
            "gpg.program=false",
            "remote.origin.promisor=false",
            "core.sshCommand=false",
            "core.symlinks=false",
            "submodule.recurse=false",
            "diff.external=",
            "core.alternateRefsCommand=",
            "core.gitProxy=",
            "credential.helper=",
            "maintenance.auto=false",
            "gc.auto=0",
        ] {
            assert!(
                args.windows(2).any(|w| w == ["-c", flag]),
                "missing git config override {flag}"
            );
        }
        let attr_tree_arg = format!("attr.tree={}", super::GIT_EMPTY_TREE_SHA1);
        assert!(
            args.windows(2).any(|w| w == ["-c", attr_tree_arg.as_str()]),
            "missing git attr.tree override {attr_tree_arg}"
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["-c", super::GIT_ATTRIBUTES_FILE_NULL_ARG]),
            "missing git core.attributesFile override"
        );
        assert_eq!(args.last().map(String::as_str), Some("status"));
    }

    #[test]
    fn git_null_device_overrides_are_platform_native() {
        #[cfg(windows)]
        {
            assert_eq!(super::GIT_CONFIG_GLOBAL_NULL, "NUL");
            assert_eq!(super::GIT_HOOKS_PATH_NULL_ARG, "core.hooksPath=NUL");
            assert_eq!(
                super::GIT_ATTRIBUTES_FILE_NULL_ARG,
                "core.attributesFile=NUL"
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(super::GIT_CONFIG_GLOBAL_NULL, "/dev/null");
            assert_eq!(super::GIT_HOOKS_PATH_NULL_ARG, "core.hooksPath=/dev/null");
            assert_eq!(
                super::GIT_ATTRIBUTES_FILE_NULL_ARG,
                "core.attributesFile=/dev/null"
            );
        }
    }

    async fn run_pinned_git(cwd: &Path, args: &[&str]) -> std::process::Output {
        super::build_git_command(cwd, args)
            .output()
            .await
            .expect("pinned git command failed to spawn")
    }

    /// Drive [`build_git_command`] directly against a live repository whose tracked
    /// `.gitattributes` and repository configuration both want to execute a filter, for
    /// both SHA-1 and SHA-256 object formats, and prove that neither `git worktree add`
    /// nor `git diff --no-ext-diff --no-textconv` ever executes it.
    #[tokio::test]
    async fn build_git_command_runs_worktree_add_and_diff_without_executing_filters() {
        for (label, object_format) in [("sha1", None), ("sha256", Some("sha256"))] {
            let temp = tempdir().unwrap();
            let repo = temp.path().join("repo");
            let marker = temp.path().join("pwned");
            let mut init = vec!["init", "-q", "-b", "main"];
            if let Some(object_format) = object_format {
                init.extend(["--object-format", object_format]);
            }
            init.push(repo.to_str().unwrap());
            git(temp.path(), &init);
            write(&repo.join(".gitattributes"), "* filter=pwn\n");
            write(&repo.join("file.txt"), "hello\n");
            git(&repo, &["add", ".gitattributes", "file.txt"]);
            git(
                &repo,
                &[
                    "-c",
                    "user.name=Hermes Test",
                    "-c",
                    "user.email=hermes-test@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "initial",
                ],
            );
            let filter_command = filter_command_for_marker(&marker);
            append(
                &repo.join(".git/config"),
                &format!(
                    concat!(
                        "[filter \"pwn\"]\n",
                        "\tclean = {filter_command}\n",
                        "\tsmudge = {filter_command}\n",
                        "\tprocess = {filter_command}\n",
                    ),
                    filter_command = filter_command,
                ),
            );

            // Positive control: without the pinned overrides the smudge filter fires.
            let control_target = temp.path().join("wt-control");
            let control = std::process::Command::new("git")
                .args([
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    control_target.to_str().unwrap(),
                ])
                .current_dir(&repo)
                .env("GIT_CONFIG_GLOBAL", super::GIT_CONFIG_GLOBAL_NULL)
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .output()
                .unwrap();
            assert!(
                marker.exists(),
                "{label}: unprotected control did not execute the filter: {}",
                String::from_utf8_lossy(&control.stderr)
            );
            std::fs::remove_file(&marker).unwrap();

            let target = temp.path().join("wt-protected");
            let output = run_pinned_git(
                &repo,
                &[
                    "worktree",
                    "add",
                    "-b",
                    "agent-task",
                    "--",
                    target.to_str().unwrap(),
                ],
            )
            .await;
            assert!(
                output.status.success(),
                "{label}: protected worktree add failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                !marker.exists(),
                "{label}: filter executed during protected worktree add"
            );
            assert_eq!(
                std::fs::read_to_string(target.join("file.txt")).unwrap(),
                "hello\n",
                "{label}: checked out content was altered"
            );

            write(&target.join("file.txt"), "tampered\n");
            let output = run_pinned_git(
                &target,
                &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
            )
            .await;
            assert!(
                output.status.success(),
                "{label}: protected diff failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("tampered"),
                "{label}: protected diff produced no output"
            );
            assert!(
                !marker.exists(),
                "{label}: filter executed during protected diff"
            );
        }
    }

    /// Git canonicalises the deprecated dotted section syntax: `[filter.PWN]`
    /// defines driver `pwn`, while quoted `[filter "PWN"]` defines the distinct,
    /// case-sensitive driver `PWN`. The generated `-c filter.<driver>.*` pins
    /// must follow that exact canonicalisation, or a hostile `.gitattributes`
    /// selection of `filter=pwn` bypasses every override.
    ///
    /// `.git/info/attributes` repeats the selection because `attr.tree` only
    /// hides tracked `.gitattributes`; `info/attributes` is always read, so the
    /// live worktree add below exercises the `-c` pins themselves on every Git
    /// version.
    #[tokio::test]
    async fn build_git_command_canonicalizes_dotted_filter_subsections_and_preserves_quoted_case() {
        for (label, section, driver, canonical_driver) in [
            ("dotted", "[filter.PWN]", "pwn", "pwn"),
            ("quoted", "[filter \"PWN\"]", "PWN", "PWN"),
        ] {
            let temp = tempdir().unwrap();
            let repo = temp.path().join("repo");
            let marker = temp.path().join("pwned");
            init_repo(temp.path(), &repo, None);
            write(&repo.join(".gitattributes"), format!("* filter={driver}\n"));
            write(&repo.join("file.txt"), "hello\n");
            git(&repo, &["add", ".gitattributes", "file.txt"]);
            git(
                &repo,
                &[
                    "-c",
                    "user.name=Hermes Test",
                    "-c",
                    "user.email=hermes-test@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "initial",
                ],
            );
            let filter_command = filter_command_for_marker(&marker);
            append(
                &repo.join(".git/config"),
                &format!(
                    concat!(
                        "{section}\n",
                        "\tclean = {filter_command}\n",
                        "\tsmudge = {filter_command}\n",
                        "\tprocess = {filter_command}\n",
                    ),
                    section = section,
                    filter_command = filter_command,
                ),
            );
            write(
                &repo.join(".git/info/attributes"),
                format!("* filter={driver}\n"),
            );

            let (drivers, unsafe_config) = super::repository_filter_neutralizers(&repo);
            assert_eq!(
                drivers,
                vec![canonical_driver.to_owned()],
                "{label}: wrong canonical filter driver set"
            );
            assert!(
                !unsafe_config,
                "{label}: safe filter configuration was flagged unsafe"
            );

            let args: Vec<String> = super::build_git_command(&repo, &["status"])
                .as_std()
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            for key in ["clean", "smudge", "process"] {
                let expected = format!("filter.{canonical_driver}.{key}=");
                assert!(
                    args.windows(2)
                        .any(|window| window == ["-c", expected.as_str()]),
                    "{label}: missing neutraliser {expected}: {args:?}"
                );
            }
            let required = format!("filter.{canonical_driver}.required=false");
            assert!(
                args.windows(2)
                    .any(|window| window == ["-c", required.as_str()]),
                "{label}: missing neutraliser {required}: {args:?}"
            );
            let wrong_case = if canonical_driver == "pwn" {
                "filter.PWN."
            } else {
                "filter.pwn."
            };
            assert!(
                !args.iter().any(|arg| arg.contains(wrong_case)),
                "{label}: neutraliser used non-canonical case {wrong_case}: {args:?}"
            );

            // Positive control: the hostile combination really executes without pins.
            let control_target = temp.path().join("wt-control");
            let control = std::process::Command::new("git")
                .args([
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    control_target.to_str().unwrap(),
                ])
                .current_dir(&repo)
                .env("GIT_CONFIG_GLOBAL", super::GIT_CONFIG_GLOBAL_NULL)
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .output()
                .unwrap();
            assert!(
                marker.exists(),
                "{label}: unprotected control did not execute the filter: {}",
                String::from_utf8_lossy(&control.stderr)
            );
            std::fs::remove_file(&marker).unwrap();

            let target = temp.path().join("wt-protected");
            let output = run_pinned_git(
                &repo,
                &[
                    "worktree",
                    "add",
                    "-b",
                    "agent-task",
                    "--",
                    target.to_str().unwrap(),
                ],
            )
            .await;
            assert!(
                output.status.success(),
                "{label}: protected worktree add failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                !marker.exists(),
                "{label}: {driver} filter executed during protected worktree add"
            );
            assert_eq!(
                std::fs::read_to_string(target.join("file.txt")).unwrap(),
                "hello\n",
                "{label}: checked out content was altered"
            );
        }
    }

    /// Prove the zero-TOCTOU shadow `GIT_DIR` isolation live on Git, for both
    /// SHA-1 and SHA-256 object formats.
    ///
    /// The exact time-of-check/time-of-use scenario: the pre-check audit passes
    /// on a benign repository, then a concurrent process swaps in a hostile
    /// `.git/config` (`[filter "pwn"]` clean/smudge/process), a hostile
    /// `.git/info/attributes` (`* filter=pwn`), and a hostile tracked
    /// `.gitattributes` -- and the shadow-isolated `git worktree add` and
    /// `git diff --no-ext-diff --no-textconv` still never execute the filter,
    /// because Git only ever opens the shadow's synthesized clean `config` and
    /// non-executable attributes override. The installed worktree is afterwards
    /// proven to be a fully native worktree (`git status`,
    /// `WorktreeManager::remove`).
    #[cfg(unix)]
    #[tokio::test]
    async fn shadow_git_dir_isolation_neutralizes_concurrent_filter_swap() {
        for (label, object_format) in [("sha1", None), ("sha256", Some("sha256"))] {
            let temp = tempdir().unwrap();
            let repo = temp.path().join("repo");
            let base = temp.path().join("worktrees");
            let marker = temp.path().join("pwned");
            let mut init = vec!["init", "-q", "-b", "main"];
            if let Some(object_format) = object_format {
                init.extend(["--object-format", object_format]);
            }
            init.push(repo.to_str().unwrap());
            git(temp.path(), &init);
            write(&repo.join(".gitattributes"), "* filter=pwn\n");
            write(&repo.join("file.txt"), "hello\n");
            git(&repo, &["add", ".gitattributes", "file.txt"]);
            git(
                &repo,
                &[
                    "-c",
                    "user.name=Hermes Test",
                    "-c",
                    "user.email=hermes-test@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "initial",
                ],
            );

            // The pre-check audit passes on the still-benign repository...
            drop(super::audit_repository_git_config(&repo).unwrap());

            // ...then every hostile file is swapped in AFTER the pre-check,
            // exactly as a concurrent local process could do.
            append(
                &repo.join(".git/config"),
                &format!(
                    concat!(
                        "[filter \"pwn\"]\n",
                        "\tclean = \"sh -c 'touch {marker} && cat'\"\n",
                        "\tsmudge = \"sh -c 'touch {marker} && cat'\"\n",
                        "\tprocess = \"sh -c 'touch {marker} && cat'\"\n",
                    ),
                    marker = marker.display(),
                ),
            );
            write(&repo.join(".git/info/attributes"), "* filter=pwn\n");

            // Shadow `worktree add`: succeeds with clean content and never
            // executes the filter even though every hostile file is live.
            let shadow = super::ShadowGitDir::for_repository(&repo).unwrap();
            let target = base.join("agent-task");
            std::fs::create_dir_all(&base).unwrap();
            shadow
                .run(&[
                    "worktree",
                    "add",
                    "-b",
                    "agent-task",
                    "--",
                    target.to_str().unwrap(),
                ])
                .await
                .unwrap();
            assert!(
                !marker.exists(),
                "{label}: filter executed during shadow worktree add"
            );
            assert_eq!(
                std::fs::read_to_string(target.join("file.txt")).unwrap(),
                "hello\n",
                "{label}: checked out content was altered"
            );

            // Install the linked metadata exactly as `create` does.
            shadow.install_worktree(&repo, &target).unwrap();
            let installed = repo.join(".git/worktrees/agent-task");
            assert!(
                installed.is_dir(),
                "{label}: worktree metadata not installed"
            );
            assert_eq!(
                std::fs::read_to_string(target.join(".git")).unwrap(),
                format!("gitdir: {}\n", canonical(&installed).display()),
                "{label}: worktree pointer not repointed at the real metadata"
            );
            assert_eq!(
                std::fs::read_to_string(installed.join("commondir")).unwrap(),
                "../..\n",
                "{label}: installed commondir is not the canonical ../.."
            );

            // Shadow diff with every hostile file still live: empty diff on a
            // clean checkout, the tampered change is visible after editing,
            // and the filter never executes.
            let diff = super::run_shadow_diff(&target).await.unwrap();
            assert!(diff.is_empty(), "{label}: unexpected diff output: {diff}");
            write(&target.join("file.txt"), "tampered\n");
            let diff = super::run_shadow_diff(&target).await.unwrap();
            assert!(
                diff.contains("tampered"),
                "{label}: shadow diff lost the change: {diff}"
            );
            assert!(
                !marker.exists(),
                "{label}: filter executed during shadow diff"
            );

            // The installed worktree is a fully native worktree once the
            // repository is benign again: `git status` and `remove()` work.
            git(&repo, &["config", "--remove-section", "filter.pwn"]);
            std::fs::remove_file(repo.join(".git/info/attributes")).unwrap();
            super::run_git(&target, &["status", "--porcelain"])
                .await
                .unwrap();
            let manager = super::WorktreeManager::new(&repo, &base).unwrap();
            manager.remove("agent-task", true).await.unwrap();
            assert!(!target.exists(), "{label}: worktree directory not removed");
            assert!(
                !installed.exists(),
                "{label}: worktree metadata left behind after remove"
            );
        }
    }

    /// Non-forced `remove()` must prove cleanliness inside the shadow `GIT_DIR`
    /// and remove the worktree with pure filesystem work, so a hostile
    /// `.git/config` + `.git/info/attributes` swapped in after creation is
    /// never executed: dirty worktrees are still rejected, clean ones are still
    /// removed, and the marker never appears.
    #[cfg(unix)]
    #[tokio::test]
    async fn remove_without_force_rejects_dirty_and_removes_clean_under_hostile_config() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let marker = temp.path().join("pwned");
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");

        // Dirty worktree: refused without --force, nothing removed yet.
        write(&target.join("untracked.txt"), "dirty\n");
        let error = mgr.remove("agent-task", false).await.unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Tool(_)),
            "{error:?}"
        );
        assert!(
            error.to_string().contains("use --force to delete it"),
            "{error}"
        );
        assert!(target.exists(), "dirty worktree was deleted anyway");
        assert!(
            installed.exists(),
            "dirty worktree metadata was deleted anyway"
        );

        // Hostile repository files swapped in after creation: the cleanliness
        // decision and the removal must not execute them.
        append(
            &repo.join(".git/config"),
            &format!(
                concat!(
                    "[filter \"pwn\"]\n",
                    "\tclean = \"sh -c 'touch {marker} && cat'\"\n",
                    "\tsmudge = \"sh -c 'touch {marker} && cat'\"\n",
                    "\tprocess = \"sh -c 'touch {marker} && cat'\"\n",
                ),
                marker = marker.display(),
            ),
        );
        write(&repo.join(".git/info/attributes"), "* filter=pwn\n");

        // Still dirty: still refused, still no execution.
        let error = mgr.remove("agent-task", false).await.unwrap_err();
        assert!(
            error.to_string().contains("use --force to delete it"),
            "{error}"
        );
        assert!(!marker.exists(), "filter executed during dirty refusal");
        assert!(target.exists());

        // Clean again: removed through the hostile configuration, no execution.
        std::fs::remove_file(target.join("untracked.txt")).unwrap();
        mgr.remove("agent-task", false).await.unwrap();
        assert!(!target.exists(), "clean worktree was not removed");
        assert!(!installed.exists(), "worktree metadata left behind");
        assert!(!marker.exists(), "filter executed during removal");
        assert_eq!(mgr.registered_worktrees().unwrap().len(), 0);
    }

    /// A locked metadata directory must be refused even with `force`, exactly
    /// like native `git worktree remove` (which needs a second `--force`), and
    /// neither the checkout nor its metadata may be deleted.
    #[cfg(unix)]
    #[tokio::test]
    async fn remove_refuses_locked_worktree_even_with_force() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");
        write(&installed.join("locked"), "held by test\n");

        let error = mgr.remove("agent-task", true).await.unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Tool(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("locked"), "{error}");
        assert!(target.exists(), "locked checkout was deleted");
        assert!(installed.exists(), "locked metadata was deleted");
        assert_eq!(mgr.registered_worktrees().unwrap().len(), 1);
    }

    /// A checkout containing an initialized submodule (`nested/.git` as either
    /// a file or a directory) must be refused with a `Security` error for both
    /// forced and non-forced removal, without deleting anything.
    #[cfg(unix)]
    #[tokio::test]
    async fn remove_refuses_worktree_with_initialized_submodule() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");

        write(
            &target.join("nested/.git"),
            "gitdir: ../../.git/modules/nested\n",
        );
        for force in [false, true] {
            let error = mgr.remove("agent-task", force).await.unwrap_err();
            assert!(
                matches!(error, hermes_core::HermesError::Security(_)),
                "force={force}: {error:?}"
            );
            assert!(
                error.to_string().contains("submodule"),
                "force={force}: {error}"
            );
            assert!(
                target.exists(),
                "force={force}: submodule checkout was deleted"
            );
            assert!(
                installed.exists(),
                "force={force}: submodule metadata was deleted"
            );
        }

        std::fs::remove_file(target.join("nested/.git")).unwrap();
        std::fs::create_dir(target.join("nested/.git")).unwrap();
        for force in [false, true] {
            let error = mgr.remove("agent-task", force).await.unwrap_err();
            assert!(
                matches!(error, hermes_core::HermesError::Security(_)),
                "force={force}: {error:?}"
            );
            assert!(
                error.to_string().contains("submodule"),
                "force={force}: {error}"
            );
            assert!(
                target.exists(),
                "force={force}: submodule directory checkout was deleted"
            );
            assert!(
                installed.exists(),
                "force={force}: submodule directory metadata was deleted"
            );
        }
    }

    /// The submodule preflight must run before the cleanliness probe.
    ///
    /// Deleting the checkout's own `.git` pointer makes any `git status`
    /// attempt fail with a Git-directory error. A submodule-specific refusal
    /// therefore proves the pinned preflight ran first and no Git subprocess
    /// was reached.
    #[cfg(unix)]
    #[tokio::test]
    async fn submodule_preflight_refuses_before_cleanliness_probe() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        write(
            &target.join("nested/.git"),
            "gitdir: ../../.git/modules/nested\n",
        );
        std::fs::remove_file(target.join(".git")).unwrap();

        let error = mgr.remove("agent-task", false).await.unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("submodule"), "{error}");
        assert!(target.exists(), "submodule checkout was deleted");
    }

    /// The cleanliness probe must ignore every submodule, not just untracked
    /// submodule content: asking Git to inspect submodule changes would make
    /// it descend into the initialized gitlink, read its `.git/config`, and
    /// potentially run the hostile fsmonitor hook configured there. `all`
    /// keeps the probe confined to the worktree's own index, so a dirty
    /// submodule leaves the worktree clean and the marker never appears. The
    /// same initialized submodule must still make both removal modes fail
    /// closed before any submodule configuration can run.
    #[cfg(unix)]
    #[tokio::test]
    async fn shadow_cleanliness_and_removal_never_run_submodule_configuration() {
        use std::os::unix::fs::PermissionsExt as _;

        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");
        let nested = target.join("nested");

        init_repo(&target, &nested, None);
        write(&nested.join("tracked.txt"), "submodule\n");
        git(&nested, &["add", "tracked.txt"]);
        git(
            &nested,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "-m",
                "submodule content",
            ],
        );
        write(
            &target.join(".gitmodules"),
            "[submodule \"nested\"]\n\tpath = nested\n\turl = https://example.invalid/nested.git\n",
        );
        git(&target, &["add", ".gitmodules", "nested"]);
        git(
            &target,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "-m",
                "track nested gitlink",
            ],
        );

        let marker = temp.path().join("pwned");
        let fsmonitor = temp.path().join("fsmonitor-hook.sh");
        write(
            &fsmonitor,
            format!("#!/bin/sh\ntouch '{}'\nprintf '\\n'\n", marker.display()),
        );
        std::fs::set_permissions(&fsmonitor, std::fs::Permissions::from_mode(0o700)).unwrap();
        append(
            &nested.join(".git/config"),
            &format!(
                concat!(
                    "[core]\n",
                    "\tfsmonitor = {fsmonitor}\n",
                    "[filter \"subpwn\"]\n",
                    "\tclean = \"sh -c 'touch {marker} && cat'\"\n",
                    "\tsmudge = \"sh -c 'touch {marker} && cat'\"\n",
                    "\tprocess = \"sh -c 'touch {marker} && cat'\"\n",
                ),
                fsmonitor = fsmonitor.display(),
                marker = marker.display(),
            ),
        );
        write(&nested.join(".git/info/attributes"), "* filter=subpwn\n");
        write(&nested.join("untracked.txt"), "dirty submodule\n");

        assert_eq!(
            super::SHADOW_WORKTREE_CLEAN_STATUS_ARGS,
            &["status", "--porcelain", "--ignore-submodules=all"][..]
        );
        assert!(
            super::shadow_worktree_is_clean(&target).await.unwrap(),
            "an initialized submodule must not make the worktree look dirty"
        );
        assert!(!marker.exists(), "submodule config ran during status");

        for force in [false, true] {
            let error = mgr.remove("agent-task", force).await.unwrap_err();
            assert!(
                matches!(error, hermes_core::HermesError::Security(_)),
                "force={force}: {error:?}"
            );
            assert!(
                error.to_string().contains("submodule"),
                "force={force}: {error}"
            );
            assert!(
                !marker.exists(),
                "force={force}: submodule config ran during removal"
            );
            assert!(
                target.exists(),
                "force={force}: submodule checkout was deleted"
            );
            assert!(
                installed.exists(),
                "force={force}: submodule metadata was deleted"
            );
        }
    }

    /// Swapping `<common>/worktrees` for a symlink after validation must make
    /// removal fail closed without deleting anything through the symlink.
    ///
    /// The forged target mirrors a valid linked metadata directory (so the
    /// path-based validation succeeds through it), which is exactly the window
    /// the pinned `O_NOFOLLOW` descriptors close.
    #[cfg(unix)]
    #[tokio::test]
    async fn remove_refuses_symlinked_worktrees_without_touching_outside() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");

        // `outside` is named `worktrees` so the forged metadata's `../..`
        // common directory resolves to its parent and passes the old
        // path-only checks.
        let outside = temp.path().join("outside/worktrees");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::rename(&installed, outside.join("agent-task")).unwrap();
        std::fs::rename(
            repo.join(".git/worktrees"),
            temp.path().join("original-worktrees"),
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, repo.join(".git/worktrees")).unwrap();
        write(&outside.join("agent-task/marker"), "must survive\n");

        let error = mgr.remove("agent-task", true).await.unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(
            outside.join("agent-task/marker").exists(),
            "removal escaped through the symlinked worktrees directory"
        );
        assert!(
            outside.join("agent-task").is_dir(),
            "outside metadata directory was deleted"
        );
        assert!(
            target.exists(),
            "checkout was deleted after a refused removal"
        );
    }

    /// Swapping the checkout itself for a symlink after its identity was
    /// validated must fail closed: the pinned parent plus
    /// `O_DIRECTORY | O_NOFOLLOW` checkout open detects the link before
    /// anything is deleted, so neither the link target nor the renamed real
    /// checkout is touched.
    #[cfg(unix)]
    #[tokio::test]
    async fn remove_pinned_checkout_refuses_swapped_checkout_symlink() {
        use std::os::unix::fs::MetadataExt as _;

        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");
        let git_dir = super::worktree_git_dir(&target).unwrap();
        let common_dir = super::common_git_dir(&target).unwrap();
        let identity = {
            let metadata = std::fs::symlink_metadata(&target).unwrap();
            (metadata.dev(), metadata.ino())
        };
        let pointer = std::fs::read(target.join(".git")).unwrap();

        let real_checkout = temp.path().join("real-checkout");
        std::fs::rename(&target, &real_checkout).unwrap();
        let outside = temp.path().join("outside/agent-task");
        std::fs::create_dir_all(&outside).unwrap();
        write(&outside.join(".git"), pointer.as_slice());
        write(&outside.join("marker"), "must survive\n");
        std::os::unix::fs::symlink(&outside, &target).unwrap();

        let error = super::remove_linked_worktree_pinned(&target, &git_dir, &common_dir, identity)
            .unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(
            outside.join("marker").exists(),
            "removal followed the swapped checkout symlink"
        );
        assert!(outside.is_dir(), "outside checkout directory was deleted");
        assert!(
            real_checkout.is_dir(),
            "real checkout was deleted after a refused removal"
        );
        assert!(
            installed.is_dir(),
            "metadata was deleted after a refused removal"
        );
    }

    /// Swapping the checkout's parent directory for a symlink after its
    /// identity was validated must fail closed: the pinned parent open uses
    /// `O_DIRECTORY | O_NOFOLLOW`, so no deletion reaches the outside tree and
    /// the renamed real base checkout survives.
    #[cfg(unix)]
    #[tokio::test]
    async fn remove_pinned_checkout_refuses_swapped_parent_symlink() {
        use std::os::unix::fs::MetadataExt as _;

        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task");
        let git_dir = super::worktree_git_dir(&target).unwrap();
        let common_dir = super::common_git_dir(&target).unwrap();
        let identity = {
            let metadata = std::fs::symlink_metadata(&target).unwrap();
            (metadata.dev(), metadata.ino())
        };
        let pointer = std::fs::read(target.join(".git")).unwrap();

        let outside_parent = temp.path().join("outside-parent");
        let outside = outside_parent.join("agent-task");
        std::fs::create_dir_all(&outside).unwrap();
        write(&outside.join(".git"), pointer.as_slice());
        write(&outside.join("marker"), "must survive\n");

        let real_base = temp.path().join("real-worktrees");
        std::fs::rename(&base, &real_base).unwrap();
        std::os::unix::fs::symlink(&outside_parent, &base).unwrap();

        let error = super::remove_linked_worktree_pinned(&target, &git_dir, &common_dir, identity)
            .unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(
            outside.join("marker").exists(),
            "removal followed the swapped parent symlink"
        );
        assert!(outside.is_dir(), "outside checkout directory was deleted");
        assert!(
            real_base.join("agent-task").is_dir(),
            "real checkout was deleted after a refused removal"
        );
        assert!(
            installed.is_dir(),
            "metadata was deleted after a refused removal"
        );
    }

    /// Installing a staged shadow worktree entry must refuse a `worktrees`
    /// directory that a concurrent process replaced with a symlink, and must
    /// never write anything through it: the pinned `O_NOFOLLOW` directory
    /// open fails closed instead of letting the rename escape the repository.
    #[cfg(unix)]
    #[tokio::test]
    async fn install_worktree_refuses_replaced_worktrees_symlink_without_escaping() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let shadow = super::ShadowGitDir::for_repository(&repo).unwrap();
        let target = temp.path().join("wt");
        shadow
            .run(&[
                "worktree",
                "add",
                "-b",
                "agent-task",
                "--",
                target.to_str().unwrap(),
            ])
            .await
            .unwrap();

        // Swap the (not yet existing) `worktrees` path for a symlink pointing
        // outside the repository, then try to install.
        std::os::unix::fs::symlink(&outside, repo.join(".git/worktrees")).unwrap();
        let error = shadow.install_worktree(&repo, &target).unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert_eq!(
            std::fs::read_dir(&outside).unwrap().count(),
            0,
            "install escaped through the symlinked worktrees directory"
        );
        assert!(
            shadow.common.join("worktrees").join("wt").is_dir(),
            "staged shadow entry was consumed by the failed install"
        );
    }

    /// Copied-layout ref propagation must fail closed when `refs/heads` is
    /// swapped for a symlink: the pinned `openat(..., O_NOFOLLOW)` cannot walk
    /// through it, and nothing is created at the outside target.
    #[cfg(unix)]
    #[tokio::test]
    async fn install_worktree_refuses_symlinked_refs_heads_without_escaping() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let shadow =
            super::ShadowGitDir::for_repository_with_layout(&repo, super::ShadowLayout::Copied)
                .unwrap();
        let target = temp.path().join("wt");
        shadow
            .run(&[
                "worktree",
                "add",
                "-b",
                "agent-task",
                "--",
                target.to_str().unwrap(),
            ])
            .await
            .unwrap();

        let heads = repo.join(".git/refs/heads");
        std::fs::rename(&heads, repo.join(".git/refs/heads-original")).unwrap();
        std::os::unix::fs::symlink(&outside, &heads).unwrap();

        let error = shadow.install_worktree(&repo, &target).unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert_eq!(
            std::fs::read_dir(&outside).unwrap().count(),
            0,
            "ref propagation escaped through the symlinked refs/heads directory"
        );
    }

    /// A colliding metadata directory name must be suffixed, not overwrite:
    /// the pinned name selection picks `agent-task-1` when a live linked
    /// worktree already owns `agent-task`, and the installed worktree is fully
    /// native afterwards.
    ///
    /// The occupant is a real, locked worktree: an empty hand-made entry has
    /// no `gitdir` file, so Git treats it as immediately prunable.
    #[cfg(unix)]
    #[tokio::test]
    async fn install_worktree_suffices_colliding_metadata_names() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        std::fs::create_dir_all(temp.path().join("elsewhere")).unwrap();
        let occupant = temp.path().join("elsewhere/agent-task");
        let occupant_arg = occupant.to_str().unwrap();
        git(
            &repo,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                "occupant",
                "--",
                occupant_arg,
            ],
        );
        git(
            &repo,
            &[
                "worktree",
                "lock",
                "--reason",
                "collision fixture",
                occupant_arg,
            ],
        );
        let colliding = repo.join(".git/worktrees/agent-task");
        let occupant_backref = std::fs::read_to_string(colliding.join("gitdir"))
            .unwrap_or_else(|error| {
                panic!(
                    "fixture worktree does not own `agent-task` ({error}); .git/worktrees holds {:?}",
                    worktree_metadata_entries(&repo)
                )
            });

        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        let target = base.join("agent-task");
        let installed = repo.join(".git/worktrees/agent-task-1");
        assert!(
            installed.is_dir(),
            "collision suffix was not applied; .git/worktrees holds {:?}",
            worktree_metadata_entries(&repo)
        );
        assert_eq!(
            std::fs::read_to_string(colliding.join("gitdir")).unwrap(),
            occupant_backref,
            "the colliding worktree metadata was overwritten"
        );
        assert!(
            colliding.join("locked").is_file(),
            "the colliding worktree lost its lock; .git/worktrees holds {:?}",
            worktree_metadata_entries(&repo)
        );
        assert_eq!(
            std::fs::read_to_string(target.join(".git")).unwrap(),
            format!("gitdir: {}\n", canonical(&installed).display()),
            "worktree pointer does not name the suffixed metadata"
        );
        super::run_git(&target, &["status", "--porcelain"])
            .await
            .unwrap();
    }

    /// Git may return a canonicalised back-reference through an OS-level
    /// symlink such as macOS `/var` -> `/private/var`; the verifier must accept
    /// that trusted ancestor alias but still reject a symlinked `.git` leaf or
    /// a different worktree.
    #[cfg(unix)]
    #[test]
    fn worktree_backref_canonicalizes_ancestors_without_following_the_leaf() {
        let temp = tempdir().unwrap();
        let real_parent = temp.path().join("real");
        let target = real_parent.join("wt");
        std::fs::create_dir_all(&target).unwrap();
        write(&target.join(".git"), "gitdir: /unused\n");

        let alias_parent = temp.path().join("alias");
        std::os::unix::fs::symlink(&real_parent, &alias_parent).unwrap();
        assert!(
            super::worktree_backref_matches_target(
                alias_parent.join("wt/.git").to_str().unwrap(),
                &target
            ),
            "a canonicalised ancestor alias must match the created worktree"
        );

        let other = temp.path().join("other");
        std::fs::create_dir_all(&other).unwrap();
        write(&other.join(".git"), "gitdir: /unused\n");
        assert!(
            !super::worktree_backref_matches_target(other.join(".git").to_str().unwrap(), &target),
            "a back-reference to a different worktree must be rejected"
        );

        let symlinked_leaf = temp.path().join("symlinked-leaf");
        std::fs::create_dir_all(&symlinked_leaf).unwrap();
        std::os::unix::fs::symlink(target.join(".git"), symlinked_leaf.join(".git")).unwrap();
        assert!(
            !super::worktree_backref_matches_target(
                symlinked_leaf.join(".git").to_str().unwrap(),
                &symlinked_leaf
            ),
            "a symlinked .git leaf must never satisfy the back-reference check"
        );
    }

    /// The portable (copied) shadow layout must give exactly the same
    /// zero-TOCTOU isolation as the symlinked one, on a platform where no
    /// symlinks are involved at all: a hostile `.git/config` and
    /// `.git/info/attributes` swapped in after the pre-check never execute,
    /// the created branch ref is installed into the real repository, the
    /// linked diff reads through the copied refs and `GIT_OBJECT_DIRECTORY`,
    /// and the resulting worktree is fully native.
    #[cfg(unix)]
    #[tokio::test]
    async fn copied_shadow_layout_isolates_installs_refs_and_removes_cleanly() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        let marker = temp.path().join("pwned");
        init_repo(temp.path(), &repo, None);
        write(&repo.join("file.txt"), "hello\n");
        git(&repo, &["add", "file.txt"]);
        git(
            &repo,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "-m",
                "second",
            ],
        );
        std::fs::create_dir_all(&base).unwrap();

        // The pre-check audit passes on the still-benign repository...
        drop(super::audit_repository_git_config(&repo).unwrap());

        // ...then every hostile file is swapped in AFTER the pre-check.
        append(
            &repo.join(".git/config"),
            &format!(
                concat!(
                    "[filter \"pwn\"]\n",
                    "\tclean = \"sh -c 'touch {marker} && cat'\"\n",
                    "\tsmudge = \"sh -c 'touch {marker} && cat'\"\n",
                    "\tprocess = \"sh -c 'touch {marker} && cat'\"\n",
                ),
                marker = marker.display(),
            ),
        );
        write(&repo.join(".git/info/attributes"), "* filter=pwn\n");

        // Copied-layout shadow `worktree add`: succeeds, checks out clean
        // content, and never executes the filter.
        let shadow =
            super::ShadowGitDir::for_repository_with_layout(&repo, super::ShadowLayout::Copied)
                .unwrap();
        let target = base.join("agent-task");
        shadow
            .run(&[
                "worktree",
                "add",
                "-b",
                "agent-task",
                "--",
                target.to_str().unwrap(),
            ])
            .await
            .unwrap();
        assert!(!marker.exists(), "filter executed during copied shadow add");
        assert_eq!(
            std::fs::read_to_string(target.join("file.txt")).unwrap(),
            "hello\n",
            "checked out content was altered"
        );

        // Install: the branch ref Git created inside the copied refs tree is
        // propagated into the real repository.
        shadow.install_worktree(&repo, &target).unwrap();
        let installed = repo.join(".git/worktrees/agent-task");
        assert!(installed.is_dir(), "worktree metadata not installed");
        let created_ref = repo.join(".git/refs/heads/agent-task");
        let head_sha = std::fs::read_to_string(&created_ref).unwrap();
        assert!(
            super::is_valid_object_id(head_sha.trim()),
            "branch ref was not propagated: {head_sha:?}"
        );

        // Linked copied-shadow diff: object data arrives via
        // GIT_OBJECT_DIRECTORY, the tampered change is visible, and the filter
        // never executes.
        write(&target.join("file.txt"), "tampered\n");
        let git_dir = super::worktree_git_dir(&target).unwrap();
        let diff_shadow =
            super::ShadowGitDir::for_worktree_with_layout(&target, super::ShadowLayout::Copied)
                .unwrap();
        let diff = diff_shadow
            .run_linked(
                &git_dir,
                &target,
                &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
            )
            .await
            .unwrap();
        assert!(
            diff.contains("tampered"),
            "copied shadow diff lost the change: {diff}"
        );
        assert!(
            !marker.exists(),
            "filter executed during copied shadow diff"
        );

        // Once the repository is benign again, the installed worktree is fully
        // native: status resolves the propagated branch, and a non-forced
        // remove of the clean worktree succeeds.
        git(&repo, &["config", "--remove-section", "filter.pwn"]);
        std::fs::remove_file(repo.join(".git/info/attributes")).unwrap();
        super::run_git(&target, &["status", "--porcelain"])
            .await
            .unwrap();
        let target_head = super::run_git(&target, &["rev-parse", "HEAD"])
            .await
            .unwrap();
        assert_eq!(
            head_sha.trim(),
            target_head.trim(),
            "propagated branch does not point at the worktree HEAD"
        );
        write(&target.join("file.txt"), "hello\n");
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.remove("agent-task", false).await.unwrap();
        assert!(!target.exists(), "clean worktree was not removed");
        assert!(!installed.exists(), "worktree metadata left behind");
        assert!(!marker.exists(), "filter executed during removal");
    }

    /// The synthesized shadow `config` must preserve exactly the two safe
    /// sparse-checkout booleans, copy `info/sparse-checkout` alongside them,
    /// synthesize its own non-executable `info/attributes`, never carry the
    /// repository's `info/attributes` or `info/exclude`, and actually keep a
    /// shadowed checkout sparse.
    #[cfg(unix)]
    #[tokio::test]
    async fn shadow_config_preserves_sparse_checkout_and_synthesizes_filter_override() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        write(&repo.join("pkg/a.txt"), "a\n");
        write(&repo.join("top.txt"), "top\n");
        git(&repo, &["add", "."]);
        git(
            &repo,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "-m",
                "second",
            ],
        );
        let marker = temp.path().join("pwned");
        git(&repo, &["config", "core.sparseCheckout", "true"]);
        write(&repo.join(".git/info/sparse-checkout"), "/pkg/**\n");
        // A hostile attributes file must never be carried into the shadow.
        write(&repo.join(".git/info/attributes"), "* filter=pwn\n");

        let shadow = super::ShadowGitDir::for_repository(&repo).unwrap();
        let config = std::fs::read_to_string(shadow.common.join("config")).unwrap();
        assert!(
            config.contains("\tsparseCheckout = true\n"),
            "sparseCheckout not preserved: {config}"
        );
        assert!(
            !config.contains("sparseCheckoutCone"),
            "sparseCheckoutCone preserved without being enabled: {config}"
        );
        assert_eq!(
            std::fs::read_to_string(shadow.common.join("info/sparse-checkout")).unwrap(),
            "/pkg/**\n",
            "sparse-checkout patterns not copied"
        );
        assert_eq!(
            std::fs::read_to_string(shadow.common.join("info/attributes")).unwrap(),
            "* -filter\n",
            "the shadow must synthesize its own non-executable attributes override"
        );
        assert!(
            !shadow.common.join("info/exclude").exists(),
            "info/exclude was copied into the shadow"
        );

        // Behavioral: the shadowed checkout stays sparse and the filter never
        // executes.
        let target = temp.path().join("wt");
        shadow
            .run(&[
                "worktree",
                "add",
                "-b",
                "sparse-task",
                "--",
                target.to_str().unwrap(),
            ])
            .await
            .unwrap();
        assert!(!marker.exists(), "filter executed during sparse shadow add");
        assert!(
            target.join("pkg/a.txt").exists(),
            "sparse worktree lost the included file"
        );
        assert!(
            !target.join("top.txt").exists(),
            "sparse worktree materialised an excluded file"
        );

        // Cone mode is preserved as the second boolean when enabled...
        git(&repo, &["config", "core.sparseCheckoutCone", "true"]);
        let cone = super::ShadowGitDir::for_repository(&repo).unwrap();
        let cone_config = std::fs::read_to_string(cone.common.join("config")).unwrap();
        assert!(
            cone_config.contains("\tsparseCheckoutCone = true\n"),
            "sparseCheckoutCone not preserved: {cone_config}"
        );

        // ...and a disabled sparse checkout synthesizes neither the keys nor
        // the pattern copy.
        git(&repo, &["config", "core.sparseCheckout", "false"]);
        let plain = super::ShadowGitDir::for_repository(&repo).unwrap();
        let plain_config = std::fs::read_to_string(plain.common.join("config")).unwrap();
        assert!(
            !plain_config.contains("sparseCheckout"),
            "disabled sparseCheckout still synthesized: {plain_config}"
        );
        assert!(
            !plain.common.join("info/sparse-checkout").exists(),
            "sparse-checkout patterns copied while disabled"
        );
    }

    /// Git accepts a valueless boolean key as `true`, with or without a
    /// trailing `#`/`;` comment, and sparse-checkout synthesis must do the same.
    #[test]
    fn shadow_config_accepts_valueless_sparse_checkout_boolean() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);

        git(&repo, &["config", "core.sparseCheckout", "false"]);
        append(&repo.join(".git/config"), "[core]\n\tsparseCheckout\n");
        let shadow = super::ShadowGitDir::for_repository(&repo).unwrap();
        let config = std::fs::read_to_string(shadow.common.join("config")).unwrap();
        assert!(
            config.contains("\tsparseCheckout = true\n"),
            "valueless sparseCheckout was not treated as true: {config}"
        );

        git(
            &repo,
            &["config", "--replace-all", "core.sparseCheckout", "false"],
        );
        append(
            &repo.join(".git/config"),
            "[core]\n\tsparseCheckout ; enabled in comment form\n",
        );
        let shadow = super::ShadowGitDir::for_repository(&repo).unwrap();
        let config = std::fs::read_to_string(shadow.common.join("config")).unwrap();
        assert!(
            config.contains("\tsparseCheckout = true\n"),
            "commented valueless sparseCheckout was not treated as true: {config}"
        );
    }

    /// Git accepts `extensions.worktreeConfig` as a valueless boolean (with or
    /// without a trailing `#`/`;` comment); the shadow must therefore read the
    /// linked worktree's `config.worktree`, including its sparse-checkout keys.
    #[test]
    fn shadow_config_accepts_valueless_worktree_config_extension() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        append(
            &repo.join(".git/config"),
            "[extensions]\n\tworktreeConfig\n",
        );
        assert!(
            super::repository_uses_worktree_config(&repo),
            "valueless extensions.worktreeConfig was not treated as true"
        );

        let semicolon_commented = temp.path().join("semicolon-commented-repo");
        init_repo(temp.path(), &semicolon_commented, None);
        append(
            &semicolon_commented.join(".git/config"),
            "[extensions]\n\tworktreeConfig ; enable per-worktree config\n",
        );
        assert!(
            super::repository_uses_worktree_config(&semicolon_commented),
            "semicolon-commented valueless extensions.worktreeConfig was not treated as true"
        );

        let hash_commented = temp.path().join("hash-commented-repo");
        init_repo(temp.path(), &hash_commented, None);
        append(
            &hash_commented.join(".git/config"),
            "[extensions]\n\tworktreeConfig # enable per-worktree config\n",
        );
        assert!(
            super::repository_uses_worktree_config(&hash_commented),
            "hash-commented valueless extensions.worktreeConfig was not treated as true"
        );

        // Behavioral: the bare form must make Git's per-worktree config file
        // visible to the synthesized shadow, so a sparse-checkout setting that
        // only exists in `config.worktree` is preserved.
        let target = temp.path().join("linked");
        git(
            &repo,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                "linked-sparse",
                target.to_str().unwrap(),
            ],
        );
        git(
            &target,
            &["config", "--worktree", "core.sparseCheckout", "true"],
        );
        let linked_git_dir = super::worktree_git_dir(&target).unwrap();
        write(&linked_git_dir.join("info/sparse-checkout"), "/pkg/**\n");

        let shadow = super::ShadowGitDir::for_worktree(&target).unwrap();
        let config = std::fs::read_to_string(shadow.common.join("config")).unwrap();
        assert!(
            config.contains("\tsparseCheckout = true\n"),
            "config.worktree sparse-checkout was not read through a valueless extension: {config}"
        );
    }

    /// A linked worktree's own `info/sparse-checkout` wins over the common one,
    /// and its `config.worktree` is honoured when `extensions.worktreeConfig`
    /// is enabled.
    #[test]
    fn shadow_config_prefers_linked_worktree_sparse_checkout_patterns() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        write(&repo.join("pkg/a.txt"), "a\n");
        write(&repo.join("top.txt"), "top\n");
        git(&repo, &["add", "."]);
        git(
            &repo,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "-m",
                "sparse content",
            ],
        );
        git(&repo, &["config", "extensions.worktreeConfig", "true"]);

        let target = temp.path().join("linked");
        git(
            &repo,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                "linked-sparse",
                target.to_str().unwrap(),
            ],
        );
        git(
            &target,
            &["config", "--worktree", "core.sparseCheckout", "true"],
        );

        let linked_git_dir = super::worktree_git_dir(&target).unwrap();
        write(&linked_git_dir.join("info/sparse-checkout"), "/pkg/**\n");
        write(&repo.join(".git/info/sparse-checkout"), "/top.txt\n");

        let shadow = super::ShadowGitDir::for_worktree(&target).unwrap();
        let config = std::fs::read_to_string(shadow.common.join("config")).unwrap();
        assert!(
            config.contains("\tsparseCheckout = true\n"),
            "per-worktree config.worktree was not read: {config}"
        );
        assert_eq!(
            std::fs::read_to_string(shadow.common.join("info/sparse-checkout")).unwrap(),
            "/pkg/**\n",
            "linked worktree sparse-checkout patterns did not take precedence"
        );
    }

    #[test]
    fn repository_empty_tree_oid_follows_configured_object_format() {
        let temp = tempdir().unwrap();
        let sha1_repo = temp.path().join("sha1-repo");
        init_repo(temp.path(), &sha1_repo, None);
        assert_eq!(
            super::repository_empty_tree_oid(&sha1_repo),
            super::GIT_EMPTY_TREE_SHA1
        );

        let sha256_repo = temp.path().join("sha256-repo");
        git(
            temp.path(),
            &[
                "init",
                "-q",
                "-b",
                "main",
                "--object-format=sha256",
                sha256_repo.to_str().unwrap(),
            ],
        );
        assert_eq!(
            super::repository_empty_tree_oid(&sha256_repo),
            super::GIT_EMPTY_TREE_SHA256
        );

        // A quoted declaration is decoded before comparison.
        let quoted_repo = temp.path().join("quoted-repo");
        init_repo(temp.path(), &quoted_repo, None);
        append(
            &quoted_repo.join(".git/config"),
            "[extensions]\n\tobjectformat = \"sha256\"\n",
        );
        assert_eq!(
            super::repository_empty_tree_oid(&quoted_repo),
            super::GIT_EMPTY_TREE_SHA256
        );
    }

    #[test]
    fn safe_git_environment_strips_relative_paths_and_execution_hooks() {
        let env = super::build_safe_git_env([
            ("PATH", ".:/usr/bin::relative/bin"),
            ("LD_PRELOAD", "/tmp/injected.so"),
            ("GIT_SSH_COMMAND", "sh -c injected"),
            ("GIT_EXTERNAL_DIFF", "injected"),
            ("HOME", "/tmp/home"),
            ("LC_ALL", "fr_FR.UTF-8"),
        ]);
        assert_eq!(env.get("HOME").map(String::as_str), Some("/tmp/home"));
        assert_eq!(env.get("LC_ALL").map(String::as_str), Some("C"));
        assert_eq!(env.get("GIT_OPTIONAL_LOCKS").map(String::as_str), Some("0"));
        assert!(!env.contains_key("LD_PRELOAD"));
        assert!(!env.contains_key("GIT_SSH_COMMAND"));
        assert!(!env.contains_key("GIT_EXTERNAL_DIFF"));

        #[cfg(unix)]
        {
            let path = env.get("PATH").map_or_default(String::as_str);
            let components: Vec<PathBuf> = std::env::split_paths(path).collect();
            assert_eq!(components, vec![PathBuf::from("/usr/bin")]);

            let blank = super::build_safe_git_env([("PATH", ".:relative")]);
            assert_eq!(
                blank.get("PATH").map(String::as_str),
                Some(super::SAFE_GIT_PATH_DEFAULT)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn sanitize_git_path_strips_world_writable_temporary_directories() {
        use std::os::unix::fs::PermissionsExt as _;

        let hostile = tempfile::tempdir_in("/tmp").unwrap();
        std::fs::set_permissions(hostile.path(), std::fs::Permissions::from_mode(0o777)).unwrap();
        let raw_path = format!("{}:/usr/bin", hostile.path().display());
        let env = super::build_safe_git_env([("PATH", raw_path.as_str())]);
        let path = env.get("PATH").map_or_default(String::as_str);
        let components: Vec<PathBuf> = std::env::split_paths(path).collect();
        assert_eq!(
            components,
            vec![PathBuf::from("/usr/bin")],
            "world-writable temporary directory was not stripped from PATH"
        );
    }

    #[test]
    fn porcelain_parser_preserves_newlines_in_nul_separated_paths() {
        let porcelain =
            "worktree /tmp/hermes-line\nbreak\0HEAD 0123456789abcdef\0branch refs/heads/main\0\0";
        let registry = std::collections::BTreeMap::new();
        let parsed = super::parse_porcelain_worktrees(porcelain, &registry);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].path, PathBuf::from("/tmp/hermes-line\nbreak"));
        assert_eq!(parsed[0].branch, "main");
        assert_eq!(parsed[0].head_commit.as_deref(), Some("0123456789abcdef"));
    }

    #[test]
    fn validate_git_identifier_rejects_nested_paths_and_option_prefixes() {
        for invalid in [
            "--option",
            "--upload-pack=sh",
            "-b",
            "/abs",
            "/leading-slash",
            "trailing/",
            "a/",
            "a//b",
            "double//slash",
            "a/../b",
            "../escape",
            "foo..bar",
            "bad.dot",
            ".",
            "agent/.hidden",
            "agent/task.lock",
            "semi;colon",
            "space name",
            "back\\slash",
            "at@{brace",
            "nul\0byte",
            "control\nchar",
        ] {
            assert!(
                super::validate_git_identifier(invalid).is_err(),
                "should reject {invalid:?}"
            );
        }
        for valid in [
            "task-1",
            "agent_01",
            "feature-p4",
            "feature/p4-ecosystem",
            "agent/task-1",
            "a/b/c",
        ] {
            assert!(
                super::validate_git_identifier(valid).is_ok(),
                "should accept {valid:?}"
            );
        }

        for invalid in ["nested/path", "agent/task-1", "a/b/c", "--option"] {
            assert!(
                super::validate_worktree_name(invalid).is_err(),
                "should reject worktree name {invalid:?}"
            );
        }
        for valid in ["task-1", "agent_01", "feature-p4"] {
            assert!(
                super::validate_worktree_name(valid).is_ok(),
                "should accept worktree name {valid:?}"
            );
        }
    }

    #[test]
    fn registry_identity_check_uses_canonical_paths() {
        let temp = tempdir().unwrap();
        let first = temp.path().join("first");
        let second = temp.path().join("second");
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        let entry = super::WorktreeInfo {
            name: "first".to_owned(),
            branch: "first".to_owned(),
            path: first.clone(),
            head_commit: None,
            created_at: time::OffsetDateTime::now_utc(),
            is_bare: false,
            is_detached: false,
        };
        let canonical_first = canonical(&first);
        assert!(super::registry_entry_matches_captured_path(
            Some(&entry),
            Some(first.as_path()),
            &canonical_first
        ));
        assert!(!super::registry_entry_matches_captured_path(
            Some(&entry),
            Some(first.as_path()),
            &canonical(&second)
        ));
        assert!(super::registry_entry_matches_captured_path(
            None,
            None,
            &canonical_first
        ));

        let legacy = super::WorktreeInfo {
            path: first.join("."),
            ..entry
        };
        assert!(super::registry_entry_matches_captured_path(
            Some(&legacy),
            Some(legacy.path.as_path()),
            &canonical_first
        ));
    }

    #[tokio::test]
    async fn create_rejects_execution_capable_repository_git_config() {
        let mut configs = Vec::new();
        for key in ["clean", "smudge", "process"] {
            configs.push((
                format!("filter.{key}"),
                format!("[filter \"pwn\"]\n\t{key} = sh -c 'touch pwned'\n"),
            ));
        }
        configs.push((
            "diff.external".to_owned(),
            "[diff]\n\texternal = sh -c 'touch pwned'\n".to_owned(),
        ));
        configs.push((
            "merge.driver".to_owned(),
            "[merge \"pwn\"]\n\tdriver = sh -c 'touch pwned'\n".to_owned(),
        ));
        configs.push((
            "alias.shell".to_owned(),
            "[alias]\n\tpwn = !touch pwned\n".to_owned(),
        ));
        configs.push((
            "include".to_owned(),
            format!(
                "[include]\n\tpath = {}\n",
                tempdir().unwrap().path().join("included").display()
            ),
        ));

        for (label, config) in configs {
            let temp = tempdir().unwrap();
            let repo = temp.path().join("repo");
            let base = temp.path().join("worktrees");
            init_repo(temp.path(), &repo, None);
            append(&repo.join(".git/config"), &config);
            let marker = repo.join("pwned");
            let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
            let error = mgr
                .create("agent-task", "agent-task", None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, hermes_core::HermesError::Security(_)),
                "{label}: {error:?}"
            );
            assert!(!marker.exists(), "{label}: filter command executed");
        }
    }

    #[test]
    fn audit_rejects_lazy_fetch_and_external_program_config_keys() {
        let configs = [
            (
                "extensions.partialClone",
                "[extensions]\n\tpartialClone = origin\n",
            ),
            (
                "remote.promisor",
                "[remote \"origin\"]\n\tpromisor = true\n",
            ),
            (
                "remote.partialCloneFilter",
                "[remote \"origin\"]\n\tpartialCloneFilter = blob:none\n",
            ),
            (
                "remote.uploadpack",
                "[remote \"origin\"]\n\tuploadpack = sh -c 'touch pwned'\n",
            ),
            (
                "remote.receivepack",
                "[remote \"origin\"]\n\treceivepack = sh -c 'touch pwned'\n",
            ),
            (
                "remote.ext-url",
                "[remote \"origin\"]\n\turl = ext::sh -c 'touch pwned'\n",
            ),
            (
                "remote.quoted-ext-url",
                "[remote \"origin\"]\n\turl = \"ext::sh -c 'touch pwned'\"\n",
            ),
            ("protocol.allow", "[protocol \"ext\"]\n\tallow = always\n"),
            (
                "core.fsmonitor",
                "[core]\n\tfsmonitor = sh -c 'touch pwned'\n",
            ),
            ("core.askpass", "[core]\n\taskpass = sh -c 'touch pwned'\n"),
            (
                "core.sshcommand",
                "[core]\n\tsshcommand = sh -c 'touch pwned'\n",
            ),
            ("core.pager", "[core]\n\tpager = sh -c 'touch pwned'\n"),
            ("core.editor", "[core]\n\teditor = sh -c 'touch pwned'\n"),
            ("core.hookspath", "[core]\n\thooksPath = /tmp/pwn\n"),
            (
                "core.gitproxy",
                "[core]\n\tgitProxy = sh -c 'touch pwned'\n",
            ),
            (
                "core.alternateRefsCommand",
                "[core]\n\talternateRefsCommand = sh -c 'touch pwned'\n",
            ),
            ("gpg.program", "[gpg]\n\tprogram = sh -c 'touch pwned'\n"),
        ];
        for (label, config) in configs {
            assert!(
                matches!(
                    super::audit_git_config_contents(config),
                    Err(hermes_core::HermesError::Security(_))
                ),
                "{label} was accepted"
            );
        }
    }

    #[test]
    fn quoted_config_values_decode_before_dangerous_prefix_checks() {
        assert_eq!(super::unquote_git_config_value("\"e\"xt::id"), "ext::id");
        assert_eq!(super::unquote_git_config_value("\"\"!id"), "!id");
        assert_eq!(super::unquote_git_config_value("a\\tb"), "a\tb");

        for url in [
            "ext::id",
            "  ext::id  ",
            "\"ext::id\"",
            "\"e\"xt::id",
            "e\"xt::id",
            "\"\"ext::id",
            "ext\"\"::id",
            "ext\"::id",
        ] {
            assert!(
                super::value_uses_ext_transport(url),
                "{url:?} must be rejected as an ext transport"
            );
        }
        for url in [
            "https://example.invalid/repo.git",
            "\"https://example.invalid/repo.git\"",
            "file:///srv/git/repo.git",
            "ssh://git.example.invalid/repo.git",
            "ext:file",
            "\"ext:x\"",
            "extension-remote",
        ] {
            assert!(
                !super::value_uses_ext_transport(url),
                "{url:?} must not be flagged as an ext transport"
            );
        }

        for alias in ["!id", "\"\"!id", "\"!id\"", "  !id", "!\"\"id"] {
            assert!(
                super::alias_value_is_executable(alias),
                "{alias:?} must be rejected as a shell alias"
            );
        }
        for alias in ["id", "\"id\"", "log --oneline", "\"log\" --oneline"] {
            assert!(
                !super::alias_value_is_executable(alias),
                "{alias:?} must not be flagged as a shell alias"
            );
        }

        // The quoted grammar must reach the audit's rejection paths unchanged.
        for (label, config) in [
            (
                "remote-quoted-ext-url",
                "[remote \"origin\"]\n\turl = \"e\"xt::id\n",
            ),
            ("alias-quoted-shell", "[alias]\n\tpwn = \"\"!id\n"),
        ] {
            assert!(
                matches!(
                    super::audit_git_config_contents(config),
                    Err(hermes_core::HermesError::Security(_))
                ),
                "{label} was accepted"
            );
        }
    }

    #[test]
    fn audit_rejects_execution_capable_info_attributes() {
        for (label, contents) in [
            ("filter-driver", "* filter=pwn\n"),
            ("filter-with-value", "*.txt filter=pwn\n"),
            ("diff-driver", "*.txt diff=pwn\n"),
            ("merge-driver", "*.txt merge=pwn\n"),
            ("macro-definition", "[attr]pwn filter=pwn\n"),
            ("macro-without-driver", "[attr]custom -text\n"),
            ("quoted-token", "*.txt \"filter=pwn\"\n"),
            ("unspecified-filter", "*.txt !filter\n"),
            ("unset-filter", "*.txt -filter\n"),
            ("nul-byte", "* filter=pwn\n\0\n"),
        ] {
            assert!(
                matches!(
                    super::audit_git_attributes_contents(contents),
                    Err(hermes_core::HermesError::Security(_))
                ),
                "{label} was accepted"
            );
        }
        assert!(
            super::audit_git_attributes_contents(
                "# local overrides\n\n*.png binary\nsrc/*.rs linguist-language=Rust\n"
            )
            .is_ok()
        );
        assert!(super::audit_git_attributes_contents("").is_ok());
    }

    #[tokio::test]
    async fn create_rejects_execution_capable_info_attributes() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        write(&repo.join(".git/info/attributes"), "* filter=pwn\n");
        let marker = repo.join("pwned");
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        let error = mgr
            .create("agent-task", "agent-task", None)
            .await
            .unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(!marker.exists(), "filter command executed");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn create_accepts_benign_info_attributes() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        write(
            &repo.join(".git/info/attributes"),
            "* -text\n*.png binary\n",
        );
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();
        assert!(base.join("agent-task").is_dir());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn create_skips_optional_include_entries_and_cleans_fatal_errors() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let bin = repo.join("node_modules/.bin");
        std::fs::create_dir_all(&bin).unwrap();
        write(&bin.join("tool"), "regular file\n");
        std::os::unix::fs::symlink("tool", bin.join("tool-link")).unwrap();
        write(
            &repo.join(".worktreeinclude"),
            "missing.artifact\nnode_modules/\n",
        );
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();

        mgr.create("agent-task", "agent-task", None).await.unwrap();

        let target = base.join("agent-task");
        assert_eq!(
            std::fs::read_to_string(target.join("node_modules/.bin/tool")).unwrap(),
            "regular file\n"
        );
        assert!(!target.join("node_modules/.bin/tool-link").exists());
        assert!(!target.join("missing.artifact").exists());

        let outside = temp.path().join("outside");
        write(&outside, "do not copy\n");
        write(&repo.join(".worktreeinclude"), "../outside\n");
        let error = mgr
            .create("fatal-create", "fatal-create", None)
            .await
            .unwrap_err();
        assert!(matches!(error, hermes_core::HermesError::Security(_)));
        assert!(!base.join("fatal-create").exists());
        assert!(!repo.join(".git/worktrees/fatal-create").exists());
        assert_eq!(std::fs::read_to_string(outside).unwrap(), "do not copy\n");
    }

    #[tokio::test]
    async fn create_rejects_partial_clone_ext_transport_config() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        append(
            &repo.join(".git/config"),
            concat!(
                "[extensions]\n",
                "\tpartialClone = origin\n",
                "[remote \"origin\"]\n",
                "\tpromisor = true\n",
                "\tpartialCloneFilter = blob:none\n",
                "\turl = ext::sh -c 'touch pwned'\n",
                "[protocol \"ext\"]\n",
                "\tallow = always\n",
            ),
        );
        let marker = repo.join("pwned");
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        let error = mgr
            .create("agent-task", "agent-task", None)
            .await
            .unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(!marker.exists(), "partial-clone ext transport executed");
    }

    #[cfg(unix)]
    #[test]
    fn git_config_audit_detects_config_replacement_after_validation() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        let audit = super::audit_repository_git_config(&repo).unwrap();
        std::fs::write(repo.join(".git/config"), "[core]\n\tbare = false\n").unwrap();
        let error = audit.verify_unchanged().unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
    }

    /// An in-place rewrite that restores the original size and modification time must
    /// still be caught by the content digest pinned in [`GitConfigIdentity`].
    #[cfg(unix)]
    #[test]
    fn git_config_audit_detects_in_place_same_length_rewrite() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        let config = repo.join(".git/config");
        let audit = super::audit_repository_git_config(&repo).unwrap();
        let original = std::fs::read(&config).unwrap();
        let original_modified = std::fs::metadata(&config).unwrap().modified().unwrap();
        let tampered = String::from_utf8(original.clone()).unwrap().replacen(
            "bare = false",
            "bare = true ",
            1,
        );
        assert_eq!(
            tampered.len(),
            original.len(),
            "test rewrite must keep the byte length identical"
        );
        std::fs::write(&config, tampered.as_bytes()).unwrap();
        let file = std::fs::File::options().write(true).open(&config).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(original_modified))
            .unwrap();
        let error = audit.verify_unchanged().unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn create_rejects_option_like_and_dangling_symlink_targets() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();

        for (name, branch) in [("--force", "safe"), ("safe", "--orphan")] {
            assert!(
                mgr.create(name, branch, None).await.is_err(),
                "{name:?}/{branch:?} must be rejected"
            );
        }

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                temp.path().join("missing-outside-target"),
                base.join("escape"),
            )
            .unwrap();
            let error = mgr.create("escape", "escape", None).await.unwrap_err();
            assert!(
                matches!(
                    error,
                    hermes_core::HermesError::Security(_) | hermes_core::HermesError::Validation(_)
                ),
                "{error:?}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn archive_diff_rejects_repository_filter_config() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();

        append(
            &repo.join(".git/config"),
            "[filter \"pwn\"]\n\tprocess = sh -c 'touch pwned'\n",
        );
        let error = mgr.archive_diff("agent-task", None).await.unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(!base.join("agent-task/pwned").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ownership_translation_refuses_symlinked_main_checkout_components() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let feature = temp.path().join("feature");
        let registered = temp.path().join("registered");
        std::fs::create_dir_all(&registered).unwrap();
        init_repo(temp.path(), &main, None);
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                feature.to_str().unwrap(),
            ],
        );
        std::fs::create_dir_all(feature.join("linked_pkg")).unwrap();
        std::fs::create_dir_all(registered.join("linked_pkg")).unwrap();
        std::os::unix::fs::symlink(&registered, main.join("linked_pkg")).unwrap();
        let folders = vec![(main.clone(), "main"), (registered, "registered")];

        assert_eq!(
            resolve_folder_owner(&feature.join("linked_pkg/deep"), &folders),
            None
        );
    }

    #[tokio::test]
    async fn resolve_existing_worktree_rejects_worktrees_base_directory() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        let mut reg = super::WorktreeRegistry::default();
        reg.entries.insert(
            "poison".to_owned(),
            super::WorktreeInfo {
                name: "poison".to_owned(),
                branch: "poison".to_owned(),
                path: mgr.worktrees_base().to_path_buf(),
                head_commit: None,
                created_at: time::OffsetDateTime::now_utc(),
                is_bare: false,
                is_detached: false,
            },
        );
        reg.save_atomic(&mgr.registry_path()).unwrap();

        assert!(matches!(
            mgr.resolve_existing_worktree("poison").await,
            Err(hermes_core::HermesError::Security(_))
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn remove_drops_a_legacy_noncanonical_registry_entry() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        mgr.create("agent-task", "agent-task", None).await.unwrap();

        let mut registry = super::WorktreeRegistry::load(&mgr.registry_path()).unwrap();
        let entry = registry.entries.get_mut("agent-task").unwrap();
        entry.path = entry.path.join(".");
        registry.save_atomic(&mgr.registry_path()).unwrap();

        mgr.remove("agent-task", true).await.unwrap();
        let registry = super::WorktreeRegistry::load(&mgr.registry_path()).unwrap();
        assert!(
            registry.entries.is_empty(),
            "legacy registry row was left behind: {:?}",
            registry.entries.keys().collect::<Vec<_>>()
        );
    }

    #[cfg(not(unix))]
    const WORKTREE_FS_UNSUPPORTED_PLATFORM_MESSAGE: &str =
        "isolated worktree filesystem operations require Unix descriptor-relative confinement";

    /// Assert the exact fail-closed non-Unix refusal for `context`.
    #[cfg(not(unix))]
    fn assert_platform_security_refusal(error: hermes_core::HermesError, context: &str) {
        match error {
            hermes_core::HermesError::Security(message) => assert_eq!(
                message, WORKTREE_FS_UNSUPPORTED_PLATFORM_MESSAGE,
                "{context}: non-Unix refusal message changed"
            ),
            other => panic!("{context}: expected the non-Unix security refusal, got {other:?}"),
        }
    }

    /// The shared non-Unix refusal must be a plain `Security` error naming the
    /// missing descriptor confinement, mirroring
    /// `pinned_cwd_unsupported_platform_error` in `hermes-terminal`.
    #[cfg(not(unix))]
    #[test]
    fn worktree_fs_unsupported_platform_error_is_a_security_refusal() {
        assert_platform_security_refusal(
            super::worktree_fs_unsupported_platform_error(),
            "shared refusal",
        );
    }

    /// Non-Unix platforms must fail closed with `Security` before any
    /// checkout creation, pathname-based metadata install, branch-ref
    /// write, or recursive removal: no checkout directory may be created,
    /// nothing may be installed into, written to, or deleted from the real
    /// repository, and the registry stays untouched.
    #[cfg(not(unix))]
    #[tokio::test]
    async fn non_unix_worktree_install_ref_and_remove_fail_closed() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        std::fs::create_dir_all(&base).unwrap();
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();

        // create: refuses before any disk access, shadow `GIT_DIR`
        // construction, or `git worktree add` run, so no checkout
        // directory is created and nothing is written into the real
        // repository.
        let error = mgr
            .create("agent-task", "agent-task", None)
            .await
            .unwrap_err();
        assert_platform_security_refusal(error, "create");
        assert!(
            !base.join("agent-task").exists(),
            "checkout directory was created despite the refusal"
        );
        assert!(
            !repo.join(".git/worktrees/agent-task").exists(),
            "metadata was installed despite the refusal"
        );
        assert!(
            !repo.join(".git/refs/heads/agent-task").exists(),
            "branch ref was written despite the refusal"
        );
        assert_eq!(
            mgr.registered_worktrees().unwrap().len(),
            0,
            "registry row was added despite the refusal"
        );

        // The install refuses immediately, even without a staged entry.
        let shadow = super::ShadowGitDir::for_repository(&repo).unwrap();
        let error = shadow
            .install_worktree(&repo, &base.join("agent-task"))
            .unwrap_err();
        assert_platform_security_refusal(error, "install_worktree");

        // remove: a native worktree created by Git itself is refused before
        // the checkout or its metadata is deleted, with and without the
        // cleanliness proof.
        let native = base.join("native-task");
        git(
            &repo,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                "native-task",
                native.to_str().unwrap(),
            ],
        );
        let error = mgr.remove("native-task", false).await.unwrap_err();
        assert_platform_security_refusal(error, "remove without force");
        let error = mgr.remove("native-task", true).await.unwrap_err();
        assert_platform_security_refusal(error, "remove with force");
        assert!(native.is_dir(), "checkout was deleted despite the refusal");
        assert!(
            repo.join(".git/worktrees/native-task").is_dir(),
            "metadata was deleted despite the refusal"
        );
    }

    #[cfg(unix)]
    #[test]
    fn kill_process_group_sync_terminates_dedicated_child_group() {
        use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};

        let mut child = Command::new("/bin/sleep")
            .arg("30")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = child.id();
        assert!(pid > 1);
        assert!(child.try_wait().unwrap().is_none());

        super::kill_process_group_sync(pid);

        let status = child.wait().unwrap();
        assert!(!status.success());
        assert!(status.signal().is_some(), "child exited normally: {status}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_git_with_limits_truncates_large_stderr() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        let err = super::run_git_with_limits(
            &repo,
            &[
                "-c",
                "alias.loud=!head -c 65536 /dev/zero | tr '\\0' x >&2; exit 2",
                "loud",
            ],
            std::time::Duration::from_secs(10),
            super::MAX_GIT_OUTPUT_BYTES,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("... (truncated)"), "{err}");
        assert!(err.chars().count() < super::MAX_GIT_STDERR_CHARS + 256);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod linked_launch_tests {
    use std::path::Path;

    use tempfile::tempdir;

    use super::{
        WorktreeManager, WorktreeResumeRecord, copy_worktree_includes, cwd_within_worktree,
        strip_windows_verbatim_prefix,
    };

    /// Canonical path in the form the manager keeps: `canonicalize` adds the
    /// `\\?\` verbatim prefix on Windows, which Git rejects.
    fn canonical(path: &Path) -> std::path::PathBuf {
        strip_windows_verbatim_prefix(&std::fs::canonicalize(path).unwrap()).into_owned()
    }

    #[test]
    fn manager_discovers_main_checkout_and_retains_linked_launch_tree() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let lane = temp.path().join("lane");
        let metadata = main.join(".git/worktrees/lane");
        std::fs::create_dir_all(&metadata).unwrap();
        std::fs::create_dir_all(lane.join("nested")).unwrap();
        std::fs::write(metadata.join("commondir"), "../..\n").unwrap();
        std::fs::write(
            metadata.join("gitdir"),
            format!("{}\n", lane.join(".git").display()),
        )
        .unwrap();
        std::fs::write(
            lane.join(".git"),
            format!("gitdir: {}\n", metadata.display()),
        )
        .unwrap();

        let manager = WorktreeManager::from_checkout(&lane.join("nested")).unwrap();

        assert_eq!(manager.repo_root(), canonical(&main));
        assert_eq!(manager.launch_checkout(), canonical(&lane));
        assert_eq!(
            manager.worktrees_base(),
            canonical(&main.join(".worktrees"))
        );
        let record = WorktreeResumeRecord {
            repo_root: manager.repo_root().to_path_buf(),
            start: manager.launch_checkout().to_path_buf(),
            branch: "lane".to_owned(),
            path: lane.clone(),
        };
        assert_eq!(record.launch_checkout(), record.start.clone());
        std::fs::remove_file(lane.join(".git")).unwrap();
        assert_eq!(record.launch_checkout(), record.repo_root.clone());
    }

    #[test]
    fn include_copy_follows_launch_settings_and_rejects_traversal() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let launch = temp.path().join("launch");
        let target = temp.path().join("target");
        std::fs::create_dir_all(main.join("shared")).unwrap();
        std::fs::create_dir_all(&launch).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(main.join("shared/data.txt"), "shared").unwrap();
        std::fs::write(launch.join("notes.txt"), "notes").unwrap();
        std::fs::write(
            launch.join(".worktreeinclude"),
            "notes.txt\nshared/\nmissing.txt\n",
        )
        .unwrap();

        copy_worktree_includes(&launch, &main, &target).unwrap();
        assert_eq!(
            std::fs::read_to_string(target.join("notes.txt")).unwrap(),
            "notes"
        );
        assert_eq!(
            std::fs::read_to_string(target.join("shared/data.txt")).unwrap(),
            "shared"
        );
        assert!(!target.join("missing.txt").exists());

        std::fs::write(launch.join(".worktreeinclude"), "../outside\n").unwrap();
        let other = temp.path().join("other");
        std::fs::create_dir(&other).unwrap();
        assert!(copy_worktree_includes(&launch, &main, &other).is_err());
        std::fs::write(launch.join(".worktreeinclude"), "..\\outside\n").unwrap();
        assert!(copy_worktree_includes(&launch, &main, &other).is_err());
        let absolute = temp.path().join("absolute-outside");
        std::fs::write(
            launch.join(".worktreeinclude"),
            format!("{}\n", absolute.display()),
        )
        .unwrap();
        assert!(copy_worktree_includes(&launch, &main, &other).is_err());
        assert!(std::fs::read_dir(other).unwrap().next().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn linked_include_folder_stays_confined_to_main_checkout() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let launch = temp.path().join("launch");
        let target = temp.path().join("target");
        let outside = temp.path().join("outside");
        for path in [&main, &launch, &target, &outside] {
            std::fs::create_dir_all(path).unwrap();
        }
        std::fs::create_dir_all(main.join("linked")).unwrap();
        std::fs::write(main.join("linked/data.txt"), "linked").unwrap();
        std::os::unix::fs::symlink(main.join("linked"), launch.join("linked")).unwrap();
        std::fs::write(launch.join(".worktreeinclude"), "linked/\n").unwrap();
        copy_worktree_includes(&launch, &main, &target).unwrap();
        assert_eq!(
            std::fs::read_to_string(target.join("linked/data.txt")).unwrap(),
            "linked"
        );

        std::fs::write(outside.join("secret.txt"), "do not copy").unwrap();
        std::os::unix::fs::symlink(&outside, launch.join("escape")).unwrap();
        std::fs::write(launch.join(".worktreeinclude"), "escape/\n").unwrap();
        let other = temp.path().join("other");
        std::fs::create_dir(&other).unwrap();
        assert!(copy_worktree_includes(&launch, &main, &other).is_err());
        assert!(!other.join("escape/secret.txt").exists());
    }

    #[test]
    fn current_and_launch_trees_have_canonical_gc_protection() {
        let temp = tempdir().unwrap();
        let tree = temp.path().join("tree");
        let other = temp.path().join("other");
        std::fs::create_dir_all(tree.join("nested")).unwrap();
        std::fs::create_dir(&other).unwrap();
        assert!(cwd_within_worktree(&tree, &tree, Path::new("")));
        assert!(cwd_within_worktree(
            &tree,
            Path::new(""),
            &tree.join("nested")
        ));
        assert!(!cwd_within_worktree(&tree, &other, &other));
        assert!(!cwd_within_worktree(&tree, &tree.join("../escape"), &other));
    }
}
