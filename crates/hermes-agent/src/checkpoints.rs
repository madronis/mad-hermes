//! Shadow-git workspace checkpoints with isolated bare storage and bounded rollback.
//!
//! Each canonicalized workspace root receives an isolated bare shadow repository under
//! `<hermes_home>/checkpoints/store/<repo_hash>`. The workspace's own `.git` directory
//! and index are never modified or created, and credential material (dotenv files,
//! shell envrc files, SSH/AWS/Kube config, secret stores, and key material), foreign
//! nested repositories, and `.gitignore`-d user artifacts are excluded from snapshots
//! and left untouched by rollback. A hostile workspace `.gitattributes` cannot
//! re-encode or abort staging: the shadow repository pins its own attribute
//! overrides ahead of every working-tree `.gitattributes` file.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex as SyncMutex, MutexGuard as SyncMutexGuard};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult, ensure_private_dir, open_regular_nofollow};
use hermes_security::Redactor;
use hermes_terminal::kill_optional_process_group;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::Mutex;
use uuid::Uuid;

/// Retained content, comparison, and checked restoration for individual files.
pub mod file_versions;

/// Default maximum number of checkpoints retained per `(workspace, session)`.
pub const DEFAULT_MAX_CHECKPOINTS: usize = 50;
/// Hard upper bound for `max_checkpoints` accepted by [`CheckpointManager::new`].
const MAX_CHECKPOINTS_LIMIT: usize = 500;
/// Maximum number of staged workspace files accepted in a single tree capture.
const MAX_WORKSPACE_FILES: usize = 10_000;
/// Maximum size of any regular file accepted into a checkpoint tree (16 MiB).
const MAX_CHECKPOINT_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum combined size of files accepted into a checkpoint tree (128 MiB).
const MAX_CHECKPOINT_TOTAL_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum serialized project metadata read when consulting the exclude cache.
const MAX_PROJECT_META_BYTES: u64 = 64 * 1024;
/// Project metadata key naming a tree with no paths hidden by `info/exclude`.
const CLEAN_EXCLUDE_TREE: &str = "clean_exclude_tree";
/// Project metadata key naming the SHA-256 digest of `info/exclude`.
const CLEAN_EXCLUDE_HASH: &str = "clean_exclude_hash";
/// Default wall-clock timeout applied to every shadow-git subprocess.
///
/// Git for Windows starts through MSYS2 and is frequently delayed by on-access
/// antivirus scanning under parallel load. On macOS, the Xcode `git` shim and
/// APFS process startup can also add latency under parallel workspace tests,
/// so both platforms get a wider bounded window without changing the tighter
/// budget on other Unix targets.
#[cfg(any(windows, target_os = "macos"))]
const GIT_TIMEOUT: Duration = Duration::from_secs(60);
#[cfg(not(any(windows, target_os = "macos")))]
const GIT_TIMEOUT: Duration = Duration::from_secs(15);
/// Grace period spent draining subprocess pipes or reaping a terminated child.
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// Default maximum stdout or stderr bytes buffered per shadow-git subprocess (256 KiB).
const MAX_GIT_OUTPUT_BYTES: usize = 256 * 1024;
/// Maximum stdout bytes for full workspace and checkpoint listings (4 MiB).
const MAX_LS_FILES_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum characters retained in a redacted git stderr excerpt.
const MAX_STDERR_CHARS: usize = 512;
/// Maximum byte length allowed for a checkpoint identifier.
const MAX_CHECKPOINT_ID_LEN: usize = 64;
/// Maximum prefix bytes kept from a sanitized session identifier before the hash suffix.
const MAX_SESSION_PREFIX_LEN: usize = 48;
/// Length of the SHA-256 hex suffix appended to sanitized session identifiers.
const SESSION_HASH_LEN: usize = 16;
/// Length of the SHA-256 hex prefix identifying a workspace shadow repository.
const REPO_HASH_LEN: usize = 32;
/// Maximum characters retained in a stored checkpoint summary.
const MAX_SUMMARY_CHARS: usize = 256;
/// Reference namespace prefix storing session checkpoints inside a bare shadow repo.
const REF_PREFIX: &str = "refs/hermes/checkpoints";
/// Maximum serialized byte budget shared by checkpoint diff statistics and patch text.
const MAX_DIFF_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum byte budget for the checkpoint diff stat section.
const MAX_DIFF_STAT_BYTES: usize = 16 * 1024;
/// Maximum byte budget for the checkpoint patch section.
const MAX_DIFF_PATCH_BYTES: usize = MAX_DIFF_OUTPUT_BYTES - MAX_DIFF_STAT_BYTES;
/// Maximum bytes of a workspace `.gitignore` parsed for top-level build-tree
/// skips; anything longer is treated as unparseable.
const MAX_GITIGNORE_PARSE_BYTES: usize = 64 * 1024;
/// Maximum bytes of the per-workspace agent-write ledger read from disk; a
/// larger (or unparseable) ledger is treated as absent, because the ledger
/// is best-effort bookkeeping and never fails a turn.
const MAX_AGENT_LEDGER_BYTES: u64 = 4 * 1024 * 1024;
/// A directory changed this recently may change again within one timestamp
/// tick (two seconds on the coarsest filesystems), so its listing is never
/// remembered by the workspace file-count guard.
const CANDIDATE_SETTLE_WINDOW_NANOS: i128 = 2_000_000_000;
/// Full re-read of a counted root this often, for filesystems that do not
/// maintain directory timestamps.
const CANDIDATE_FULL_READ_INTERVAL: Duration = Duration::from_secs(300);
/// Remembered roots for the workspace file-count guard; the least recently
/// counted root is dropped beyond it.
const MAX_CACHED_CANDIDATE_ROOTS: usize = 8;
/// Remembered directory paths per counted root; directories past the cap
/// are simply listed fresh every time.
const MAX_CACHED_CANDIDATE_PATHS: usize = 20_000;

/// Read-only patch output for one checkpoint and the current working tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointDiff {
    /// Concise per-file change statistics.
    pub stat: String,
    /// Unified diff patch text.
    pub diff: String,
    /// Whether either output section was truncated to its byte budget.
    pub truncated: bool,
}

/// Pathspecs excluding Git metadata and credential material at every workspace depth.
const STAGE_PATHSPECS: &[&str] = &[
    ".",
    ":(icase,exclude).env",
    ":(icase,glob,exclude).env.*",
    ":(icase,exclude).envrc",
    ":(icase,glob,exclude).env-*",
    ":(icase,glob,exclude)**/.env",
    ":(icase,glob,exclude)**/.env.*",
    ":(icase,glob,exclude)**/.envrc",
    ":(icase,glob,exclude)**/.env-*",
    ":(icase,exclude).git",
    ":(icase,glob,exclude).git/**",
    ":(icase,glob,exclude)**/.git",
    ":(icase,glob,exclude)**/.git/**",
    ":(icase,exclude).hermes",
    ":(icase,glob,exclude).hermes/**",
    ":(icase,glob,exclude)**/.hermes",
    ":(icase,glob,exclude)**/.hermes/**",
    ":(icase,exclude).ssh",
    ":(icase,glob,exclude).ssh/**",
    ":(icase,glob,exclude)**/.ssh",
    ":(icase,glob,exclude)**/.ssh/**",
    ":(icase,exclude).aws",
    ":(icase,glob,exclude).aws/**",
    ":(icase,glob,exclude)**/.aws",
    ":(icase,glob,exclude)**/.aws/**",
    ":(icase,exclude).kube",
    ":(icase,glob,exclude).kube/**",
    ":(icase,glob,exclude)**/.kube",
    ":(icase,glob,exclude)**/.kube/**",
    ":(icase,exclude)secrets",
    ":(icase,glob,exclude)secrets/**",
    ":(icase,glob,exclude)**/secrets",
    ":(icase,glob,exclude)**/secrets/**",
    ":(icase,exclude).npmrc",
    ":(icase,glob,exclude)**/.npmrc",
    ":(icase,exclude).netrc",
    ":(icase,glob,exclude)**/.netrc",
    ":(icase,exclude)_netrc",
    ":(icase,glob,exclude)**/_netrc",
    ":(icase,exclude).pgpass",
    ":(icase,glob,exclude)**/.pgpass",
    ":(icase,exclude).pypirc",
    ":(icase,glob,exclude)**/.pypirc",
    ":(icase,exclude).git-credentials",
    ":(icase,glob,exclude)**/.git-credentials",
    ":(icase,exclude)auth.json",
    ":(icase,glob,exclude)**/auth.json",
    ":(icase,exclude)kubeconfig",
    ":(icase,glob,exclude)**/kubeconfig",
    ":(icase,glob,exclude)*.kubeconfig",
    ":(icase,glob,exclude)**/*.kubeconfig",
    ":(icase,glob,exclude)id_rsa*",
    ":(icase,glob,exclude)**/id_rsa*",
    ":(icase,glob,exclude)id_ed25519*",
    ":(icase,glob,exclude)**/id_ed25519*",
    ":(icase,glob,exclude)id_ecdsa*",
    ":(icase,glob,exclude)**/id_ecdsa*",
    ":(icase,glob,exclude)id_dsa*",
    ":(icase,glob,exclude)**/id_dsa*",
    ":(icase,glob,exclude)*.pem",
    ":(icase,glob,exclude)**/*.pem",
    ":(icase,glob,exclude)*.key",
    ":(icase,glob,exclude)**/*.key",
    ":(icase,glob,exclude)*.p12",
    ":(icase,glob,exclude)**/*.p12",
    ":(icase,glob,exclude)*.pfx",
    ":(icase,glob,exclude)**/*.pfx",
    ":(icase,glob,exclude)*.tfstate*",
    ":(icase,glob,exclude)**/*.tfstate*",
    ":(icase,glob,exclude)*.tfvars",
    ":(icase,glob,exclude)**/*.tfvars",
    ":(icase,glob,exclude).docker/config.json",
    ":(icase,glob,exclude)**/.docker/config.json",
    ":(icase,glob,exclude).config/gh/hosts.yml",
    ":(icase,glob,exclude)**/.config/gh/hosts.yml",
    ":(icase,glob,exclude).envrc.*",
    ":(icase,glob,exclude)**/.envrc.*",
    ":(icase,glob,exclude)*.jks",
    ":(icase,glob,exclude)**/*.jks",
    ":(icase,glob,exclude)*.keystore",
    ":(icase,glob,exclude)**/*.keystore",
    ":(icase,glob,exclude).htpasswd",
    ":(icase,glob,exclude)**/.htpasswd",
];

#[cfg(windows)]
const GIT_HOOKS_PATH_NULL: &str = "core.hooksPath=NUL";
#[cfg(not(windows))]
const GIT_HOOKS_PATH_NULL: &str = "core.hooksPath=/dev/null";

#[cfg(windows)]
const GIT_CONFIG_GLOBAL_NULL: &str = "NUL";
#[cfg(not(windows))]
const GIT_CONFIG_GLOBAL_NULL: &str = "/dev/null";

/// Null device used to pin `core.attributesFile` so only the workspace's own
/// `.gitattributes` files can set attributes.
#[cfg(windows)]
const GIT_ATTRIBUTES_FILE_NULL: &str = "NUL";
#[cfg(not(windows))]
const GIT_ATTRIBUTES_FILE_NULL: &str = "/dev/null";

/// Attribute overrides pinned inside every shadow repository's
/// `info/attributes` file.
///
/// `$GIT_DIR/info/attributes` takes precedence over every `.gitattributes`
/// file in the working tree, so unsetting `working-tree-encoding` for all
/// paths keeps a hostile workspace `.gitattributes` from re-encoding staged
/// or restored files - or from aborting `git add` outright with exit 128 -
/// during snapshot, diff, and rollback. Checkpoints stay byte-exact instead
/// of inheriting the workspace's encoding conversions.
const SHADOW_INFO_ATTRIBUTES: &str = "* -working-tree-encoding\n";

#[cfg(windows)]
const SAFE_GIT_PATH: &str = "";
#[cfg(not(windows))]
const SAFE_GIT_PATH: &str = "/usr/bin:/bin";

/// Metadata describing a single persisted workspace checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointInfo {
    /// Session-scoped checkpoint identifier (`<turn>-<seq>`).
    pub id: String,
    /// Owning session identifier.
    pub session_id: String,
    /// Turn number for which this checkpoint was captured.
    pub turn: u64,
    /// Full shadow-git commit object identifier.
    pub commit: String,
    /// Unix timestamp in seconds when the checkpoint was created.
    pub created_at_epoch_secs: i64,
    /// Canonicalized workspace root directory associated with this checkpoint.
    pub workspace: PathBuf,
    /// Sanitized single-line human-readable summary recorded with the checkpoint.
    pub summary: String,
    /// User-config-ignored files preserved by the rollback that returned this record.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preserved_ignored: Vec<PathBuf>,
}

/// Compact single-line payload stored in the shadow commit subject.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointMeta {
    id: String,
    session_id: String,
    turn: u64,
    created_at_epoch_secs: i64,
    summary: String,
}

/// Internal checkpoint record paired with its full shadow-git ref name.
#[derive(Debug, Clone)]
struct CheckpointEntry {
    refname: String,
    info: CheckpointInfo,
}

/// A commit and its tree returned by one fail-closed ref lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RefTip {
    commit: String,
    tree: String,
}

/// Project metadata needed by the tree-keyed exclude cache.
#[derive(Debug, Clone, Copy)]
struct ProjectExcludeCache<'a> {
    store_root: &'a Path,
    workspace_hash: &'a str,
}

/// A staged tree and the evidence needed to update the exclude cache safely.
#[derive(Debug)]
struct StagedWorkspaceTree {
    tree_oid: String,
    /// Whether the staged delta proves the tree identical to its parent (or
    /// empty for a first capture), so `snapshot` can skip persisting it.
    delta_empty: bool,
    new_tree_clean: bool,
    exclude_digest: Option<String>,
}

/// One recorded agent write: the content digest of a file the agent wrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AgentWriteRecord {
    sha256: String,
    recorded_at_epoch_secs: i64,
}

/// Load the per-workspace agent-write ledger, or an empty map when absent.
///
/// A ledger that cannot be read (missing, symlinked, unreadable, or larger
/// than [`MAX_AGENT_LEDGER_BYTES`]) or parsed is treated as absent: the
/// ledger is best-effort bookkeeping, and a corrupt file never fails a
/// turn.
async fn load_agent_write_ledger(
    ledger_path: &Path,
) -> HermesResult<std::collections::BTreeMap<String, AgentWriteRecord>> {
    let ledger_path = ledger_path.to_owned();
    let loaded = tokio::task::spawn_blocking(move || {
        read_bounded_regular_file(&ledger_path, MAX_AGENT_LEDGER_BYTES)
    })
    .await
    .map_err(|error| HermesError::Tool(format!("agent-write ledger task failed: {error}")))?;
    match loaded {
        Some(contents) => Ok(serde_json::from_slice(&contents).unwrap_or_default()),
        None => Ok(std::collections::BTreeMap::new()),
    }
}

/// Persist the per-workspace agent-write ledger atomically.
async fn save_agent_write_ledger(
    ledger_path: &Path,
    ledger: &std::collections::BTreeMap<String, AgentWriteRecord>,
) -> HermesResult<()> {
    let serialized = serde_json::to_string(ledger)?;
    let ledger_path = ledger_path.to_owned();
    tokio::task::spawn_blocking(move || write_file_atomic(&ledger_path, serialized.as_bytes()))
        .await
        .map_err(|error| HermesError::Tool(format!("agent-write ledger task failed: {error}")))?
        .map_err(|error| HermesError::Tool(format!("agent-write ledger write failed: {error}")))
}

struct TemporaryFile {
    path: PathBuf,
    renamed: bool,
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        if !self.renamed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Write `contents` to `path` atomically through a fresh `0600` temporary
/// file and a single rename.
///
/// Concurrent readers never observe a partial file, and the rename replaces
/// whatever sits at `path` (a symlink included) instead of writing through
/// it, closing the read/write swap race on the destination.
fn write_file_atomic(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(ErrorKind::InvalidInput, "atomic write path has no parent")
    })?;
    let file_name = path.file_name().and_then(OsStr::to_str).ok_or_else(|| {
        std::io::Error::new(
            ErrorKind::InvalidInput,
            "atomic write path has no file name",
        )
    })?;
    let temporary_path = parent.join(format!(".{file_name}.{}.tmp", Uuid::new_v4()));

    let mut temporary = TemporaryFile {
        path: temporary_path,
        renamed: false,
    };
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary.path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(contents)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&temporary.path, path)?;
    temporary.renamed = true;
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

/// The SHA-256 digest of a file the agent just wrote, or `None` when it
/// cannot be read safely: missing, unreadable, a symlink, not a regular
/// file, or larger than [`MAX_CHECKPOINT_FILE_BYTES`]. Bounded reads keep a
/// tampered multi-gigabyte target from exhausting memory.
fn hash_file_for_ledger(path: &Path) -> Option<String> {
    let contents = read_bounded_regular_file(path, MAX_CHECKPOINT_FILE_BYTES)?;
    Some(Redactor::sha256_hex(&contents))
}

fn project_meta_path(store_root: &Path, workspace_hash: &str) -> PathBuf {
    store_root
        .join("projects")
        .join(format!("{workspace_hash}.json"))
}

/// Read project metadata without following a symlink or replacing malformed state.
fn read_project_meta(
    store_root: &Path,
    workspace_hash: &str,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let contents = read_bounded_regular_file(
        &project_meta_path(store_root, workspace_hash),
        MAX_PROJECT_META_BYTES,
    )?;
    let contents = contents.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&contents);
    match serde_json::from_slice(contents).ok()? {
        serde_json::Value::Object(meta) => Some(meta),
        _ => None,
    }
}

/// Create the project identity needed by future orphan pruning without healing
/// an existing unreadable or partial metadata file.
///
/// A non-UTF-8 workspace root has no serializable string form, so identity
/// creation is skipped rather than failing an otherwise valid snapshot.
fn ensure_project_meta(
    store_root: &Path,
    workspace_hash: &str,
    workspace_canon: &Path,
) -> HermesResult<()> {
    let path = project_meta_path(store_root, workspace_hash);
    match fs::symlink_metadata(&path) {
        Ok(_) => return Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            return Err(sanitize_io_error(
                "inspect checkpoint project metadata",
                error.kind(),
            ));
        }
    }
    // A non-UTF-8 workspace root has no JSON string form. Skip identity
    // creation instead of failing a snapshot that is otherwise valid; without
    // `workdir` the exclude cache stays disabled for this workspace.
    let Some(workdir) = workspace_canon.to_str() else {
        return Ok(());
    };
    let Some(parent) = path.parent() else {
        return Err(HermesError::Validation(
            "checkpoint project metadata path has no parent".to_owned(),
        ));
    };
    ensure_private_dir(parent)?;
    let serialized = serde_json::to_vec(&serde_json::json!({
        "workdir": workdir,
    }))?;
    write_file_atomic(&path, &serialized)
        .map_err(|error| sanitize_io_error("write checkpoint project metadata", error.kind()))
}

/// Record a clean tree only in complete, readable project metadata. Writing
/// just the cache keys over an unreadable or workdir-less object could erase
/// its identity and let orphan pruning delete a live project's refs.
fn record_clean_exclude(
    store_root: &Path,
    workspace_hash: &str,
    tree_oid: &str,
    exclude_digest: &str,
) {
    let Some(mut meta) = read_project_meta(store_root, workspace_hash) else {
        return;
    };
    if !meta.contains_key("workdir") {
        return;
    }
    if meta
        .get(CLEAN_EXCLUDE_TREE)
        .and_then(serde_json::Value::as_str)
        == Some(tree_oid)
        && meta
            .get(CLEAN_EXCLUDE_HASH)
            .and_then(serde_json::Value::as_str)
            == Some(exclude_digest)
    {
        return;
    }
    meta.insert(
        CLEAN_EXCLUDE_TREE.to_owned(),
        serde_json::Value::String(tree_oid.to_owned()),
    );
    meta.insert(
        CLEAN_EXCLUDE_HASH.to_owned(),
        serde_json::Value::String(exclude_digest.to_owned()),
    );
    let serialized = match serde_json::to_vec(&serde_json::Value::Object(meta)) {
        Ok(serialized) => serialized,
        Err(error) => {
            tracing::debug!(%error, "could not serialize checkpoint exclude state");
            return;
        }
    };
    if let Err(error) =
        write_file_atomic(&project_meta_path(store_root, workspace_hash), &serialized)
    {
        tracing::debug!(
            error = %sanitize_io_error("write checkpoint exclude state", error.kind()),
            "could not record checkpoint exclude state"
        );
    }
}

/// The one on-disk size-cap predicate. An unstattable path is not oversize,
/// and `lstat` keeps a symlink's own link length from ever following an
/// external target outside the workspace.
fn size_exceeds(path: &Path, cap_bytes: u64) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.len() > cap_bytes)
}

/// Whether a NUL-separated `diff-index --name-status` delta contains only
/// modifications and deletions. Additions, type changes, copies, and renames
/// can introduce a newly ignored path and therefore cannot prove cleanliness.
fn keeps_paths_clean(name_status_z: &[u8]) -> bool {
    name_status_z
        .split(|&byte| byte == 0)
        .step_by(2)
        .all(|status| status.is_empty() || status == b"M" || status == b"D")
}

/// Read a regular file without following symlinks, refusing anything whose
/// content could exceed `max_bytes`.
///
/// The leaf is refused before the path is touched (a FIFO would block the
/// open indefinitely), then opened with `O_NOFOLLOW` and re-verified through
/// the opened descriptor, and the read is capped chunk by chunk - so a path
/// swapped for a symlink, or a file growing past the bound mid-read, yields
/// `None` instead of following the link or loading unbounded bytes. `None`
/// is the universal "no usable content" answer: missing, unreadable, not a
/// regular file, or over-budget.
fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let initial = fs::symlink_metadata(path).ok()?;
    if !initial.is_file() || initial.len() > max_bytes {
        return None;
    }
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_o_nofollow())
            .open(path)
            .ok()?
    };
    #[cfg(not(unix))]
    let mut file = {
        if fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return None;
        }
        fs::OpenOptions::new().read(true).open(path).ok()?
    };
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > max_bytes {
        return None;
    }
    let max_len = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    let mut contents =
        Vec::with_capacity(usize::try_from(metadata.len()).unwrap_or(0).min(64 * 1024));
    let mut chunk = [0_u8; 8192];
    loop {
        let read = file.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        if contents.len().saturating_add(read) > max_len {
            return None;
        }
        contents.extend_from_slice(&chunk[..read]);
    }
    Some(contents)
}

/// Canonicalize `path`, or the deepest prefix of it that exists, with the
/// unresolved remainder re-joined verbatim.
///
/// A missing leaf (or a broken symlink) therefore still resolves through
/// interior symlinks and symlinked root aliases, so containment and key
/// derivation see the same canonical spelling whether or not the leaf
/// currently exists.
fn resolve_existing_prefix(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return canonical;
    }
    let mut resolved = PathBuf::new();
    let mut unresolved = PathBuf::new();
    for component in path.components() {
        if unresolved.as_os_str().is_empty()
            && let Ok(canonical) = fs::canonicalize(resolved.join(component))
        {
            resolved = canonical;
            continue;
        }
        unresolved.push(component);
    }
    resolved.push(&unresolved);
    resolved
}

/// Resolve an agent-written `path` against the workspace root into its
/// ledger key and the workspace-rooted target to hash.
///
/// The key is strictly workspace-relative: a path is resolved through its
/// deepest existing prefix (so a workspace reached through a symlinked alias
/// still lands inside the root), then validated to sit under the workspace
/// root, and any traversal or otherwise non-normal component is rejected -
/// ledger keys can never address files outside the workspace.
fn resolve_workspace_ledger_path(
    workspace_canon: &Path,
    path: &Path,
) -> HermesResult<(String, PathBuf)> {
    if !path.is_absolute()
        && path
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(
            "agent-write path must not contain traversal components".to_owned(),
        ));
    }
    let candidate = if path.is_absolute() {
        resolve_existing_prefix(path)
    } else {
        resolve_existing_prefix(&workspace_canon.join(path))
    };
    let relative = candidate.strip_prefix(workspace_canon).map_err(|_| {
        HermesError::Security("agent-write path escapes its workspace root".to_owned())
    })?;
    let mut key = PathBuf::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => key.push(part),
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => {
                return Err(HermesError::Security(
                    "agent-write path must not contain traversal components".to_owned(),
                ));
            }
        }
    }
    if key.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "agent-write path must name a workspace file".to_owned(),
        ));
    }
    let Some(key) = key.to_str() else {
        return Err(HermesError::Validation(
            "agent-write path must be valid UTF-8".to_owned(),
        ));
    };
    Ok((key.to_owned(), workspace_canon.join(relative)))
}

/// Parameters describing one isolated `git` subprocess invocation.
struct GitInvocation<'a> {
    binary: &'a Path,
    shadow_dir: &'a Path,
    workspace: Option<&'a Path>,
    cwd: &'a Path,
    index_file: Option<&'a Path>,
    args: Vec<OsString>,
}

/// Signals a spawned child's process group if the subprocess is cancelled or times out.
struct ProcessGroupGuard {
    pgid: Option<u32>,
}

impl ProcessGroupGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid }
    }

    fn kill_now(&mut self) {
        kill_optional_process_group(self.pgid.take());
    }

    const fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Removes a temporary `GIT_INDEX_FILE` and any stale `.lock` sibling on drop.
struct IndexFileGuard {
    path: PathBuf,
}

impl IndexFileGuard {
    fn new(shadow_dir: &Path) -> Self {
        Self {
            path: shadow_dir.join(format!("index-{}.tmp", Uuid::new_v4())),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for IndexFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let mut lock_path = self.path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let _ = fs::remove_file(Path::new(&lock_path));
    }
}

/// Return the exact `O_NOFOLLOW` value for the target Unix ABI.
#[cfg(unix)]
pub(crate) const fn unix_o_nofollow() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "visionos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const VALUE: i32 = 0o400;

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
    const VALUE: i32 = 0o100_000;

    #[cfg(all(
        target_os = "linux",
        any(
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
    ))]
    const VALUE: i32 = 0o400_000;

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const VALUE: i32 = 0o400_000;

    #[cfg(any(target_os = "solaris", target_os = "illumos"))]
    const VALUE: i32 = 0o400_000;

    #[cfg(target_os = "haiku")]
    const VALUE: i32 = 0x0008_0000;

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "visionos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "solaris",
        target_os = "illumos",
        target_os = "haiku",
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
    compile_error!("unsupported Unix target for O_NOFOLLOW");

    VALUE
}

/// Serializes checkpoint operations across processes until the owned file is dropped.
struct WorkspaceFileLock {
    _file: fs::File,
}

impl WorkspaceFileLock {
    #[cfg(unix)]
    fn acquire(path: &Path) -> HermesResult<Self> {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let mut options = fs::OpenOptions::new();
        options
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(unix_o_nofollow());
        let file = options
            .open(path)
            .map_err(|error| sanitize_io_error("open checkpoint workspace lock", error.kind()))?;
        if !file
            .metadata()
            .map_err(|error| sanitize_io_error("inspect checkpoint workspace lock", error.kind()))?
            .is_file()
        {
            return Err(HermesError::Security(
                "checkpoint workspace lock is not a regular file".to_owned(),
            ));
        }
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|error| {
                sanitize_io_error("protect checkpoint workspace lock", error.kind())
            })?;
        file.lock()
            .map_err(|error| sanitize_io_error("lock checkpoint workspace", error.kind()))?;
        Ok(Self { _file: file })
    }

    #[cfg(not(unix))]
    fn acquire(path: &Path) -> HermesResult<Self> {
        if fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(HermesError::Security(
                "refusing symlink checkpoint workspace lock".to_owned(),
            ));
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path)
            .map_err(|error| sanitize_io_error("open checkpoint workspace lock", error.kind()))?;
        file.lock()
            .map_err(|error| sanitize_io_error("lock checkpoint workspace", error.kind()))?;
        Ok(Self { _file: file })
    }
}

/// Maximum bytes read from a shadow repository's `info/attributes` file.
const MAX_SHADOW_ATTRIBUTES_BYTES: u64 = 4096;

/// Pin the shadow repository's attribute overrides.
///
/// Installs [`SHADOW_INFO_ATTRIBUTES`] into the shadow repository's
/// `info/attributes`, which git consults ahead of every `.gitattributes`
/// file in the working tree - neutralizing hostile `working-tree-encoding`
/// attributes without touching the workspace. Idempotent: the file is
/// rewritten only when missing or altered, opened without following symlinks
/// and bounded to [`MAX_SHADOW_ATTRIBUTES_BYTES`] bytes so symlinks,
/// non-regular files, and oversized files are rejected explicitly. This
/// touches only the shadow repository's own private state, never the
/// workspace or checkpoint refs.
fn ensure_shadow_attributes(shadow_dir: &Path) -> HermesResult<()> {
    let info_dir = shadow_dir.join("info");
    ensure_private_dir(&info_dir)?;
    let attributes_path = info_dir.join("attributes");
    let current = match open_regular_nofollow(
        &attributes_path,
        "shadow repository attributes",
        false,
    ) {
        Ok(Some((file, _metadata))) => {
            let mut contents = Vec::new();
            file.take(MAX_SHADOW_ATTRIBUTES_BYTES + 1)
                .read_to_end(&mut contents)
                .map_err(|error| {
                    sanitize_io_error("read shadow repository attributes", error.kind())
                })?;
            if u64::try_from(contents.len()).unwrap_or(u64::MAX) > MAX_SHADOW_ATTRIBUTES_BYTES {
                return Err(HermesError::Validation(format!(
                    "shadow repository attributes exceed the {MAX_SHADOW_ATTRIBUTES_BYTES}-byte limit"
                )));
            }
            contents
        }
        Ok(None) => Vec::new(),
        Err(HermesError::Io(error)) => {
            return Err(sanitize_io_error(
                "open shadow repository attributes",
                error.kind(),
            ));
        }
        Err(error) => return Err(error),
    };
    if current.as_slice() == SHADOW_INFO_ATTRIBUTES.as_bytes() {
        return Ok(());
    }
    write_file_atomic(&attributes_path, SHADOW_INFO_ATTRIBUTES.as_bytes())
        .map_err(|error| sanitize_io_error("write shadow repository attributes", error.kind()))
}

/// Ensure the shadow repository always has a regular `info/exclude` file.
fn ensure_shadow_excludes(shadow_dir: &Path) -> HermesResult<()> {
    let info_dir = shadow_dir.join("info");
    ensure_private_dir(&info_dir)?;
    let exclude_path = info_dir.join("exclude");
    match fs::symlink_metadata(&exclude_path) {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(HermesError::Validation(
            "shadow repository exclude file is not regular".to_owned(),
        )),
        Err(error) if error.kind() == ErrorKind::NotFound => write_file_atomic(&exclude_path, b"")
            .map_err(|error| sanitize_io_error("write shadow repository excludes", error.kind())),
        Err(error) => Err(sanitize_io_error(
            "inspect shadow repository excludes",
            error.kind(),
        )),
    }
}

fn info_exclude_digest(shadow_dir: &Path) -> Option<String> {
    read_bounded_regular_file(
        &shadow_dir.join("info").join("exclude"),
        MAX_PROJECT_META_BYTES,
    )
    .map(|contents| Redactor::sha256_hex(&contents))
}

/// Holds both checkpoint store locks for one complete storage operation.
pub(crate) struct CheckpointStoreGuard<'a> {
    _process: tokio::sync::MutexGuard<'a, ()>,
    _file: WorkspaceFileLock,
}

/// Manages per-workspace bare shadow-git checkpoints scoped by session.
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    hermes_home: PathBuf,
    max_checkpoints: usize,
    max_workspace_files: usize,
    lock: Arc<Mutex<()>>,
}

impl CheckpointManager {
    /// Construct a checkpoint manager rooted at `hermes_home`.
    ///
    /// `max_checkpoints` is clamped to `1..=500` (use [`DEFAULT_MAX_CHECKPOINTS`] for the
    /// default cap of `50`). Missing store directories are created lazily with `0700`
    /// permissions on the first lock-acquiring store operation (such as [`Self::snapshot`],
    /// [`Self::list`], [`Self::diff`], or [`Self::rollback`]).
    pub fn new(hermes_home: PathBuf, max_checkpoints: usize) -> HermesResult<Self> {
        reject_parent_dir(&hermes_home, "hermes home")?;
        let _ = reject_symlink_dir_if_exists(&hermes_home, "hermes home")?;
        let hermes_home = if hermes_home.is_absolute() {
            hermes_home
        } else {
            std::env::current_dir()
                .map_err(|error| sanitize_io_error("resolve current directory", error.kind()))?
                .join(hermes_home)
        };
        Ok(Self {
            hermes_home,
            max_checkpoints: max_checkpoints.clamp(1, MAX_CHECKPOINTS_LIMIT),
            max_workspace_files: MAX_WORKSPACE_FILES,
            lock: Arc::new(Mutex::new(())),
        })
    }

    /// Return the clamped per-session checkpoint retention limit.
    pub const fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Serialize a complete checkpoint operation in this process and across processes.
    pub(crate) async fn lock_store(
        &self,
        workspace_canon: &Path,
    ) -> HermesResult<CheckpointStoreGuard<'_>> {
        let process = self.lock.lock().await;
        let file = self.acquire_workspace_file_lock(workspace_canon).await?;
        Ok(CheckpointStoreGuard {
            _process: process,
            _file: file,
        })
    }

    async fn acquire_workspace_file_lock(
        &self,
        workspace_canon: &Path,
    ) -> HermesResult<WorkspaceFileLock> {
        let checkpoints_root = self.checkpoints_root();
        let store_root = self.store_root();
        let lock_path = store_root.join(format!("{}.lock", workspace_repo_hash(workspace_canon)));
        tokio::task::spawn_blocking(move || {
            ensure_private_dir(&checkpoints_root)?;
            ensure_private_dir(&store_root)?;
            WorkspaceFileLock::acquire(&lock_path)
        })
        .await
        .map_err(|error| HermesError::Tool(format!("checkpoint lock task failed: {error}")))?
    }

    /// Check for an already captured turn without creating a repository,
    /// project metadata, or any other checkpoint state.
    async fn checkpoint_exists_for_turn(
        &self,
        workspace_canon: &Path,
        session_id: &str,
        sanitized_session: &str,
        turn: u64,
    ) -> HermesResult<bool> {
        let Some(shadow_dir) = self.initialized_shadow_dir(workspace_canon)? else {
            return Ok(false);
        };
        let git = resolve_git_binary()?;
        let existing = list_locked(
            &git,
            &shadow_dir,
            workspace_canon,
            session_id,
            sanitized_session,
        )
        .await?;
        Ok(existing.iter().any(|entry| entry.info.turn == turn))
    }

    async fn oversized_workspace_error(&self, workspace_canon: &Path) -> HermesError {
        // A size refusal must not register the root as a project: a
        // registered root claims every write below it, so none would
        // get a snapshot.
        tracing::debug!(
            limit = self.max_workspace_files,
            workspace = %workspace_canon.display(),
            "checkpoint skipped: workspace exceeds the checkpoint file limit"
        );
        self.forget_refused_project_meta(workspace_canon).await;
        HermesError::Validation(format!(
            "workspace contains more than {} checkpoint files",
            self.max_workspace_files
        ))
    }

    /// Capture a shadow-git snapshot of `workspace` for `(session_id, turn)`.
    ///
    /// Returns `Ok(None)` when a checkpoint already exists for `(session_id, turn)`
    /// (at most one snapshot per turn), when the staged workspace tree matches the
    /// session's most recent checkpoint, or when exclusions and size limits leave a
    /// first take empty. Enforces the workspace file count ceiling and prunes oldest
    /// checkpoints beyond `max_checkpoints`. The ceiling is pre-checked through a
    /// directory-stamp cache before any lock is taken. A cached size refusal is
    /// confirmed by a fresh walk, and an oversized root is never registered.
    pub async fn snapshot(
        &self,
        workspace: &Path,
        session_id: &str,
        turn: u64,
        summary: &str,
    ) -> HermesResult<Option<CheckpointInfo>> {
        self.snapshot_inner(
            workspace,
            session_id,
            Some(turn),
            summary,
            true,
            false,
            false,
        )
        .await
    }

    /// Capture a safety snapshot while the caller holds [`Self::lock_store`].
    pub(crate) async fn take(
        &self,
        workspace: &Path,
        session_id: &str,
        summary: &str,
        prune: bool,
    ) -> HermesResult<Option<CheckpointInfo>> {
        self.snapshot_inner(workspace, session_id, None, summary, prune, true, true)
            .await
    }

    async fn prepare_snapshot(
        &self,
        workspace: &Path,
        session_id: &str,
        requested_turn: Option<u64>,
        fresh_count: bool,
    ) -> HermesResult<Option<(String, PathBuf, bool)>> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let workspace_canon = validate_workspace(workspace)?;
        if let Some(turn) = requested_turn
            && self
                .checkpoint_exists_for_turn(&workspace_canon, session_id, &sanitized_session, turn)
                .await?
        {
            return Ok(None);
        }
        // Counted before the store lock, which never waits: a slow walk
        // under it cost every other session its snapshot.
        let oversized =
            count_workspace_candidates(&workspace_canon, self.max_workspace_files, fresh_count)
                > self.max_workspace_files
                && (fresh_count
                    || count_workspace_candidates(
                        &workspace_canon,
                        self.max_workspace_files,
                        true,
                    ) > self.max_workspace_files);
        Ok(Some((sanitized_session, workspace_canon, oversized)))
    }

    fn next_checkpoint_identity(
        requested_turn: Option<u64>,
        existing: &[CheckpointEntry],
    ) -> (u64, String) {
        if let Some(turn) = requested_turn {
            (turn, format!("{turn}-1"))
        } else {
            let turn = existing.first().map_or(1, |entry| entry.info.turn);
            let sequence = existing
                .iter()
                .filter(|entry| entry.info.turn == turn)
                .filter_map(|entry| checkpoint_id_sequence(&entry.info.id))
                .max()
                .map_or(1, |sequence| sequence.saturating_add(1));
            (turn, format!("{turn}-{sequence}"))
        }
    }

    async fn snapshot_inner(
        &self,
        workspace: &Path,
        session_id: &str,
        requested_turn: Option<u64>,
        summary: &str,
        prune: bool,
        fresh_count: bool,
        already_locked: bool,
    ) -> HermesResult<Option<CheckpointInfo>> {
        let Some((sanitized_session, workspace_canon, oversized)) = self
            .prepare_snapshot(workspace, session_id, requested_turn, fresh_count)
            .await?
        else {
            return Ok(None);
        };
        let _locks = if already_locked {
            None
        } else {
            Some((
                self.lock.lock().await,
                self.acquire_workspace_file_lock(&workspace_canon).await?,
            ))
        };
        if oversized {
            if let Some(turn) = requested_turn
                && self
                    .checkpoint_exists_for_turn(
                        &workspace_canon,
                        session_id,
                        &sanitized_session,
                        turn,
                    )
                    .await?
            {
                return Ok(None);
            }
            return Err(self.oversized_workspace_error(&workspace_canon).await);
        }
        let git = resolve_git_binary()?;
        let shadow_dir = self.ensure_shadow_repo(&git, &workspace_canon).await?;

        let existing = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        if requested_turn.is_some_and(|turn| existing.iter().any(|entry| entry.info.turn == turn)) {
            return Ok(None);
        }

        let (turn, id) = Self::next_checkpoint_identity(requested_turn, &existing);
        let full_ref = Self::checkpoint_ref(&sanitized_session, &id);
        let target_tip = ref_tip(&git, &shadow_dir, &workspace_canon, &full_ref).await?;
        if target_tip.is_some() {
            return Ok(None);
        }
        let parent = match existing.first() {
            Some(latest) => {
                ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &latest.refname).await?
            }
            None => None,
        };
        let store_root = self.store_root();
        let workspace_hash = workspace_repo_hash(&workspace_canon);
        ensure_project_meta(&store_root, &workspace_hash, &workspace_canon)?;
        let cache = ProjectExcludeCache {
            store_root: &store_root,
            workspace_hash: &workspace_hash,
        };
        let staged = stage_workspace_tree_internal(
            &git,
            &shadow_dir,
            &workspace_canon,
            self.max_workspace_files,
            parent.as_ref(),
            Some(cache),
            MAX_CHECKPOINT_FILE_BYTES,
            MAX_CHECKPOINT_TOTAL_BYTES,
        )
        .await?;
        if staged.delta_empty {
            return Ok(None);
        }
        let tree_oid = &staged.tree_oid;
        let created_at_epoch_secs = OffsetDateTime::now_utc().unix_timestamp();
        let clean_summary = redact_summary(summary);
        let meta = CheckpointMeta {
            id: id.clone(),
            session_id: session_id.to_owned(),
            turn,
            created_at_epoch_secs,
            summary: clean_summary.clone(),
        };
        let meta_json = serde_json::to_string(&meta)?;
        let commit = commit_checkpoint_tree(
            &git,
            &shadow_dir,
            &workspace_canon,
            tree_oid,
            parent.as_ref(),
            &meta_json,
        )
        .await?;

        let _ = run_git(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: checkpoint_update_ref_args(&full_ref, &commit, target_tip.as_deref()),
            },
            "update-ref",
        )
        .await?;
        if staged.new_tree_clean
            && let Some(exclude_digest) = &staged.exclude_digest
        {
            record_clean_exclude(
                &store_root,
                &workspace_hash,
                &staged.tree_oid,
                exclude_digest,
            );
        }

        if prune {
            let _ = prune_locked(
                &git,
                &shadow_dir,
                &workspace_canon,
                session_id,
                &sanitized_session,
                self.max_checkpoints,
            )
            .await?;
        }

        Ok(Some(CheckpointInfo {
            id,
            session_id: session_id.to_owned(),
            turn,
            commit,
            created_at_epoch_secs,
            workspace: workspace_canon,
            summary: clean_summary,
            preserved_ignored: Vec::new(),
        }))
    }

    /// List checkpoints for `(workspace, session_id)` ordered newest first.
    ///
    /// The working directory is resolved to the project directory its
    /// checkpoints are filed under first ([`Self::checkpoint_dir_for`]), so a
    /// chat that started in a project subfolder lists the checkpoints its
    /// edits made. This method never modifies workspace files or checkpoint
    /// refs and returns an empty vector when no shadow repository exists for
    /// that project directory yet.
    pub async fn list(
        &self,
        workspace: &Path,
        session_id: &str,
    ) -> HermesResult<Vec<CheckpointInfo>> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = self.checkpoint_root_for(workspace)?;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Ok(Vec::new());
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        Ok(entries.into_iter().map(|entry| entry.info).collect())
    }

    /// Record the content digest of a file the agent just successfully wrote.
    ///
    /// Feeds the agent-write ledger used by safe-mode restores: at restore
    /// time, a file whose current content no longer matches the recorded
    /// digest was hand-edited by the user after the agent last touched it,
    /// and is skipped instead of clobbered. `path` may be absolute (under
    /// the workspace root) or workspace-relative, is validated to name a
    /// file strictly inside the workspace, and is keyed workspace-relatively.
    /// A target that cannot be read safely (missing, symlinked, or over the
    /// checkpoint per-file limit) records nothing; the ledger is best-effort
    /// bookkeeping and never fails a turn through anything but a storage
    /// fault. The whole read-modify-write runs under the workspace's
    /// cross-process lock. Hosted callers never reach this method: their
    /// write targets live in the agent's sandbox, not this host.
    pub async fn record_agent_write(&self, workspace: &Path, path: &Path) -> HermesResult<()> {
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let (key, target) = resolve_workspace_ledger_path(&workspace_canon, path)?;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        let digest = tokio::task::spawn_blocking(move || hash_file_for_ledger(&target))
            .await
            .map_err(|error| {
                HermesError::Tool(format!("agent-write ledger task failed: {error}"))
            })?;
        let Some(digest) = digest else {
            return Ok(());
        };
        let ledger_path = self.agent_write_ledger_path(&workspace_canon)?;
        let mut ledger = load_agent_write_ledger(&ledger_path).await?;
        let record = AgentWriteRecord {
            sha256: digest,
            recorded_at_epoch_secs: OffsetDateTime::now_utc().unix_timestamp(),
        };
        if ledger
            .get(&key)
            .is_none_or(|existing| existing.sha256 != record.sha256)
        {
            ledger.insert(key, record);
            save_agent_write_ledger(&ledger_path, &ledger).await?;
        }
        Ok(())
    }

    /// The recorded digest of the agent's last write to `path`, if any.
    ///
    /// `path` is resolved exactly like [`Self::record_agent_write`]
    /// (absolute under the workspace root, or workspace-relative). `None`
    /// when no ledger entry exists for the path (the agent never wrote it,
    /// or the write predated the ledger).
    pub async fn agent_write_digest(
        &self,
        workspace: &Path,
        path: &Path,
    ) -> HermesResult<Option<String>> {
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let (key, _target) = resolve_workspace_ledger_path(&workspace_canon, path)?;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        let ledger_path = self.agent_write_ledger_path(&workspace_canon)?;
        let ledger = load_agent_write_ledger(&ledger_path).await?;
        Ok(ledger.get(&key).map(|record| record.sha256.clone()))
    }

    /// Path of the per-workspace agent-write ledger, creating its directories.
    fn agent_write_ledger_path(&self, workspace_canon: &Path) -> HermesResult<PathBuf> {
        let checkpoints_root = self.checkpoints_root();
        let store_root = self.store_root();
        ensure_private_dir(&checkpoints_root)?;
        ensure_private_dir(&store_root)?;
        Ok(store_root.join(format!(
            "{}.agent-writes.json",
            workspace_repo_hash(workspace_canon)
        )))
    }

    /// Render the diff from one session-owned checkpoint to the working tree.
    ///
    /// The method never changes workspace files, refs, the workspace's own Git state, or
    /// checkpoint metadata. Current contents are captured through a self-cleaning temporary
    /// index, and Git compares tree objects without a shell using the snapshot path exclusions.
    /// The working directory is resolved like [`Self::list`] does, and the diff
    /// names paths relative to that project directory.
    pub async fn diff(
        &self,
        workspace: &Path,
        session_id: &str,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointDiff> {
        validate_checkpoint_id(checkpoint_id)?;
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = self.checkpoint_root_for(workspace)?;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Err(HermesError::NotFound(
                "checkpoint not found for session".to_owned(),
            ));
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        let commit = entries
            .iter()
            .find(|entry| entry.info.id == checkpoint_id)
            .map(|entry| entry.info.commit.clone())
            .ok_or_else(|| HermesError::NotFound("checkpoint not found for session".to_owned()))?;
        render_checkpoint_diff(
            &git,
            &shadow_dir,
            &workspace_canon,
            &commit,
            self.max_workspace_files,
        )
        .await
    }

    /// Render cumulative changes since the session's earliest retained checkpoint.
    ///
    /// Returns `Ok(None)` when no checkpoint exists. The output is bounded and
    /// excludes dotenv files exactly like [`Self::diff`], whose working
    /// directory resolution it shares.
    pub async fn session_diff(
        &self,
        workspace: &Path,
        session_id: &str,
    ) -> HermesResult<Option<CheckpointDiff>> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = self.checkpoint_root_for(workspace)?;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Ok(None);
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        let Some(earliest) = entries.last() else {
            return Ok(None);
        };
        render_checkpoint_diff(
            &git,
            &shadow_dir,
            &workspace_canon,
            &earliest.info.commit,
            self.max_workspace_files,
        )
        .await
        .map(Some)
    }

    /// Restore `workspace` to a prior checkpoint belonging to `session_id`.
    ///
    /// `checkpoint_id` is strictly validated (1..=64 ASCII alphanumeric, `-`, or `_`
    /// characters, not starting with `-`) and must exist inside `session_id`'s ref
    /// namespace; cross-session identifiers and arbitrary git refspecs are rejected.
    ///
    /// Tracked files are restored via `git checkout --force <commit> --` with the
    /// same credential-excluding pathspecs used for capture, skipped when no
    /// tracked entry remains restorable (an empty target tree, or every
    /// tracked path replaced by an ignored directory). Files added after the
    /// checkpoint are removed only when reported by
    /// `git diff --no-renames --name-only --diff-filter=A -z` against
    /// the current non-ignored working tree, and protected credential paths
    /// are never removed. A tracked file whose path is currently occupied
    /// by an ignored directory is simply not restored over it. Destructive
    /// `git clean -fdx` is never invoked, leaving `.git`, credential files,
    /// and ignored artifacts untouched.
    ///
    /// The working directory is resolved to the project directory its
    /// checkpoints are filed under first ([`Self::checkpoint_dir_for`]), so a
    /// chat that started in a project subfolder restores the checkpoints its
    /// edits made. When the working directory is a strict subfolder of that
    /// directory, the restore covers the folder alone (the selection `.`),
    /// so the chat's own rollback never reverts files outside the directory it
    /// works in. [`Self::rollback_paths`] restores individual files or folders.
    ///
    /// # Caller Invariant (`0b3996702cf`)
    ///
    /// Callers must **never** invoke `rollback` on a read-only RPC reader path, and
    /// must preserve kept turns prior to the rolled-back turn in session storage.
    pub async fn rollback(
        &self,
        workspace: &Path,
        session_id: &str,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        self.rollback_inner(workspace, session_id, checkpoint_id, None)
            .await
    }

    /// Restore only the files `file_path` selects to a prior checkpoint.
    ///
    /// `file_path` is relative to the chat's working directory (`workspace`),
    /// spelled the way [`Self::diff`] prints it: a file, a folder, `.` for the
    /// chat's own folder, a pattern, or a pathspec carrying its own magic. From
    /// a subfolder of the checkpoint directory, a plain name the checkpoint
    /// holds at the root wins over a same-named file inside the folder, while
    /// `./name` always stays inside the folder. A selection that is blank,
    /// absolute, or climbs out of the working directory or the checkpoint
    /// directory is refused before anything is read or written, and so is one
    /// that names nothing the checkpoint holds.
    ///
    /// Within the selection the restore behaves exactly like [`Self::rollback`]:
    /// the files the checkpoint tracks are restored, the files added after it
    /// are removed, and credential material is never touched.
    pub async fn rollback_paths(
        &self,
        workspace: &Path,
        session_id: &str,
        checkpoint_id: &str,
        file_path: &str,
    ) -> HermesResult<CheckpointInfo> {
        validate_selection(file_path)?;
        self.rollback_inner(workspace, session_id, checkpoint_id, Some(file_path))
            .await
    }

    async fn rollback_inner(
        &self,
        workspace: &Path,
        session_id: &str,
        checkpoint_id: &str,
        file_path: Option<&str>,
    ) -> HermesResult<CheckpointInfo> {
        validate_checkpoint_id(checkpoint_id)?;
        let sanitized_session = sanitize_session_id(session_id)?;
        let cwd_dir = validate_workspace(workspace)?;
        let workspace_canon = self.checkpoint_dir_for(&cwd_dir)?;
        // Counted afresh before the store lock: the tree this restore is
        // about to replace holds the user's own edits, so a stale
        // timestamp must never be what refuses it.
        let oversized =
            count_workspace_candidates(&workspace_canon, self.max_workspace_files, true)
                > self.max_workspace_files;
        let _guard = self.lock.lock().await;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        if oversized {
            return Err(HermesError::Validation(format!(
                "workspace contains more than {} checkpoint files",
                self.max_workspace_files
            )));
        }
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Err(HermesError::NotFound(format!(
                "checkpoint '{checkpoint_id}' not found for session"
            )));
        };
        let git = resolve_git_binary()?;
        let target = rollback_target(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
            checkpoint_id,
        )
        .await?;

        let current_tree = stage_workspace_tree(
            &git,
            &shadow_dir,
            &workspace_canon,
            self.max_workspace_files,
        )
        .await?;
        let selection = restore_selection(
            &git,
            &shadow_dir,
            &cwd_dir,
            &workspace_canon,
            &target.info.commit,
            file_path,
        )
        .await?;
        let (mut added_paths, tracked_paths, checkout_file_paths) =
            if let Some(selection) = &selection {
                let plans = rollback_selection_plans(
                    &git,
                    &shadow_dir,
                    &workspace_canon,
                    &target.info.commit,
                    &current_tree,
                    &selection.pathspec,
                )
                .await?;
                if plans.tracked_paths.is_empty() {
                    return Err(HermesError::NotFound(format!(
                        "selection `{}` names nothing in checkpoint '{checkpoint_id}'",
                        selection.path
                    )));
                }
                (plans.added_paths, plans.tracked_paths, plans.checkout_files)
            } else {
                rollback_path_plans(
                    &git,
                    &shadow_dir,
                    &workspace_canon,
                    &target.info.commit,
                    &current_tree,
                )
                .await?
            };
        let candidates = added_paths
            .iter()
            .chain(tracked_paths.iter())
            .cloned()
            .collect::<Vec<_>>();
        let preserved_ignored = if file_path.is_none() {
            config_ignored(&git, &shadow_dir, &workspace_canon, &candidates).await
        } else {
            HashSet::new()
        };
        added_paths.retain(|path| !preserved_ignored.contains(path));

        // A forced checkout throws away untracked files and directories in the
        // way of the paths it writes, so a directory sitting where the
        // checkpoint tracks a file would be destroyed with everything inside
        // it. Refuse before any workspace mutation when that would destroy
        // credential material the snapshot never captured; an ignored
        // directory is instead excluded from the checkout and left in place.
        let mut skipped_checkout_paths = untouchable_checkout_directories(
            &workspace_canon,
            &checkout_file_paths,
            self.max_workspace_files,
        )?;
        skipped_checkout_paths.extend(preserved_ignored.iter().cloned());
        skipped_checkout_paths.sort();
        skipped_checkout_paths.dedup();
        // The checkout only runs while at least one tracked entry stays
        // restorable: once the staging pathspecs and the skipped paths
        // exclude every entry, `git checkout --force` matches nothing and
        // exits 1, failing the rollback only after the removals below had
        // already mutated the workspace. User-info and global excludes are
        // skipped here too, including when an outer repository ignores the
        // project directory itself.
        let has_restorable_entries = tracked_paths.iter().any(|rel_path| {
            !is_stage_excluded_rel_path(rel_path) && !skipped_checkout_paths.contains(rel_path)
        });

        // Remove post-checkpoint files before restoring tracked paths: a
        // restored file, directory, or symlink can otherwise sit at (or above)
        // an added path, making this safe removal abort the rollback mid-way
        // with a security error after the workspace was already restored.
        for rel_path in &added_paths {
            remove_workspace_file_safely(&workspace_canon, rel_path)?;
        }

        if has_restorable_entries {
            checkout_rollback(
                &git,
                &shadow_dir,
                &workspace_canon,
                &target.info.commit,
                selection.as_ref(),
                &skipped_checkout_paths,
            )
            .await?;
        }

        let mut info = target.info;
        info.preserved_ignored = preserved_ignored.into_iter().collect::<Vec<_>>();
        info.preserved_ignored.sort();
        Ok(info)
    }

    /// Delete the oldest checkpoints for `(workspace, session_id)` exceeding
    /// `max_checkpoints`, returning the number of removed references.
    pub async fn prune(&self, workspace: &Path, session_id: &str) -> HermesResult<usize> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let _file_guard = self.acquire_workspace_file_lock(&workspace_canon).await?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Ok(0);
        };
        let git = resolve_git_binary()?;
        prune_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
            self.max_checkpoints,
        )
        .await
    }

    fn checkpoints_root(&self) -> PathBuf {
        self.hermes_home.join("checkpoints")
    }

    /// Root containing every isolated workspace store owned by this manager.
    pub(crate) fn store_root(&self) -> PathBuf {
        self.checkpoints_root().join("store")
    }

    /// Full ref name for one sanitized session namespace and checkpoint identifier.
    pub(crate) fn checkpoint_ref(sanitized_session: &str, checkpoint_id: &str) -> String {
        format!("{REF_PREFIX}/{sanitized_session}/{checkpoint_id}")
    }

    /// Isolated shadow repository path for one canonical workspace root.
    pub(crate) fn shadow_dir_path(&self, workspace_canon: &Path) -> PathBuf {
        self.store_root().join(workspace_repo_hash(workspace_canon))
    }

    /// Resolve the nearest explicitly checkpointed root that owns `file_path`.
    ///
    /// The directory of `file_path` is resolved through
    /// [`Self::checkpoint_dir_for`], the same walk every checkpoint read uses.
    pub(crate) fn working_dir_for_path(&self, file_path: &Path) -> HermesResult<PathBuf> {
        let resolved = resolve_existing_prefix(file_path);
        let candidate = if resolved.is_dir() {
            resolved
        } else {
            resolved
                .parent()
                .map(Path::to_path_buf)
                .ok_or_else(|| HermesError::Validation("file path has no parent".to_owned()))?
        };
        self.checkpoint_dir_for(&candidate)
    }

    /// The project directory a chat's working directory is checkpointed under.
    ///
    /// Resolution matches the walk creation uses to file a snapshot
    /// (`Self::working_dir_for_path`): the nearest registered checkpoint
    /// root that contains the directory wins, and otherwise the nearest
    /// ancestor carrying a project marker (`.git`, `Cargo.toml`,
    /// `pyproject.toml`, `package.json`, ...) does. With neither, the
    /// directory itself is the root. The result is always the directory or one
    /// of its ancestors, never a sibling, so a chat that started in a project
    /// subfolder reads the checkpoints filed under the project root.
    pub fn checkpoint_dir_for(&self, working_dir: &Path) -> HermesResult<PathBuf> {
        if working_dir.as_os_str().is_empty() {
            return Err(HermesError::Validation(
                "checkpoint directory path must not be empty".to_owned(),
            ));
        }
        self.nearest_checkpoint_root(&resolve_existing_prefix(working_dir))
    }

    /// The checkpoint directory a read of `workspace` consults.
    ///
    /// `workspace` is validated as a working directory first, then resolved to
    /// the project directory its checkpoints are filed under.
    fn checkpoint_root_for(&self, workspace: &Path) -> HermesResult<PathBuf> {
        self.checkpoint_dir_for(&validate_workspace(workspace)?)
    }

    /// The registered checkpoint root, else the nearest marked ancestor, of
    /// `candidate`, falling back to `candidate` itself.
    fn nearest_checkpoint_root(&self, candidate: &Path) -> HermesResult<PathBuf> {
        const MARKERS: &[&str] = &[
            ".git",
            "pyproject.toml",
            "package.json",
            "Cargo.toml",
            "go.mod",
            "Makefile",
            "pom.xml",
            ".hg",
            "Gemfile",
        ];

        let projects = self.store_root().join("projects");
        let mut owners = Vec::new();
        match fs::read_dir(&projects) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
                        continue;
                    }
                    let Some(contents) = read_bounded_regular_file(&path, MAX_PROJECT_META_BYTES)
                    else {
                        continue;
                    };
                    let Ok(serde_json::Value::Object(meta)) =
                        serde_json::from_slice::<serde_json::Value>(&contents)
                    else {
                        continue;
                    };
                    let Some(workdir) = meta.get("workdir").and_then(serde_json::Value::as_str)
                    else {
                        continue;
                    };
                    let root = Path::new(workdir);
                    if !root.is_absolute() {
                        continue;
                    }
                    let Ok(root) = fs::canonicalize(root) else {
                        continue;
                    };
                    if candidate.starts_with(&root) {
                        owners.push(root);
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                return Err(sanitize_io_error(
                    "list checkpoint project metadata",
                    error.kind(),
                ));
            }
        }
        if let Some(owner) = owners.into_iter().max_by(|left, right| {
            left.components()
                .count()
                .cmp(&right.components().count())
                .then_with(|| left.cmp(right))
        }) {
            return Ok(owner);
        }

        let mut check = candidate.to_path_buf();
        loop {
            if MARKERS.iter().any(|marker| check.join(marker).exists()) {
                return Ok(check);
            }
            if !check.pop() {
                break;
            }
        }
        Ok(candidate.to_path_buf())
    }

    /// Find an initialized shadow repository without creating or updating
    /// anything, for idempotence checks that precede workspace size refusal.
    fn initialized_shadow_dir(&self, workspace_canon: &Path) -> HermesResult<Option<PathBuf>> {
        let checkpoints_root = self.checkpoints_root();
        let store_root = self.store_root();
        let shadow_dir = self.shadow_dir_path(workspace_canon);

        if !reject_symlink_dir_if_exists(&self.hermes_home, "hermes home")?
            || !reject_symlink_dir_if_exists(&checkpoints_root, "checkpoints")?
            || !reject_symlink_dir_if_exists(&store_root, "checkpoint store")?
            || !reject_symlink_dir_if_exists(&shadow_dir, "shadow repository")?
        {
            return Ok(None);
        }
        let head = shadow_dir.join("HEAD");
        match fs::symlink_metadata(&head) {
            Ok(meta) if meta.file_type().is_symlink() => Err(HermesError::Security(
                "refusing symlink shadow repository HEAD".to_owned(),
            )),
            Ok(meta) if meta.is_file() => Ok(Some(shadow_dir)),
            Ok(_) => Err(HermesError::Validation(
                "shadow repository HEAD is not a regular file".to_owned(),
            )),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(sanitize_io_error(
                "inspect shadow repository HEAD",
                error.kind(),
            )),
        }
    }

    fn existing_shadow_dir(&self, workspace_canon: &Path) -> HermesResult<Option<PathBuf>> {
        let Some(shadow_dir) = self.initialized_shadow_dir(workspace_canon)? else {
            return Ok(None);
        };
        ensure_shadow_attributes(&shadow_dir)?;
        ensure_shadow_excludes(&shadow_dir)?;
        Ok(Some(shadow_dir))
    }

    /// Bookkeeping for a root the size check refused.
    ///
    /// A refused root that already holds snapshots is still in use, so the
    /// project identity recorded for it must survive for the pruning that
    /// reads it. A refused root without any snapshot was registered by a
    /// build that wrote the metadata before the size check, so the
    /// registration is dropped: a registered root claims every write below
    /// it, and none of them would ever get a snapshot. An answer that
    /// cannot be read keeps the file, the safer side.
    async fn forget_refused_project_meta(&self, workspace_canon: &Path) {
        let keeps = match self.existing_shadow_dir(workspace_canon) {
            Ok(Some(shadow_dir)) => match resolve_git_binary() {
                Ok(git) => {
                    workspace_holds_checkpoint_refs(&git, &shadow_dir, workspace_canon).await
                }
                Err(_) => true,
            },
            Ok(None) => false,
            Err(_) => true,
        };
        if keeps {
            return;
        }
        let meta_path =
            project_meta_path(&self.store_root(), &workspace_repo_hash(workspace_canon));
        if let Err(error) = fs::remove_file(&meta_path)
            && error.kind() != ErrorKind::NotFound
        {
            tracing::debug!(
                error = %sanitize_io_error("remove checkpoint project metadata", error.kind()),
                "could not remove the refused root's checkpoint project metadata"
            );
        }
    }

    async fn ensure_shadow_repo(
        &self,
        git: &Path,
        workspace_canon: &Path,
    ) -> HermesResult<PathBuf> {
        let checkpoints_root = self.checkpoints_root();
        let store_root = self.store_root();
        let shadow_dir = self.shadow_dir_path(workspace_canon);

        ensure_private_dir(&checkpoints_root)?;
        ensure_private_dir(&store_root)?;
        ensure_private_dir(&shadow_dir)?;

        let head = shadow_dir.join("HEAD");
        let initialized = match fs::symlink_metadata(&head) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(
                    "refusing symlink shadow repository HEAD".to_owned(),
                ));
            }
            Ok(meta) if meta.is_file() => true,
            Ok(_) => {
                return Err(HermesError::Validation(
                    "shadow repository HEAD is not a regular file".to_owned(),
                ));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => false,
            Err(error) => {
                return Err(sanitize_io_error(
                    "inspect shadow repository HEAD",
                    error.kind(),
                ));
            }
        };

        if !initialized {
            // `git init --bare` rejects `--work-tree` when paired with bare initialization,
            // so pass only `--git-dir` here and supply `--work-tree` on every subsequent call.
            let _ = run_git(
                &GitInvocation {
                    binary: git,
                    shadow_dir: &shadow_dir,
                    workspace: None,
                    cwd: &shadow_dir,
                    index_file: None,
                    args: os_args(&["init", "--bare", "--quiet", "--template="]),
                },
                "init",
            )
            .await?;
        }

        ensure_shadow_attributes(&shadow_dir)?;
        ensure_shadow_excludes(&shadow_dir)?;
        Ok(shadow_dir)
    }
}

async fn render_checkpoint_diff(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    commit: &str,
    max_workspace_files: usize,
) -> HermesResult<CheckpointDiff> {
    if !is_valid_oid(commit) {
        return Err(HermesError::Tool(
            "stored checkpoint references an invalid object identifier".to_owned(),
        ));
    }
    let current_tree =
        stage_workspace_tree(git, shadow_dir, workspace_canon, max_workspace_files).await?;
    let invocation = |stat: bool| {
        let mut args = os_args(&["diff", "--no-ext-diff", "--no-textconv"]);
        if stat {
            args.push(OsString::from("--stat"));
        }
        args.push(OsString::from(commit));
        args.push(OsString::from(current_tree.as_str()));
        args.push(OsString::from("--"));
        args.extend(STAGE_PATHSPECS.iter().copied().map(OsString::from));
        GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args,
        }
    };
    let (stat_bytes, stat_capped) =
        run_git_capped(&invocation(true), "diff --stat", MAX_GIT_OUTPUT_BYTES).await?;
    let (diff_bytes, diff_capped) =
        run_git_capped(&invocation(false), "diff", MAX_GIT_OUTPUT_BYTES).await?;
    let (stat, stat_text_capped) = redacted_bounded_utf8(&stat_bytes, MAX_DIFF_STAT_BYTES);
    let (diff, diff_text_capped) = redacted_bounded_utf8(&diff_bytes, MAX_DIFF_PATCH_BYTES);
    Ok(CheckpointDiff {
        stat,
        diff,
        truncated: stat_capped || diff_capped || stat_text_capped || diff_text_capped,
    })
}

/// Redact credential shapes before truncating so a boundary-straddling secret
/// can never survive as a partial value in the rendered diff.
fn redacted_bounded_utf8(bytes: &[u8], maximum: usize) -> (String, bool) {
    let raw = String::from_utf8_lossy(bytes);
    let redacted = Redactor::redact_text(&raw, None);
    let boundary = redacted.floor_char_boundary(redacted.len().min(maximum));
    (redacted[..boundary].to_owned(), boundary < redacted.len())
}

/// Format a concise user-facing command hint for restoring `info`.
pub fn undo_hint(info: &CheckpointInfo) -> String {
    format!(
        "/undo to restore checkpoint {} (turn {})",
        info.id, info.turn
    )
}

/// A file or folder selection resolved against the names a checkpoint holds.
///
/// Both fields are relative to the checkpoint root: `path` names what the
/// selection covers, and `pathspec` is the Git pathspec selecting exactly
/// that inside the root.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedSelection {
    path: String,
    pathspec: String,
}

fn verbatim_selection(file_path: &str) -> ResolvedSelection {
    ResolvedSelection {
        path: file_path.to_owned(),
        pathspec: file_path.to_owned(),
    }
}

/// Resolve a selection made from a working directory below the checkpoint root.
///
/// `file_path` is relative to `cwd_dir`. It is passed through untouched when
/// `cwd_dir` is `project_root` itself or the selection already carries pathspec
/// magic (a leading `:`), so a literal name such as `:(literal)notes\v1.txt`
/// is never rewritten. Otherwise the name is resolved root-relative, in this
/// order:
///
/// * `.` and `./...` stay inside the working directory: `.` selects that folder
///   alone, and `./note.txt` selects the folder's own file rather than a
///   same-named file at the root. Any `..` that would climb out of the folder
///   or the root is refused;
/// * a plain name the checkpoint tree holds, spelled the way `/rollback diff`
///   prints it, wins over the same name inside the working directory;
/// * then the same name inside the working directory;
/// * then a pattern (`*`, `?`, or `[`) scoped to the working directory, whose
///   own name is escaped so its wildcard characters stay literal;
/// * otherwise the plain root-relative name.
fn selection_from_cwd(
    file_path: &str,
    cwd_dir: &Path,
    project_root: &Path,
    tree_paths: &HashSet<String>,
) -> HermesResult<ResolvedSelection> {
    if cwd_dir == project_root || file_path.starts_with(':') {
        return Ok(verbatim_selection(file_path));
    }
    let raw = file_path.replace('\\', "/");
    let Some(relative) = posix_relative(cwd_dir, project_root)? else {
        return Ok(verbatim_selection(file_path));
    };
    let literal = |path: &str| ResolvedSelection {
        path: path.to_owned(),
        pathspec: format!(":(literal){path}"),
    };
    if raw == "." || raw.starts_with("./") || raw.split('/').any(|part| part == "..") {
        let Some(local) = normalize_dot_segments(&raw) else {
            return Err(HermesError::Security(
                "checkpoint selection escapes its working directory".to_owned(),
            ));
        };
        let target = if local == "." {
            relative.clone()
        } else {
            format!("{relative}/{local}")
        };
        if local == "." || tree_has(&target, tree_paths) {
            return Ok(literal(&target));
        }
        return Ok(ResolvedSelection {
            pathspec: format!("{}/{local}", escape_pathspec_prefix(&relative)),
            path: target,
        });
    }
    let text = normalize_separators(&raw);
    if tree_has(&text, tree_paths) {
        return Ok(literal(&text));
    }
    let from_cwd = if text == "." {
        relative.clone()
    } else {
        format!("{relative}/{text}")
    };
    if tree_has(&from_cwd, tree_paths) {
        return Ok(literal(&from_cwd));
    }
    if text.contains(['*', '?', '[']) {
        return Ok(ResolvedSelection {
            pathspec: format!("{}/{text}", escape_pathspec_prefix(&relative)),
            path: from_cwd,
        });
    }
    Ok(verbatim_selection(&text))
}

/// The `/`-separated name of `cwd_dir` below `project_root`, `None` at the root.
///
/// A working directory that is not inside the root has no relative name and is
/// refused rather than guessed.
fn posix_relative(cwd_dir: &Path, project_root: &Path) -> HermesResult<Option<String>> {
    let Ok(relative) = cwd_dir.strip_prefix(project_root) else {
        return Err(HermesError::Security(
            "checkpoint working directory lies outside the checkpoint root".to_owned(),
        ));
    };
    let mut parts = Vec::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => {
                let Some(part) = part.to_str() else {
                    return Err(HermesError::Validation(
                        "checkpoint working directory is not valid UTF-8".to_owned(),
                    ));
                };
                parts.push(part);
            }
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => {
                return Err(HermesError::Security(
                    "checkpoint working directory holds non-normal path components".to_owned(),
                ));
            }
        }
    }
    Ok((!parts.is_empty()).then(|| parts.join("/")))
}

/// Whether the checkpoint tree holds `candidate` as a file, or below it as a
/// folder.
fn tree_has(candidate: &str, tree_paths: &HashSet<String>) -> bool {
    let name = candidate.trim_end_matches('/');
    if name.is_empty() || name == "." {
        return false;
    }
    let prefix = format!("{name}/");
    tree_paths.contains(name) || tree_paths.iter().any(|path| path.starts_with(&prefix))
}

/// Collapse separator runs, `.` components, and trailing separators the way a
/// POSIX path spells them; an empty remainder is `.`, and a leading separator
/// is kept so an absolute name stays recognizable.
fn normalize_separators(raw: &str) -> String {
    let parts: Vec<&str> = raw
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if raw.starts_with('/') {
        return format!("/{}", parts.join("/"));
    }
    if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }
}

/// Resolve the `.` and `..` components of a relative POSIX path lexically.
///
/// `None` when the path is absolute or climbs above the directory it started
/// from.
fn normalize_dot_segments(raw: &str) -> Option<String> {
    if raw.starts_with('/') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for part in raw.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|last| *last != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let local = if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    };
    (local != ".." && !local.starts_with("../")).then_some(local)
}

/// Escape the working directory's own name for use as a pathspec prefix.
///
/// A backslash is doubled first, then each `*`, `?`, and `[` is wrapped in a
/// bracket expression, so wildcard characters in a folder name stay literal
/// while the pattern that follows them still applies.
fn escape_pathspec_prefix(relative: &str) -> String {
    let mut escaped = String::with_capacity(relative.len());
    for character in relative.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '*' => escaped.push_str("[*]"),
            '?' => escaped.push_str("[?]"),
            '[' => escaped.push_str("[[]"),
            other => escaped.push(other),
        }
    }
    escaped
}

/// Refuse a selection that is blank, absolute, or leaves the project root.
///
/// Pathspec magic is handed to git untouched: a pathspec can never name a path
/// outside the work tree. Every other spelling is normalized across both
/// separator conventions before it is checked for traversal.
fn validate_selection(file_path: &str) -> HermesResult<()> {
    if file_path.trim().is_empty() {
        return Err(HermesError::Validation(
            "checkpoint selection must not be empty".to_owned(),
        ));
    }
    if file_path.contains('\0') {
        return Err(HermesError::Validation(
            "checkpoint selection must not contain NUL bytes".to_owned(),
        ));
    }
    if file_path.starts_with(':') {
        return Ok(());
    }
    let portable = file_path.replace('\\', "/");
    if Path::new(file_path).is_absolute() || portable.starts_with('/') {
        return Err(HermesError::Validation(
            "absolute checkpoint selections are not allowed".to_owned(),
        ));
    }
    if normalize_dot_segments(&portable).is_none() {
        return Err(HermesError::Security(
            "checkpoint selection escapes the project root".to_owned(),
        ));
    }
    Ok(())
}

/// Identity and timestamps that change when a directory's entry set changes.
///
/// On Unix this is the `(dev, ino)` identity plus the modification and change
/// times: a deletion stays visible after the modification time is restored,
/// because the change time moves with every metadata update. Elsewhere only
/// the modification time is exposed, with the creation time standing in for
/// the change time when the platform reports one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectoryStamp {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    mtime_ns: i128,
    ctime_ns: i128,
}

impl DirectoryStamp {
    /// Stamp `metadata`, or `None` when the platform exposes no usable time
    /// for the file.
    #[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
    #[cfg(unix)]
    fn of(metadata: &fs::Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;

        Some(Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
            mtime_ns: stamp_nanos(metadata.mtime(), metadata.mtime_nsec()),
            ctime_ns: stamp_nanos(metadata.ctime(), metadata.ctime_nsec()),
        })
    }

    /// Stamp `metadata`, or `None` when the platform exposes no usable time
    /// for the file.
    #[cfg(not(unix))]
    fn of(metadata: &fs::Metadata) -> Option<Self> {
        let mtime_ns = metadata.modified().ok().and_then(system_time_nanos)?;
        let ctime_ns = metadata
            .created()
            .ok()
            .and_then(system_time_nanos)
            .unwrap_or(mtime_ns);
        Some(Self { mtime_ns, ctime_ns })
    }

    /// Whether the directory last changed before `before_ns`, so a change
    /// inside the settle window is still visible.
    fn settled_before(&self, before_ns: i128) -> bool {
        self.mtime_ns.max(self.ctime_ns) < before_ns
    }
}

/// Seconds and nanoseconds folded into one nanosecond count.
#[cfg(unix)]
fn stamp_nanos(secs: i64, subsec_nanos: i64) -> i128 {
    i128::from(secs) * 1_000_000_000 + i128::from(subsec_nanos)
}

/// A `SystemTime` folded into one nanosecond count, or `None` before the
/// Unix epoch.
#[cfg(not(unix))]
fn system_time_nanos(time: std::time::SystemTime) -> Option<i128> {
    time.duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|since| i128::from(since.as_secs()) * 1_000_000_000 + i128::from(since.subsec_nanos()))
}

/// One remembered directory listing for the workspace file-count guard.
#[derive(Debug, Clone)]
struct CandidateListing {
    /// Stamp the listing was read under; `None` when an entry could not be
    /// classified during the read, so the listing is never reused.
    stamp: Option<DirectoryStamp>,
    /// Files the directory contributes to the count.
    files: usize,
    /// Filesystem entries examined while reading this directory.
    entries: usize,
    /// Directories still to walk; `None` when the read stopped at a file or
    /// metadata-walk limit, so `files` and `entries` are minima.
    subdirs: Option<Vec<PathBuf>>,
}

/// Remembered listings for one counted root.
#[derive(Debug)]
struct CandidateRootEntry {
    /// Canonical root the listings were read under.
    root: PathBuf,
    /// Digest of the entry-classification rules, so a rule change can never
    /// reuse listings remembered under the old rules.
    signature: String,
    /// File-count limit the listings were counted under.
    limit: usize,
    /// When the root was first read after its last full re-read.
    first_read: Instant,
    /// Remembered paths (`1 + subdirs` per listing), bounded by
    /// [`MAX_CACHED_CANDIDATE_PATHS`].
    paths: usize,
    listings: HashMap<PathBuf, CandidateListing>,
}

/// Process-wide remembered candidate roots, so every session counting the
/// same workspace between turns shares one guard.
static CACHED_CANDIDATE_ROOTS: SyncMutex<Vec<CandidateRootEntry>> = SyncMutex::new(Vec::new());

/// Lock the remembered roots, recovering from a panic that poisoned the
/// mutex: remembered listings are only a cache.
fn lock_candidate_roots() -> SyncMutexGuard<'static, Vec<CandidateRootEntry>> {
    match CACHED_CANDIDATE_ROOTS.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Digest of the candidate-classification rules and the workspace's current
/// top-level ignore rules. Both the ignore file's metadata and bounded content
/// participate, so an edit invalidates remembered directory listings at once.
fn candidate_exclude_signature(root: &Path) -> String {
    static RULES_SIGNATURE: LazyLock<String> = LazyLock::new(|| {
        let mut rules = String::new();
        for spec in STAGE_PATHSPECS {
            rules.push_str(spec);
            rules.push('\0');
        }
        rules.push_str(&MAX_CHECKPOINT_FILE_BYTES.to_string());
        rules.push('\0');
        rules.push_str(&MAX_GITIGNORE_PARSE_BYTES.to_string());
        rules.push('\0');
        rules.push_str("excluded-checkpoint-directory protected-credential-path nested-git-marker");
        Redactor::sha256_hex(rules.as_bytes())
    });
    let gitignore = root.join(".gitignore");
    let metadata_fingerprint = fs::symlink_metadata(&gitignore).map_or_else(
        |error| format!("unavailable: {}", error.kind()),
        |metadata| format!("{metadata:?}"),
    );
    let content_fingerprint =
        read_bounded_regular_file(&gitignore, MAX_GITIGNORE_PARSE_BYTES as u64)
            .map_or_else(|| "unreadable".to_owned(), |raw| Redactor::sha256_hex(&raw));
    Redactor::sha256_hex(
        format!(
            "{}\0{metadata_fingerprint}\0{content_fingerprint}",
            RULES_SIGNATURE.as_str()
        )
        .as_bytes(),
    )
}

/// Take the remembered root matching `(root, limit)`, or start a fresh one.
///
/// The entry is held out of the cache for the whole count, so a concurrent
/// count of the same root simply walks fresh instead of sharing half-built
/// state. `fresh` drops the remembered listings, and so does the periodic
/// full re-read for filesystems that do not maintain directory timestamps.
fn take_candidate_root(root: &Path, limit: usize, fresh: bool) -> CandidateRootEntry {
    let now = Instant::now();
    let signature = candidate_exclude_signature(root);
    let mut roots = lock_candidate_roots();
    let position = roots.iter().position(|entry| {
        entry.root == root && entry.signature == signature && entry.limit == limit
    });
    let mut entry = match position {
        Some(position) => roots.remove(position),
        None => CandidateRootEntry {
            root: root.to_path_buf(),
            signature,
            limit,
            first_read: now,
            paths: 0,
            listings: HashMap::new(),
        },
    };
    if fresh || now.duration_since(entry.first_read) > CANDIDATE_FULL_READ_INTERVAL {
        entry.first_read = now;
        entry.listings.clear();
        entry.paths = 0;
    }
    entry
}

/// Store a counted root back, keeping at most [`MAX_CACHED_CANDIDATE_ROOTS`]
/// roots by dropping the least recently counted one.
fn store_candidate_root(entry: CandidateRootEntry) {
    let mut roots = lock_candidate_roots();
    roots.retain(|cached| {
        cached.root != entry.root
            || cached.signature != entry.signature
            || cached.limit != entry.limit
    });
    roots.push(entry);
    while roots.len() > MAX_CACHED_CANDIDATE_ROOTS {
        roots.remove(0);
    }
}

/// List one directory for the file-count guard, stopping at the first file
/// past `remaining_slots` or entry past `remaining_walk_entries`.
///
/// Entries are classified exactly like the bounds walk that follows an
/// accepted root: nested git markers are skipped, credential directories are
/// never descended into, credential files and files over the per-file byte
/// cap are never counted, and a top-level directory ignored by the
/// workspace's own `.gitignore` counts for nothing. An entry whose type
/// cannot be read is counted as a file, as the bounds walk treats it, and
/// the listing is marked unclassifiable so it is never reused.
///
/// Returns `None` when the directory cannot be listed at all, so it hides
/// nothing its siblings still contribute.
fn read_candidate_listing(
    directory: &Path,
    stamp: Option<DirectoryStamp>,
    root: &Path,
    ignored_top_level: &HashSet<String>,
    remaining_slots: usize,
    remaining_walk_entries: usize,
) -> Option<CandidateListing> {
    let Ok(directory_entries) = fs::read_dir(directory) else {
        return None;
    };
    let mut files = 0_usize;
    let mut entries = 0_usize;
    let mut subdirs = Vec::new();
    let mut kept_stamp = stamp;
    for entry in directory_entries {
        let Ok(entry) = entry else {
            return None;
        };
        entries = entries.saturating_add(1);
        if entries > remaining_walk_entries {
            return Some(CandidateListing {
                stamp: None,
                files,
                entries,
                subdirs: None,
            });
        }
        let path = entry.path();
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        if is_nested_git_marker(relative) {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            // Counted as a file, as the bounds walk treats an entry it
            // cannot inspect; the error may pass, so the listing is
            // never reused.
            kept_stamp = None;
            files += 1;
            if files > remaining_slots {
                return Some(CandidateListing {
                    stamp: kept_stamp,
                    files,
                    entries,
                    subdirs: None,
                });
            }
            continue;
        };
        if file_type.is_dir() {
            if !is_excluded_checkpoint_directory(relative)
                && !is_ignored_top_level_directory(relative, ignored_top_level)
            {
                subdirs.push(path);
            }
            continue;
        }
        if is_protected_credential_path(relative) {
            continue;
        }
        if !file_type.is_file() && !file_type.is_symlink() {
            continue;
        }
        if file_type.is_file()
            && entry
                .metadata()
                .is_ok_and(|meta| meta.len() > MAX_CHECKPOINT_FILE_BYTES)
        {
            // An oversize file is left on disk and excluded from the tree,
            // so it consumes neither the file-count budget nor this count.
            continue;
        }
        files += 1;
        if files > remaining_slots {
            return Some(CandidateListing {
                stamp: kept_stamp,
                files,
                entries,
                subdirs: None,
            });
        }
    }
    Some(CandidateListing {
        stamp: kept_stamp,
        files,
        entries,
        subdirs: Some(subdirs),
    })
}

/// Number of candidate files below `entry`'s root, or `limit + 1` as soon as
/// there are more.
///
/// Creating, deleting, or renaming an entry changes its directory's
/// timestamps, so an unchanged directory costs one `stat` instead of a
/// listing. A directory changed inside the settle window, and a listing in
/// which an entry could not be classified, are never remembered; a root
/// past the remembered-path cap simply lists those directories again. The
/// walk stops at the first file past `limit` or entry past the metadata-walk
/// limit, so a counting root never walks the whole tree it is about to refuse.
fn count_candidates_with_entry(entry: &mut CandidateRootEntry) -> usize {
    let root = entry.root.clone();
    let limit = entry.limit;
    let max_walk_entries = limit.saturating_mul(2).max(1);
    let ignored_top_level = ignored_top_level_directory_names(&root);
    let settled_before =
        OffsetDateTime::now_utc().unix_timestamp_nanos() - CANDIDATE_SETTLE_WINDOW_NANOS;
    let mut remembered: HashMap<PathBuf, CandidateListing> = HashMap::new();
    let mut paths = 0_usize;
    let mut count = 0_usize;
    let mut visited_entries = 0_usize;
    let mut pending = vec![root.clone()];
    while count <= limit
        && let Some(directory) = pending.pop()
    {
        let Ok(metadata) = fs::metadata(&directory) else {
            // An unreadable directory does not hide its siblings.
            continue;
        };
        let stamp = DirectoryStamp::of(&metadata);
        let listing = match entry.listings.get(&directory) {
            // An unclassifiable listing is never reused, so the remembered
            // stamp must be present and still name this directory.
            Some(known)
                if stamp.is_some()
                    && known.stamp == stamp
                    && !(known.subdirs.is_none() && count.saturating_add(known.files) <= limit) =>
            {
                known.clone()
            }
            _ => {
                match read_candidate_listing(
                    &directory,
                    stamp,
                    &root,
                    &ignored_top_level,
                    limit - count,
                    max_walk_entries.saturating_sub(visited_entries),
                ) {
                    Some(listing) => listing,
                    None => continue,
                }
            }
        };
        let subdirs = listing.subdirs.clone().unwrap_or_default();
        let size = 1 + subdirs.len();
        let settled = stamp.is_some_and(|stamp| stamp.settled_before(settled_before));
        count = count.saturating_add(listing.files);
        visited_entries = visited_entries.saturating_add(listing.entries);
        if visited_entries > max_walk_entries {
            entry.listings = remembered;
            entry.paths = paths;
            return limit.saturating_add(1);
        }
        if settled
            && listing.stamp.is_some()
            && paths.saturating_add(size) <= MAX_CACHED_CANDIDATE_PATHS
        {
            remembered.insert(directory, listing);
            paths += size;
        }
        pending.extend(subdirs);
    }
    entry.listings = remembered;
    entry.paths = paths;
    count.min(limit.saturating_add(1))
}

/// Number of candidate files below `root`, or `limit + 1` as soon as there
/// are more.
///
/// The count runs before every snapshot and every rollback, so it is
/// remembered per root in a process-wide cache (see
/// [`count_candidates_with_entry`] for the walk). `fresh` lists every
/// directory again, for a decision a stale timestamp must not make.
fn count_workspace_candidates(root: &Path, limit: usize, fresh: bool) -> usize {
    let mut entry = take_candidate_root(root, limit, fresh);
    let count = count_candidates_with_entry(&mut entry);
    store_candidate_root(entry);
    count
}

/// Enforce the checkpoint bounds over the workspace tree and collect the
/// workspace-relative roots of directories holding a nested `.git` marker.
///
/// The returned roots are excluded from every staging invocation (see
/// [`stage_workspace_tree`]): `git add -A` would otherwise either abort on a
/// repository marker it cannot resolve or record the parent directory as a
/// gitlink (`160000`) referencing a commit that does not exist in the
/// shadow repository. Directories the walk itself skips (credential
/// directories, ignored top-level directories) never report markers - git
/// never traverses them either.
fn validate_workspace_tree_bounds_with_limits(
    workspace: &Path,
    max_workspace_files: usize,
    max_file_bytes: u64,
    max_total_bytes: u64,
) -> HermesResult<Vec<PathBuf>> {
    let workspace_canon = fs::canonicalize(workspace).map_err(|error| {
        sanitize_io_error("canonicalize workspace for bounds check", error.kind())
    })?;
    let root_meta = fs::symlink_metadata(&workspace_canon)
        .map_err(|error| sanitize_io_error("inspect workspace for bounds check", error.kind()))?;
    if !root_meta.is_dir() {
        return Err(HermesError::Validation(
            "workspace bounds root is not a directory".to_owned(),
        ));
    }

    let ignored_top_level = ignored_top_level_directory_names(&workspace_canon);
    let max_walk_entries = max_workspace_files.saturating_mul(2).max(1);
    let mut pending = vec![workspace_canon.clone()];
    let mut visited_entries = 0usize;
    let mut file_count = 0usize;
    let mut total_bytes = 0u64;
    let mut nested_repo_roots = Vec::new();
    while let Some(directory) = pending.pop() {
        let entries = fs::read_dir(&directory)
            .map_err(|error| sanitize_io_error("walk workspace for bounds check", error.kind()))?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                sanitize_io_error("read workspace entry for bounds check", error.kind())
            })?;
            visited_entries = visited_entries.saturating_add(1);
            if visited_entries > max_walk_entries {
                return Err(HermesError::Validation(format!(
                    "workspace exceeds checkpoint metadata walk limit ({max_walk_entries} entries)"
                )));
            }

            let path = entry.path();
            let relative = path.strip_prefix(&workspace_canon).map_err(|_| {
                HermesError::Security("workspace bounds walk escaped its root".to_owned())
            })?;
            let meta = fs::symlink_metadata(&path).map_err(|error| {
                sanitize_io_error("inspect workspace entry for bounds check", error.kind())
            })?;
            if is_nested_git_marker(relative) {
                // `git add` would abort on the marker or record its parent
                // as a broken gitlink, so the parent is collected below for
                // exclusion as opaque foreign state.
                if let Some(parent) = relative.parent() {
                    nested_repo_roots.push(parent.to_path_buf());
                }
                continue;
            }
            if meta.is_dir() {
                // A top-level directory the workspace's own `.gitignore`
                // ignores is never staged by `git add`, so it does not count
                // against the checkpoint bounds either.
                if !is_excluded_checkpoint_directory(relative)
                    && !is_ignored_top_level_directory(relative, &ignored_top_level)
                {
                    pending.push(path);
                }
                continue;
            }
            if is_protected_credential_path(relative) {
                continue;
            }
            if !meta.is_file() && !meta.file_type().is_symlink() {
                continue;
            }

            if meta.is_file() && size_exceeds(&path, max_file_bytes) {
                // Oversize files are left on disk and excluded from the tree,
                // so they consume neither the file-count nor byte budgets.
                continue;
            }
            file_count = file_count.saturating_add(1);
            if file_count > max_workspace_files {
                return Err(HermesError::Validation(format!(
                    "workspace contains more than {max_workspace_files} checkpoint files"
                )));
            }
            total_bytes = total_bytes.checked_add(meta.len()).ok_or_else(|| {
                HermesError::Validation("workspace checkpoint byte count overflowed".to_owned())
            })?;
            if total_bytes > max_total_bytes {
                return Err(HermesError::Validation(format!(
                    "workspace exceeds checkpoint total byte limit ({max_total_bytes} bytes)"
                )));
            }
        }
    }
    Ok(nested_repo_roots)
}

#[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
fn append_os_bytes(output: &mut Vec<u8>, value: &OsStr) -> HermesResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        output.extend_from_slice(value.as_bytes());
    }
    #[cfg(not(unix))]
    {
        let text = value
            .to_str()
            .ok_or_else(|| HermesError::Validation("git pathspec is not valid UTF-8".to_owned()))?;
        output.extend_from_slice(text.as_bytes());
    }
    Ok(())
}

fn write_staging_pathspec(
    path: &Path,
    nested_repo_roots: &[PathBuf],
    oversize: &[PathBuf],
) -> HermesResult<()> {
    let mut serialized = Vec::new();
    for spec in STAGE_PATHSPECS {
        append_os_bytes(&mut serialized, OsStr::new(spec))?;
        serialized.push(0);
    }
    for relative in nested_repo_roots.iter().chain(oversize) {
        let exclusion = exclude_literal_pathspec(relative).ok_or_else(|| {
            HermesError::Validation(
                "workspace path cannot be expressed as a staging pathspec".to_owned(),
            )
        })?;
        append_os_bytes(&mut serialized, &exclusion)?;
        serialized.push(0);
    }
    write_file_atomic(path, &serialized)
        .map_err(|error| sanitize_io_error("write oversize staging pathspec", error.kind()))
}

/// Return `(all, tracked)` workspace paths currently over the staging cap.
async fn oversize_paths_for_staging(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    max_file_bytes: u64,
) -> HermesResult<(Vec<PathBuf>, Vec<PathBuf>)> {
    let listed = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&[
                "ls-files",
                "-t",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ]),
        },
        "ls-files",
    )
    .await?;
    let mut oversize = Vec::new();
    let mut tracked = Vec::new();
    for record in listed.split(|&byte| byte == 0) {
        if record.is_empty() {
            continue;
        }
        if record.len() < 3 || record[1] != b' ' {
            return Err(HermesError::Tool(
                "git ls-files returned a malformed tagged path".to_owned(),
            ));
        }
        let relative = parse_single_git_path(&record[2..])?;
        if size_exceeds(&workspace_canon.join(&relative), max_file_bytes) {
            oversize.push(relative.clone());
            if record[0] != b'?' {
                tracked.push(relative);
            }
        }
    }
    Ok((oversize, tracked))
}

/// Stage without opening paths found over the cap during preflight. Tracked
/// preflight hits retain their old index entries until the caller re-stats them.
async fn stage_with_oversize_preflight(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    nested_repo_roots: &[PathBuf],
    max_file_bytes: u64,
) -> HermesResult<Vec<PathBuf>> {
    let (oversize, tracked) = if max_file_bytes > 0 {
        oversize_paths_for_staging(git, shadow_dir, workspace_canon, index_file, max_file_bytes)
            .await?
    } else {
        (Vec::new(), Vec::new())
    };
    let mut add_args = os_args(&["add", "-A"]);
    let pathspec_guard = if oversize.is_empty() {
        add_args.push(OsString::from("--"));
        add_args.extend(STAGE_PATHSPECS.iter().copied().map(OsString::from));
        for root in nested_repo_roots {
            let exclusion = exclude_literal_pathspec(root).ok_or_else(|| {
                HermesError::Validation(
                    "nested repository path cannot be expressed as a staging pathspec".to_owned(),
                )
            })?;
            add_args.push(exclusion);
        }
        None
    } else {
        let guard = IndexFileGuard::new(shadow_dir);
        write_staging_pathspec(guard.path(), nested_repo_roots, &oversize)?;
        let mut from_file = OsString::from("--pathspec-from-file=");
        from_file.push(guard.path().as_os_str());
        add_args.push(from_file);
        add_args.push(OsString::from("--pathspec-file-nul"));
        Some(guard)
    };
    let _ = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: add_args,
        },
        "add",
    )
    .await?;
    drop(pathspec_guard);
    Ok(tracked)
}

fn still_oversize(workspace_canon: &Path, paths: &[PathBuf], cap_bytes: u64) -> Vec<PathBuf> {
    if cap_bytes == 0 {
        return Vec::new();
    }
    paths
        .iter()
        .filter(|relative| size_exceeds(&workspace_canon.join(relative), cap_bytes))
        .cloned()
        .collect()
}

/// Remove exact index entries through NUL-separated stdin, so raw path bytes
/// (including non-UTF-8 names on Unix) and arbitrarily long path sets never
/// hit the platform argument-length limit. A host that cannot express a path
/// as bytes fails closed before any index mutation.
async fn drop_index_paths(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    paths: &[PathBuf],
) -> HermesResult<()> {
    if paths.is_empty() {
        return Ok(());
    }
    let mut removal_list = Vec::new();
    for relative in paths {
        append_os_bytes(&mut removal_list, relative.as_os_str())?;
        removal_list.push(0);
    }
    let list_guard = IndexFileGuard::new(shadow_dir);
    write_file_atomic(list_guard.path(), &removal_list)
        .map_err(|error| sanitize_io_error("write index removal list", error.kind()))?;
    let _ = run_git_with_stdin_file(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&["update-index", "--force-remove", "-z", "--stdin"]),
        },
        list_guard.path(),
        "update-index",
        MAX_GIT_OUTPUT_BYTES,
    )
    .await?;
    Ok(())
}

/// Drop index entries newly covered by `info/exclude`, returning their count.
async fn unstage_excluded(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
) -> HermesResult<usize> {
    let mut exclude_from = OsString::from("--exclude-from=");
    exclude_from.push(shadow_dir.join("info").join("exclude").as_os_str());
    let listed = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: vec![
                OsString::from("ls-files"),
                OsString::from("--cached"),
                OsString::from("--ignored"),
                OsString::from("-z"),
                exclude_from,
            ],
        },
        "ls-files --ignored",
    )
    .await?;
    let paths = parse_nul_paths(&listed)?;
    drop_index_paths(git, shadow_dir, workspace_canon, index_file, &paths).await?;
    Ok(paths.len())
}

/// Drop index entries hidden by every standard ignore source (`.gitignore`
/// files at any depth plus `info/exclude`), returning their count.
///
/// `git add -A` never removes a tracked path that later became ignored, so a
/// seeded index must be filtered before staging. This scan deliberately
/// includes `.gitignore` and always runs: the clean-exclude cache only proves
/// `info/exclude` cleanliness, never that a `.gitignore` is unchanged.
async fn unstage_gitignore_excluded(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
) -> HermesResult<usize> {
    let listed = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&[
                "ls-files",
                "--cached",
                "--ignored",
                "--exclude-standard",
                "-z",
            ]),
        },
        "ls-files --ignored --exclude-standard",
    )
    .await?;
    let paths = parse_nul_paths(&listed)?;
    drop_index_paths(git, shadow_dir, workspace_canon, index_file, &paths).await?;
    Ok(paths.len())
}

/// Skip the `info/exclude`-only scan only when both the seeded tree and
/// `info/exclude` match a previously proven-clean pair. `.gitignore` is never
/// covered by this cache: [`unstage_gitignore_excluded`] always runs on a
/// seeded index, and the caller records a new clean pair only after every
/// pre-add exclusion scan drops nothing.
async fn drop_excluded(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    cache: ProjectExcludeCache<'_>,
    seeded_tree: Option<&str>,
    exclude_digest: Option<&str>,
) -> HermesResult<bool> {
    if let (Some(seeded_tree), Some(exclude_digest)) = (seeded_tree, exclude_digest)
        && let Some(meta) = read_project_meta(cache.store_root, cache.workspace_hash)
        && meta
            .get(CLEAN_EXCLUDE_TREE)
            .and_then(serde_json::Value::as_str)
            == Some(seeded_tree)
        && meta
            .get(CLEAN_EXCLUDE_HASH)
            .and_then(serde_json::Value::as_str)
            == Some(exclude_digest)
    {
        return Ok(true);
    }
    let dropped = unstage_excluded(git, shadow_dir, workspace_canon, index_file).await?;
    Ok(seeded_tree.is_some() && dropped == 0)
}

/// Protect old checkpoints from newly expanded static exclusions and foreign
/// nested repositories before `add -A` preserves their tracked entries.
async fn unstage_workspace_exclusions(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    nested_repo_roots: &[PathBuf],
) -> HermesResult<usize> {
    let listed = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&["ls-files", "--cached", "-z"]),
        },
        "ls-files",
    )
    .await?;
    let shadow_relative = shadow_dir
        .strip_prefix(workspace_canon)
        .ok()
        .filter(|path| !path.as_os_str().is_empty());
    let excluded: Vec<PathBuf> = parse_nul_paths(&listed)?
        .into_iter()
        .filter(|path| {
            is_unsafe_or_protected_rel_path(path)
                || is_excluded_checkpoint_directory(path)
                || nested_repo_roots.iter().any(|root| path.starts_with(root))
                || shadow_relative.is_some_and(|root| path.starts_with(root))
        })
        .collect();
    let dropped = excluded.len();
    drop_index_paths(git, shadow_dir, workspace_canon, index_file, &excluded).await?;
    Ok(dropped)
}

/// Post-add fail-safe: drop any staged path protected by credential rules or
/// checkpoint directory exclusions, including non-UTF-8 names that no UTF-8
/// staging pathspec can express.
///
/// Index entries are parsed from raw bytes into `OsStr` values, so non-UTF-8
/// paths are removed without any lossy conversion before a tree is written.
async fn unstage_protected_index_paths(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
) -> HermesResult<usize> {
    let listed = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&["ls-files", "--cached", "-z"]),
        },
        "ls-files",
    )
    .await?;
    let excluded: Vec<PathBuf> = parse_nul_paths(&listed)?
        .into_iter()
        .filter(|path| {
            is_unsafe_or_protected_rel_path(path) || is_excluded_checkpoint_directory(path)
        })
        .collect();
    let dropped = excluded.len();
    drop_index_paths(git, shadow_dir, workspace_canon, index_file, &excluded).await?;
    Ok(dropped)
}

fn parse_diff_index_paths(bytes: &[u8]) -> HermesResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let mut fields = bytes.split(|&byte| byte == 0);
    while let Some(status) = fields.next() {
        if status.is_empty() {
            if fields.any(|field| !field.is_empty()) {
                return Err(HermesError::Tool(
                    "git diff-index returned an empty status".to_owned(),
                ));
            }
            break;
        }
        let Some(path) = fields.next() else {
            return Err(HermesError::Tool(
                "git diff-index returned a status without a path".to_owned(),
            ));
        };
        if path.is_empty() {
            return Err(HermesError::Tool(
                "git diff-index returned an empty path".to_owned(),
            ));
        }
        if status != b"D" {
            paths.push(parse_single_git_path(path)?);
        }
    }
    Ok(paths)
}

fn filter_nul_paths(workspace_paths: &[PathBuf], dropped: &[PathBuf]) -> HermesResult<Vec<u8>> {
    let dropped: HashSet<&Path> = dropped.iter().map(PathBuf::as_path).collect();
    let mut filtered = Vec::new();
    for path in workspace_paths {
        if dropped.contains(path.as_path()) {
            continue;
        }
        append_os_bytes(&mut filtered, path.as_os_str())?;
        filtered.push(0);
    }
    Ok(filtered)
}

/// List the exact staged delta, drop paths that grew over the cap during add,
/// and refresh the delta after a late drop. Only listed, non-deleted paths are
/// statted on disk.
async fn staged_changes(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    parent: Option<&RefTip>,
    max_file_bytes: u64,
) -> HermesResult<Vec<u8>> {
    let args = if let Some(parent) = parent {
        os_args(&[
            "diff-index",
            "--cached",
            "--no-renames",
            "--name-status",
            "-z",
            parent.commit.as_str(),
        ])
    } else {
        os_args(&["ls-files", "--cached", "-z"])
    };
    let listing = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: args.clone(),
        },
        "staged changes",
    )
    .await?;
    let paths = if parent.is_some() {
        parse_diff_index_paths(&listing)?
    } else {
        parse_nul_paths(&listing)?
    };
    let late = still_oversize(workspace_canon, &paths, max_file_bytes);
    if late.is_empty() {
        return Ok(listing);
    }
    drop_index_paths(git, shadow_dir, workspace_canon, index_file, &late).await?;
    if parent.is_none() {
        return filter_nul_paths(&paths, &late);
    }
    run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args,
        },
        "staged changes after oversize drop",
    )
    .await
}

/// Parse NUL-separated `git ls-files --stage -z` output into the blob OIDs in
/// index order. Gitlink entries are skipped (their OID names a commit, not
/// staged content); malformed headers, unknown modes, and invalid OIDs fail
/// closed instead of silently shrinking the byte budget.
fn staged_blob_oids(listing: &[u8]) -> HermesResult<Vec<&[u8]>> {
    let mut object_ids = Vec::new();
    for entry in listing.split(|&byte| byte == 0) {
        if entry.is_empty() {
            continue;
        }
        let Some(tab) = entry.iter().position(|&byte| byte == b'\t') else {
            return Err(HermesError::Tool(
                "git ls-files --stage returned an entry without a path".to_owned(),
            ));
        };
        let mut fields = entry[..tab].split(|&byte| byte == b' ');
        let (Some(mode), Some(object_id), Some(stage), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(HermesError::Tool(
                "git ls-files --stage returned a malformed header".to_owned(),
            ));
        };
        if !stage.iter().all(u8::is_ascii_digit) {
            return Err(HermesError::Tool(
                "git ls-files --stage returned a malformed stage number".to_owned(),
            ));
        }
        if mode == b"160000" {
            continue;
        }
        if mode != b"100644" && mode != b"100755" && mode != b"120000" {
            return Err(HermesError::Tool(
                "git ls-files --stage returned an unexpected entry mode".to_owned(),
            ));
        }
        if !std::str::from_utf8(object_id).is_ok_and(is_valid_oid) {
            return Err(HermesError::Tool(
                "git ls-files --stage returned an invalid object id".to_owned(),
            ));
        }
        object_ids.push(object_id);
    }
    Ok(object_ids)
}

/// Enforce the staged file-count, per-file, and total-byte caps on the actual
/// post-add index, before any tree is written.
///
/// Blob sizes come from one `git cat-file --batch-check` over every staged
/// OID, so every cap is exact even for non-UTF-8 paths, symlinks (their link
/// length), and files that shrank after the preflight stat.
async fn enforce_staged_index_limits(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    max_workspace_files: usize,
    max_file_bytes: u64,
    max_total_bytes: u64,
) -> HermesResult<(usize, u64)> {
    let listing = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&["ls-files", "--stage", "-z"]),
        },
        "ls-files --stage",
    )
    .await?;
    let file_count = listing
        .split(|&byte| byte == 0)
        .filter(|entry| !entry.is_empty())
        .count();
    if file_count > max_workspace_files {
        return Err(HermesError::Validation(format!(
            "workspace contains {file_count} staged files, exceeding checkpoint limit ({max_workspace_files})"
        )));
    }
    let staged_oids = staged_blob_oids(&listing)?;
    if staged_oids.is_empty() {
        return Ok((file_count, 0));
    }
    let mut object_id_list =
        Vec::with_capacity(staged_oids.iter().map(|blob_oid| blob_oid.len() + 1).sum());
    for &blob_oid in &staged_oids {
        object_id_list.extend_from_slice(blob_oid);
        object_id_list.push(b'\n');
    }
    let list_guard = IndexFileGuard::new(shadow_dir);
    write_file_atomic(list_guard.path(), &object_id_list)
        .map_err(|error| sanitize_io_error("write staged object list", error.kind()))?;
    let size_output = run_git_with_stdin_file(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&["cat-file", "--batch-check=%(objecttype) %(objectsize)"]),
        },
        list_guard.path(),
        "cat-file --batch-check",
        MAX_LS_FILES_OUTPUT_BYTES,
    )
    .await?;
    let mut size_records = size_output
        .split(|&byte| byte == b'\n')
        .filter(|candidate| !candidate.is_empty());
    let mut total_bytes = 0_u64;
    for _ in &staged_oids {
        let record = size_records.next().ok_or_else(|| {
            HermesError::Tool("git cat-file returned too few object sizes".to_owned())
        })?;
        let Some(space) = record.iter().position(|&byte| byte == b' ') else {
            return Err(HermesError::Tool(
                "git cat-file returned a malformed object size".to_owned(),
            ));
        };
        if record[..space] != b"blob"[..] {
            return Err(HermesError::Tool(
                "staged checkpoint entry is not a blob".to_owned(),
            ));
        }
        let object_size = std::str::from_utf8(&record[space + 1..])
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
            .ok_or_else(|| {
                HermesError::Tool("git cat-file returned an invalid object size".to_owned())
            })?;
        if object_size > max_file_bytes {
            return Err(HermesError::Validation(format!(
                "workspace file exceeds checkpoint per-file byte limit ({max_file_bytes} bytes)"
            )));
        }
        total_bytes = total_bytes.checked_add(object_size).ok_or_else(|| {
            HermesError::Validation("staged checkpoint byte count overflowed".to_owned())
        })?;
        if total_bytes > max_total_bytes {
            return Err(HermesError::Validation(format!(
                "workspace exceeds checkpoint total byte limit ({max_total_bytes} bytes)"
            )));
        }
    }
    if size_records.next().is_some() {
        return Err(HermesError::Tool(
            "git cat-file returned too many object sizes".to_owned(),
        ));
    }
    Ok((file_count, total_bytes))
}

/// Prove the seeded tree clean and record the exclude cache only when every
/// pre-add exclusion scan dropped nothing.
///
/// The `info/exclude` scan runs first so [`unstage_workspace_exclusions`] can
/// never hide a dirty seed tree from the clean proof; `.gitignore` is always
/// checked separately because the cache does not cover it.
async fn seed_index_exclusions(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    nested_repo_roots: &[PathBuf],
    project_cache: Option<ProjectExcludeCache<'_>>,
    seeded_tree: Option<&str>,
    exclude_digest: Option<&str>,
) -> HermesResult<bool> {
    let info_exclude_clean = match project_cache {
        Some(cache) => {
            drop_excluded(
                git,
                shadow_dir,
                workspace_canon,
                index_file,
                cache,
                seeded_tree,
                exclude_digest,
            )
            .await?
        }
        None => unstage_excluded(git, shadow_dir, workspace_canon, index_file).await? == 0,
    };
    let workspace_dropped = unstage_workspace_exclusions(
        git,
        shadow_dir,
        workspace_canon,
        index_file,
        nested_repo_roots,
    )
    .await?;
    let gitignore_dropped =
        unstage_gitignore_excluded(git, shadow_dir, workspace_canon, index_file).await?;
    let clean = info_exclude_clean && workspace_dropped == 0 && gitignore_dropped == 0;
    if clean
        && let (Some(cache), Some(tree), Some(digest)) =
            (project_cache, seeded_tree, exclude_digest)
    {
        record_clean_exclude(cache.store_root, cache.workspace_hash, tree, digest);
    }
    Ok(clean)
}

async fn seed_index(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    index_file: &Path,
    parent: Option<&RefTip>,
) -> HermesResult<bool> {
    let Some(parent) = parent else {
        return Ok(false);
    };
    let _ = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_file),
            args: os_args(&["read-tree", parent.commit.as_str()]),
        },
        "read-tree",
    )
    .await?;
    Ok(true)
}

async fn stage_workspace_tree(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    max_workspace_files: usize,
) -> HermesResult<String> {
    let staged = stage_workspace_tree_internal(
        git,
        shadow_dir,
        workspace_canon,
        max_workspace_files,
        None,
        None,
        MAX_CHECKPOINT_FILE_BYTES,
        MAX_CHECKPOINT_TOTAL_BYTES,
    )
    .await?;
    Ok(staged.tree_oid)
}

async fn stage_workspace_tree_internal(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    max_workspace_files: usize,
    parent: Option<&RefTip>,
    project_cache: Option<ProjectExcludeCache<'_>>,
    max_file_bytes: u64,
    max_total_bytes: u64,
) -> HermesResult<StagedWorkspaceTree> {
    let nested_repo_roots = validate_workspace_tree_bounds_with_limits(
        workspace_canon,
        max_workspace_files,
        max_file_bytes,
        max_total_bytes,
    )?;
    let index_guard = IndexFileGuard::new(shadow_dir);
    let seeded = seed_index(git, shadow_dir, workspace_canon, index_guard.path(), parent).await?;
    let exclude_digest = info_exclude_digest(shadow_dir);
    let seeded_clean = seeded
        && seed_index_exclusions(
            git,
            shadow_dir,
            workspace_canon,
            index_guard.path(),
            &nested_repo_roots,
            project_cache,
            parent.map(|tip| tip.tree.as_str()),
            exclude_digest.as_deref(),
        )
        .await?;
    let preflight_tracked = stage_with_oversize_preflight(
        git,
        shadow_dir,
        workspace_canon,
        index_guard.path(),
        &nested_repo_roots,
        max_file_bytes,
    )
    .await?;
    // A preflight-flagged file may have shrunk. Only paths still over the
    // unified on-disk cap lose the stored copy retained in the seeded index.
    let tracked_oversize = still_oversize(workspace_canon, &preflight_tracked, max_file_bytes);
    drop_index_paths(
        git,
        shadow_dir,
        workspace_canon,
        index_guard.path(),
        &tracked_oversize,
    )
    .await?;
    // Static pathspecs cannot spell every protected or non-UTF-8 name, so the
    // actual post-add index is filtered before any delta or tree is computed.
    unstage_protected_index_paths(git, shadow_dir, workspace_canon, index_guard.path()).await?;
    // `git add` updates tracked paths that `.gitignore` started matching only
    // after the seed scan ran, so the ignore rules are re-enforced on the
    // post-add index before the delta and clean proof are computed from it.
    unstage_gitignore_excluded(git, shadow_dir, workspace_canon, index_guard.path()).await?;

    let changes = staged_changes(
        git,
        shadow_dir,
        workspace_canon,
        index_guard.path(),
        parent,
        max_file_bytes,
    )
    .await?;
    let delta_empty = changes.is_empty();
    // Enforce the caps on the actual post-add, post-late-drop index before any
    // tree is accepted. A file that shrank after the preflight stat may now be
    // staged, so only the exact blob sizes of the final index can fail closed.
    enforce_staged_index_limits(
        git,
        shadow_dir,
        workspace_canon,
        index_guard.path(),
        max_workspace_files,
        max_file_bytes,
        max_total_bytes,
    )
    .await?;
    if delta_empty && let Some(parent) = parent {
        // The validated index matches the parent tree, so reuse it instead of
        // writing an identical tree object.
        return Ok(StagedWorkspaceTree {
            tree_oid: parent.tree.clone(),
            delta_empty,
            new_tree_clean: false,
            exclude_digest,
        });
    }

    let tree_out = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_guard.path()),
            args: os_args(&["write-tree"]),
        },
        "write-tree",
    )
    .await?;
    let tree_oid = String::from_utf8_lossy(&tree_out).trim().to_owned();
    if !is_valid_oid(&tree_oid) {
        return Err(HermesError::Tool(
            "git write-tree returned an invalid object identifier".to_owned(),
        ));
    }
    let new_tree_clean = seeded_clean && parent.is_some() && keeps_paths_clean(&changes);
    Ok(StagedWorkspaceTree {
        tree_oid,
        delta_empty,
        new_tree_clean,
        exclude_digest,
    })
}

/// Commit one staged tree with its checkpoint metadata and return its object ID.
async fn commit_checkpoint_tree(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    tree_oid: &str,
    parent: Option<&RefTip>,
    meta_json: &str,
) -> HermesResult<String> {
    let mut commit_args = os_args(&["commit-tree", tree_oid]);
    if let Some(parent) = parent {
        commit_args.push(OsString::from("-p"));
        commit_args.push(OsString::from(parent.commit.as_str()));
    }
    commit_args.push(OsString::from("-m"));
    commit_args.push(OsString::from(meta_json));
    let commit_out = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: commit_args,
        },
        "commit-tree",
    )
    .await?;
    let commit = String::from_utf8_lossy(&commit_out).trim().to_owned();
    if !is_valid_oid(&commit) {
        return Err(HermesError::Tool(
            "git commit-tree returned an invalid object identifier".to_owned(),
        ));
    }
    Ok(commit)
}

/// Plan the path mutations a rollback to `target_commit` must perform.
///
/// Returns the post-checkpoint files the current `tree` added (which the
/// rollback removes), every tracked entry path in `target_commit` (which
/// decides whether a forced checkout has anything left to restore), and the
/// tracked file paths the checkout restores (gitlinks excluded, because
/// they never collide with working-tree files).
async fn rollback_path_plans(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    target_commit: &str,
    current_tree: &str,
) -> HermesResult<(Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>)> {
    let added_out = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&[
                "diff",
                "--no-renames",
                "--name-only",
                "--diff-filter=A",
                "-z",
                target_commit,
                current_tree,
            ]),
        },
        "diff",
    )
    .await?;
    let added_paths = parse_nul_paths(&added_out)?;
    let tracked_out = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&["ls-tree", "-r", "-z", target_commit]),
        },
        "ls-tree",
    )
    .await?;
    let (tracked_paths, checkout_file_paths) = parse_ls_tree_checkout_files(&tracked_out)?;
    Ok((added_paths, tracked_paths, checkout_file_paths))
}

/// Paths a scoped rollback touches inside one selection.
#[derive(Debug)]
struct SelectionPlans {
    added_paths: Vec<PathBuf>,
    tracked_paths: Vec<PathBuf>,
    checkout_files: Vec<PathBuf>,
}

/// The checkpoint `checkpoint_id` names inside one session's store.
async fn rollback_target(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    session_id: &str,
    sanitized_session: &str,
    checkpoint_id: &str,
) -> HermesResult<CheckpointEntry> {
    let entries = list_locked(
        git,
        shadow_dir,
        workspace_canon,
        session_id,
        sanitized_session,
    )
    .await?;
    let target = entries
        .into_iter()
        .find(|entry| entry.info.id == checkpoint_id)
        .ok_or_else(|| {
            HermesError::NotFound(format!(
                "checkpoint '{checkpoint_id}' not found for session"
            ))
        })?;
    if !is_valid_oid(&target.info.commit) {
        return Err(HermesError::Tool(
            "stored checkpoint references an invalid object identifier".to_owned(),
        ));
    }
    Ok(target)
}

async fn config_ignored(
    git: &Path,
    shadow_dir: &Path,
    workspace: &Path,
    paths: &[PathBuf],
) -> HashSet<PathBuf> {
    const REPOSITORY_ENV: &[&str] = &[
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ];

    if paths.is_empty() {
        return HashSet::new();
    }
    let input = IndexFileGuard::new(shadow_dir);
    let mut serialized = Vec::new();
    if append_os_bytes(&mut serialized, OsStr::new(".")).is_err() {
        return HashSet::new();
    }
    serialized.push(0);
    for path in paths {
        if append_os_bytes(&mut serialized, path.as_os_str()).is_err() {
            return HashSet::new();
        }
        serialized.push(0);
    }
    if write_file_atomic(input.path(), &serialized).is_err() {
        return HashSet::new();
    }
    let Ok(stdin) = fs::File::open(input.path()) else {
        return HashSet::new();
    };
    let mut command = Command::new(git);
    command
        .args([
            "-c",
            "core.fsmonitor=false",
            "check-ignore",
            "-v",
            "-z",
            "--stdin",
        ])
        .current_dir(workspace)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::from(stdin))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for name in REPOSITORY_ENV {
        command.env_remove(name);
    }
    #[cfg(unix)]
    command.process_group(0);
    let Ok((output, false)) =
        run_command_capped(&mut command, "check-ignore", MAX_LS_FILES_OUTPUT_BYTES).await
    else {
        return HashSet::new();
    };

    let mut ignored = HashSet::new();
    let fields = output.split(|&byte| byte == 0).collect::<Vec<_>>();
    for record in fields.as_chunks::<4>().0 {
        if record[2].starts_with(b"!") {
            continue;
        }
        let (Ok(source), Ok(path)) = (
            parse_single_git_path(record[0]),
            parse_single_git_path(record[3]),
        ) else {
            continue;
        };
        if !source.is_absolute() && source.file_name() == Some(OsStr::new(".gitignore")) {
            continue;
        }
        ignored.insert(path);
    }
    if ignored.contains(Path::new(".")) {
        HashSet::new()
    } else {
        ignored
    }
}

/// Force a checkpoint tree's entries into the working tree through a
/// self-cleaning temporary index.
///
/// Without a selection the staging pathspecs apply exactly as they do to
/// capture. A selection is the one positive pattern, so the leading `.` of the
/// staging pathspecs is dropped and nothing outside the selection is restored.
/// Tracked paths replaced by ignored directories are excluded instead of
/// destroyed, so the checkout never writes over them.
async fn checkout_rollback(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    commit: &str,
    selection: Option<&ResolvedSelection>,
    skipped_checkout_paths: &[PathBuf],
) -> HermesResult<()> {
    let index_guard = IndexFileGuard::new(shadow_dir);
    let mut checkout_args = os_args(&["checkout", "--force", commit, "--"]);
    let excludes = if selection.is_some() {
        &STAGE_PATHSPECS[1..]
    } else {
        STAGE_PATHSPECS
    };
    if let Some(selection) = selection {
        checkout_args.push(OsString::from(selection.pathspec.as_str()));
    }
    checkout_args.extend(excludes.iter().copied().map(OsString::from));
    for rel_path in skipped_checkout_paths {
        let exclusion = exclude_literal_pathspec(rel_path).ok_or_else(|| {
            HermesError::Validation(
                "skipped checkout path cannot be expressed as a staging pathspec".to_owned(),
            )
        })?;
        checkout_args.push(exclusion);
    }
    let _ = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_guard.path()),
            args: checkout_args,
        },
        "checkout",
    )
    .await?;
    Ok(())
}

/// Resolve what a restore from `cwd_dir` touches inside `workspace_canon`.
///
/// `None` for a restore of the whole checkpoint directory: no explicit
/// selection from the checkpoint directory itself. An explicit selection is
/// resolved against the chat's working directory, and with none, a working
/// directory below the checkpoint directory restores that folder alone.
async fn restore_selection(
    git: &Path,
    shadow_dir: &Path,
    cwd_dir: &Path,
    workspace_canon: &Path,
    commit: &str,
    file_path: Option<&str>,
) -> HermesResult<Option<ResolvedSelection>> {
    if file_path.is_none() && cwd_dir == workspace_canon {
        return Ok(None);
    }
    let requested = file_path.unwrap_or(".");
    if cwd_dir == workspace_canon || requested.starts_with(':') {
        return selection_from_cwd(requested, cwd_dir, workspace_canon, &HashSet::new()).map(Some);
    }
    let names = tree_names(git, shadow_dir, workspace_canon, commit).await?;
    selection_from_cwd(requested, cwd_dir, workspace_canon, &names).map(Some)
}

/// The `/`-separated names a checkpoint tree holds, skipping names that have
/// no UTF-8 spelling (a selection is text and could never name them anyway).
async fn tree_names(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    commit: &str,
) -> HermesResult<HashSet<String>> {
    let names_out = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&["ls-tree", "-r", "-z", "--name-only", commit]),
        },
        "ls-tree",
    )
    .await?;
    let mut names = HashSet::new();
    for name in names_out.split(|&byte| byte == 0) {
        if let Ok(name) = std::str::from_utf8(name)
            && !name.is_empty()
        {
            names.insert(name.to_owned());
        }
    }
    Ok(names)
}

/// Plan the path mutations of a rollback limited to one selection.
///
/// Git decides what the selection's pathspec covers: the tracked entries come
/// from an inspection index seeded with the checkpoint tree, and the files
/// added after the checkpoint from the same diff [`rollback_path_plans`] runs,
/// both limited to the pathspec.
async fn rollback_selection_plans(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    target_commit: &str,
    current_tree: &str,
    pathspec: &str,
) -> HermesResult<SelectionPlans> {
    let inspect = IndexFileGuard::new(shadow_dir);
    let _ = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(inspect.path()),
            args: os_args(&["read-tree", target_commit]),
        },
        "read-tree",
    )
    .await?;
    let tracked_out = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(inspect.path()),
            args: vec![
                OsString::from("ls-files"),
                OsString::from("--stage"),
                OsString::from("-z"),
                OsString::from("--full-name"),
                OsString::from("--"),
                OsString::from(pathspec),
            ],
        },
        "ls-files",
    )
    .await?;
    // `ls-files --stage` prefixes each name with its mode, so the ls-tree
    // parser tells gitlinks from files the same way.
    let (tracked_paths, checkout_files) = parse_ls_tree_checkout_files(&tracked_out)?;
    let added_out = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: vec![
                OsString::from("diff"),
                OsString::from("--no-renames"),
                OsString::from("--name-only"),
                OsString::from("--diff-filter=A"),
                OsString::from("-z"),
                OsString::from(target_commit),
                OsString::from(current_tree),
                OsString::from("--"),
                OsString::from(pathspec),
            ],
        },
        "diff",
    )
    .await?;
    Ok(SelectionPlans {
        added_paths: parse_nul_paths(&added_out)?,
        tracked_paths,
        checkout_files,
    })
}

/// Whether the static staging pathspecs ([`STAGE_PATHSPECS`]) would exclude
/// `rel` from the forced checkout, mirroring the credential rules those
/// pathspecs apply to staging and restore alike.
///
/// Git's exclusion globs match raw bytes while this mirror decodes UTF-8,
/// so a path with no UTF-8 spelling is never treated as excluded: the
/// checkout still runs for it rather than silently stranding a tracked
/// file. Wrongly claiming an exclusion can only strand restorable files,
/// while wrongly missing one can only make a redundant checkout run.
fn is_stage_excluded_rel_path(rel: &Path) -> bool {
    rel.to_str().is_some() && is_unsafe_or_protected_rel_path(rel)
}

/// Resolve a commit and tree in one subprocess. `Ok(None)` is reserved for a
/// genuinely absent ref; every execution or parse failure aborts the caller.
async fn ref_tip_and_tree(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    refname: &str,
) -> HermesResult<Option<RefTip>> {
    let output = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&["for-each-ref", "--format=%(objectname) %(tree)", refname]),
        },
        "for-each-ref",
    )
    .await?;
    if output.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let text = std::str::from_utf8(&output)
        .map_err(|_| HermesError::Tool("git ref lookup returned non-UTF-8 output".to_owned()))?;
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.len() != 1 {
        return Err(HermesError::Tool(
            "git ref lookup returned an ambiguous result".to_owned(),
        ));
    }
    let mut parts = lines[0].split_whitespace();
    let (Some(commit), Some(tree), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(HermesError::Tool(
            "git ref lookup returned a malformed result".to_owned(),
        ));
    };
    if !is_valid_oid(commit) || !is_valid_oid(tree) {
        return Err(HermesError::Tool(
            "git ref lookup returned an invalid object identifier".to_owned(),
        ));
    }
    Ok(Some(RefTip {
        commit: commit.to_owned(),
        tree: tree.to_owned(),
    }))
}

/// Return only the commit while retaining fail-closed lookup semantics.
async fn ref_tip(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    refname: &str,
) -> HermesResult<Option<String>> {
    Ok(ref_tip_and_tree(git, shadow_dir, workspace_canon, refname)
        .await?
        .map(|tip| tip.commit))
}

/// Use a matching all-zero old OID for a first create, or the exact old tip
/// for a later update. SHA-1 and SHA-256 stores therefore share one code path.
fn checkpoint_update_ref_args(
    refname: &str,
    new_oid: &str,
    previous_tip: Option<&str>,
) -> Vec<OsString> {
    let expected = match previous_tip {
        Some(previous) => previous.to_owned(),
        None => "0".repeat(new_oid.len()),
    };
    os_args(&["update-ref", "--", refname, new_oid, expected.as_str()])
}

async fn list_locked(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    session_id: &str,
    sanitized_session: &str,
) -> HermesResult<Vec<CheckpointEntry>> {
    let prefix = format!("{REF_PREFIX}/{sanitized_session}");
    let out = run_git_large_output(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&[
                "for-each-ref",
                "--format=%(refname)%00%(objectname)%00%(contents:subject)",
                &prefix,
            ]),
        },
        "for-each-ref",
    )
    .await?;
    Ok(parse_ref_listing(
        &out,
        &prefix,
        session_id,
        workspace_canon,
    ))
}

/// Whether `workspace`'s shadow repository holds at least one checkpoint
/// reference, so the project identity recorded for it is still in use.
///
/// `true` is also returned when the answer cannot be read, because keeping
/// the identity of a root that may hold snapshots is the safer side.
async fn workspace_holds_checkpoint_refs(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
) -> bool {
    let Ok(out) = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&["for-each-ref", "--count=1", REF_PREFIX]),
        },
        "for-each-ref",
    )
    .await
    else {
        return true;
    };
    !String::from_utf8_lossy(&out).trim().is_empty()
}

async fn prune_locked(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    session_id: &str,
    sanitized_session: &str,
    max_checkpoints: usize,
) -> HermesResult<usize> {
    let entries = list_locked(
        git,
        shadow_dir,
        workspace_canon,
        session_id,
        sanitized_session,
    )
    .await?;
    if entries.len() <= max_checkpoints {
        return Ok(0);
    }
    let mut removed = 0usize;
    let mut removal_error = None;
    for entry in &entries[max_checkpoints..] {
        if let Err(error) = run_git(
            &GitInvocation {
                binary: git,
                shadow_dir,
                workspace: Some(workspace_canon),
                cwd: workspace_canon,
                index_file: None,
                args: os_args(&["update-ref", "-d", &entry.refname]),
            },
            "update-ref",
        )
        .await
        {
            removal_error = Some(error);
            break;
        }
        removed += 1;
    }
    if removed > 0
        && let Err(error) = run_git(
            &GitInvocation {
                binary: git,
                shadow_dir,
                workspace: Some(workspace_canon),
                cwd: workspace_canon,
                index_file: None,
                args: os_args(&["prune", "--expire=now"]),
            },
            "prune",
        )
        .await
    {
        tracing::warn!(error = %error, "git prune after checkpoint deletion failed");
    }
    if let Some(error) = removal_error {
        return Err(error);
    }
    Ok(removed)
}

fn checkpoint_id_sequence(id: &str) -> Option<u64> {
    id.rsplit_once('-')?.1.parse().ok()
}

fn parse_ref_listing(
    stdout: &[u8],
    expected_prefix: &str,
    session_id: &str,
    workspace: &Path,
) -> Vec<CheckpointEntry> {
    let text = String::from_utf8_lossy(stdout);
    let prefix_slash = format!("{expected_prefix}/");
    let mut entries = Vec::new();

    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, '\0');
        let (Some(refname), Some(commit), Some(subject)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let Some(ref_id) = refname.strip_prefix(&prefix_slash) else {
            continue;
        };
        if ref_id.contains('/') || validate_checkpoint_id(ref_id).is_err() || !is_valid_oid(commit)
        {
            continue;
        }
        let Ok(meta) = serde_json::from_str::<CheckpointMeta>(subject) else {
            continue;
        };
        if meta.session_id != session_id || meta.id != ref_id {
            continue;
        }
        entries.push(CheckpointEntry {
            refname: refname.to_owned(),
            info: CheckpointInfo {
                id: meta.id,
                session_id: meta.session_id,
                turn: meta.turn,
                commit: commit.to_owned(),
                created_at_epoch_secs: meta.created_at_epoch_secs,
                workspace: workspace.to_path_buf(),
                summary: redact_summary(&meta.summary),
                preserved_ignored: Vec::new(),
            },
        });
    }

    entries.sort_by(|left, right| {
        right
            .info
            .turn
            .cmp(&left.info.turn)
            .then_with(|| {
                right
                    .info
                    .created_at_epoch_secs
                    .cmp(&left.info.created_at_epoch_secs)
            })
            .then_with(|| {
                checkpoint_id_sequence(&right.info.id).cmp(&checkpoint_id_sequence(&left.info.id))
            })
            .then_with(|| right.info.id.cmp(&left.info.id))
    });
    entries
}

fn build_git_command(inv: &GitInvocation<'_>) -> Command {
    let mut git_dir_arg = OsString::from("--git-dir=");
    git_dir_arg.push(inv.shadow_dir.as_os_str());

    let mut attributes_file_arg = OsString::from("core.attributesFile=");
    attributes_file_arg.push(GIT_ATTRIBUTES_FILE_NULL);

    let mut cmd = Command::new(inv.binary);
    cmd.args([
        "-c",
        GIT_HOOKS_PATH_NULL,
        "-c",
        "protocol.file.allow=never",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.sshCommand=false",
        "-c",
    ])
    .arg(&attributes_file_arg)
    .arg(git_dir_arg);

    if let Some(workspace) = inv.workspace {
        let mut work_tree_arg = OsString::from("--work-tree=");
        work_tree_arg.push(workspace.as_os_str());
        cmd.arg(work_tree_arg);
    }

    cmd.args(&inv.args)
        .current_dir(inv.cwd)
        .env_clear()
        .env("PATH", SAFE_GIT_PATH)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", GIT_CONFIG_GLOBAL_NULL)
        .env("GIT_ATTR_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_AUTHOR_NAME", "hermes")
        .env("GIT_AUTHOR_EMAIL", "hermes@local")
        .env("GIT_COMMITTER_NAME", "hermes")
        .env("GIT_COMMITTER_EMAIL", "hermes@local")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(index_file) = inv.index_file {
        cmd.env("GIT_INDEX_FILE", index_file);
    }
    #[cfg(unix)]
    cmd.process_group(0);

    cmd
}

async fn read_pipe_bounded<R>(mut pipe: R, max_bytes: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut buf = Vec::with_capacity(max_bytes.min(8192));
    let mut chunk = [0_u8; 8192];
    let mut exceeded = false;
    loop {
        let read = pipe.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        let retained = max_bytes.saturating_sub(buf.len()).min(read);
        buf.extend_from_slice(&chunk[..retained]);
        exceeded |= read > retained;
    }
    Ok((buf, exceeded))
}

async fn drain_pipe_task(
    mut task: tokio::task::JoinHandle<std::io::Result<(Vec<u8>, bool)>>,
    stream_name: &str,
) -> HermesResult<(Vec<u8>, bool)> {
    match tokio::time::timeout(PIPE_DRAIN_TIMEOUT, &mut task).await {
        Ok(Ok(Ok(result))) => Ok(result),
        Ok(Ok(Err(error))) => Err(HermesError::Tool(format!(
            "failed reading git {stream_name}: {}",
            error.kind()
        ))),
        Ok(Err(error)) => Err(HermesError::Tool(format!(
            "git {stream_name} reader task failed: {error}"
        ))),
        Err(_) => {
            task.abort();
            Err(HermesError::Timeout(format!(
                "timed out draining git {stream_name} pipe"
            )))
        }
    }
}

async fn run_git(inv: &GitInvocation<'_>, label: &str) -> HermesResult<Vec<u8>> {
    let mut command = build_git_command(inv);
    run_git_output(&mut command, label, MAX_GIT_OUTPUT_BYTES).await
}

async fn run_git_large_output(inv: &GitInvocation<'_>, label: &str) -> HermesResult<Vec<u8>> {
    let mut command = build_git_command(inv);
    run_git_output(&mut command, label, MAX_LS_FILES_OUTPUT_BYTES).await
}

/// Run one git invocation whose stdin is a bounded private file instead of
/// the default null device, keeping both output streams capped like every
/// other shadow-git call.
///
/// Input file names are always literal: `GIT_LITERAL_PATHSPECS=1` keeps a
/// workspace name with pathspec magic from being reinterpreted, while
/// `cat-file` callers are unaffected because they pass object IDs.
async fn run_git_with_stdin_file(
    inv: &GitInvocation<'_>,
    input_path: &Path,
    label: &str,
    maximum: usize,
) -> HermesResult<Vec<u8>> {
    let stdin = fs::File::open(input_path)
        .map_err(|error| sanitize_io_error("open git stdin input", error.kind()))?;
    let mut command = build_git_command(inv);
    command.env("GIT_LITERAL_PATHSPECS", "1");
    command.stdin(Stdio::from(stdin));
    run_git_output(&mut command, label, maximum).await
}

/// Run one bounded subprocess whose stdout/stderr are captured with the same
/// git semantics used by [`run_git`] and [`run_git_large_output`], rejecting
/// output that exceeds `maximum` bytes.
async fn run_git_output(
    command: &mut Command,
    label: &str,
    maximum: usize,
) -> HermesResult<Vec<u8>> {
    let (bytes, exceeded) = run_command_capped(command, label, maximum).await?;
    if exceeded {
        return Err(HermesError::Tool(format!(
            "git {label} stdout exceeded limit ({maximum} bytes)"
        )));
    }
    Ok(bytes)
}

async fn run_git_capped(
    inv: &GitInvocation<'_>,
    label: &str,
    maximum: usize,
) -> HermesResult<(Vec<u8>, bool)> {
    let mut command = build_git_command(inv);
    run_command_capped(&mut command, label, maximum).await
}

/// Shared bounded subprocess runner used by git invocations and by tests that
/// need identical stdout caps without writing a fake executable to disk.
async fn run_command_capped(
    command: &mut Command,
    label: &str,
    maximum: usize,
) -> HermesResult<(Vec<u8>, bool)> {
    run_command_capped_with_differences(command, label, maximum, false).await
}

/// Run a bounded command, optionally accepting status 1 as `git diff`'s difference result.
async fn run_command_capped_with_differences(
    command: &mut Command,
    label: &str,
    maximum: usize,
    accept_differences: bool,
) -> HermesResult<(Vec<u8>, bool)> {
    let mut child = command.spawn().map_err(|error| {
        HermesError::Tool(format!("failed executing git {label}: {}", error.kind()))
    })?;
    let mut pg_guard = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stdout pipe".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stderr pipe".to_owned()))?;

    let stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, maximum));
    let stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, MAX_GIT_OUTPUT_BYTES));

    let status = match tokio::time::timeout(GIT_TIMEOUT, child.wait()).await {
        Ok(Ok(status)) => {
            pg_guard.disarm();
            status
        }
        Ok(Err(error)) => {
            pg_guard.kill_now();
            let _ = child.kill().await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Tool(format!(
                "failed waiting for git {label}: {}",
                error.kind()
            )));
        }
        Err(_) => {
            pg_guard.kill_now();
            let _ = child.kill().await;
            let _ = tokio::time::timeout(PIPE_DRAIN_TIMEOUT, child.wait()).await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Timeout(format!(
                "git {label} timed out after {}s",
                GIT_TIMEOUT.as_secs()
            )));
        }
    };

    let (stdout_res, stderr_res) = tokio::join!(
        drain_pipe_task(stdout_task, "stdout"),
        drain_pipe_task(stderr_task, "stderr"),
    );
    let (stdout_bytes, stdout_exceeded) = stdout_res?;
    let (stderr_bytes, _stderr_exceeded) = stderr_res?;

    if !(status.success() || accept_differences && status.code() == Some(1)) {
        let raw = String::from_utf8_lossy(&stderr_bytes);
        let redacted = Redactor::redact_text(raw.trim(), None);
        let clean = sanitize_inline(&redacted, MAX_STDERR_CHARS);
        return Err(HermesError::Tool(format!(
            "git {label} exited with status {status}: {clean}"
        )));
    }
    Ok((stdout_bytes, stdout_exceeded))
}

#[cfg(unix)]
fn current_unix_uid() -> Option<u32> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::sync::OnceLock;

    static CURRENT_UID: OnceLock<Option<u32>> = OnceLock::new();
    *CURRENT_UID.get_or_init(|| {
        if let Ok(process) = fs::metadata("/proc/self") {
            return Some(process.uid());
        }

        let probe = std::env::temp_dir().join(format!(".hermes-uid-{}", Uuid::new_v4()));
        let mut options = fs::OpenOptions::new();
        options
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(unix_o_nofollow());
        let uid = match options.open(&probe) {
            Ok(file) => file.metadata().ok().map(|meta| meta.uid()),
            Err(_) => None,
        };
        let _ = fs::remove_file(probe);
        uid
    })
}

#[cfg(unix)]
fn has_safe_unix_owner(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    let owner = meta.uid();
    owner == 0 || current_unix_uid().is_some_and(|uid| owner == uid)
}

#[cfg(unix)]
fn is_safe_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    let Ok(canonical) = fs::canonicalize(path) else {
        return false;
    };
    let Ok(meta) = fs::symlink_metadata(&canonical) else {
        return false;
    };
    let mode = meta.permissions().mode();
    if !meta.is_file() || mode & 0o111 == 0 || mode & 0o022 != 0 || !has_safe_unix_owner(&meta) {
        return false;
    }
    let Some(parent) = canonical.parent() else {
        return false;
    };
    fs::symlink_metadata(parent).is_ok_and(|meta| {
        meta.is_dir() && meta.permissions().mode() & 0o022 == 0 && has_safe_unix_owner(&meta)
    })
}

#[cfg(unix)]
fn is_safe_search_dir(dir: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    if !dir.is_absolute() {
        return false;
    }
    fs::canonicalize(dir)
        .and_then(fs::symlink_metadata)
        .is_ok_and(|meta| {
            meta.is_dir() && (meta.permissions().mode() & 0o022 == 0) && has_safe_unix_owner(&meta)
        })
}

fn resolve_git_binary() -> HermesResult<PathBuf> {
    #[cfg(unix)]
    {
        const FIXED_PATHS: &[&str] = &[
            "/usr/bin/git",
            "/bin/git",
            "/usr/local/bin/git",
            "/opt/homebrew/bin/git",
        ];
        for candidate in FIXED_PATHS {
            let path = Path::new(candidate);
            if is_safe_executable_file(path) {
                return Ok(path.to_path_buf());
            }
        }
        if let Some(path_env) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_env) {
                if !is_safe_search_dir(&dir) {
                    continue;
                }
                let candidate = dir.join("git");
                if is_safe_executable_file(&candidate) {
                    return Ok(candidate);
                }
            }
        }
        Err(HermesError::NotFound(
            "git executable not found in trusted paths".to_owned(),
        ))
    }
    #[cfg(not(unix))]
    {
        if let Some(path_env) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_env) {
                if !dir.is_absolute() {
                    continue;
                }
                let candidate = dir.join("git.exe");
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        Err(HermesError::NotFound(
            "git executable not found in PATH".to_owned(),
        ))
    }
}

fn os_args(items: &[&str]) -> Vec<OsString> {
    items.iter().copied().map(OsString::from).collect()
}

fn sanitize_io_error(action: &str, kind: ErrorKind) -> HermesError {
    HermesError::Io(std::io::Error::new(kind, format!("{action}: {kind}")))
}

fn reject_parent_dir(path: &Path, label: &str) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} path must not be empty"
        )));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(format!(
            "refusing parent-directory traversal in {label} path"
        )));
    }
    Ok(())
}

fn reject_symlink_dir_if_exists(path: &Path, label: &str) -> HermesResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink {label} directory"
        ))),
        Ok(meta) if !meta.is_dir() => Err(HermesError::Validation(format!(
            "{label} path is not a directory"
        ))),
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(sanitize_io_error(
            &format!("inspect {label} directory"),
            error.kind(),
        )),
    }
}

fn validate_workspace(workspace: &Path) -> HermesResult<PathBuf> {
    if workspace.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "workspace path must not be empty".to_owned(),
        ));
    }
    if !reject_symlink_dir_if_exists(workspace, "workspace")? {
        return Err(HermesError::NotFound(
            "workspace directory does not exist".to_owned(),
        ));
    }
    fs::canonicalize(workspace)
        .map_err(|error| sanitize_io_error("canonicalize workspace", error.kind()))
}

fn workspace_repo_hash(workspace_canon: &Path) -> String {
    #[cfg(unix)]
    let digest = {
        use std::os::unix::ffi::OsStrExt;
        Redactor::sha256_hex(workspace_canon.as_os_str().as_bytes())
    };
    #[cfg(not(unix))]
    let digest = Redactor::sha256_hex(workspace_canon.to_string_lossy().as_bytes());
    digest.get(..REPO_HASH_LEN).unwrap_or(&digest).to_owned()
}

fn validate_diff_session_id(session_id: &str) -> HermesResult<()> {
    if session_id.is_empty()
        || session_id.len() > 128
        || session_id.eq_ignore_ascii_case("current")
        || !session_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(HermesError::Validation(
            "session id must be 1..=128 ASCII alphanumeric, '-', '_', or '.' characters".to_owned(),
        ));
    }
    Ok(())
}

fn sanitize_session_id(session_id: &str) -> HermesResult<String> {
    validate_diff_session_id(session_id)?;
    let mut prefix = String::with_capacity(session_id.len().clamp(1, MAX_SESSION_PREFIX_LEN));
    for ch in session_id.chars() {
        if prefix.len() >= MAX_SESSION_PREFIX_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
            prefix.push(ch);
        } else {
            prefix.push('_');
        }
    }
    if prefix.is_empty() || prefix.starts_with('-') {
        prefix.insert(0, 's');
    }
    let digest = Redactor::sha256_hex(session_id.as_bytes());
    let suffix = digest.get(..SESSION_HASH_LEN).unwrap_or(&digest);
    Ok(format!("{prefix}-{suffix}"))
}

fn validate_checkpoint_id(checkpoint_id: &str) -> HermesResult<()> {
    if checkpoint_id.is_empty()
        || checkpoint_id.len() > MAX_CHECKPOINT_ID_LEN
        || checkpoint_id.starts_with('-')
        || !checkpoint_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(
            "checkpoint id must be 1..=64 ASCII alphanumeric, '-', or '_' characters".to_owned(),
        ));
    }
    Ok(())
}

fn is_valid_oid(value: &str) -> bool {
    (40..=64).contains(&value.len()) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Whether a character is an invisible Unicode format (`Cf`) or bidi character.
const fn is_bidi_or_format(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

fn sanitize_inline(input: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for ch in input.trim().chars() {
        if count >= max_chars {
            break;
        }
        if matches!(ch, '\r' | '\n' | '\t') {
            out.push(' ');
            count += 1;
        } else if !ch.is_control() && !is_bidi_or_format(ch) {
            out.push(ch);
            count += 1;
        }
    }
    out.trim().to_owned()
}

fn sanitize_summary(input: &str) -> String {
    const REDACTION_MARKER: &str = "[REDACTED]";

    let extended = sanitize_inline(
        input,
        MAX_SUMMARY_CHARS + REDACTION_MARKER.len().saturating_sub(1),
    );
    let Some((boundary, _)) = extended.char_indices().nth(MAX_SUMMARY_CHARS) else {
        return extended;
    };
    let (prefix, suffix) = extended.split_at(boundary);
    let mut bounded = prefix.to_owned();
    for split in (1..REDACTION_MARKER.len()).rev() {
        let (marker_prefix, marker_suffix) = REDACTION_MARKER.split_at(split);
        if prefix.ends_with(marker_prefix) && suffix.starts_with(marker_suffix) {
            bounded.truncate(bounded.len() - marker_prefix.len());
            break;
        }
    }
    bounded.trim_end().to_owned()
}

fn redact_summary(summary: &str) -> String {
    const SPLIT_SECRET_MARGIN_CHARS: usize = 512;

    let redacted = Redactor::redact_text(summary, None);
    let sanitized = sanitize_inline(
        &redacted,
        MAX_SUMMARY_CHARS.saturating_add(SPLIT_SECRET_MARGIN_CHARS),
    );
    let redacted = Redactor::redact_text(&sanitized, None);
    sanitize_summary(&redacted)
}

#[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
fn parse_single_git_path(entry: &[u8]) -> HermesResult<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Ok(PathBuf::from(OsStr::from_bytes(entry)))
    }
    #[cfg(not(unix))]
    {
        let text = std::str::from_utf8(entry).map_err(|_| {
            HermesError::Validation("git reported a non-UTF-8 workspace path".to_owned())
        })?;
        Ok(PathBuf::from(text))
    }
}

fn parse_nul_paths(bytes: &[u8]) -> HermesResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in bytes.split(|&byte| byte == 0) {
        if entry.is_empty() {
            continue;
        }
        paths.push(parse_single_git_path(entry)?);
    }
    Ok(paths)
}

/// Parse NUL-separated `git ls-tree -r -z` output into the full list of
/// tracked entry paths and the subset a forced checkout writes as files.
///
/// Gitlink entries (`160000 commit`) remain directories on `git checkout
/// --force` and do not unlink working-tree subdirectories, so only
/// non-gitlink entries (regular files and symlinks) are returned for
/// directory-collision checks. Gitlinks still count toward the tracked
/// list, because the checkout must run for a tree holding nothing else.
fn parse_ls_tree_checkout_files(bytes: &[u8]) -> HermesResult<(Vec<PathBuf>, Vec<PathBuf>)> {
    let mut tracked_paths = Vec::new();
    let mut checkout_files = Vec::new();
    for entry in bytes.split(|&byte| byte == 0) {
        if entry.is_empty() {
            continue;
        }
        let Some(tab) = entry.iter().position(|&byte| byte == b'\t') else {
            return Err(HermesError::Validation(
                "git ls-tree returned a malformed entry".to_owned(),
            ));
        };
        let header = &entry[..tab];
        let path = parse_single_git_path(&entry[tab + 1..])?;
        if !header.starts_with(b"160000 ") {
            checkout_files.push(path.clone());
        }
        tracked_paths.push(path);
    }
    Ok((tracked_paths, checkout_files))
}

fn protected_credential_directory(name: &str) -> bool {
    const DIRECTORIES: &[&str] = &[".git", ".hermes", ".ssh", ".aws", ".kube", "secrets"];
    DIRECTORIES.contains(&name.to_ascii_lowercase().as_str())
}

fn protected_credential_file_path(name_or_path: &str) -> bool {
    const FILES: &[&str] = &[
        ".npmrc",
        ".netrc",
        "_netrc",
        ".pgpass",
        ".pypirc",
        ".git-credentials",
        ".htpasswd",
        "auth.json",
        "kubeconfig",
    ];
    const NESTED_PATHS: &[&str] = &[".docker/config.json", ".config/gh/hosts.yml"];
    const PREFIXES: &[&str] = &["id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"];
    const SUFFIXES: &[&str] = &[
        ".kubeconfig",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".tfvars",
        ".jks",
        ".keystore",
    ];

    let folded = name_or_path.to_ascii_lowercase().replace('\\', "/");
    let leaf = folded.rsplit('/').next().unwrap_or(folded.as_str());
    FILES.contains(&leaf)
        || leaf == ".env"
        || leaf.starts_with(".env.")
        || leaf == ".envrc"
        || leaf.starts_with(".envrc.")
        || leaf.starts_with(".env-")
        || PREFIXES.iter().any(|prefix| leaf.starts_with(prefix))
        || SUFFIXES.iter().any(|suffix| leaf.ends_with(suffix))
        || leaf.contains(".tfstate")
        || NESTED_PATHS.iter().any(|path| {
            folded
                .strip_suffix(path)
                .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('/'))
        })
}

fn is_excluded_checkpoint_directory(rel: &Path) -> bool {
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                let Some(part) = part.to_str() else {
                    return true;
                };
                if protected_credential_directory(part) {
                    return true;
                }
            }
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => return true,
        }
    }
    false
}

/// Whether `relative` names a top-level directory the workspace's own
/// `.gitignore` ignores, as precomputed by
/// [`ignored_top_level_directory_names`].
fn is_ignored_top_level_directory(relative: &Path, ignored: &HashSet<String>) -> bool {
    let mut components = relative.components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(first)), None) => {
            first.to_str().is_some_and(|name| ignored.contains(name))
        }
        _ => false,
    }
}

/// Names the workspace's top-level `.gitignore` ignores with a plain
/// directory-name pattern.
///
/// Only unambiguous single-component patterns are honoured (`node_modules`,
/// `/target/`, with a later `!dist` negation winning), so the result stays in
/// lock-step with what `git add` stages:
///
/// * a top-level directory matched by its own root `.gitignore` pattern can
///   never be re-included by a deeper `.gitignore`, because git does not
///   descend into an excluded directory;
/// * no deeper pattern can affect a top-level path at all.
///
/// The file is read through [`read_bounded_regular_file`], so a symlinked,
/// non-regular, or over-budget `.gitignore` (a FIFO that would block a plain
/// read, or a multi-gigabyte file) is treated as unparseable instead of
/// followed, hung on, or loaded whole. Line and pattern trimming mirror
/// `git check-ignore`: at most one trailing `\r` (the CRLF half of the line
/// ending, which `lines` already strips) and unescaped trailing ASCII spaces
/// are removed, then at most one leading and one trailing `/` - never `\t`,
/// a lone `\r`, or repeated slashes, which git keeps distinct.
///
/// Anything ambiguous bails out to an empty set, which only makes the bounds
/// walk visit more of the tree - never less than git stages. That includes
/// a negation that is not itself a plain component: `![t]arget` re-includes
/// `target` through git's glob semantics while this parser cannot interpret
/// it, so keeping an earlier plain `target` skip would stage everything
/// inside the directory without bounds. Globs, multi-component paths,
/// escaped or commented lines, and over-budget files are likewise ignored.
fn ignored_top_level_directory_names(workspace: &Path) -> HashSet<String> {
    let Some(raw) = read_bounded_regular_file(
        &workspace.join(".gitignore"),
        MAX_GITIGNORE_PARSE_BYTES as u64,
    ) else {
        return HashSet::new();
    };
    let text = String::from_utf8_lossy(&raw);
    let mut ignored = HashSet::new();
    for line in text.lines() {
        // Spaces only, never `\t` or a lone `\r`: git keeps `target\t`,
        // `target\r `, and `target\r\r` distinct from `target`, so those
        // bytes must survive and fail the plain-component check below. An
        // escaped trailing space (`target\ `) also survives git's trim, but
        // its backslash alone already fails that check.
        let line = line.trim_end_matches(' ');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (negated, pattern) = match line.strip_prefix('!') {
            Some(rest) => (true, rest),
            None => (false, line),
        };
        // At most one `/` on either side: stripping a second trailing slash
        // off `/target//` would invent a skip git never stages, so the
        // leftover `/` must stay and fail the plain-component check.
        let pattern = pattern.strip_prefix('/').unwrap_or(pattern);
        let pattern = pattern.strip_suffix('/').unwrap_or(pattern);
        if !is_plain_ignore_component(pattern) {
            if negated {
                // A negation that is not a plain component could still
                // re-include a directory a plain pattern ignored, and git
                // would stage it while this parser keeps skipping the walk.
                return HashSet::new();
            }
            continue;
        }
        if negated {
            ignored.remove(pattern);
        } else {
            ignored.insert(pattern.to_owned());
        }
    }
    ignored
}

/// Whether `pattern` is a single literal path component safe to match against
/// a directory name, with no gitignore metacharacters or whitespace.
fn is_plain_ignore_component(pattern: &str) -> bool {
    !pattern.is_empty()
        && pattern
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
}

/// Whether `relative` is a `.git` marker inside a workspace subdirectory,
/// naming a foreign nested repository (a directory, gitfile, or symlink).
///
/// The check is case-insensitive to match the static staging pathspecs on
/// case-insensitive filesystems; the workspace root's own `.git` is not a
/// nested marker.
fn is_nested_git_marker(relative: &Path) -> bool {
    relative
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case(OsStr::new(".git")))
        && relative
            .parent()
            .is_some_and(|parent| !parent.as_os_str().is_empty())
}

/// Render `relative` as an exclude pathspec whose body matches literally.
///
/// `literal` magic keeps glob metacharacters in workspace names (a directory
/// literally named `we[ird]`) from widening the exclusion, and the body is
/// joined with `/` regardless of the host separator. `None` when `relative`
/// holds no normal components.
fn exclude_literal_pathspec(relative: &Path) -> Option<OsString> {
    let mut spec = OsString::from(":(exclude,literal)");
    spec.push(git_relative_body(relative)?);
    Some(spec)
}

/// Join `relative`'s normal components into a `/`-separated git path body.
fn git_relative_body(relative: &Path) -> Option<OsString> {
    let mut body = OsString::new();
    let mut first = true;
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return None;
        };
        if !first {
            body.push("/");
        }
        body.push(part);
        first = false;
    }
    if first { None } else { Some(body) }
}

/// Return whether a relative path names credential material that must never be
/// staged, diffed, restored, or deleted by checkpoint operations.
fn is_protected_credential_path(rel: &Path) -> bool {
    let mut normalized = String::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                let Some(part) = part.to_str() else {
                    return true;
                };
                if protected_credential_directory(part) {
                    return true;
                }
                if !normalized.is_empty() {
                    normalized.push('/');
                }
                normalized.push_str(part);
            }
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => return true,
        }
    }
    protected_credential_file_path(&normalized)
}

fn is_unsafe_or_protected_rel_path(rel: &Path) -> bool {
    let mut saw_normal = false;
    for component in rel.components() {
        match component {
            Component::Normal(_) => saw_normal = true,
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => return true,
        }
    }
    !saw_normal || is_protected_credential_path(rel)
}

/// Without descriptor-relative `unlinkat`, safe stdlib Rust cannot atomically pin the
/// parent and leaf. These checks narrow the race, but a concurrently malicious workspace
/// writer can still replace a component between the final verification and `remove_file`.
fn remove_workspace_file_safely(workspace: &Path, rel: &Path) -> HermesResult<()> {
    if is_unsafe_or_protected_rel_path(rel) {
        return Ok(());
    }
    let workspace_meta = fs::symlink_metadata(workspace)
        .map_err(|error| sanitize_io_error("inspect workspace removal root", error.kind()))?;
    if workspace_meta.file_type().is_symlink() || !workspace_meta.is_dir() {
        return Err(HermesError::Security(
            "workspace removal root must be a real directory".to_owned(),
        ));
    }
    let workspace_canon = fs::canonicalize(workspace)
        .map_err(|error| sanitize_io_error("canonicalize workspace removal root", error.kind()))?;
    let components: Vec<&OsStr> = rel
        .components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part),
            _ => None,
        })
        .collect();
    let Some((leaf, parents)) = components.split_last() else {
        return Ok(());
    };

    let mut parent_path = workspace_canon.clone();
    for parent in parents {
        parent_path.push(parent);
        match fs::symlink_metadata(&parent_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(
                    "refusing to delete through symlinked workspace directory".to_owned(),
                ));
            }
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                return Err(sanitize_io_error(
                    "inspect workspace ancestor",
                    error.kind(),
                ));
            }
        }
    }

    let leaf_path = parent_path.join(leaf);
    let leaf_meta = match fs::symlink_metadata(&leaf_path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(sanitize_io_error(
                "inspect post-checkpoint file",
                error.kind(),
            ));
        }
    };
    if leaf_meta.is_dir() {
        return Ok(());
    }
    #[cfg(windows)]
    if leaf_meta.file_type().is_symlink()
        && fs::metadata(&leaf_path).is_ok_and(|meta| meta.is_dir())
    {
        return Ok(());
    }

    let parent_meta = fs::symlink_metadata(&parent_path)
        .map_err(|error| sanitize_io_error("verify workspace removal parent", error.kind()))?;
    if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
        return Err(HermesError::Security(
            "workspace removal parent must be a real directory".to_owned(),
        ));
    }
    let canonical_parent = fs::canonicalize(&parent_path)
        .map_err(|error| sanitize_io_error("verify workspace removal parent", error.kind()))?;
    let canonical_meta = fs::symlink_metadata(&canonical_parent)
        .map_err(|error| sanitize_io_error("inspect canonical removal parent", error.kind()))?;
    #[cfg(unix)]
    let same_parent = {
        use std::os::unix::fs::MetadataExt;
        canonical_meta.dev() == parent_meta.dev() && canonical_meta.ino() == parent_meta.ino()
    };
    #[cfg(windows)]
    let same_parent = canonical_parent
        .as_os_str()
        .eq_ignore_ascii_case(parent_path.as_os_str());
    #[cfg(not(any(unix, windows)))]
    let same_parent = canonical_parent == parent_path;
    if !canonical_meta.is_dir()
        || canonical_meta.file_type().is_symlink()
        || !same_parent
        || !canonical_parent.starts_with(&workspace_canon)
    {
        return Err(HermesError::Security(
            "workspace removal parent changed or escaped its root".to_owned(),
        ));
    }
    match fs::remove_file(&leaf_path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(sanitize_io_error(
            "remove post-checkpoint file",
            error.kind(),
        )),
    }
}

/// Plan how the forced checkout must treat directories sitting where the
/// target checkpoint tracks a file.
///
/// Returns the tracked paths whose current occupant is a directory the
/// checkout must leave untouched. An ignored directory replacing a tracked
/// file is opaque user state the checkpoint never captured, so restoring
/// over it is skipped instead of destroying it - its contents were never
/// bounded by a snapshot walk, so scanning it could also starve the
/// workspace entry budget. Any other directory holding credential material
/// fails closed with a security error before the workspace is mutated.
fn untouchable_checkout_directories(
    workspace: &Path,
    tracked_paths: &[PathBuf],
    max_workspace_files: usize,
) -> HermesResult<Vec<PathBuf>> {
    let ignored_top_level = ignored_top_level_directory_names(workspace);
    let mut skipped = Vec::new();
    for rel_path in tracked_paths {
        if is_unsafe_or_protected_rel_path(rel_path) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(workspace.join(rel_path)) else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        if is_ignored_top_level_directory(rel_path, &ignored_top_level) {
            skipped.push(rel_path.clone());
            continue;
        }
        if directory_holds_protected_material(workspace, rel_path, max_workspace_files)? {
            return Err(HermesError::Security(format!(
                "rollback would replace directory `{}` holding credential material",
                rel_path.display()
            )));
        }
    }
    Ok(skipped)
}

/// Whether `rel`, a workspace directory, contains credential material.
///
/// Walks the directory without following symlinks and reports `true` on the
/// first protected entry, so protected directories such as `foo/.git` are
/// never descended into. Ignored top-level directories never reach this
/// walk (they are skipped wholesale by [`untouchable_checkout_directories`]).
/// The walk reuses the workspace entry budget: every non-protected entry it
/// can visit was already counted by the bounds walk that precedes a
/// rollback, and a directory that cannot be proven safe is reported as an
/// error rather than silently destroyed.
fn directory_holds_protected_material(
    workspace: &Path,
    rel: &Path,
    max_workspace_files: usize,
) -> HermesResult<bool> {
    let max_walk_entries = max_workspace_files.saturating_mul(2).max(1);
    let mut pending = vec![rel.to_path_buf()];
    let mut visited_entries = 0_usize;
    while let Some(current) = pending.pop() {
        let entries = fs::read_dir(workspace.join(&current)).map_err(|error| {
            sanitize_io_error("walk replaced workspace directory", error.kind())
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                sanitize_io_error("read replaced workspace entry", error.kind())
            })?;
            visited_entries = visited_entries.saturating_add(1);
            if visited_entries > max_walk_entries {
                return Err(HermesError::Validation(format!(
                    "workspace exceeds checkpoint metadata walk limit ({max_walk_entries} entries)"
                )));
            }
            let path = entry.path();
            let relative = path.strip_prefix(workspace).map_err(|_| {
                HermesError::Security("workspace bounds walk escaped its root".to_owned())
            })?;
            if is_protected_credential_path(relative) {
                return Ok(true);
            }
            if fs::symlink_metadata(&path)
                .map_err(|error| {
                    sanitize_io_error("inspect replaced workspace entry", error.kind())
                })?
                .is_dir()
            {
                pending.push(relative.to_path_buf());
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn run_test_git(git: &Path, workspace: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new(git)
            .args([
                "-c",
                "user.name=tester",
                "-c",
                "user.email=tester@local",
                "-c",
                GIT_HOOKS_PATH_NULL,
            ])
            .args(args)
            .current_dir(workspace)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", GIT_CONFIG_GLOBAL_NULL)
            .env("GIT_TERMINAL_PROMPT", "0")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    }

    #[tokio::test]
    async fn snapshot_list_dedup_and_preserves_workspace_git() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        fs::write(workspace.join(".env"), "API_KEY=initial\n").unwrap();

        let _ = run_test_git(&git, &workspace, &["init", "--quiet"]);
        let _ = run_test_git(&git, &workspace, &["add", "a.txt"]);
        let _ = run_test_git(&git, &workspace, &["commit", "--quiet", "-m", "init"]);
        let head_before = run_test_git(&git, &workspace, &["rev-parse", "HEAD"]);

        let manager = CheckpointManager::new(home.clone(), DEFAULT_MAX_CHECKPOINTS).unwrap();
        assert_eq!(manager.max_checkpoints(), DEFAULT_MAX_CHECKPOINTS);
        assert_eq!(manager.list(&workspace, "sess-1").await.unwrap().len(), 0);
        assert!(home.join("checkpoints").join("store").is_dir());

        let first = manager
            .snapshot(&workspace, "sess-1", 1, "initial\nsnapshot")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.id, "1-1");
        assert_eq!(first.turn, 1);
        assert_eq!(first.session_id, "sess-1");
        assert_eq!(first.summary, "initial snapshot");
        assert_eq!(
            undo_hint(&first),
            "/undo to restore checkpoint 1-1 (turn 1)"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let store_mode = fs::metadata(home.join("checkpoints").join("store"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(store_mode & 0o777, 0o700);
        }

        // Same turn is deduplicated even after a file change.
        fs::write(workspace.join("a.txt"), "v2\n").unwrap();
        assert!(
            manager
                .snapshot(&workspace, "sess-1", 1, "duplicate turn")
                .await
                .unwrap()
                .is_none()
        );

        let second = manager
            .snapshot(&workspace, "sess-1", 2, "updated")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.id, "2-1");

        // Unchanged tree and `.env`-only edits do not create a new checkpoint.
        assert!(
            manager
                .snapshot(&workspace, "sess-1", 3, "no change")
                .await
                .unwrap()
                .is_none()
        );
        fs::write(workspace.join(".env"), "API_KEY=rotated\n").unwrap();
        assert!(
            manager
                .snapshot(&workspace, "sess-1", 4, "env only")
                .await
                .unwrap()
                .is_none()
        );

        let listed = manager.list(&workspace, "sess-1").await.unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, second.id);
        assert_eq!(listed[1].id, first.id);
        assert_eq!(manager.list(&workspace, "sess-2").await.unwrap().len(), 0);

        let head_after = run_test_git(&git, &workspace, &["rev-parse", "HEAD"]);
        assert_eq!(head_before, head_after);
    }

    #[tokio::test]
    async fn rollback_restores_files_and_preserves_git_env_and_ignored() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        let nested = workspace.join("nested");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::create_dir_all(&nested).unwrap();
        fs::write(workspace.join(".gitignore"), "*.log\n").unwrap();
        fs::write(workspace.join("a.txt"), "v1").unwrap();
        fs::write(workspace.join("sub").join("keep.txt"), "keep").unwrap();
        fs::write(workspace.join(".env"), "TOKEN=one").unwrap();
        fs::write(workspace.join(".ENV.production"), "CASE_TOKEN=one").unwrap();
        fs::write(nested.join("keep.txt"), "nested-keep").unwrap();
        fs::write(workspace.join("before.log"), "keep-before").unwrap();

        let _ = run_test_git(&git, &workspace, &["init", "--quiet"]);
        let git_head_before = fs::read_to_string(workspace.join(".git").join("HEAD")).unwrap();
        let _ = run_test_git(&git, &nested, &["init", "--quiet"]);
        let _ = run_test_git(&git, &nested, &["add", "keep.txt"]);
        let _ = run_test_git(&git, &nested, &["commit", "--quiet", "-m", "init"]);
        let nested_commit_before = run_test_git(&git, &nested, &["rev-parse", "HEAD"]);

        let manager = CheckpointManager::new(home, 10).unwrap();
        let cp1 = manager
            .snapshot(&workspace, "sess-1", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::write(workspace.join("a.txt"), "v2").unwrap();
        fs::write(workspace.join(".env"), "TOKEN=two").unwrap();
        fs::write(workspace.join(".ENV.production"), "CASE_TOKEN=two").unwrap();
        fs::remove_file(workspace.join("sub").join("keep.txt")).unwrap();
        fs::write(workspace.join("added.txt"), "temp").unwrap();
        fs::write(workspace.join("sub").join("added2.txt"), "temp2").unwrap();
        fs::write(workspace.join("after.log"), "keep-after").unwrap();

        // Cross-session and invalid refspec/traversal checkpoint IDs are rejected.
        assert!(
            manager
                .rollback(&workspace, "sess-2", &cp1.id)
                .await
                .is_err()
        );
        for bad_id in [
            "",
            "../1-1",
            "1-1/../../HEAD",
            "HEAD~1",
            "1-1^{tree}",
            "-flag",
            "bad id",
        ] {
            assert!(
                manager
                    .rollback(&workspace, "sess-1", bad_id)
                    .await
                    .is_err(),
                "expected rejection for checkpoint id {bad_id:?}"
            );
        }

        let restored = manager
            .rollback(&workspace, "sess-1", &cp1.id)
            .await
            .unwrap();
        assert_eq!(restored.id, cp1.id);
        assert_eq!(fs::read_to_string(workspace.join("a.txt")).unwrap(), "v1");
        assert_eq!(
            fs::read_to_string(workspace.join("sub").join("keep.txt")).unwrap(),
            "keep"
        );
        assert!(!workspace.join("added.txt").exists());
        assert!(!workspace.join("sub").join("added2.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.join(".env")).unwrap(),
            "TOKEN=two"
        );
        assert_eq!(
            fs::read_to_string(workspace.join(".ENV.production")).unwrap(),
            "CASE_TOKEN=two"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("before.log")).unwrap(),
            "keep-before"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("after.log")).unwrap(),
            "keep-after"
        );
        assert_eq!(
            fs::read_to_string(workspace.join(".git").join("HEAD")).unwrap(),
            git_head_before
        );
        assert_eq!(
            run_test_git(&git, &nested, &["rev-parse", "HEAD"]),
            nested_commit_before
        );
        assert_eq!(
            fs::read_to_string(nested.join("keep.txt")).unwrap(),
            "nested-keep"
        );
    }

    #[tokio::test]
    async fn rollback_preserves_and_names_user_info_excluded_files() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let _ = run_test_git(&git, &workspace, &["init", "--quiet"]);
        fs::write(
            workspace.join(".git").join("info").join("exclude"),
            "*.local\n",
        )
        .unwrap();
        fs::write(workspace.join("tracked.txt"), "before").unwrap();
        fs::write(workspace.join("user.local"), "user-before").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "session", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("tracked.txt"), "after").unwrap();
        fs::write(workspace.join("user.local"), "user-after").unwrap();

        let restored = manager
            .rollback(&workspace, "session", &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
            "before"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("user.local")).unwrap(),
            "user-after"
        );
        assert_eq!(
            restored.preserved_ignored,
            vec![PathBuf::from("user.local")]
        );
    }

    #[tokio::test]
    async fn an_outer_repository_ignoring_the_project_does_not_ignore_its_files() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let outer = temp.path().join("outer");
        let project = outer.join("project");
        fs::create_dir_all(&project).unwrap();
        let _ = run_test_git(&git, &outer, &["init", "--quiet"]);
        fs::write(
            outer.join(".git").join("info").join("exclude"),
            "project/\n",
        )
        .unwrap();
        fs::write(project.join("tracked.txt"), "before").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&project, "session", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(project.join("tracked.txt"), "after").unwrap();

        let restored = manager
            .rollback(&project, "session", &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(project.join("tracked.txt")).unwrap(),
            "before"
        );
        assert_eq!(restored.preserved_ignored, Vec::<PathBuf>::new());
    }

    #[tokio::test]
    async fn rollback_removes_added_files_and_restores_tracked_files() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let workspace = temp.path().join("rollback-ws");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "checkpoint").unwrap();
        let cp = manager
            .snapshot(&workspace, "sess-empty", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("tracked.txt"), "changed").unwrap();
        fs::write(workspace.join("stray.txt"), "remove me").unwrap();

        let _ = manager
            .rollback(&workspace, "sess-empty", &cp.id)
            .await
            .unwrap();
        assert!(!workspace.join("stray.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
            "checkpoint"
        );
    }

    #[tokio::test]
    async fn prune_enforces_max_checkpoints_and_clamps_bounds() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(
            CheckpointManager::new(temp.path().join("h-low"), 0)
                .unwrap()
                .max_checkpoints(),
            1
        );
        assert_eq!(
            CheckpointManager::new(temp.path().join("h-high"), 9_999)
                .unwrap()
                .max_checkpoints(),
            MAX_CHECKPOINTS_LIMIT
        );

        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let home = temp.path().join("home");
        let workspace = temp.path().join("ws");
        fs::create_dir_all(&workspace).unwrap();

        let manager = CheckpointManager::new(home.clone(), 2).unwrap();
        for turn in 1..=3_u64 {
            fs::write(workspace.join("file.txt"), format!("turn-{turn}")).unwrap();
            let _ = manager
                .snapshot(&workspace, "sess-1", turn, "step")
                .await
                .unwrap()
                .unwrap();
        }
        let after_auto = manager.list(&workspace, "sess-1").await.unwrap();
        assert_eq!(after_auto.len(), 2);
        assert_eq!(after_auto[0].id, "3-1");
        assert_eq!(after_auto[1].id, "2-1");

        let tighter = CheckpointManager::new(home, 1).unwrap();
        let removed = tighter.prune(&workspace, "sess-1").await.unwrap();
        assert_eq!(removed, 1);
        let remaining = tighter.list(&workspace, "sess-1").await.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "3-1");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_symlink_home_and_workspace() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let real_home = temp.path().join("real-home");
        let link_home = temp.path().join("link-home");
        let real_ws = temp.path().join("real-ws");
        let link_ws = temp.path().join("link-ws");
        fs::create_dir_all(&real_home).unwrap();
        fs::create_dir_all(&real_ws).unwrap();
        symlink(&real_home, &link_home).unwrap();
        symlink(&real_ws, &link_ws).unwrap();

        assert!(CheckpointManager::new(link_home, 5).is_err());
        let manager = CheckpointManager::new(real_home, 5).unwrap();
        assert!(manager.snapshot(&link_ws, "sess-1", 1, "x").await.is_err());
    }

    #[tokio::test]
    async fn diff_is_session_scoped_bounded_and_excludes_dotenv() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("nested")).unwrap();
        fs::write(workspace.join("a.txt"), "before\n").unwrap();
        fs::write(workspace.join(".env"), "ROOT_SECRET=never-render\n").unwrap();
        fs::write(
            workspace.join("nested").join(".env.local"),
            "NESTED_SECRET=never-render\n",
        )
        .unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-1", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::write(workspace.join("a.txt"), "after\n").unwrap();
        fs::write(workspace.join("added.txt"), "new-file-contents\n").unwrap();
        fs::write(workspace.join(".env"), "ROOT_SECRET=rotated\n").unwrap();
        fs::write(workspace.join(".ENV.local"), "CASE_SECRET=never-render\n").unwrap();
        let rendered = manager
            .diff(&workspace, "sess-1", &checkpoint.id)
            .await
            .unwrap();
        assert!(rendered.diff.contains("after"));
        assert!(rendered.diff.contains("new-file-contents"));
        assert!(rendered.stat.contains("added.txt"));
        assert!(!rendered.diff.contains("never-render"));
        assert!(!rendered.stat.contains(".env"));
        assert!(!rendered.stat.contains(".ENV"));
        assert!(!rendered.truncated);
        let cumulative = manager
            .session_diff(&workspace, "sess-1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(cumulative, rendered);
        assert!(
            manager
                .session_diff(&workspace, "sess-2")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            manager
                .diff(&workspace, "sess-2", &checkpoint.id)
                .await
                .is_err()
        );
        assert!(
            manager
                .diff(&workspace, "../sess-1", &checkpoint.id)
                .await
                .is_err()
        );
        assert!(manager.diff(&workspace, "sess-1", "HEAD~1").await.is_err());

        fs::write(
            workspace.join("a.txt"),
            format!("{}\n", "x".repeat(100_000)),
        )
        .unwrap();
        let truncated = manager
            .diff(&workspace, "sess-1", &checkpoint.id)
            .await
            .unwrap();
        assert!(truncated.truncated);
        assert!(truncated.stat.len() + truncated.diff.len() <= MAX_DIFF_OUTPUT_BYTES);
    }

    fn write_fixture(workspace: &Path, relative: &str, contents: &str) {
        let path = workspace.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }

    #[tokio::test]
    async fn checkpoint_diffs_exclude_credential_files_at_every_depth() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("nested").join(".ssh")).unwrap();
        fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
        let credentials = [
            ".npmrc",
            "kubeconfig",
            ".envrc",
            "id_rsa",
            "nested/.npmrc",
            "nested/kubeconfig",
            "nested/.envrc",
            "nested/.ssh/id_rsa",
        ];
        for relative in credentials {
            write_fixture(&workspace, relative, "credential-before\n");
        }
        let checkpoint = manager
            .snapshot(&workspace, "sess-credentials", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("tracked.txt"), "after\n").unwrap();
        for relative in credentials {
            write_fixture(&workspace, relative, "credential-after\n");
        }
        let rendered = manager
            .diff(&workspace, "sess-credentials", &checkpoint.id)
            .await
            .unwrap();
        let cumulative = manager
            .session_diff(&workspace, "sess-credentials")
            .await
            .unwrap()
            .unwrap();
        assert!(rendered.diff.contains("after"));
        for output in [&rendered, &cumulative] {
            assert!(!output.diff.contains("credential-after"));
            assert!(!output.diff.contains("credential-before"));
            for relative in credentials {
                let name = Path::new(relative)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                assert!(
                    !output.stat.contains(&name),
                    "diff stat listed credential {relative}: {}",
                    output.stat
                );
            }
        }
    }

    #[tokio::test]
    async fn rollback_never_overwrites_or_deletes_credential_files() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
        let existing = [".npmrc", "kubeconfig", ".envrc", "id_rsa"];
        for relative in existing {
            write_fixture(&workspace, relative, "credential-v1\n");
        }
        let checkpoint = manager
            .snapshot(&workspace, "sess-credentials", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("tracked.txt"), "after\n").unwrap();
        for relative in existing {
            write_fixture(&workspace, relative, "credential-v2\n");
        }
        let added = [
            ".env-extra",
            "secrets/kubeconfig",
            "nested/.envrc",
            "nested/.ssh/id_rsa",
        ];
        for relative in added {
            write_fixture(&workspace, relative, "post-checkpoint\n");
        }
        let _ = manager
            .rollback(&workspace, "sess-credentials", &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
            "before\n"
        );
        for relative in existing {
            assert_eq!(
                fs::read_to_string(workspace.join(relative)).unwrap(),
                "credential-v2\n",
                "rollback overwrote {relative}"
            );
        }
        for relative in added {
            assert_eq!(
                fs::read_to_string(workspace.join(relative)).unwrap(),
                "post-checkpoint\n",
                "rollback deleted {relative}"
            );
        }
    }

    #[tokio::test]
    async fn rollback_refuses_to_replace_a_directory_holding_credentials() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        for (tracked, credential) in [
            ("foo", "foo/.env"),
            ("foo", "foo/.git/HEAD"),
            ("nested/foo", "nested/foo/.ssh/id_rsa"),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let workspace = temp.path().join("workspace");
            fs::create_dir_all(&workspace).unwrap();
            fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
            write_fixture(&workspace, tracked, "checkpoint file\n");
            let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
            let checkpoint = manager
                .snapshot(&workspace, "sess-dir-collision", 1, "base")
                .await
                .unwrap()
                .unwrap();

            fs::remove_file(workspace.join(tracked)).unwrap();
            write_fixture(&workspace, credential, "credential material\n");
            write_fixture(&workspace, &format!("{tracked}/added.txt"), "added\n");

            let error = manager
                .rollback(&workspace, "sess-dir-collision", &checkpoint.id)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{credential}: {error}"
            );
            // The refusal happens before any workspace mutation: the
            // credential file, the staged sibling, and the blocking directory
            // itself all survive untouched.
            assert_eq!(
                fs::read_to_string(workspace.join(credential)).unwrap(),
                "credential material\n",
                "{credential}"
            );
            assert_eq!(
                fs::read_to_string(workspace.join(tracked).join("added.txt")).unwrap(),
                "added\n",
                "{credential}"
            );
            assert_eq!(
                fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
                "before\n",
                "{credential}"
            );
            assert!(
                fs::symlink_metadata(workspace.join(tracked))
                    .unwrap()
                    .is_dir(),
                "{credential}"
            );
        }
    }

    #[tokio::test]
    async fn rollback_replaces_unprotected_directory_blocking_a_tracked_file() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
        fs::write(workspace.join("foo"), "checkpoint file\n").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-dir-replace", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::remove_file(workspace.join("foo")).unwrap();
        write_fixture(&workspace, "foo/added.txt", "added\n");
        manager
            .rollback(&workspace, "sess-dir-replace", &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(workspace.join("foo")).unwrap(),
            "checkpoint file\n"
        );
        assert!(!workspace.join("foo").is_dir());
        assert_eq!(
            fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
            "before\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rollback_restores_symlink_after_removing_added_child_under_it() {
        use std::os::unix::fs::symlink;

        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        let outside = temp.path().join("outside.txt");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(&outside, "external contents").unwrap();
        symlink(&outside, workspace.join("a")).unwrap();
        fs::write(workspace.join("keep.txt"), "keep").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-symlink-order", 1, "base")
            .await
            .unwrap()
            .unwrap();

        // Replace the symlinked path with a directory holding a
        // post-checkpoint file: restoring the tracked symlink first would
        // make the added-path removal abort on the symlinked parent.
        fs::remove_file(workspace.join("a")).unwrap();
        write_fixture(&workspace, "a/child", "added child\n");
        manager
            .rollback(&workspace, "sess-symlink-order", &checkpoint.id)
            .await
            .unwrap();

        assert!(
            fs::symlink_metadata(workspace.join("a"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(!workspace.join("a").join("child").exists());
        assert_eq!(fs::read_to_string(&outside).unwrap(), "external contents");
        assert_eq!(
            fs::read_to_string(workspace.join("keep.txt")).unwrap(),
            "keep"
        );
    }

    #[test]
    fn diff_redaction_precedes_byte_truncation() {
        let secret = format!("sk-{}", "a".repeat(80));
        let raw = format!("prefix {secret} suffix");
        let (bounded, truncated) = redacted_bounded_utf8(raw.as_bytes(), 20);
        assert!(truncated);
        assert!(!bounded.contains("sk-"));
        assert!(!bounded.contains("aaaaaaaa"));
    }

    #[test]
    fn summary_strips_format_characters_and_preserves_redaction_markers() {
        const MARKER: &str = "[REDACTED]";

        let fixture = ["sk-", "abcdefghij1234567890XYZ"].concat();
        let split_secret = fixture.replacen('-', "-\u{200B}", 1);
        let cleaned = redact_summary(&format!("prefix {split_secret}\u{202E}"));
        assert_eq!(cleaned, "prefix [REDACTED]");

        let prefix = "x".repeat(MAX_SUMMARY_CHARS - 4);
        let bounded = redact_summary(&format!("{prefix} {split_secret}"));
        assert!(bounded.chars().count() <= MAX_SUMMARY_CHARS);
        assert!(!bounded.contains(&fixture));
        assert!(!bounded.contains('\u{200B}'));
        for split in 1..MARKER.len() {
            assert!(!bounded.ends_with(&MARKER[..split]));
        }

        let exact_prefix = "y".repeat(MAX_SUMMARY_CHARS - MARKER.len() - 1);
        let exact = redact_summary(&format!("{exact_prefix} {split_secret}"));
        assert_eq!(exact.chars().count(), MAX_SUMMARY_CHARS);
        assert!(exact.ends_with(MARKER));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux_x86_64_nofollow_matches_abi() {
        assert_eq!(unix_o_nofollow(), 0o400_000);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn large_git_listing_output_exceeds_legacy_cap_without_truncation() {
        // `build_git_command` injects git global options ahead of `inv.args`,
        // so a shell cannot be driven through `GitInvocation`. Exercise the
        // same capped runner directly with `/bin/sh`: no executable is ever
        // written to disk, so a concurrent fork cannot inherit a writable
        // descriptor to the program image and make exec fail with ETXTBSY.
        let shell_command = || {
            let mut command = Command::new(Path::new("/bin/sh"));
            command
                .args(["-c", "printf '%*s' 300000 '' | tr ' ' x"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .process_group(0);
            command
        };

        let mut command = shell_command();
        let error = run_git_output(&mut command, "listing", MAX_GIT_OUTPUT_BYTES)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Tool(message) if message.contains("exceeded limit")),
            "{error}"
        );

        let mut command = shell_command();
        let output = run_git_output(&mut command, "listing", MAX_LS_FILES_OUTPUT_BYTES)
            .await
            .unwrap();
        assert!(output.len() > MAX_GIT_OUTPUT_BYTES);
        assert_eq!(output.len(), 300_000);
        assert!(output.len() < MAX_LS_FILES_OUTPUT_BYTES);
    }

    #[tokio::test]
    async fn summary_is_redacted_before_commit_metadata_and_checkpoint_info() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "contents").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let fixture = ["sk-", "abcdefghij1234567890XYZ"].concat();
        let checkpoint = manager
            .snapshot(
                &workspace,
                "sess-redaction",
                1,
                &format!("release {fixture}\nnext"),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(!checkpoint.summary.contains(&fixture));
        assert!(checkpoint.summary.contains("[REDACTED]"));

        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let metadata = run_git(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&["show", "-s", "--format=%B", &checkpoint.commit]),
            },
            "show",
        )
        .await
        .unwrap();
        let metadata = String::from_utf8(metadata).unwrap();
        assert!(!metadata.contains(&fixture));
        assert!(metadata.contains("[REDACTED]"));
        let persisted: CheckpointMeta = serde_json::from_str(metadata.trim()).unwrap();
        assert_eq!(persisted.summary, checkpoint.summary);
        assert_eq!(
            redact_summary(&format!("token {fixture}")),
            "token [REDACTED]"
        );
    }

    #[tokio::test]
    async fn distinct_managers_serialize_concurrent_snapshot_creation() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "one").unwrap();
        let first_manager = CheckpointManager::new(home.clone(), 5).unwrap();
        let second_manager = CheckpointManager::new(home.clone(), 5).unwrap();

        let (first, second) = tokio::join!(
            first_manager.snapshot(&workspace, "sess-concurrent", 1, "first"),
            second_manager.snapshot(&workspace, "sess-concurrent", 1, "second")
        );
        let first = first.unwrap();
        let second = second.unwrap();
        assert_ne!(first.is_some(), second.is_some());
        let listed = first_manager
            .list(&workspace, "sess-concurrent")
            .await
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "1-1");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let workspace_canon = validate_workspace(&workspace).unwrap();
            let lock_path = home
                .join("checkpoints")
                .join("store")
                .join(format!("{}.lock", workspace_repo_hash(&workspace_canon)));
            assert_eq!(
                fs::metadata(lock_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn workspace_lock_rejects_a_symlink() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "contents").unwrap();
        let manager = CheckpointManager::new(home.clone(), 5).unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let store = home.join("checkpoints").join("store");
        fs::create_dir_all(&store).unwrap();
        let target = temp.path().join("lock-target");
        fs::write(&target, "do not follow").unwrap();
        symlink(
            &target,
            store.join(format!("{}.lock", workspace_repo_hash(&workspace_canon))),
        )
        .unwrap();

        assert!(
            manager
                .snapshot(&workspace, "sess-lock", 1, "reject")
                .await
                .is_err()
        );
        assert_eq!(fs::read_to_string(target).unwrap(), "do not follow");
    }

    #[tokio::test]
    async fn pruning_refs_also_prunes_unreachable_objects() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let manager = CheckpointManager::new(home, 1).unwrap();
        for turn in 1..=2_u64 {
            fs::write(workspace.join("tracked.txt"), format!("turn-{turn}")).unwrap();
            let _ = manager
                .snapshot(&workspace, "sess-prune", turn, "step")
                .await
                .unwrap()
                .unwrap();
        }

        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let shadow_arg = format!("--git-dir={}", shadow_dir.to_string_lossy());
        fs::write(workspace.join("orphan.bin"), "unreachable object").unwrap();
        let orphan = run_test_git(
            &git,
            &workspace,
            &[shadow_arg.as_str(), "hash-object", "-w", "orphan.bin"],
        );
        fs::remove_file(workspace.join("orphan.bin")).unwrap();
        let orphan_path = shadow_dir
            .join("objects")
            .join(&orphan[..2])
            .join(&orphan[2..]);
        assert!(orphan_path.exists());

        fs::write(workspace.join("tracked.txt"), "turn-3").unwrap();
        let _ = manager
            .snapshot(&workspace, "sess-prune", 3, "step")
            .await
            .unwrap()
            .unwrap();
        assert!(!orphan_path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn rollback_removal_rejects_symlink_ancestors_and_unlinks_leaves() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        let outside = temp.path().join("outside");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("nested.txt"), "keep nested").unwrap();
        symlink(&outside, workspace.join("linked-dir")).unwrap();
        assert!(
            remove_workspace_file_safely(&workspace, Path::new("linked-dir/nested.txt")).is_err()
        );
        assert_eq!(
            fs::read_to_string(outside.join("nested.txt")).unwrap(),
            "keep nested"
        );

        fs::write(outside.join("leaf.txt"), "keep leaf").unwrap();
        symlink(outside.join("leaf.txt"), workspace.join("linked-file")).unwrap();
        remove_workspace_file_safely(&workspace, Path::new("linked-file")).unwrap();
        assert_eq!(
            fs::read_to_string(outside.join("leaf.txt")).unwrap(),
            "keep leaf"
        );
        assert!(fs::symlink_metadata(workspace.join("linked-file")).is_err());

        fs::write(workspace.join("ordinary.txt"), "remove").unwrap();
        remove_workspace_file_safely(&workspace, Path::new("ordinary.txt")).unwrap();
        assert!(!workspace.join("ordinary.txt").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rollback_unlinks_leaf_symlink_without_touching_external_target() {
        use std::os::unix::fs::symlink;

        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        let outside = temp.path().join("outside.txt");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(&outside, "external contents").unwrap();
        fs::write(workspace.join("base.txt"), "base").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-symlink", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let link = workspace.join("post-checkpoint-link");
        symlink(&outside, &link).unwrap();

        let _ = manager
            .rollback(&workspace, "sess-symlink", &checkpoint.id)
            .await
            .unwrap();
        assert!(fs::symlink_metadata(link).is_err());
        assert_eq!(fs::read_to_string(outside).unwrap(), "external contents");
    }

    #[test]
    fn credential_named_directories_do_not_bypass_workspace_bounds() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("foo.keystore")).unwrap();
        let oversized = workspace.join("foo.keystore").join("oversize.bin");
        fs::write(&oversized, vec![b'x'; 17]).unwrap();
        assert!(!is_protected_credential_path(Path::new(
            "foo.keystore/oversize.bin"
        )));
        validate_workspace_tree_bounds_with_limits(&workspace, 10, 16, 128).unwrap();
        for name in ["one.txt", "two.txt", "three.txt"] {
            write_fixture(&workspace, &format!("foo.keystore/{name}"), "x");
        }
        assert!(validate_workspace_tree_bounds_with_limits(&workspace, 2, 16, 128).is_err());

        fs::remove_dir_all(workspace.join("foo.keystore")).unwrap();
        for name in ["one.bin", "two.bin", "three.bin"] {
            write_fixture(&workspace, &format!(".env.d/{name}"), "x");
        }
        assert!(validate_workspace_tree_bounds_with_limits(&workspace, 2, 16, 128).is_err());
    }

    #[tokio::test]
    async fn rollback_cleans_non_credentials_inside_credential_named_directories() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("base.txt"), "base").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-credential-dirs", 1, "base")
            .await
            .unwrap()
            .unwrap();
        write_fixture(&workspace, "foo.keystore/added.bin", "remove");
        write_fixture(&workspace, ".env.d/added.txt", "remove");
        write_fixture(&workspace, "foo.keystore/private.key", "preserve");

        let _ = manager
            .rollback(&workspace, "sess-credential-dirs", &checkpoint.id)
            .await
            .unwrap();
        assert!(!workspace.join("foo.keystore").join("added.bin").exists());
        assert!(!workspace.join(".env.d").join("added.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.join("foo.keystore").join("private.key")).unwrap(),
            "preserve"
        );
    }

    #[tokio::test]
    async fn expanded_credential_paths_are_excluded_from_snapshots() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let credentials = [
            "terraform.tfstate.backup",
            "nested/prod.tfstate.backup",
            ".docker/config.json",
            "nested/.docker/config.json",
            ".config/gh/hosts.yml",
            "nested/.config/gh/hosts.yml",
            ".envrc.local",
            "nested/.envrc.production",
            "certificate.jks",
            "nested/certificate.JKS",
            "certificate.keystore",
            "nested/certificate.keystore",
            ".htpasswd",
            "nested/.htpasswd",
        ];
        let allowed = [
            "tracked.txt",
            "config.json",
            "hosts.yml",
            ".docker/allowed.txt",
            ".config/gh/allowed.yml",
        ];
        for relative in credentials.iter().chain(allowed.iter()) {
            write_fixture(&workspace, relative, "contents");
        }
        let checkpoint = manager
            .snapshot(&workspace, "sess-expanded-credentials", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let tree = run_git_large_output(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&["ls-tree", "-r", "--name-only", &checkpoint.commit]),
            },
            "ls-tree",
        )
        .await
        .unwrap();
        let tree = String::from_utf8(tree).unwrap();
        for relative in credentials {
            assert!(
                is_protected_credential_path(Path::new(relative)),
                "credential was not classified as protected: {relative}"
            );
            assert!(
                !tree.lines().any(|path| path == relative),
                "credential entered checkpoint tree: {relative}"
            );
        }
        for relative in allowed {
            assert!(tree.lines().any(|path| path == relative));
            assert!(!is_protected_credential_path(Path::new(relative)));
        }
    }

    #[tokio::test]
    async fn all_checkpoint_operations_validate_session_ids_consistently() {
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        for invalid in [
            "",
            "current",
            "CURRENT",
            ":",
            "bad/id",
            "bad session",
            "../sess",
        ] {
            assert!(
                manager
                    .snapshot(temp.path(), invalid, 1, "invalid")
                    .await
                    .is_err(),
                "snapshot accepted {invalid:?}"
            );
            assert!(manager.list(temp.path(), invalid).await.is_err());
            assert!(manager.rollback(temp.path(), invalid, "1-1").await.is_err());
            assert!(manager.prune(temp.path(), invalid).await.is_err());
            assert!(manager.diff(temp.path(), invalid, "1-1").await.is_err());
            assert!(manager.session_diff(temp.path(), invalid).await.is_err());
        }
        assert!(validate_diff_session_id("valid.session-1_test").is_ok());
    }

    #[test]
    fn workspace_bounds_ignore_oversized_files_and_enforce_total_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("oversized.bin"), vec![b'x'; 17]).unwrap();
        validate_workspace_tree_bounds_with_limits(&workspace, 10, 16, 128).unwrap();

        fs::remove_file(workspace.join("oversized.bin")).unwrap();
        fs::write(workspace.join("first.bin"), vec![b'x'; 6]).unwrap();
        fs::write(workspace.join("second.bin"), vec![b'y'; 6]).unwrap();
        assert!(validate_workspace_tree_bounds_with_limits(&workspace, 10, 16, 10).is_err());

        fs::remove_file(workspace.join("first.bin")).unwrap();
        fs::remove_file(workspace.join("second.bin")).unwrap();
        fs::write(workspace.join(".env"), vec![b'z'; 64]).unwrap();
        validate_workspace_tree_bounds_with_limits(&workspace, 10, 1, 1).unwrap();
    }

    /// A local counted root, so a test observes the listing memory without
    /// the process-wide cache.
    fn test_candidate_entry(root: &Path, limit: usize) -> CandidateRootEntry {
        CandidateRootEntry {
            root: root.to_path_buf(),
            signature: candidate_exclude_signature(root),
            limit,
            first_read: Instant::now(),
            paths: 0,
            listings: HashMap::new(),
        }
    }

    /// Serializes the tests that read or plant the process-wide remembered
    /// roots; the other cache tests run on local entries.
    static TEST_ROOTS_LOCK: SyncMutex<()> = SyncMutex::new(());

    fn run_async_test(future: impl std::future::Future<Output = ()>) {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future);
    }

    #[test]
    fn count_workspace_candidates_counts_what_the_bounds_walk_counts() {
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("sub").join(".git")).unwrap();
        fs::write(workspace.join("sub").join(".git").join("HEAD"), "ref").unwrap();
        fs::write(workspace.join("sub").join("c.txt"), "c").unwrap();
        fs::create_dir_all(workspace.join(".ssh")).unwrap();
        fs::write(workspace.join(".ssh").join("id_rsa"), "key").unwrap();
        fs::create_dir_all(workspace.join("target")).unwrap();
        fs::write(workspace.join("target").join("inner.txt"), "x").unwrap();
        fs::write(workspace.join(".gitignore"), "target\n").unwrap();
        for name in ["a.txt", "d.txt", "e.txt"] {
            fs::write(workspace.join(name), "x").unwrap();
        }
        // One byte past the per-file cap, so both the count and the walk
        // leave it out of the tree a snapshot would stage.
        fs::write(
            workspace.join("big.bin"),
            vec![b'x'; usize::try_from(MAX_CHECKPOINT_FILE_BYTES).unwrap() + 1],
        )
        .unwrap();
        let workspace = fs::canonicalize(&workspace).unwrap();

        // `.gitignore`, `a.txt`, `d.txt`, `e.txt`, and `sub/c.txt` count; the
        // nested git marker, the credential directory, the gitignored tree,
        // and the oversize file do not.
        let count = count_workspace_candidates(&workspace, 1_000, false);
        assert_eq!(count, 5);
        validate_workspace_tree_bounds_with_limits(
            &workspace,
            count,
            MAX_CHECKPOINT_FILE_BYTES,
            MAX_CHECKPOINT_TOTAL_BYTES,
        )
        .unwrap();
        assert!(
            validate_workspace_tree_bounds_with_limits(
                &workspace,
                count - 1,
                MAX_CHECKPOINT_FILE_BYTES,
                MAX_CHECKPOINT_TOTAL_BYTES,
            )
            .is_err()
        );
    }

    #[test]
    fn a_count_stops_at_the_first_file_past_the_limit() {
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        for index in 0..8 {
            fs::write(workspace.join(format!("f{index}.txt")), "x").unwrap();
        }
        let workspace = fs::canonicalize(&workspace).unwrap();

        assert_eq!(count_workspace_candidates(&workspace, 5, false), 6);
        assert_eq!(count_workspace_candidates(&workspace, 8, false), 8);
        assert_eq!(count_workspace_candidates(&workspace, 100, false), 8);
    }

    #[test]
    fn an_unchanged_directory_reuses_its_remembered_listing() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::write(workspace.join("sub").join("one.txt"), "1").unwrap();
        fs::write(workspace.join("sub").join("two.txt"), "2").unwrap();
        let workspace = fs::canonicalize(&workspace).unwrap();
        let sub = workspace.join("sub");

        // A freshly built tree sits inside the settle window, so its first
        // count remembers nothing and the tree is listed again each time.
        let mut entry = test_candidate_entry(&workspace, 1_000);
        assert_eq!(count_candidates_with_entry(&mut entry), 2);
        assert!(entry.listings.is_empty());

        // A remembered listing with the wrong count proves the unchanged
        // directory was not listed again: the planted number is the answer.
        entry.listings.insert(
            sub,
            CandidateListing {
                stamp: DirectoryStamp::of(&fs::metadata(workspace.join("sub")).unwrap()),
                files: 999,
                entries: 2,
                subdirs: Some(Vec::new()),
            },
        );
        assert_eq!(count_candidates_with_entry(&mut entry), 999);
    }

    #[test]
    fn a_newly_modified_directory_invalidates_its_listing() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::write(workspace.join("sub").join("one.txt"), "1").unwrap();
        fs::write(workspace.join("sub").join("two.txt"), "2").unwrap();
        let workspace = fs::canonicalize(&workspace).unwrap();
        let sub = workspace.join("sub");

        let mut entry = test_candidate_entry(&workspace, 1_000);
        entry.listings.insert(
            sub.clone(),
            CandidateListing {
                stamp: DirectoryStamp::of(&fs::metadata(&sub).unwrap()),
                files: 999,
                entries: 2,
                subdirs: Some(Vec::new()),
            },
        );
        // The planted stamp names the directory before the change, so the
        // new entry re-lists it: the count is the tree on disk, not 999.
        fs::write(workspace.join("sub").join("three.txt"), "3").unwrap();
        // A coarse timestamp may not move across the write above, so make
        // the directory's mtime explicitly distinct before counting.
        #[cfg(unix)]
        {
            let when = std::time::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
            fs::File::open(&sub)
                .unwrap()
                .set_times(fs::FileTimes::new().set_modified(when))
                .unwrap();
        }
        // Directory handles are not portable through `File::open` elsewhere,
        // so make the planted stamp provably stale instead.
        #[cfg(not(unix))]
        {
            if let Some(listing) = entry.listings.get_mut(&sub)
                && let Some(stamp) = listing.stamp.as_mut()
            {
                stamp.mtime_ns = stamp.mtime_ns.saturating_sub(1);
                stamp.ctime_ns = stamp.ctime_ns.saturating_sub(1);
            }
        }
        assert_eq!(count_candidates_with_entry(&mut entry), 3);
    }

    #[test]
    fn a_fresh_count_bypasses_the_remembered_listings() {
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::write(workspace.join("sub").join("one.txt"), "1").unwrap();
        fs::write(workspace.join("sub").join("two.txt"), "2").unwrap();
        let workspace = fs::canonicalize(&workspace).unwrap();
        let limit = 1_000;

        // The remembered listing answers for the unchanged directory.
        plant_stale_listing(&workspace, limit, &workspace, 999);
        assert_eq!(count_workspace_candidates(&workspace, limit, false), 999);
        // Planted again, `fresh` drops it before the walk, so the stale 999
        // never answers for the tree on disk.
        plant_stale_listing(&workspace, limit, &workspace, 999);
        assert_eq!(count_workspace_candidates(&workspace, limit, true), 2);
    }

    /// Remember a stale listing for `directory` under `(root, limit)`,
    /// exactly as a settled count would have, with `files` as its count.
    fn plant_stale_listing(root: &Path, limit: usize, directory: &Path, files: usize) {
        let mut roots = lock_candidate_roots();
        roots.retain(|cached| cached.root != root || cached.limit != limit);
        let mut listings = HashMap::new();
        listings.insert(
            directory.to_path_buf(),
            CandidateListing {
                stamp: DirectoryStamp::of(&fs::metadata(directory).unwrap()),
                files,
                entries: 1,
                subdirs: Some(Vec::new()),
            },
        );
        roots.push(CandidateRootEntry {
            root: root.to_path_buf(),
            signature: candidate_exclude_signature(root),
            limit,
            first_read: Instant::now(),
            paths: 1,
            listings,
        });
    }

    #[test]
    fn a_count_stops_at_the_metadata_walk_limit_with_only_empty_directories() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let subdir_count = MAX_CACHED_CANDIDATE_PATHS + 1;
        for index in 0..subdir_count {
            fs::create_dir_all(workspace.join(format!("d{index}"))).unwrap();
        }
        let workspace = fs::canonicalize(&workspace).unwrap();

        // Directories without files still consume the same metadata-walk
        // budget as the bounds walk, so this root is refused at entry 20_001
        // without allocating a pending path for every directory.
        let limit = MAX_CACHED_CANDIDATE_PATHS / 2;
        let mut entry = test_candidate_entry(&workspace, limit);
        assert_eq!(count_candidates_with_entry(&mut entry), limit + 1);
        assert_eq!(entry.listings.len(), 0);
        assert_eq!(entry.paths, 0);
    }

    #[test]
    fn remembered_roots_are_bounded_and_drop_the_oldest_counted() {
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        let temp = tempfile::tempdir().unwrap();
        let mut roots = Vec::new();
        for index in 0..=MAX_CACHED_CANDIDATE_ROOTS {
            let workspace = temp.path().join(format!("ws{index}"));
            fs::create_dir_all(&workspace).unwrap();
            fs::write(workspace.join("a.txt"), "x").unwrap();
            roots.push(fs::canonicalize(&workspace).unwrap());
        }

        for root in &roots {
            count_workspace_candidates(root, 10, false);
        }
        let cached = lock_candidate_roots();
        assert!(cached.len() <= MAX_CACHED_CANDIDATE_ROOTS);
        // The most recently counted root survives, and with more roots
        // counted than the cache holds, at least one of them was dropped.
        assert!(
            cached
                .iter()
                .any(|entry| entry.root == roots[MAX_CACHED_CANDIDATE_ROOTS])
        );
        let remembered = cached
            .iter()
            .filter(|entry| roots.contains(&entry.root))
            .count();
        assert!(remembered < roots.len());
    }

    #[test]
    fn a_refused_oversized_root_never_registers_as_a_project() {
        let Ok(_git) = resolve_git_binary() else {
            return;
        };
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        run_async_test(async {
            let temp = tempfile::tempdir().unwrap();
            let home = temp.path().join("home");
            let workspace = temp.path().join("workspace");
            fs::create_dir_all(&workspace).unwrap();
            for index in 0..4 {
                fs::write(workspace.join(format!("f{index}.txt")), "x").unwrap();
            }
            let mut manager = CheckpointManager::new(home, DEFAULT_MAX_CHECKPOINTS).unwrap();
            manager.max_workspace_files = 3;
            let workspace_canon = fs::canonicalize(&workspace).unwrap();

            let error = manager
                .snapshot(&workspace, "sess-1", 1, "before edit")
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(ref message) if message
                    == "workspace contains more than 3 checkpoint files"),
                "refused with the bounds walk's own error: {error:?}"
            );
            // Neither the shadow repository nor the project identity was
            // created for the refused root.
            assert_eq!(manager.existing_shadow_dir(&workspace_canon).unwrap(), None);
            assert!(
                !project_meta_path(
                    &manager.store_root(),
                    &workspace_repo_hash(&workspace_canon),
                )
                .exists()
            );
        });
    }

    #[test]
    fn a_refused_root_keeps_a_registered_identity_only_with_snapshots() {
        let Ok(_git) = resolve_git_binary() else {
            return;
        };
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        run_async_test(async {
            let temp = tempfile::tempdir().unwrap();
            let home = temp.path().join("home");
            let workspace = temp.path().join("workspace");
            fs::create_dir_all(&workspace).unwrap();
            fs::write(workspace.join("a.txt"), "v1\n").unwrap();
            let workspace_canon = fs::canonicalize(&workspace).unwrap();
            let mut manager = CheckpointManager::new(home, DEFAULT_MAX_CHECKPOINTS).unwrap();

            // A registration written by a build that preceded the size check,
            // for a root that never got a snapshot, is dropped by the refusal:
            // a registered root claims every write below it, so none of them
            // would ever get a snapshot.
            let store_root = manager.store_root();
            let workspace_hash = workspace_repo_hash(&workspace_canon);
            ensure_project_meta(&store_root, &workspace_hash, &workspace_canon).unwrap();
            manager.max_workspace_files = 0;
            assert!(
                manager
                    .snapshot(&workspace, "sess-1", 1, "refused")
                    .await
                    .is_err()
            );
            assert!(!project_meta_path(&store_root, &workspace_hash).exists());

            // A root that outgrew the limit is still in use: the snapshots it
            // already has must keep their project identity.
            manager.max_workspace_files = MAX_WORKSPACE_FILES;
            assert!(
                manager
                    .snapshot(&workspace, "sess-1", 1, "first")
                    .await
                    .unwrap()
                    .is_some()
            );
            assert!(project_meta_path(&store_root, &workspace_hash).exists());
            manager.max_workspace_files = 0;
            assert!(
                manager
                    .snapshot(&workspace, "sess-1", 2, "refused again")
                    .await
                    .is_err()
            );
            assert!(project_meta_path(&store_root, &workspace_hash).exists());

            // Retrying the captured turn is idempotent even though its workspace
            // is now oversized, and it does not rewrite the project identity.
            assert_eq!(
                manager
                    .snapshot(&workspace, "sess-1", 1, "same-turn retry")
                    .await
                    .unwrap(),
                None
            );
            assert!(project_meta_path(&store_root, &workspace_hash).exists());
        });
    }

    #[test]
    fn snapshot_and_rollback_count_afresh_when_a_listing_is_stale() {
        let Ok(_git) = resolve_git_binary() else {
            return;
        };
        let _roots = TEST_ROOTS_LOCK.lock().unwrap();
        run_async_test(async {
            let temp = tempfile::tempdir().unwrap();
            let home = temp.path().join("home");
            let workspace = temp.path().join("workspace");
            fs::create_dir_all(&workspace).unwrap();
            fs::write(workspace.join("main.txt"), "v1\n").unwrap();
            let manager = CheckpointManager::new(home, DEFAULT_MAX_CHECKPOINTS).unwrap();
            let limit = manager.max_workspace_files;
            let first = manager
                .snapshot(&workspace, "sess-1", 1, "initial")
                .await
                .unwrap()
                .unwrap();
            let workspace_canon = fs::canonicalize(&workspace).unwrap();

            // The user edits the tracked file; a stale remembered listing that
            // never saw the edit still claims a refused tree.
            fs::write(workspace.join("main.txt"), "user edit\n").unwrap();
            plant_stale_listing(&workspace_canon, limit, &workspace_canon, limit + 1);

            // The cached refusal is confirmed with a fresh walk before any error
            // is returned, so the real one-file tree is captured normally.
            assert!(
                manager
                    .snapshot(&workspace, "sess-1", 2, "fresh after cached refusal")
                    .await
                    .unwrap()
                    .is_some()
            );
            // The rollback also counts afresh, so no stale listing can refuse
            // the restore of the user's own edits.
            let restored = manager
                .rollback(&workspace, "sess-1", &first.id)
                .await
                .unwrap();
            assert_eq!(restored.id, first.id);
            assert_eq!(
                fs::read_to_string(workspace.join("main.txt")).unwrap(),
                "v1\n"
            );
        });
    }

    #[cfg(unix)]
    #[test]
    fn git_resolution_rejects_writable_files_and_parents() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let temp = tempfile::tempdir().unwrap();
        // The temp root is an ancestor of every fixture entry. A permissive
        // process umask makes it group-writable, which the safety checks below
        // reject before they even reach the fixture file.
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(
            current_unix_uid(),
            Some(fs::metadata(temp.path()).unwrap().uid())
        );
        let executable = temp.path().join("git");
        fs::write(&executable, "executable").unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(is_safe_executable_file(&executable));
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o775)).unwrap();
        assert!(!is_safe_executable_file(&executable));
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o757)).unwrap();
        assert!(!is_safe_executable_file(&executable));

        let sticky_dir = temp.path().join("sticky-bin");
        let sticky_git = sticky_dir.join("git");
        fs::create_dir_all(&sticky_dir).unwrap();
        fs::write(&sticky_git, "executable").unwrap();
        fs::set_permissions(&sticky_git, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&sticky_dir, fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(!is_safe_executable_file(&sticky_git));

        let search_dir = temp.path().join("bin");
        fs::create_dir_all(&search_dir).unwrap();
        fs::set_permissions(&search_dir, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(is_safe_search_dir(&search_dir));
        fs::set_permissions(&search_dir, fs::Permissions::from_mode(0o775)).unwrap();
        assert!(!is_safe_search_dir(&search_dir));
        fs::set_permissions(&search_dir, fs::Permissions::from_mode(0o757)).unwrap();
        assert!(!is_safe_search_dir(&search_dir));

        let system_git = Path::new("/usr/bin/git");
        if system_git.exists() {
            assert!(is_safe_executable_file(system_git));
        }
        if let Ok(resolved) = resolve_git_binary() {
            assert!(is_safe_executable_file(&resolved));
        }
    }

    #[test]
    fn git_invocations_isolate_attribute_sources() {
        let invocation = GitInvocation {
            binary: Path::new("git"),
            shadow_dir: Path::new("shadow"),
            workspace: Some(Path::new("ws")),
            cwd: Path::new("ws"),
            index_file: None,
            args: os_args(&["status"]),
        };
        let command = build_git_command(&invocation);
        let standard = command.as_std();

        let nosystem = OsStr::new("GIT_ATTR_NOSYSTEM");
        assert_eq!(
            standard
                .get_envs()
                .find(|(key, _)| *key == nosystem)
                .map(|(_, value)| value),
            Some(Some(OsStr::new("1"))),
            "system gitattributes must not be read"
        );

        let arguments: Vec<OsString> = standard.get_args().map(OsStr::to_os_string).collect();
        let expected = OsString::from(format!("core.attributesFile={GIT_ATTRIBUTES_FILE_NULL}"));
        assert!(
            arguments.contains(&expected),
            "user attributes file must be pinned to the null device"
        );
    }

    #[test]
    fn workspace_bounds_skip_top_level_dirs_ignored_by_gitignore() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(
            workspace.join(".gitignore"),
            "/target\nnode_modules\n!important\n",
        )
        .unwrap();
        write_fixture(&workspace, "src/main.rs", "fn main() {}\n");
        for index in 0..6 {
            write_fixture(&workspace, &format!("node_modules/dep{index}/file.js"), "x");
            write_fixture(
                &workspace,
                &format!("target/debug/deps/artifact{index}"),
                "x",
            );
        }

        // The ignored top-level build trees do not count against the bounds.
        validate_workspace_tree_bounds_with_limits(&workspace, 4, 1024, 4096).unwrap();

        // A same-named directory deeper in the tree is still walked, because
        // only unambiguous top-level patterns are interpreted.
        for index in 0..4 {
            write_fixture(
                &workspace,
                &format!("crates/node_modules/dep{index}/file.js"),
                "x",
            );
        }
        assert!(
            validate_workspace_tree_bounds_with_limits(&workspace, 4, 1024, 4096).is_err(),
            "a deeper ignored-looking directory must still be counted"
        );

        // A negated pattern does not skip its directory.
        let negated = temp.path().join("negated-ws");
        fs::create_dir_all(negated.join("build")).unwrap();
        fs::write(negated.join(".gitignore"), "build\n!build\n").unwrap();
        for index in 0..4 {
            write_fixture(&negated, &format!("build/file{index}.txt"), "x");
        }
        assert!(
            validate_workspace_tree_bounds_with_limits(&negated, 2, 1024, 4096).is_err(),
            "a directory re-included by negation must still be counted"
        );
    }

    #[test]
    fn oversized_gitignore_fails_closed_for_top_level_skips() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // The trailing `!build` re-includes the directory for git, so the
        // bounds walk must not skip it; parsing only a truncated prefix
        // would miss the negation and skip `build` anyway.
        let padding = "#".repeat(MAX_GITIGNORE_PARSE_BYTES);
        fs::write(
            workspace.join(".gitignore"),
            format!("build\n{padding}\n!build\n"),
        )
        .unwrap();
        assert_eq!(
            ignored_top_level_directory_names(&workspace),
            HashSet::<String>::new()
        );

        // Limits that tolerate the over-budget `.gitignore` itself, so only
        // accepted files inside `build/` can trip the count ceiling.
        let max_file_bytes = (MAX_GITIGNORE_PARSE_BYTES * 2) as u64;
        let max_total_bytes = (MAX_GITIGNORE_PARSE_BYTES * 4) as u64;
        write_fixture(&workspace, "build/small.txt", "x");
        validate_workspace_tree_bounds_with_limits(&workspace, 8, max_file_bytes, max_total_bytes)
            .unwrap();

        for index in 0..8 {
            write_fixture(&workspace, &format!("build/file-{index}.txt"), "x");
        }
        assert!(
            validate_workspace_tree_bounds_with_limits(
                &workspace,
                8,
                max_file_bytes,
                max_total_bytes
            )
            .is_err(),
            "an over-budget .gitignore must fail closed so files inside build/ stay bounded"
        );
    }

    #[tokio::test]
    async fn agent_write_ledger_records_updates_and_skips_missing_targets() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let manager = CheckpointManager::new(home, DEFAULT_MAX_CHECKPOINTS).unwrap();

        // A target that cannot be read records nothing and never fails.
        let missing = workspace.join("missing.txt");
        manager
            .record_agent_write(&workspace, &missing)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &missing)
                .await
                .unwrap(),
            None
        );

        // A landed write records its content digest.
        let target = workspace.join("notes.txt");
        fs::write(&target, "first").unwrap();
        manager
            .record_agent_write(&workspace, &target)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &target)
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"first"))
        );

        // A later write with new content replaces the digest; a re-record of
        // unchanged content keeps one entry.
        fs::write(&target, "second").unwrap();
        manager
            .record_agent_write(&workspace, &target)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &target)
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"second"))
        );
        manager
            .record_agent_write(&workspace, &target)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &target)
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"second"))
        );

        // A path the agent never wrote has no entry.
        let untouched = workspace.join("untouched.txt");
        fs::write(&untouched, "user content").unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &untouched)
                .await
                .unwrap(),
            None
        );

        // A path outside the queried workspace is rejected outright: ledger
        // keys are strictly workspace-relative, so no workspace's ledger can
        // ever hold an entry for another workspace's file.
        let other_workspace = temp.path().join("other-workspace");
        fs::create_dir_all(&other_workspace).unwrap();
        assert!(
            manager
                .agent_write_digest(&other_workspace, &target)
                .await
                .is_err()
        );
        assert!(
            manager
                .record_agent_write(&other_workspace, &target)
                .await
                .is_err()
        );
        assert_eq!(
            manager
                .agent_write_digest(&other_workspace, &other_workspace.join("notes.txt"))
                .await
                .unwrap(),
            None
        );

        let workspace_canon = validate_workspace(&workspace).unwrap();
        let ledger_path = manager.agent_write_ledger_path(&workspace_canon).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            assert_eq!(
                fs::metadata(&ledger_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let temporary_files = fs::read_dir(ledger_path.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(temporary_files, 0);
    }

    #[test]
    fn gitignore_glob_negations_fail_closed_for_top_level_skips() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // `![t]arget` and `!targe?` re-include `target` for git even though
        // neither negation is a plain component: honouring only the plain
        // `target` skip would let git stage everything inside the directory
        // while the bounds walk never visited it.
        for gitignore in ["target\n![t]arget\n", "target\n!targe?\n"] {
            fs::write(workspace.join(".gitignore"), gitignore).unwrap();
            assert_eq!(
                ignored_top_level_directory_names(&workspace),
                HashSet::<String>::new()
            );
            for index in 0..6 {
                write_fixture(&workspace, &format!("target/file{index}.txt"), "x");
            }
            assert!(
                validate_workspace_tree_bounds_with_limits(&workspace, 4, 1024, 4096).is_err(),
                "a glob-negated directory must stay inside the checkpoint bounds"
            );
            fs::remove_dir_all(workspace.join("target")).unwrap();
        }
    }

    #[test]
    fn gitignore_top_level_skips_match_git_whitespace_and_slash_parity() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // Git strips one trailing `\r` (the CRLF ending `lines` removes),
        // unescaped trailing spaces, and one trailing `/` - never `\t`, a
        // lone `\r`, or a second slash - so only these keep git ignoring
        // the directory.
        for pattern in ["target", "/target", "target/", "/target/", "target/   "] {
            fs::write(workspace.join(".gitignore"), format!("{pattern}\n")).unwrap();
            assert_eq!(
                ignored_top_level_directory_names(&workspace),
                HashSet::from(["target".to_owned()]),
                "pattern {pattern:?} must ignore the top-level target directory"
            );
        }
        // Each of these leaves a stray byte git also leaves in place, so
        // none of them may skip the directory: `git check-ignore` reports
        // no match for every one of them.
        for pattern in ["target\t", "/target//", "target\r ", "target\r\r"] {
            fs::write(workspace.join(".gitignore"), format!("{pattern}\n")).unwrap();
            assert_eq!(
                ignored_top_level_directory_names(&workspace),
                HashSet::<String>::new(),
                "pattern {pattern:?} must not ignore the top-level target directory"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn gitignore_read_never_follows_symlinks() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let outside = temp.path().join("outside.gitignore");
        fs::write(&outside, "target/\n").unwrap();
        symlink(&outside, workspace.join(".gitignore")).unwrap();
        // A plain read would follow the link and skip `target`; the bounded
        // regular-file read must treat the symlink as unparseable.
        assert_eq!(
            ignored_top_level_directory_names(&workspace),
            HashSet::<String>::new()
        );
    }

    #[test]
    fn gitignore_read_is_bounded_by_the_parse_budget() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // A `.gitignore` of exactly the budget still parses: the comment
        // padding keeps the file at the limit without adding patterns.
        let at_limit = format!(
            "target\n#{}\n",
            "a".repeat(MAX_GITIGNORE_PARSE_BYTES - "target\n#\n".len())
        );
        assert_eq!(at_limit.len(), MAX_GITIGNORE_PARSE_BYTES);
        fs::write(workspace.join(".gitignore"), &at_limit).unwrap();
        assert_eq!(
            ignored_top_level_directory_names(&workspace),
            HashSet::from(["target".to_owned()])
        );
        // A single byte past the budget is treated as unparseable, even
        // though its final line would otherwise add another plain skip.
        fs::write(workspace.join(".gitignore"), format!("{at_limit}b\n")).unwrap();
        assert_eq!(
            ignored_top_level_directory_names(&workspace),
            HashSet::<String>::new()
        );
    }

    #[tokio::test]
    async fn agent_write_ledger_keys_are_workspace_relative() {
        let temp = tempfile::tempdir().unwrap();
        let manager =
            CheckpointManager::new(temp.path().join("home"), DEFAULT_MAX_CHECKPOINTS).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        let target = workspace.join("sub").join("notes.txt");
        fs::write(&target, "content").unwrap();

        // Recording with the absolute path and looking up with the
        // workspace-relative spelling (and vice versa) share one key.
        manager
            .record_agent_write(&workspace, &target)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, Path::new("sub/notes.txt"))
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"content"))
        );
        manager
            .record_agent_write(&workspace, Path::new("sub/notes.txt"))
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &target)
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"content"))
        );

        // Escapes and traversals are rejected outright on both sides.
        for bad in [
            workspace.parent().unwrap().join("escape.txt"),
            PathBuf::from("../escape.txt"),
            PathBuf::from("sub/../notes.txt"),
            PathBuf::from("sub/../../escape.txt"),
            workspace.join("..").join("escape.txt"),
        ] {
            assert!(
                manager.record_agent_write(&workspace, &bad).await.is_err(),
                "expected rejection for {bad:?}"
            );
            assert!(
                manager.agent_write_digest(&workspace, &bad).await.is_err(),
                "expected rejection for {bad:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn resolve_workspace_ledger_path_rejects_directory_symlink_escape() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        let outside = temp.path().join("outside");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), "outside contents").unwrap();
        symlink(&outside, workspace.join("escape")).unwrap();
        let workspace_canon = fs::canonicalize(&workspace).unwrap();

        let error = resolve_workspace_ledger_path(&workspace_canon, Path::new("escape/secret.txt"))
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_)),
            "an interior workspace directory symlink must not escape: {error:?}"
        );
    }

    #[tokio::test]
    async fn agent_write_ledger_skips_symlinked_and_oversized_targets() {
        let temp = tempfile::tempdir().unwrap();
        let manager =
            CheckpointManager::new(temp.path().join("home"), DEFAULT_MAX_CHECKPOINTS).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // A symlink escaping the workspace is rejected outright instead
            // of being followed, hashed, and recorded under a foreign path.
            let outside = temp.path().join("outside.txt");
            fs::write(&outside, "external contents").unwrap();
            symlink(&outside, workspace.join("escape.txt")).unwrap();
            assert!(
                manager
                    .record_agent_write(&workspace, &workspace.join("escape.txt"))
                    .await
                    .is_err()
            );
            assert!(
                manager
                    .agent_write_digest(&workspace, &workspace.join("escape.txt"))
                    .await
                    .is_err()
            );

            // A symlink to a sibling inside the workspace resolves to the
            // target's own relative key on both sides of the round trip.
            fs::write(workspace.join("real.txt"), "real contents").unwrap();
            symlink("real.txt", workspace.join("linked.txt")).unwrap();
            manager
                .record_agent_write(&workspace, &workspace.join("linked.txt"))
                .await
                .unwrap();
            assert_eq!(
                manager
                    .agent_write_digest(&workspace, &workspace.join("real.txt"))
                    .await
                    .unwrap(),
                Some(Redactor::sha256_hex(b"real contents"))
            );

            // A broken symlink records nothing.
            symlink(
                workspace.join("missing-target.txt"),
                workspace.join("broken.txt"),
            )
            .unwrap();
            manager
                .record_agent_write(&workspace, &workspace.join("broken.txt"))
                .await
                .unwrap();
            assert_eq!(
                manager
                    .agent_write_digest(&workspace, &workspace.join("broken.txt"))
                    .await
                    .unwrap(),
                None
            );
        }

        // A target larger than the checkpoint per-file limit records
        // nothing, without reading it into memory whole.
        let oversized = workspace.join("oversized.bin");
        fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_CHECKPOINT_FILE_BYTES + 1)
            .unwrap();
        manager
            .record_agent_write(&workspace, &oversized)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &oversized)
                .await
                .unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn agent_write_ledger_treats_hostile_ledger_files_as_absent() {
        let temp = tempfile::tempdir().unwrap();
        let manager =
            CheckpointManager::new(temp.path().join("home"), DEFAULT_MAX_CHECKPOINTS).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let target = workspace.join("notes.txt");
        fs::write(&target, "first").unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let ledger_path = manager.agent_write_ledger_path(&workspace_canon).unwrap();

        // A symlinked ledger is never read through; the next record heals
        // the path by replacing the link with a regular ledger file.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = temp.path().join("outside-ledger.json");
            fs::write(&outside, "{}").unwrap();
            symlink(&outside, &ledger_path).unwrap();
        }
        manager
            .record_agent_write(&workspace, &target)
            .await
            .unwrap();
        assert!(fs::symlink_metadata(&ledger_path).unwrap().is_file());
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &target)
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"first"))
        );

        // An over-budget ledger is treated as absent and rewritten whole.
        fs::File::create(&ledger_path)
            .unwrap()
            .set_len(MAX_AGENT_LEDGER_BYTES + 1)
            .unwrap();
        fs::write(&target, "second").unwrap();
        manager
            .record_agent_write(&workspace, &target)
            .await
            .unwrap();
        assert_eq!(
            manager
                .agent_write_digest(&workspace, &target)
                .await
                .unwrap(),
            Some(Redactor::sha256_hex(b"second"))
        );
    }

    #[tokio::test]
    async fn hostile_gitattributes_cannot_break_snapshot_diff_or_rollback() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // `working-tree-encoding` on every path would abort `git add` with
        // exit 128 (and re-encode restored files to UTF-16) if the shadow
        // repository did not pin its own attribute overrides ahead of the
        // workspace's `.gitattributes`.
        fs::write(
            workspace.join(".gitattributes"),
            "* working-tree-encoding=UTF-16\n",
        )
        .unwrap();
        let original = b"plain utf-8 checkpoint\n";
        fs::write(workspace.join("a.txt"), original).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-attributes", 1, "base")
            .await
            .unwrap()
            .unwrap();

        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        assert_eq!(
            fs::read(shadow_dir.join("info").join("attributes")).unwrap(),
            SHADOW_INFO_ATTRIBUTES.as_bytes().to_vec()
        );

        fs::write(workspace.join("a.txt"), "replaced\n").unwrap();
        let rendered = manager
            .diff(&workspace, "sess-attributes", &checkpoint.id)
            .await
            .unwrap();
        assert!(rendered.diff.contains("replaced"));

        manager
            .rollback(&workspace, "sess-attributes", &checkpoint.id)
            .await
            .unwrap();
        // Restored byte-for-byte, with no UTF-16 re-encoding.
        assert_eq!(
            fs::read(workspace.join("a.txt")).unwrap(),
            original.to_vec()
        );
    }

    #[test]
    fn nested_git_markers_are_collected_for_staging_exclusion() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("top.txt"), "top\n").unwrap();
        // Nested repository markers: a directory, a garbage gitfile, a
        // case-variant name, and a deep root all mark their parent as a
        // foreign repository; the workspace root's own `.git` does not.
        fs::create_dir_all(workspace.join("repo").join(".git")).unwrap();
        fs::create_dir_all(workspace.join("broken")).unwrap();
        fs::write(workspace.join("broken").join(".git"), "garbage").unwrap();
        fs::create_dir_all(workspace.join("cased").join(".GIT")).unwrap();
        fs::create_dir_all(workspace.join("deep").join("a").join(".git")).unwrap();
        fs::create_dir_all(workspace.join(".git")).unwrap();

        let mut roots =
            validate_workspace_tree_bounds_with_limits(&workspace, 32, 1024, 4096).unwrap();
        roots.sort();
        assert_eq!(
            roots,
            [
                PathBuf::from("broken"),
                PathBuf::from("cased"),
                PathBuf::from("deep/a"),
                PathBuf::from("repo"),
            ]
        );
    }

    #[test]
    fn literal_exclude_pathspecs_escape_workspace_names() {
        assert_eq!(
            exclude_literal_pathspec(Path::new("we[ird]/dir")),
            Some(OsString::from(":(exclude,literal)we[ird]/dir"))
        );
        assert_eq!(
            exclude_literal_pathspec(Path::new("foo")),
            Some(OsString::from(":(exclude,literal)foo"))
        );
        assert_eq!(exclude_literal_pathspec(Path::new("")), None);
        assert_eq!(exclude_literal_pathspec(Path::new("../escape")), None);
    }

    #[tokio::test]
    async fn nested_repositories_are_excluded_from_snapshots_and_restores() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("top.txt"), "before\n").unwrap();
        // A valid nested repository and a broken `.git` marker: staging
        // either as a gitlink or aborting on it would break snapshot and
        // rollback.
        let nested = workspace.join("nested");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("keep.txt"), "nested-keep\n").unwrap();
        let _ = run_test_git(&git, &nested, &["init", "--quiet"]);
        let _ = run_test_git(&git, &nested, &["add", "keep.txt"]);
        let _ = run_test_git(&git, &nested, &["commit", "--quiet", "-m", "init"]);
        let nested_head = run_test_git(&git, &nested, &["rev-parse", "HEAD"]);
        fs::create_dir_all(workspace.join("broken").join(".git")).unwrap();
        fs::write(workspace.join("broken").join("leaf.txt"), "broken-keep\n").unwrap();

        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-nested", 1, "base")
            .await
            .unwrap()
            .unwrap();

        // The tree contains neither a gitlink nor anything below the
        // nested roots.
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let tree = run_git_large_output(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&["ls-tree", "-r", "--name-only", &checkpoint.commit]),
            },
            "ls-tree",
        )
        .await
        .unwrap();
        let tree = String::from_utf8(tree).unwrap();
        assert!(tree.lines().any(|path| path == "top.txt"));
        assert!(
            !tree.lines().any(|path| path.starts_with("nested")),
            "nested repository leaked into the checkpoint tree: {tree}"
        );
        assert!(
            !tree.lines().any(|path| path.starts_with("broken")),
            "broken marker directory leaked into the checkpoint tree: {tree}"
        );

        // Rolling back over the untouched nested state leaves it alone.
        fs::write(workspace.join("top.txt"), "after\n").unwrap();
        manager
            .rollback(&workspace, "sess-nested", &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(workspace.join("top.txt")).unwrap(),
            "before\n"
        );
        assert_eq!(
            run_test_git(&git, &nested, &["rev-parse", "HEAD"]),
            nested_head
        );
        assert_eq!(
            fs::read_to_string(nested.join("keep.txt")).unwrap(),
            "nested-keep\n"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("broken").join("leaf.txt")).unwrap(),
            "broken-keep\n"
        );
    }

    #[test]
    fn ignored_directory_replacing_a_tracked_file_never_starves_the_walk_budget() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join(".gitignore"), "foo/\n").unwrap();
        // More entries than the protected-material walk budget implied by
        // `max_workspace_files = 2` (four entries): scanning the ignored
        // directory would die with a walk-limit validation error here.
        for index in 0..6 {
            write_fixture(&workspace, &format!("foo/file{index}.txt"), "x");
        }
        let skipped = untouchable_checkout_directories(
            &workspace,
            &[PathBuf::from("foo"), PathBuf::from("unrelated.txt")],
            2,
        )
        .unwrap();
        assert_eq!(skipped, [PathBuf::from("foo")]);
    }

    #[tokio::test]
    async fn rollback_preserves_an_ignored_directory_replacing_a_tracked_file() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // `foo/` ignores directories only, so the tracked `foo` file is
        // captured by the checkpoint while the directory replacing it later
        // is ignored user state.
        fs::write(workspace.join(".gitignore"), "foo/\n").unwrap();
        fs::write(workspace.join("foo"), "checkpoint file\n").unwrap();
        fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-ignored-dir", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::remove_file(workspace.join("foo")).unwrap();
        for index in 0..12 {
            write_fixture(&workspace, &format!("foo/file{index}.txt"), "ignored\n");
        }
        fs::write(workspace.join("tracked.txt"), "after\n").unwrap();
        manager
            .rollback(&workspace, "sess-ignored-dir", &checkpoint.id)
            .await
            .unwrap();

        // The ignored directory is left untouched and the tracked file is
        // simply not restored over it; everything else rolls back.
        assert_eq!(
            fs::read_to_string(workspace.join("foo").join("file7.txt")).unwrap(),
            "ignored\n"
        );
        assert!(
            fs::symlink_metadata(workspace.join("foo"))
                .unwrap()
                .is_dir()
        );
        assert_eq!(
            fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
            "before\n"
        );
    }

    #[tokio::test]
    async fn rollback_skips_checkout_when_all_tracked_entries_become_ignored_directories() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        // The checkpoint tracks two top-level files and no `.gitignore`,
        // so nothing in its tree can stay restorable once both files are
        // replaced by ignored directories.
        fs::write(workspace.join("alpha"), "checkpoint one\n").unwrap();
        fs::write(workspace.join("beta"), "checkpoint two\n").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-all-skipped", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::write(workspace.join(".gitignore"), "alpha/\nbeta/\n").unwrap();
        fs::remove_file(workspace.join("alpha")).unwrap();
        write_fixture(&workspace, "alpha/inner.txt", "ignored one\n");
        fs::remove_file(workspace.join("beta")).unwrap();
        write_fixture(&workspace, "beta/inner.txt", "ignored two\n");
        fs::write(workspace.join("added.txt"), "added later\n").unwrap();

        // Every tracked entry is skipped, so the checkout pathspecs match
        // nothing: the rollback must still succeed instead of failing with
        // `git checkout` exit 1 after `added.txt` and `.gitignore` were
        // already removed as post-checkpoint files.
        manager
            .rollback(&workspace, "sess-all-skipped", &checkpoint.id)
            .await
            .unwrap();
        assert!(!workspace.join("added.txt").exists());
        assert!(!workspace.join(".gitignore").exists());
        for (name, contents) in [("alpha", "ignored one\n"), ("beta", "ignored two\n")] {
            assert!(
                fs::symlink_metadata(workspace.join(name)).unwrap().is_dir(),
                "ignored directory {name} must stay in place"
            );
            assert_eq!(
                fs::read_to_string(workspace.join(name).join("inner.txt")).unwrap(),
                contents
            );
        }
    }

    #[tokio::test]
    async fn ref_lookup_distinguishes_absent_refs_from_failures() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "base").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-ref-lookup", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let session = sanitize_session_id("sess-ref-lookup").unwrap();
        let reference = format!("{REF_PREFIX}/{session}/{}", checkpoint.id);

        let found = ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &reference)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(found.commit, checkpoint.commit);
        assert!(is_valid_oid(&found.tree));
        assert_eq!(
            ref_tip(&git, &shadow_dir, &workspace_canon, &reference)
                .await
                .unwrap(),
            Some(found.commit)
        );
        let missing = format!("{REF_PREFIX}/{session}/999-1");
        assert_eq!(
            ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &missing)
                .await
                .unwrap(),
            None
        );

        let failed_git = temp.path().join("missing-git");
        assert!(
            ref_tip_and_tree(&failed_git, &shadow_dir, &workspace_canon, &reference)
                .await
                .is_err(),
            "a failed lookup must not become an absent ref"
        );
        assert!(
            ref_tip(&failed_git, &shadow_dir, &workspace_canon, &reference)
                .await
                .is_err(),
            "the commit-only compatibility helper must also fail closed"
        );
    }

    #[test]
    fn first_update_ref_zero_oid_matches_the_store_hash_width() {
        let sha1 = "a".repeat(40);
        let sha1_args = checkpoint_update_ref_args("refs/test", &sha1, None);
        assert_eq!(sha1_args[4], OsString::from("0".repeat(40)));

        let sha256 = "b".repeat(64);
        let sha256_args = checkpoint_update_ref_args("refs/test", &sha256, None);
        assert_eq!(sha256_args[4], OsString::from("0".repeat(64)));
        let previous = "c".repeat(64);
        let later = checkpoint_update_ref_args("refs/test", &sha256, Some(&previous));
        assert_eq!(later[4], OsString::from(previous));
    }

    #[test]
    fn clean_path_deltas_allow_only_modifications_and_deletions() {
        assert!(keeps_paths_clean(b""));
        assert!(keeps_paths_clean(b"M\0modified.txt\0D\0deleted.txt\0"));
        for delta in [
            b"A\0added.txt\0".as_slice(),
            b"T\0type-change.txt\0".as_slice(),
            b"C100\0old.txt\0new.txt\0".as_slice(),
            b"R100\0old.txt\0new.txt\0".as_slice(),
        ] {
            assert!(
                !keeps_paths_clean(delta),
                "unclean delta was accepted: {}",
                String::from_utf8_lossy(delta)
            );
        }
    }

    #[test]
    fn clean_exclude_metadata_guard_preserves_project_identity() {
        let temp = tempfile::tempdir().unwrap();
        let store_root = temp.path().join("store");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        ensure_project_meta(&store_root, "live", &workspace).unwrap();
        let metadata_path = project_meta_path(&store_root, "live");
        let original = serde_json::json!({
            "workdir": workspace,
            "parent": "refs/hermes/project/live",
            "unrelated": 17,
        });
        fs::write(&metadata_path, serde_json::to_vec(&original).unwrap()).unwrap();

        record_clean_exclude(&store_root, "live", "tree-one", "digest-one");
        let updated: serde_json::Value =
            serde_json::from_slice(&fs::read(&metadata_path).unwrap()).unwrap();
        assert_eq!(updated["workdir"], original["workdir"]);
        assert_eq!(updated["parent"], original["parent"]);
        assert_eq!(updated["unrelated"], original["unrelated"]);
        assert_eq!(updated[CLEAN_EXCLUDE_TREE], "tree-one");
        assert_eq!(updated[CLEAN_EXCLUDE_HASH], "digest-one");

        let unreadable_path = project_meta_path(&store_root, "unreadable");
        let unreadable = b"{not valid json";
        fs::write(&unreadable_path, unreadable).unwrap();
        record_clean_exclude(&store_root, "unreadable", "tree", "digest");
        assert_eq!(fs::read(&unreadable_path).unwrap(), unreadable);

        let partial_path = project_meta_path(&store_root, "partial");
        let partial = b"{\"parent\":\"refs/hermes/project/partial\"}";
        fs::write(&partial_path, partial).unwrap();
        record_clean_exclude(&store_root, "partial", "tree", "digest");
        assert_eq!(fs::read(&partial_path).unwrap(), partial);
    }

    #[tokio::test]
    async fn clean_exclude_cache_skips_ignored_scan_and_tracks_exclude_digest() {
        let temp = tempfile::tempdir().unwrap();
        let store_root = temp.path().join("store");
        let workspace = temp.path().join("workspace");
        let shadow_dir = temp.path().join("shadow");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(shadow_dir.join("info")).unwrap();
        ensure_project_meta(&store_root, "cache", &workspace).unwrap();
        let exclude_path = shadow_dir.join("info").join("exclude");
        fs::write(&exclude_path, "ignored.txt\n").unwrap();
        let tree = "a".repeat(40);
        let digest = info_exclude_digest(&shadow_dir).unwrap();
        record_clean_exclude(&store_root, "cache", &tree, &digest);
        let cache = ProjectExcludeCache {
            store_root: &store_root,
            workspace_hash: "cache",
        };
        let missing_git = temp.path().join("missing-git");
        let index = temp.path().join("index");

        assert!(
            drop_excluded(
                &missing_git,
                &shadow_dir,
                &workspace,
                &index,
                cache,
                Some(&tree),
                Some(&digest),
            )
            .await
            .unwrap(),
            "a matching cache entry skipped the ignored-path scan"
        );
        assert!(
            drop_excluded(
                &missing_git,
                &shadow_dir,
                &workspace,
                &index,
                cache,
                Some(&"b".repeat(40)),
                Some(&digest),
            )
            .await
            .is_err(),
            "a different seeded tree must not use the cached clean bit"
        );

        fs::write(&exclude_path, "other-ignored.txt\n").unwrap();
        let changed_digest = info_exclude_digest(&shadow_dir).unwrap();
        assert_ne!(digest, changed_digest);
        assert!(
            drop_excluded(
                &missing_git,
                &shadow_dir,
                &workspace,
                &index,
                cache,
                Some(&tree),
                Some(&changed_digest),
            )
            .await
            .is_err(),
            "an info/exclude change must invalidate the cache"
        );
    }

    #[tokio::test]
    async fn shrank_tracked_preflight_file_keeps_its_seeded_index_entry() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let tracked_path = workspace.join("tracked.txt");
        fs::write(&tracked_path, "small").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-restat", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let session = sanitize_session_id("sess-restat").unwrap();
        let reference = format!("{REF_PREFIX}/{session}/{}", checkpoint.id);
        let parent = ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &reference)
            .await
            .unwrap()
            .unwrap();
        let index = IndexFileGuard::new(&shadow_dir);
        assert!(
            seed_index(
                &git,
                &shadow_dir,
                &workspace_canon,
                index.path(),
                Some(&parent),
            )
            .await
            .unwrap()
        );

        fs::write(&tracked_path, vec![b'x'; 17]).unwrap();
        let (oversize, tracked) =
            oversize_paths_for_staging(&git, &shadow_dir, &workspace_canon, index.path(), 16)
                .await
                .unwrap();
        assert_eq!(oversize, [PathBuf::from("tracked.txt")]);
        assert_eq!(tracked, oversize);
        fs::write(&tracked_path, "shrunk").unwrap();
        let still = still_oversize(&workspace_canon, &tracked, 16);
        assert_eq!(still, Vec::<PathBuf>::new());
        drop_index_paths(&git, &shadow_dir, &workspace_canon, index.path(), &still)
            .await
            .unwrap();
        let listed = run_git_large_output(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: Some(index.path()),
                args: os_args(&["ls-files", "--cached", "-z"]),
            },
            "ls-files",
        )
        .await
        .unwrap();
        assert_eq!(listed, b"tracked.txt\0");
    }

    #[tokio::test]
    async fn late_oversize_drop_refreshes_first_and_warm_staged_deltas() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let tracked_path = workspace.join("tracked.txt");
        fs::write(&tracked_path, "small").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-late-size", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let session = sanitize_session_id("sess-late-size").unwrap();
        let reference = format!("{REF_PREFIX}/{session}/{}", checkpoint.id);
        let parent = ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &reference)
            .await
            .unwrap()
            .unwrap();

        let first_index = IndexFileGuard::new(&shadow_dir);
        let _ = stage_with_oversize_preflight(
            &git,
            &shadow_dir,
            &workspace_canon,
            first_index.path(),
            &[],
            16,
        )
        .await
        .unwrap();
        // Growth after `git add` is the late-drop window. Dropping the only
        // first-take file leaves no delta, which snapshot treats as a skip.
        fs::write(&tracked_path, vec![b'x'; 17]).unwrap();
        let first = staged_changes(
            &git,
            &shadow_dir,
            &workspace_canon,
            first_index.path(),
            None,
            16,
        )
        .await
        .unwrap();
        assert_eq!(first, b"");

        fs::write(&tracked_path, "modified").unwrap();
        let warm_index = IndexFileGuard::new(&shadow_dir);
        assert!(
            seed_index(
                &git,
                &shadow_dir,
                &workspace_canon,
                warm_index.path(),
                Some(&parent),
            )
            .await
            .unwrap()
        );
        let _ = stage_with_oversize_preflight(
            &git,
            &shadow_dir,
            &workspace_canon,
            warm_index.path(),
            &[],
            16,
        )
        .await
        .unwrap();
        fs::write(&tracked_path, vec![b'y'; 17]).unwrap();
        let warm = staged_changes(
            &git,
            &shadow_dir,
            &workspace_canon,
            warm_index.path(),
            Some(&parent),
            16,
        )
        .await
        .unwrap();
        assert_eq!(
            warm, b"D\0tracked.txt\0",
            "the refreshed diff-index must describe the post-drop index"
        );
    }

    #[tokio::test]
    async fn empty_first_take_after_oversize_drop_is_not_saved() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let oversized = workspace.join("oversized.bin");
        fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_CHECKPOINT_FILE_BYTES + 1)
            .unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        assert_eq!(
            manager
                .snapshot(&workspace, "sess-empty-size", 1, "oversize")
                .await
                .unwrap(),
            None
        );
        assert_eq!(
            manager.list(&workspace, "sess-empty-size").await.unwrap(),
            Vec::new()
        );

        fs::write(&oversized, "small").unwrap();
        assert!(
            manager
                .snapshot(&workspace, "sess-empty-size", 1, "small")
                .await
                .unwrap()
                .is_some(),
            "a skipped first take must not reserve the turn's ref"
        );
    }

    #[tokio::test]
    async fn newly_gitignored_tracked_path_is_dropped_and_cannot_bypass_total_cap() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("keep.txt"), "keep-data\n").unwrap();
        fs::write(workspace.join("ignored.log"), "log-data\n").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let first = manager
            .snapshot(&workspace, "sess-ignore", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let session = sanitize_session_id("sess-ignore").unwrap();
        let first_ref = format!("{REF_PREFIX}/{session}/{}", first.id);
        let parent = ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &first_ref)
            .await
            .unwrap()
            .unwrap();

        // Before the ignore rule exists, the seeded pair already exceeds a
        // tiny cap; retaining it would bypass `MAX_CHECKPOINT_TOTAL_BYTES`.
        let seeded = IndexFileGuard::new(&shadow_dir);
        assert!(
            seed_index(
                &git,
                &shadow_dir,
                &workspace_canon,
                seeded.path(),
                Some(&parent),
            )
            .await
            .unwrap()
        );
        assert!(
            enforce_staged_index_limits(
                &git,
                &shadow_dir,
                &workspace_canon,
                seeded.path(),
                usize::MAX,
                16,
                1,
            )
            .await
            .is_err(),
            "the seeded pair must exceed the tiny cap before the ignore drop"
        );

        fs::write(workspace.join(".gitignore"), "ignored.log\n").unwrap();
        assert_eq!(
            unstage_gitignore_excluded(&git, &shadow_dir, &workspace_canon, seeded.path())
                .await
                .unwrap(),
            1,
            "a newly ignored tracked path must leave the seeded index"
        );
        enforce_staged_index_limits(
            &git,
            &shadow_dir,
            &workspace_canon,
            seeded.path(),
            usize::MAX,
            16,
            16,
        )
        .await
        .expect("only the non-ignored file remains under the cap");

        fs::write(workspace.join("keep.txt"), "keep-data-two\n").unwrap();
        manager
            .snapshot(&workspace, "sess-ignore", 2, "ignored")
            .await
            .unwrap()
            .unwrap();
        // A clean capture primes the tree-keyed exclude cache.
        fs::write(workspace.join("keep.txt"), "keep-data-three\n").unwrap();
        let third = manager
            .snapshot(&workspace, "sess-ignore", 3, "warm")
            .await
            .unwrap()
            .unwrap();
        let store_root = manager.store_root();
        let workspace_hash = workspace_repo_hash(&workspace_canon);
        let third_ref = format!("{REF_PREFIX}/{session}/{}", third.id);
        let third_tip = ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &third_ref)
            .await
            .unwrap()
            .unwrap();
        let cache_meta = read_project_meta(&store_root, &workspace_hash).unwrap();
        assert_eq!(
            cache_meta
                .get(CLEAN_EXCLUDE_TREE)
                .and_then(serde_json::Value::as_str),
            Some(third_tip.tree.as_str()),
            "the third capture must prime the tree-keyed cache used below"
        );

        // The cache hit still must run the `.gitignore` scan: keep.txt is now
        // tracked but newly ignored, so it must not survive into the tree.
        fs::write(workspace.join(".gitignore"), "ignored.log\nkeep.txt\n").unwrap();
        let fourth = manager
            .snapshot(&workspace, "sess-ignore", 4, "newly ignored")
            .await
            .unwrap()
            .unwrap();
        let listing = run_git_large_output(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&["ls-tree", "-r", "--name-only", "-z", fourth.commit.as_str()]),
            },
            "ls-tree",
        )
        .await
        .unwrap();
        let paths = parse_nul_paths(&listing).unwrap();
        assert!(paths.contains(&PathBuf::from(".gitignore")));
        assert!(!paths.contains(&PathBuf::from("keep.txt")));
        assert!(!paths.contains(&PathBuf::from("ignored.log")));
    }

    #[cfg(unix)]
    #[test]
    fn size_exceeds_never_follows_a_symlink_to_an_oversized_target() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let outside = temp.path().join("outside.bin");
        fs::File::create(&outside)
            .unwrap()
            .set_len(MAX_CHECKPOINT_FILE_BYTES + 1)
            .unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let link = workspace.join("link.bin");
        symlink(&outside, &link).unwrap();
        assert!(
            !size_exceeds(&link, MAX_CHECKPOINT_FILE_BYTES),
            "a symlink's own link length must not inherit its target's size"
        );
        assert!(size_exceeds(&outside, MAX_CHECKPOINT_FILE_BYTES));
    }

    #[tokio::test]
    async fn post_add_total_cap_catches_a_shrunk_preflight_oversize_file() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let target = workspace.join("target.bin");
        fs::write(&target, vec![b'a'; 15]).unwrap();
        fs::write(workspace.join("other.bin"), vec![b'b'; 6]).unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-shrink-cap", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let session = sanitize_session_id("sess-shrink-cap").unwrap();
        let reference = format!("{REF_PREFIX}/{session}/{}", checkpoint.id);
        let parent = ref_tip_and_tree(&git, &shadow_dir, &workspace_canon, &reference)
            .await
            .unwrap()
            .unwrap();
        let index = IndexFileGuard::new(&shadow_dir);
        assert!(
            seed_index(
                &git,
                &shadow_dir,
                &workspace_canon,
                index.path(),
                Some(&parent),
            )
            .await
            .unwrap()
        );

        // The preflight sees a file over the 16-byte per-file cap, excludes it
        // from `git add`, and leaves the seeded 15-byte entry in place.
        fs::write(&target, vec![b'c'; 17]).unwrap();
        let preflight_tracked = stage_with_oversize_preflight(
            &git,
            &shadow_dir,
            &workspace_canon,
            index.path(),
            &[],
            16,
        )
        .await
        .unwrap();
        assert_eq!(preflight_tracked, [PathBuf::from("target.bin")]);

        // The file shrinks below the per-file cap after add, so the late
        // re-stat keeps the seeded entry. The post-add total remains 15 + 6.
        fs::write(&target, vec![b'd'; 15]).unwrap();
        assert_eq!(
            still_oversize(&workspace_canon, &preflight_tracked, 16),
            Vec::<PathBuf>::new()
        );
        let error = enforce_staged_index_limits(
            &git,
            &shadow_dir,
            &workspace_canon,
            index.path(),
            usize::MAX,
            16,
            20,
        )
        .await
        .unwrap_err();
        assert!(matches!(
            &error,
            HermesError::Validation(message) if message.contains("total byte limit")
        ));
    }

    #[tokio::test]
    async fn post_add_per_file_cap_rejects_an_exact_oversize_blob() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("base.txt"), "base\n").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        manager
            .snapshot(&workspace, "sess-file-cap", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();

        // A zero preflight cap stages every file verbatim, so `git add` reads
        // the 17-byte blob before the shrink below erases the on-disk evidence.
        let index = IndexFileGuard::new(&shadow_dir);
        let target = workspace.join("target.bin");
        fs::write(&target, vec![b'a'; 17]).unwrap();
        let _ = stage_with_oversize_preflight(
            &git,
            &shadow_dir,
            &workspace_canon,
            index.path(),
            &[],
            0,
        )
        .await
        .unwrap();
        // The shrink closes every lstat-based drop, so only the exact staged
        // blob size can fail closed against the per-file cap.
        fs::write(&target, vec![b'a'; 5]).unwrap();
        assert_eq!(
            still_oversize(&workspace_canon, &[PathBuf::from("target.bin")], 16),
            Vec::<PathBuf>::new()
        );
        let error = enforce_staged_index_limits(
            &git,
            &shadow_dir,
            &workspace_canon,
            index.path(),
            usize::MAX,
            16,
            MAX_CHECKPOINT_TOTAL_BYTES,
        )
        .await
        .unwrap_err();
        assert!(matches!(
            &error,
            HermesError::Validation(message) if message.contains("per-file byte limit")
        ));
    }

    /// Whether an error means the filesystem itself refuses non-UTF-8 names,
    /// as APFS does with `EILSEQ` or `EINVAL`.
    #[cfg(unix)]
    fn rejects_non_utf8_names(error: &std::io::Error) -> bool {
        error.kind() == ErrorKind::InvalidInput || rejects_non_utf8_os_error(error)
    }

    /// macOS reports `EILSEQ` as 92 beside `EINVAL` as 22.
    #[cfg(all(unix, target_os = "macos"))]
    fn rejects_non_utf8_os_error(error: &std::io::Error) -> bool {
        matches!(error.raw_os_error(), Some(22 | 92))
    }

    /// Linux reports `EILSEQ` as 84 beside `EINVAL` as 22.
    #[cfg(all(unix, target_os = "linux"))]
    fn rejects_non_utf8_os_error(error: &std::io::Error) -> bool {
        matches!(error.raw_os_error(), Some(22 | 84))
    }

    /// Other hosts refuse the name with `EINVAL` alone.
    #[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
    fn rejects_non_utf8_os_error(error: &std::io::Error) -> bool {
        error.raw_os_error() == Some(22)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn non_utf8_workspace_path_is_never_staged_into_a_checkpoint_tree() {
        use std::os::unix::ffi::OsStringExt;

        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("ok.txt"), "one\n").unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        manager
            .snapshot(&workspace, "sess-nonutf8", 1, "base")
            .await
            .unwrap()
            .unwrap();
        let raw_name = OsString::from_vec(b"secret-\xff.bin".to_vec());
        match fs::write(workspace.join(&raw_name), "must-not-be-captured") {
            Ok(()) => {}
            // Another UTF-8-enforcing filesystem cannot host this fixture.
            Err(error) if rejects_non_utf8_names(&error) => return,
            Err(error) => panic!("writing a non-UTF-8 workspace name: {error}"),
        }
        fs::write(workspace.join("ok.txt"), "two\n").unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-nonutf8", 2, "nonutf8")
            .await
            .unwrap()
            .unwrap();
        let workspace_canon = validate_workspace(&workspace).unwrap();
        let shadow_dir = manager
            .existing_shadow_dir(&workspace_canon)
            .unwrap()
            .unwrap();
        let listing = run_git_large_output(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&[
                    "ls-tree",
                    "-r",
                    "--name-only",
                    "-z",
                    checkpoint.commit.as_str(),
                ]),
            },
            "ls-tree",
        )
        .await
        .unwrap();
        let paths = parse_nul_paths(&listing).unwrap();
        assert_eq!(paths, [PathBuf::from("ok.txt")]);
        assert!(
            !paths
                .iter()
                .any(|candidate| candidate.as_os_str() == raw_name.as_os_str()),
            "a non-UTF-8 path must never reach a checkpoint tree"
        );
    }

    #[cfg(unix)]
    #[test]
    fn project_meta_creation_skips_a_non_utf8_workspace_root() {
        use std::os::unix::ffi::OsStringExt;

        let temp = tempfile::tempdir().unwrap();
        let workspace = temp
            .path()
            .join(OsString::from_vec(b"workspace-\xff".to_vec()));
        match fs::create_dir_all(&workspace) {
            Ok(()) => {}
            // Another UTF-8-enforcing filesystem cannot host this fixture.
            Err(error) if rejects_non_utf8_names(&error) => return,
            Err(error) => panic!("creating a non-UTF-8 workspace root: {error}"),
        }
        let workspace_canon = fs::canonicalize(&workspace).unwrap();
        assert!(workspace_canon.to_str().is_none());
        let store_root = temp.path().join("store");
        ensure_project_meta(&store_root, "nonutf8-root", &workspace_canon).unwrap();
        assert!(
            !project_meta_path(&store_root, "nonutf8-root").exists(),
            "a non-UTF-8 root is skipped instead of failing the snapshot"
        );
    }

    #[test]
    fn ensure_shadow_attributes_rejects_oversized_and_symlinked_files() {
        let temp = tempfile::tempdir().unwrap();
        let shadow_dir = temp.path().join("shadow");
        ensure_shadow_attributes(&shadow_dir).unwrap();
        let attributes_path = shadow_dir.join("info").join("attributes");
        assert_eq!(
            fs::read(&attributes_path).unwrap(),
            SHADOW_INFO_ATTRIBUTES.as_bytes()
        );

        // An altered bounded regular file is rewritten to the pinned overrides.
        fs::write(&attributes_path, b"* text\n").unwrap();
        ensure_shadow_attributes(&shadow_dir).unwrap();
        assert_eq!(
            fs::read(&attributes_path).unwrap(),
            SHADOW_INFO_ATTRIBUTES.as_bytes()
        );

        // An oversized file (> 4096 bytes) is explicitly rejected without reading unbounded bytes.
        fs::write(
            &attributes_path,
            vec![b'a'; usize::try_from(MAX_SHADOW_ATTRIBUTES_BYTES).unwrap() + 1],
        )
        .unwrap();
        let error = ensure_shadow_attributes(&shadow_dir).unwrap_err();
        assert!(matches!(
            &error,
            HermesError::Validation(message) if message.contains("4096-byte limit")
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside = temp.path().join("outside-attributes");
            fs::write(&outside, b"keep-outside").unwrap();
            fs::remove_file(&attributes_path).unwrap();
            symlink(&outside, &attributes_path).unwrap();
            let error = ensure_shadow_attributes(&shadow_dir).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)));
            assert_eq!(fs::read(&outside).unwrap(), b"keep-outside");
        }
    }

    /// Create `project`, whose `pkg` folder a chat works in, and return both.
    fn project_tree(temp: &Path) -> (PathBuf, PathBuf) {
        let root = temp.join("project");
        let sub = root.join("pkg");
        fs::create_dir_all(&sub).unwrap();
        fs::write(root.join("Cargo.toml"), "[package]\n").unwrap();
        write_fixture(&root, "pkg/memo.txt", "original\n");
        write_fixture(&root, "note.txt", "root original\n");
        write_fixture(&root, "pkg/note.txt", "sub original\n");
        write_fixture(&root, "pkg/sub2/a.txt", "nested original\n");
        (root, sub)
    }

    async fn snapshot_project(manager: &CheckpointManager, root: &Path) -> String {
        manager
            .snapshot(root, "sess-sub", 1, "before write")
            .await
            .unwrap()
            .unwrap()
            .id
    }

    fn read_fixture(root: &Path, relative: &str) -> String {
        fs::read_to_string(root.join(relative)).unwrap()
    }

    fn listed_ids(entries: &[CheckpointInfo]) -> Vec<String> {
        entries
            .iter()
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>()
    }

    #[tokio::test]
    async fn subfolder_chats_list_diff_and_restore_project_root_checkpoints() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let (root, sub) = project_tree(temp.path());
        let checkpoint = snapshot_project(&manager, &root).await;
        let canonical_root = fs::canonicalize(&root).unwrap();

        // The subfolder resolves to the project root its checkpoint is filed under.
        assert_eq!(manager.checkpoint_dir_for(&sub).unwrap(), canonical_root);

        // Reads from the chat's working directory find the project's store,
        // from the folder itself and from a folder below it.
        for working_dir in [&sub, &sub.join("sub2")] {
            let listed = manager.list(working_dir, "sess-sub").await.unwrap();
            assert_eq!(listed_ids(&listed), vec![checkpoint.clone()]);
        }
        fs::write(sub.join("memo.txt"), "edited\n").unwrap();
        let diff = manager.diff(&sub, "sess-sub", &checkpoint).await.unwrap();
        assert!(diff.diff.contains("pkg/memo.txt"), "{}", diff.diff);
        let cumulative = manager.session_diff(&sub, "sess-sub").await.unwrap();
        assert!(cumulative.is_some());

        // The chat's own restore covers its folder alone: a file outside it
        // keeps the hand edit, and a file added inside it is removed.
        fs::write(root.join("note.txt"), "hand edit\n").unwrap();
        fs::write(sub.join("added.txt"), "added after\n").unwrap();
        manager
            .rollback(&sub, "sess-sub", &checkpoint)
            .await
            .unwrap();
        assert_eq!(read_fixture(&root, "pkg/memo.txt"), "original\n");
        assert!(!sub.join("added.txt").exists());
        assert_eq!(read_fixture(&root, "note.txt"), "hand edit\n");

        // The project root itself restores everything it holds.
        fs::write(sub.join("memo.txt"), "edited again\n").unwrap();
        manager
            .rollback(&root, "sess-sub", &checkpoint)
            .await
            .unwrap();
        assert_eq!(read_fixture(&root, "pkg/memo.txt"), "original\n");
        assert_eq!(read_fixture(&root, "note.txt"), "root original\n");
    }

    #[tokio::test]
    async fn subfolder_selections_prefer_printed_names_and_keep_explicit_dot_local() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let (root, sub) = project_tree(temp.path());
        let checkpoint = snapshot_project(&manager, &root).await;
        fs::write(root.join("note.txt"), "root edited\n").unwrap();
        fs::write(sub.join("note.txt"), "sub edited\n").unwrap();
        fs::write(sub.join("memo.txt"), "edited\n").unwrap();
        fs::write(sub.join("sub2").join("a.txt"), "nested edited\n").unwrap();

        // A plain name is the root path the diff prints, not the chat's own file.
        manager
            .rollback_paths(&sub, "sess-sub", &checkpoint, "note.txt")
            .await
            .unwrap();
        assert_eq!(read_fixture(&root, "note.txt"), "root original\n");
        assert_eq!(read_fixture(&root, "pkg/note.txt"), "sub edited\n");

        // Windows-style backslashes normalize to Git's POSIX names.
        manager
            .rollback_paths(&sub, "sess-sub", &checkpoint, "pkg\\memo.txt")
            .await
            .unwrap();
        assert_eq!(read_fixture(&root, "pkg/memo.txt"), "original\n");
        assert_eq!(read_fixture(&root, "pkg/note.txt"), "sub edited\n");

        // An explicit `./` keeps the selection inside the chat's folder.
        for selection in ["./note.txt", ".\\note.txt"] {
            manager
                .rollback_paths(&sub, "sess-sub", &checkpoint, selection)
                .await
                .unwrap();
        }
        assert_eq!(read_fixture(&root, "pkg/note.txt"), "sub original\n");

        // `.` restores the chat's folder, never a sibling or the root.
        fs::write(sub.join("memo.txt"), "edited once more\n").unwrap();
        manager
            .rollback_paths(&sub, "sess-sub", &checkpoint, ".")
            .await
            .unwrap();
        assert_eq!(read_fixture(&root, "pkg/memo.txt"), "original\n");

        // A folder is selected by its chat-relative or its printed name.
        for selection in ["sub2", "pkg/sub2"] {
            fs::write(sub.join("sub2").join("a.txt"), "nested edited\n").unwrap();
            manager
                .rollback_paths(&sub, "sess-sub", &checkpoint, selection)
                .await
                .unwrap();
            assert_eq!(read_fixture(&root, "pkg/sub2/a.txt"), "nested original\n");
        }
    }

    #[tokio::test]
    async fn selections_that_escape_the_working_directory_are_refused() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let (root, sub) = project_tree(temp.path());
        let checkpoint = snapshot_project(&manager, &root).await;
        fs::write(root.join("note.txt"), "hand edit\n").unwrap();
        fs::write(sub.join("memo.txt"), "edited\n").unwrap();

        let escaping = [
            "..",
            "../note.txt",
            "./..",
            "a/../../note.txt",
            "..\\note.txt",
            "/note.txt",
            "\\note.txt",
            "",
            "   ",
            "note.txt\u{0}",
        ];
        for working_dir in [&sub, &root] {
            for selection in escaping {
                let error = manager
                    .rollback_paths(working_dir, "sess-sub", &checkpoint, selection)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                    "{selection:?} from {} was not refused: {error}",
                    working_dir.display()
                );
            }
        }
        assert_eq!(read_fixture(&root, "note.txt"), "hand edit\n");
        assert_eq!(read_fixture(&root, "pkg/memo.txt"), "edited\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pathspec_magic_selections_are_never_rewritten() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let (root, sub) = project_tree(temp.path());
        let literal = root.join("notes\\v1.txt");
        fs::write(&literal, "literal name\n").unwrap();
        let checkpoint = snapshot_project(&manager, &root).await;
        fs::write(&literal, "edited\n").unwrap();

        manager
            .rollback_paths(&sub, "sess-sub", &checkpoint, ":(literal)notes\\v1.txt")
            .await
            .unwrap();

        assert_eq!(fs::read_to_string(&literal).unwrap(), "literal name\n");
    }

    #[tokio::test]
    async fn patterns_stay_inside_a_folder_named_with_wildcard_characters() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let root = temp.path().join("project");
        let bracketed = root.join("[1-2]");
        fs::create_dir_all(&bracketed).unwrap();
        fs::create_dir_all(root.join("1")).unwrap();
        write_fixture(&root, "[1-2]/page.txt", "bracket original\n");
        write_fixture(&root, "1/page.txt", "sibling original\n");
        fs::write(root.join("Cargo.toml"), "[package]\n").unwrap();
        let checkpoint = snapshot_project(&manager, &root).await;

        for selection in ["*.txt", "./*.txt", "page.txt"] {
            write_fixture(&root, "[1-2]/page.txt", "bracket edited\n");
            write_fixture(&root, "1/page.txt", "sibling hand edit\n");
            manager
                .rollback_paths(&bracketed, "sess-sub", &checkpoint, selection)
                .await
                .unwrap();
            assert_eq!(
                read_fixture(&root, "[1-2]/page.txt"),
                "bracket original\n",
                "{selection}"
            );
            assert_eq!(
                read_fixture(&root, "1/page.txt"),
                "sibling hand edit\n",
                "{selection}"
            );
        }

        // `.` is that folder alone.
        write_fixture(&root, "[1-2]/page.txt", "bracket edited\n");
        manager
            .rollback_paths(&bracketed, "sess-sub", &checkpoint, ".")
            .await
            .unwrap();
        assert_eq!(read_fixture(&root, "[1-2]/page.txt"), "bracket original\n");
    }

    #[tokio::test]
    async fn selections_naming_nothing_in_the_checkpoint_are_refused() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let (root, sub) = project_tree(temp.path());
        let checkpoint = snapshot_project(&manager, &root).await;
        fs::write(sub.join("memo.txt"), "edited\n").unwrap();

        let error = manager
            .rollback_paths(&sub, "sess-sub", &checkpoint, "missing.txt")
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert_eq!(read_fixture(&root, "pkg/memo.txt"), "edited\n");
    }

    #[tokio::test]
    async fn subfolder_reads_never_cross_into_another_project() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let (root, sub) = project_tree(temp.path());
        let checkpoint = snapshot_project(&manager, &root).await;
        let other = temp.path().join("other");
        let other_sub = other.join("pkg");
        fs::create_dir_all(&other_sub).unwrap();
        fs::write(other.join("pyproject.toml"), "[project]\n").unwrap();
        write_fixture(&other, "pkg/b.txt", "b\n");
        let other_checkpoint = manager
            .snapshot(&other, "sess-sub", 2, "before write")
            .await
            .unwrap()
            .unwrap()
            .id;
        assert_ne!(other_checkpoint, checkpoint);

        // Each chat reads only its own project's store, by the same session.
        let listed = manager.list(&sub, "sess-sub").await.unwrap();
        assert_eq!(listed_ids(&listed), vec![checkpoint.clone()]);
        let other_listed = manager.list(&other_sub, "sess-sub").await.unwrap();
        assert_eq!(listed_ids(&other_listed), vec![other_checkpoint]);
        assert_eq!(
            manager.checkpoint_dir_for(&other_sub).unwrap(),
            fs::canonicalize(&other).unwrap()
        );

        // A folder without a marked ancestor is its own root, never a sibling.
        let plain = temp.path().join("plain");
        fs::create_dir_all(&plain).unwrap();
        assert_eq!(
            manager.checkpoint_dir_for(&plain).unwrap(),
            fs::canonicalize(&plain).unwrap()
        );
        let error = manager.checkpoint_dir_for(Path::new("")).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[test]
    fn selection_from_cwd_matches_printed_names_and_keeps_patterns_local() {
        let tree = HashSet::from(
            [
                "note.txt",
                "pkg/note.txt",
                "pkg/memo.txt",
                "pkg/sub2/a.txt",
                "other/keep.txt",
                "notes\\v1.txt",
                "a[12].txt",
                "pkg/a[12].txt",
            ]
            .map(str::to_owned),
        );
        let root = Path::new("/t/project");
        let cwd = Path::new("/t/project/pkg");
        let resolve = |file_path: &str| {
            selection_from_cwd(file_path, cwd, root, &tree)
                .map(|selection| (selection.path, selection.pathspec))
        };

        let cases = [
            ("memo.txt", "pkg/memo.txt", ":(literal)pkg/memo.txt"),
            ("pkg/memo.txt", "pkg/memo.txt", ":(literal)pkg/memo.txt"),
            ("pkg\\memo.txt", "pkg/memo.txt", ":(literal)pkg/memo.txt"),
            // The name the diff prints wins over the chat's same-named file.
            ("note.txt", "note.txt", ":(literal)note.txt"),
            ("a[12].txt", "a[12].txt", ":(literal)a[12].txt"),
            ("./a[12].txt", "pkg/a[12].txt", ":(literal)pkg/a[12].txt"),
            ("./note.txt", "pkg/note.txt", ":(literal)pkg/note.txt"),
            (".\\note.txt", "pkg/note.txt", ":(literal)pkg/note.txt"),
            (".", "pkg", ":(literal)pkg"),
            ("sub2/..", "pkg", ":(literal)pkg"),
            (
                "./sub/../note.txt",
                "pkg/note.txt",
                ":(literal)pkg/note.txt",
            ),
            ("sub2", "pkg/sub2", ":(literal)pkg/sub2"),
            ("pkg/sub2", "pkg/sub2", ":(literal)pkg/sub2"),
            // Pathspec magic is passed through before any separator is touched.
            (
                ":(literal)notes\\v1.txt",
                ":(literal)notes\\v1.txt",
                ":(literal)notes\\v1.txt",
            ),
            ("*.txt", "pkg/*.txt", "pkg/*.txt"),
            ("./*.txt", "pkg/*.txt", "pkg/*.txt"),
            ("sub/*.txt", "pkg/sub/*.txt", "pkg/sub/*.txt"),
            // A name the checkpoint does not hold stays relative to the root.
            ("missing.txt", "missing.txt", "missing.txt"),
            ("./missing.txt", "pkg/missing.txt", "pkg/missing.txt"),
        ];
        for (file_path, path, pathspec) in cases {
            assert_eq!(
                resolve(file_path).unwrap(),
                (path.to_owned(), pathspec.to_owned()),
                "{file_path}"
            );
        }

        for escaping in ["..", "../other/keep.txt", "./..", "a/../../b"] {
            let error = resolve(escaping).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{escaping}");
        }

        // From the root itself every selection is used as spelled.
        let root_selection = selection_from_cwd("pkg/memo.txt", root, root, &tree).unwrap();
        assert_eq!(root_selection.path, "pkg/memo.txt");
        assert_eq!(root_selection.pathspec, "pkg/memo.txt");

        let error =
            selection_from_cwd("memo.txt", Path::new("/elsewhere"), root, &tree).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
    }

    #[test]
    fn selection_patterns_escape_the_chat_folder_name() {
        let tree = HashSet::from(["[1-2]/page.txt".to_owned(), "1/page.txt".to_owned()]);
        let root = Path::new("/t");
        let bracketed = Path::new("/t/[1-2]");
        let resolve = |file_path: &str| {
            selection_from_cwd(file_path, bracketed, root, &tree)
                .map(|selection| (selection.path, selection.pathspec))
        };
        let cases = [
            ("page.txt", "[1-2]/page.txt", ":(literal)[1-2]/page.txt"),
            ("*.txt", "[1-2]/*.txt", "[[]1-2]/*.txt"),
            ("./*.txt", "[1-2]/*.txt", "[[]1-2]/*.txt"),
            (".", "[1-2]", ":(literal)[1-2]"),
        ];
        for (file_path, path, pathspec) in cases {
            assert_eq!(
                resolve(file_path).unwrap(),
                (path.to_owned(), pathspec.to_owned()),
                "{file_path}"
            );
        }

        // The escape covers every wildcard character of the folder's own name.
        let deep_tree = HashSet::from(["app/[1-2]/page.txt".to_owned()]);
        let deep = Path::new("/t/app/[1-2]");
        let selection = selection_from_cwd("*.txt", deep, root, &deep_tree).unwrap();
        assert_eq!(selection.path, "app/[1-2]/*.txt");
        assert_eq!(selection.pathspec, "app/[[]1-2]/*.txt");
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_name_holding_a_backslash_is_doubled_before_pattern_use() {
        let tree = HashSet::from(["a\\b/page.txt".to_owned()]);
        let root = Path::new("/t");
        let cwd = Path::new("/t/a\\b");
        let named = selection_from_cwd("page.txt", cwd, root, &tree).unwrap();
        assert_eq!(named.path, "a\\b/page.txt");
        assert_eq!(named.pathspec, ":(literal)a\\b/page.txt");
        let pattern = selection_from_cwd("*.txt", cwd, root, &tree).unwrap();
        assert_eq!(pattern.pathspec, "a\\\\b/*.txt");
    }

    #[test]
    fn selection_helpers_normalize_and_escape_like_posix_paths() {
        assert_eq!(normalize_separators("sub2//"), "sub2");
        assert_eq!(normalize_separators("a/./b"), "a/b");
        assert_eq!(normalize_separators("//"), "/");
        assert_eq!(normalize_separators("/abs//x"), "/abs/x");
        assert_eq!(
            normalize_dot_segments("./sub/../note.txt").as_deref(),
            Some("note.txt")
        );
        assert_eq!(normalize_dot_segments("a/../../b"), None);
        assert_eq!(normalize_dot_segments("/abs"), None);
        assert_eq!(
            normalize_dot_segments("..hidden").as_deref(),
            Some("..hidden")
        );
        assert_eq!(escape_pathspec_prefix("a*b?c[d\\e"), "a[*]b[?]c[[]d\\\\e");
        assert_eq!(escape_pathspec_prefix("plain/name"), "plain/name");
    }
}
