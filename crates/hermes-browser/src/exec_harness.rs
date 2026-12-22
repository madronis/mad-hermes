//! Confined, approval-gated argv execution primitives for browser workflows.
//!
//! [`PathPolicy`] protects harness file access but does not sandbox the spawned
//! program. Descriptor-pinned working directories, kernel-sealed approved-script
//! materialization, and process-group containment are supported only on Linux;
//! other platforms fail closed. Process-group teardown stops normal background
//! descendants, but same-UID `setsid` or job-control (`set -m`) escapes require
//! cgroup v2 or PID-namespace sandboxing.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::future::Future;
use std::io::Read as _;
#[cfg(target_os = "linux")]
use std::io::{Seek as _, SeekFrom, Write as _};
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{PathPolicy, Redactor, is_dangerous_env_key, validate_env_entry};
use hermes_tools::{ApprovalGrantHandle, PreparedApproval, Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio::task::{AbortHandle, JoinHandle};

use crate::VaultPreviewRedactor;

/// Maximum accepted size of one script read through [`PathPolicy`].
pub const MAX_EXEC_SCRIPT_BYTES: usize = 256 * 1024;
/// Maximum retained bytes across standard output and standard error.
pub const MAX_EXEC_OUTPUT_BYTES: usize = 64 * 1024;
/// Longest caller-selectable execution deadline.
pub const MAX_EXEC_TIMEOUT: Duration = Duration::from_secs(300);
/// Default lifetime of one outstanding execution approval.
pub const DEFAULT_GRANT_TTL: Duration = Duration::from_secs(60);
/// Maximum number of simultaneously outstanding execution approvals.
pub const MAX_OUTSTANDING_GRANTS: usize = 64;
/// Maximum combined UTF-8 bytes in environment keys and values.
pub const MAX_EXEC_ENV_BYTES: usize = 32 * 1024;
/// Maximum UTF-8 bytes in one environment key.
pub const MAX_EXEC_ENV_KEY_BYTES: usize = 256;
/// Maximum UTF-8 bytes in one environment value.
pub const MAX_EXEC_ENV_VALUE_BYTES: usize = 4096;

const DEFAULT_EXEC_TIMEOUT: Duration = Duration::from_secs(30);
const PIPE_CHUNK_BYTES: usize = 8192;
const PIPE_DRAIN_GRACE: Duration = Duration::from_secs(1);
const CHILD_REAP_GRACE: Duration = Duration::from_secs(2);
const MAX_EXEC_ARGUMENT_BYTES: usize = 64 * 1024;
const MAX_EXEC_ENVIRONMENT_ENTRIES: usize = 64;
const MAX_CLOSED_TOMBSTONES: usize = 4096;
const MAX_ENV_PREVIEW_BYTES: usize = 4096;
/// How long a closed call identity keeps blocking re-issue after its grant is
/// consumed or revoked. It always exceeds [`DEFAULT_GRANT_TTL`] by more than a
/// full day so an expired grant can never replay its `call_id` inside that
/// window, and expired tombstones are pruned by every store operation so the
/// closed set can never wedge issuance permanently.
const CLOSED_TOMBSTONE_RETENTION: Duration = DEFAULT_GRANT_TTL
    .saturating_add(Duration::from_hours(24))
    .saturating_add(Duration::from_secs(1));

/// Derive the single stable sidecar name used for launch and teardown.
///
/// Raw names contain at most 57 safe ASCII bytes. Other valid inputs produce
/// `h` followed by 63 lowercase hexadecimal digest characters. The resulting
/// 64-byte hashed form is disjoint by length from every raw form.
pub fn derive_sidecar_name(name: &str) -> HermesResult<String> {
    if name.is_empty() || name.trim().is_empty() {
        return Err(HermesError::Validation(
            "sidecar name must not be empty or whitespace-only".to_owned(),
        ));
    }
    if name.len() > 128 {
        return Err(HermesError::Validation(
            "sidecar name exceeds 128 UTF-8 bytes".to_owned(),
        ));
    }
    if name.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "sidecar name contains a control character".to_owned(),
        ));
    }
    if name.contains(['/', '\\']) {
        return Err(HermesError::Validation(
            "sidecar name contains a path separator".to_owned(),
        ));
    }
    if matches!(name, "." | "..") {
        return Err(HermesError::Validation(
            "sidecar name must not be a relative path component".to_owned(),
        ));
    }
    if name.len() <= 57
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Ok(name.to_owned());
    }

    let mut digest = hex::encode(Sha256::digest(name.as_bytes()));
    digest.truncate(63);
    Ok(format!("h{digest}"))
}

/// A script opened and hashed beneath the pinned workspace root.
pub struct ResolvedExecScript {
    path: PathBuf,
    bytes: Vec<u8>,
    sha256: String,
    _source_file: std::fs::File,
}

impl ResolvedExecScript {
    /// Return the resolved in-workspace path of the opened regular file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the complete script bytes, bounded by [`MAX_EXEC_SCRIPT_BYTES`].
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Return the lowercase SHA-256 digest of [`Self::bytes`].
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Return the exact approved byte count.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        self.bytes.len()
    }
}

impl std::fmt::Debug for ResolvedExecScript {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResolvedExecScript")
            .field("path", &self.path)
            .field("sha256", &self.sha256)
            .field("byte_len", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

/// Open, bind, hash, and retain the verified script descriptor.
pub fn resolve_and_read_script(
    policy: &PathPolicy,
    path: &Path,
) -> HermesResult<ResolvedExecScript> {
    let (mut file, resolved) = policy.open_read_resolved(path)?;
    let mut bytes = Vec::new();
    (&mut file)
        .take((MAX_EXEC_SCRIPT_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_EXEC_SCRIPT_BYTES {
        return Err(HermesError::Validation(format!(
            "script exceeds {MAX_EXEC_SCRIPT_BYTES} bytes"
        )));
    }
    let sha256 = hex::encode(Sha256::digest(&bytes));
    Ok(ResolvedExecScript {
        path: resolved,
        bytes,
        sha256,
        _source_file: file,
    })
}

/// Anonymous executable copy of the exact byte buffer approved by the operator.
///
/// The sealed descriptor keeps `FD_CLOEXEC` for its entire lifetime; no
/// descriptor flag is ever mutated with a post-open `fcntl`. Direct-exec
/// formats spawn through the sealed descriptor's `/proc/self/fd` path (the
/// kernel resolves it during `execve` before closing close-on-exec
/// descriptors), and `#!` interpreter scripts spawn through a per-invocation
/// read-only descriptor opened without `O_CLOEXEC` atomically at open time
/// under `SCRIPT_SPAWN_LOCK` (see `spawn_program` on Linux).
#[derive(Clone, Debug)]
pub struct MaterializedApprovedScript {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    #[cfg_attr(not(test), allow(dead_code))]
    descriptor: Arc<OwnedFd>,
    /// Whether the approved bytes start with `#!`, requiring the spawn
    /// descriptor to survive the child's `execve` for the interpreter to
    /// reopen the script.
    #[cfg(target_os = "linux")]
    interpreter_script: bool,
}

impl MaterializedApprovedScript {
    /// Return the descriptor path used only for process creation.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Open the per-spawn program descriptor with atomic open flags.
    ///
    /// Returns `Ok(None)` when the sealed, always close-on-exec descriptor is
    /// itself the spawn program: the kernel resolves `/proc/self/fd/<fd>`
    /// during `execve` before closing close-on-exec descriptors, so the child
    /// inherits no descriptor at all. `#!` interpreter scripts are the
    /// exception, because the interpreter reopens the script path inside the
    /// child after `execve`; for those this opens a fresh read-only
    /// descriptor without `O_CLOEXEC` atomically at open time — under
    /// [`SCRIPT_SPAWN_LOCK`], so no concurrent spawn on any other thread can
    /// inherit it — returns its `/proc/self/fd` path as the child program,
    /// and the caller drops the descriptor as soon as the spawn completes,
    /// so the inheritable descriptor exists only for the single serialized
    /// spawn that needs it.
    #[cfg(target_os = "linux")]
    fn spawn_program(&self) -> HermesResult<Option<(PathBuf, OwnedFd)>> {
        use std::os::fd::AsRawFd as _;

        use rustix::fs::{CWD, Mode, OFlags, openat};

        if !self.interpreter_script {
            return Ok(None);
        }
        let descriptor =
            openat(CWD, self.path.as_path(), OFlags::RDONLY, Mode::empty()).map_err(|error| {
                HermesError::Tool(format!(
                    "failed to prepare approved script descriptor: {error}"
                ))
            })?;
        let path = PathBuf::from(format!("/proc/self/fd/{}", descriptor.as_raw_fd()));
        Ok(Some((path, descriptor)))
    }
}

impl PartialEq for MaterializedApprovedScript {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
    }
}

impl Eq for MaterializedApprovedScript {}

#[cfg(target_os = "linux")]
fn seal_and_verify_memfd(
    mut file: std::fs::File,
    expected_bytes: &[u8],
    expected_sha256: &str,
) -> HermesResult<Arc<OwnedFd>> {
    use rustix::fs::{SealFlags, fcntl_add_seals};

    fcntl_add_seals(
        &file,
        SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
    )
    .map_err(std::io::Error::from)?;
    file.seek(SeekFrom::Start(0))?;
    let mut materialized_bytes = Vec::with_capacity(expected_bytes.len());
    file.read_to_end(&mut materialized_bytes)?;
    if materialized_bytes.as_slice() == expected_bytes
        && hex::encode(Sha256::digest(&materialized_bytes)) == expected_sha256
    {
        file.seek(SeekFrom::Start(0))?;
        Ok(Arc::new(OwnedFd::from(file)))
    } else {
        Err(HermesError::Security(
            "approved script bytes do not match the bound digest".to_owned(),
        ))
    }
}

/// Materialize verified bytes in a kernel-sealed anonymous executable.
#[cfg(target_os = "linux")]
pub fn materialize_approved_script(
    script: &ResolvedExecScript,
) -> HermesResult<MaterializedApprovedScript> {
    use std::os::fd::AsRawFd as _;

    use rustix::fs::{MemfdFlags, memfd_create};

    let descriptor = memfd_create(
        c"hermes-browser-exec",
        MemfdFlags::ALLOW_SEALING | MemfdFlags::CLOEXEC,
    )
    .map_err(std::io::Error::from)?;
    let mut file = std::fs::File::from(descriptor);
    file.write_all(script.bytes())?;
    let descriptor = seal_and_verify_memfd(file, script.bytes(), script.sha256())?;
    let path = PathBuf::from(format!("/proc/self/fd/{}", descriptor.as_raw_fd()));
    Ok(MaterializedApprovedScript {
        path,
        descriptor,
        interpreter_script: script.bytes().starts_with(b"#!"),
    })
}

/// Refuse platforms without descriptor-pinned Linux execution guarantees.
#[cfg(not(target_os = "linux"))]
pub fn materialize_approved_script(
    _script: &ResolvedExecScript,
) -> HermesResult<MaterializedApprovedScript> {
    Err(HermesError::Security(
        "approved script execution is supported only on Linux".to_owned(),
    ))
}

/// A validated working directory whose descriptor remains open for its lifetime.
#[derive(Debug)]
pub struct PinnedWorkingDir {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    directory: OwnedFd,
}

impl PinnedWorkingDir {
    /// Return the resolved workspace-confined directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the live `/proc/self/fd` path for the pinned child directory.
    #[cfg(target_os = "linux")]
    pub fn command_path(&self) -> HermesResult<PathBuf> {
        use std::os::fd::AsRawFd as _;

        let path = PathBuf::from(format!("/proc/self/fd/{}", self.directory.as_raw_fd()));
        std::fs::read_link(&path)?;
        Ok(path)
    }

    /// Return the pinned directory device and inode identity.
    #[cfg(target_os = "linux")]
    pub fn identity(&self) -> HermesResult<(u64, u64)> {
        use std::os::fd::AsFd as _;

        let stat = rustix::fs::fstat(self.directory.as_fd()).map_err(std::io::Error::from)?;
        Ok((stat.st_dev, stat.st_ino))
    }

    /// Refuse path-based working directories on unsupported platforms.
    #[cfg(not(target_os = "linux"))]
    pub fn command_path(&self) -> HermesResult<PathBuf> {
        Err(HermesError::Security(
            "descriptor-pinned working directories are supported only on Linux".to_owned(),
        ))
    }
}

/// Open and validate a working directory beneath the pinned workspace root.
#[cfg(target_os = "linux")]
pub fn pin_working_dir(policy: &PathPolicy, path: &Path) -> HermesResult<PinnedWorkingDir> {
    let (directory, resolved) = policy.open_dir(path)?;
    Ok(PinnedWorkingDir {
        path: resolved,
        directory,
    })
}

/// Refuse platforms without descriptor-relative directory confinement.
#[cfg(not(target_os = "linux"))]
pub fn pin_working_dir(_policy: &PathPolicy, _path: &Path) -> HermesResult<PinnedWorkingDir> {
    Err(HermesError::Security(
        "descriptor-pinned working directories are supported only on Linux".to_owned(),
    ))
}

/// Atomically write an artifact beneath the pinned workspace root.
pub fn write_harness_artifact(
    policy: &PathPolicy,
    path: &Path,
    bytes: &[u8],
) -> HermesResult<PathBuf> {
    policy
        .write_atomic_with_status(path, bytes, true)
        .map(|outcome| outcome.path)
}

/// Shared positive target-to-owner attribution for concurrent browser scopes.
#[derive(Debug, Default)]
pub struct TabOwnershipRegistry {
    owners: Mutex<BTreeMap<String, u64>>,
}

impl TabOwnershipRegistry {
    fn claim(&self, scope_id: u64, target_id: &str) -> HermesResult<()> {
        let mut owners = self.owners.lock().map_err(|_| {
            HermesError::Security("tab ownership registry is unavailable".to_owned())
        })?;
        if owners
            .get(target_id)
            .is_some_and(|existing| *existing != scope_id)
        {
            return Err(HermesError::Conflict(
                "browser target already belongs to another owner".to_owned(),
            ));
        }
        owners.insert(target_id.to_owned(), scope_id);
        Ok(())
    }

    fn release(&self, scope_id: u64, target_id: &str) -> HermesResult<bool> {
        let mut owners = self.owners.lock().map_err(|_| {
            HermesError::Security("tab ownership registry is unavailable".to_owned())
        })?;
        if owners.get(target_id) != Some(&scope_id) {
            return Ok(false);
        }
        owners.remove(target_id);
        Ok(true)
    }
}

static NEXT_TAB_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

/// Positive per-owner creation evidence and independent current-target state.
///
/// Created targets and the current pointer each hold a claim in the shared
/// [`TabOwnershipRegistry`] for exactly as long as this owner keeps them, so
/// another owner can never claim or hijack a target this owner points at.
/// The type is deliberately not deserializable: [`ExecTabOwnership`] values
/// exist only through [`ExecTabOwnership::with_registry`], so they can never be
/// re-created into a detached, unregistered state that bypasses the shared
/// [`TabOwnershipRegistry`] ownership checks. Serialization skips the live
/// registry handle and the process-wide scope identity, emitting only the
/// auditable `owner`/`created`/`current` fields.
#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecTabOwnership {
    owner: String,
    created: BTreeSet<String>,
    current: Option<String>,
    #[serde(skip)]
    scope_id: u64,
    #[serde(skip)]
    registry: Arc<TabOwnershipRegistry>,
}

impl ExecTabOwnership {
    /// Construct ownership state sharing a registry with concurrent owners.
    pub fn with_registry(
        owner: impl Into<String>,
        registry: Arc<TabOwnershipRegistry>,
    ) -> HermesResult<Self> {
        let owner = owner.into();
        if owner.trim().is_empty() {
            return Err(HermesError::Validation(
                "tab owner must not be empty".to_owned(),
            ));
        }
        Ok(Self {
            owner,
            created: BTreeSet::new(),
            current: None,
            scope_id: NEXT_TAB_SCOPE_ID.fetch_add(1, Ordering::Relaxed),
            registry,
        })
    }

    /// Return the stable owner identity.
    #[must_use]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Return targets with positive creation evidence for this owner.
    #[must_use]
    pub const fn created(&self) -> &BTreeSet<String> {
        &self.created
    }

    /// Return the current target without implying ownership.
    #[must_use]
    pub fn current(&self) -> Option<&str> {
        self.current.as_deref()
    }

    /// Record the target ID returned by a successful creation response.
    pub fn record_created(&mut self, target_id: impl Into<String>) -> HermesResult<()> {
        let target_id = target_id.into();
        if target_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "created browser target ID must not be empty".to_owned(),
            ));
        }
        self.registry.claim(self.scope_id, &target_id)?;
        self.created.insert(target_id);
        Ok(())
    }

    /// Change the current target, claiming it for this owner atomically.
    ///
    /// Blank or whitespace-only target IDs are ignored so a caller can never
    /// record an unusable current target. The claim happens atomically under
    /// the registry lock, so a target currently owned by a different owner is
    /// refused (the pointer can never be hijacked onto another owner's tab)
    /// and a previously unclaimed target becomes owned by this scope for as
    /// long as it stays current or created: no other owner can claim the
    /// target between this check and the pointer change.
    pub fn set_current(&mut self, target_id: impl Into<String>) -> HermesResult<()> {
        let target_id = target_id.into();
        if target_id.trim().is_empty() {
            return Ok(());
        }
        self.registry.claim(self.scope_id, &target_id)?;
        if self.current.as_deref() == Some(target_id.as_str()) {
            return Ok(());
        }
        let previous = self.current.replace(target_id);
        self.release_current_claim(previous.as_ref());
        Ok(())
    }

    /// Clear and return the current target, releasing the claim its pointer
    /// took through [`Self::set_current`] when no creation record also backs
    /// the target.
    pub fn take_current(&mut self) -> Option<String> {
        let previous = self.current.take();
        self.release_current_claim(previous.as_ref());
        previous
    }

    /// Release the registry claim held for a no-longer-current target that
    /// was never created by this owner; claims for created targets are
    /// managed by [`Self::remove_created`] and
    /// [`Self::drain_owned_for_teardown`].
    fn release_current_claim(&self, target_id: Option<&String>) {
        if let Some(target) = target_id
            && !self.created.contains(target)
        {
            let _ = self.registry.release(self.scope_id, target);
        }
    }

    /// Forget a manually closed target so teardown cannot close it again.
    pub fn remove_created(&mut self, target_id: &str) -> bool {
        let removed = self.created.remove(target_id);
        if self.current.as_deref() == Some(target_id) {
            self.current = None;
        }
        removed
            && self
                .registry
                .release(self.scope_id, target_id)
                .is_ok_and(|released| released)
    }

    /// Atomically detach and return only targets still attributed to this owner.
    pub fn drain_owned_for_teardown(&mut self) -> Vec<String> {
        let created = std::mem::take(&mut self.created);
        if self
            .current
            .as_deref()
            .is_some_and(|current| created.contains(current))
        {
            self.current = None;
        } else if let Some(current) = self.current.as_deref() {
            // A current target that survives teardown is kept as a record
            // only; the claim its pointer took is released with the teardown.
            let _ = self.registry.release(self.scope_id, current);
        }
        created
            .into_iter()
            .filter(|target_id| {
                self.registry
                    .release(self.scope_id, target_id)
                    .is_ok_and(|released| released)
            })
            .collect()
    }
}

impl Drop for ExecTabOwnership {
    fn drop(&mut self) {
        let _ = self.drain_owned_for_teardown();
    }
}

/// The exact invocation identity covered by one execution approval.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecApprovalRequest {
    /// Session for which approval was granted.
    pub session_id: String,
    /// Canonical workspace root used to open and hash the script.
    pub canonical_workspace_root: PathBuf,
    /// Lowercase SHA-256 digest of the exact approved script.
    pub script_sha256: String,
    /// Canonical digest of the script, argv, cwd, environment, deadline, and cap.
    pub invocation_sha256: String,
    /// Unique upstream call identifier.
    pub call_id: String,
}

impl ExecApprovalRequest {
    /// Construct a bound approval request.
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        canonical_workspace_root: impl Into<PathBuf>,
        script_sha256: impl Into<String>,
        invocation_sha256: impl Into<String>,
        call_id: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            canonical_workspace_root: canonical_workspace_root.into(),
            script_sha256: script_sha256.into(),
            invocation_sha256: invocation_sha256.into(),
            call_id: call_id.into(),
        }
    }
}

/// Proof that one bound request was issued and has not yet been consumed.
#[derive(Debug)]
pub struct ExecApprovalGrant {
    request: ExecApprovalRequest,
    script: Option<Arc<ResolvedExecScript>>,
    cwd_identity: Option<(u64, u64)>,
    store: ExecGrantStore,
    revoke_on_drop: bool,
}

impl ExecApprovalGrant {
    /// Return the invocation identity carried by this grant.
    #[must_use]
    pub const fn request(&self) -> &ExecApprovalRequest {
        &self.request
    }

    /// Return the immutable approved script snapshot when this is an exec grant.
    #[must_use]
    pub fn script(&self) -> Option<&ResolvedExecScript> {
        self.script.as_deref()
    }

    /// Return the approved working-directory device and inode identity.
    #[must_use]
    pub const fn cwd_identity(&self) -> Option<(u64, u64)> {
        self.cwd_identity
    }
}

impl Drop for ExecApprovalGrant {
    fn drop(&mut self) {
        if self.revoke_on_drop {
            // Best effort: drop cannot propagate, and a refused close means
            // the closed set is saturated, which already fails every new
            // issuance fail-closed.
            let _ = self.store.revoke(&self.request);
        }
    }
}

#[derive(Debug, Clone)]
struct GrantEntry {
    issued_at: Instant,
    script: Option<Arc<ResolvedExecScript>>,
    cwd_identity: Option<(u64, u64)>,
}

type CallIdentityKey = (String, PathBuf, String);

fn call_identity_key(request: &ExecApprovalRequest) -> CallIdentityKey {
    (
        request.session_id.clone(),
        request.canonical_workspace_root.clone(),
        request.call_id.clone(),
    )
}

#[derive(Debug)]
struct GrantStoreInner {
    grants: BTreeMap<ExecApprovalRequest, GrantEntry>,
    closed: BTreeMap<CallIdentityKey, Instant>,
    ttl: Duration,
}

impl Default for GrantStoreInner {
    fn default() -> Self {
        Self {
            grants: BTreeMap::new(),
            closed: BTreeMap::new(),
            ttl: DEFAULT_GRANT_TTL,
        }
    }
}

/// Thread-safe store with expiry, capacity bounds, and atomic single-use consume.
#[derive(Debug, Clone, Default)]
pub struct ExecGrantStore {
    inner: Arc<Mutex<GrantStoreInner>>,
}

impl ExecGrantStore {
    /// Issue one grant for a validated, canonical invocation identity.
    pub fn issue(&self, request: ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        self.issue_inner(request, None, None)
    }

    fn issue_with_script(
        &self,
        request: ExecApprovalRequest,
        script: Arc<ResolvedExecScript>,
    ) -> HermesResult<ExecApprovalGrant> {
        self.issue_with_script_identity(request, script, None)
    }

    fn issue_with_script_identity(
        &self,
        request: ExecApprovalRequest,
        script: Arc<ResolvedExecScript>,
        cwd_identity: Option<(u64, u64)>,
    ) -> HermesResult<ExecApprovalGrant> {
        if request.script_sha256 != script.sha256() {
            return Err(HermesError::Security(
                "approved script snapshot does not match the grant digest".to_owned(),
            ));
        }
        self.issue_inner(request, Some(script), cwd_identity)
    }

    fn issue_inner(
        &self,
        request: ExecApprovalRequest,
        script: Option<Arc<ResolvedExecScript>>,
        cwd_identity: Option<(u64, u64)>,
    ) -> HermesResult<ExecApprovalGrant> {
        validate_approval_request(&request)?;
        let call_identity = call_identity_key(&request);
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        if inner.closed.contains_key(&call_identity)
            || inner
                .grants
                .keys()
                .any(|existing| call_identity_key(existing) == call_identity)
        {
            return Err(HermesError::Conflict(
                "the approval call identity is already issued or closed".to_owned(),
            ));
        }
        if inner.grants.len() >= MAX_OUTSTANDING_GRANTS {
            return Err(HermesError::Conflict(format!(
                "execution approval grant limit of {MAX_OUTSTANDING_GRANTS} has been reached"
            )));
        }
        // Reserve the eventual closing tombstone before admitting the grant:
        // issuance fails closed once `closed + grants` reaches the tombstone
        // bound, so revoke, consume, and drop can always record the closed
        // identity and the call can never be re-issued with a different
        // invocation digest after its grant is gone.
        if inner.closed.len().saturating_add(inner.grants.len()) >= MAX_CLOSED_TOMBSTONES {
            return Err(HermesError::Conflict(format!(
                "closed execution approval tombstone limit of {MAX_CLOSED_TOMBSTONES} has been reached"
            )));
        }
        let grant_script = script.clone();
        inner.grants.insert(
            request.clone(),
            GrantEntry {
                issued_at: now,
                script,
                cwd_identity,
            },
        );
        Ok(ExecApprovalGrant {
            request,
            script: grant_script,
            cwd_identity,
            store: self.clone(),
            revoke_on_drop: true,
        })
    }

    /// Atomically consume the grant matching every bound field.
    ///
    /// A missing, expired, mismatched, or previously consumed grant is denied,
    /// and a consumed invocation is recorded as closed so it can never be
    /// re-issued or consumed again.
    pub fn consume(&self, request: &ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        let entry = inner.grants.get(request).cloned().ok_or_else(|| {
            HermesError::Security("no unconsumed approval grant matches this invocation".to_owned())
        })?;
        record_closed(&mut inner, request, now)?;
        Ok(ExecApprovalGrant {
            request: request.clone(),
            script: entry.script,
            cwd_identity: entry.cwd_identity,
            store: self.clone(),
            revoke_on_drop: false,
        })
    }

    /// Consume the unique script grant bound to authoritative call identifiers.
    ///
    /// The grant is consumed only when its bound `invocation_sha256` matches
    /// the digest of the invocation actually being executed, so a caller can
    /// never burn a grant belonging to a different approved argument set, and
    /// the consumed invocation is recorded as closed so a closed grant cannot
    /// be re-issued and reused after its single consumption.
    pub fn consume_script(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
        invocation_sha256: &str,
    ) -> HermesResult<ExecApprovalGrant> {
        self.consume_script_inner(
            session_id,
            canonical_workspace_root,
            call_id,
            invocation_sha256,
        )
    }

    fn consume_script_inner(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
        invocation_sha256: &str,
    ) -> HermesResult<ExecApprovalGrant> {
        validate_script_identifiers(session_id, canonical_workspace_root, call_id)?;
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        let request = find_script_request(&inner, session_id, canonical_workspace_root, call_id)?;
        if request.invocation_sha256 != invocation_sha256 {
            return Err(HermesError::Security(
                "browser_exec invocation does not match its approved argument digest".to_owned(),
            ));
        }
        let entry = inner.grants.get(&request).cloned().ok_or_else(|| {
            HermesError::Security("approved script grant disappeared before use".to_owned())
        })?;
        record_closed(&mut inner, &request, now)?;
        if entry.script.is_none() {
            return Err(HermesError::Security(
                "approval grant has no approved script snapshot".to_owned(),
            ));
        }
        Ok(ExecApprovalGrant {
            request,
            script: entry.script,
            cwd_identity: entry.cwd_identity,
            store: self.clone(),
            revoke_on_drop: false,
        })
    }

    fn peek_script_request(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
    ) -> HermesResult<ExecApprovalRequest> {
        validate_script_identifiers(session_id, canonical_workspace_root, call_id)?;
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        find_script_request(&inner, session_id, canonical_workspace_root, call_id)
    }

    /// Revoke an outstanding grant, closing its call identity against
    /// re-issue.
    ///
    /// The close fails closed with [`HermesError::Conflict`] when the identity
    /// has no outstanding grant and the closed set is at capacity, so a storm
    /// of revocations for never-issued requests can never evict an unexpired
    /// tombstone. While the set is saturated every new issuance fails as
    /// well, so a refused tombstone still cannot reopen a replay window.
    fn revoke(&self, request: &ExecApprovalRequest) -> HermesResult<()> {
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        record_closed(&mut inner, request, now)
    }

    fn lock(&self) -> HermesResult<MutexGuard<'_, GrantStoreInner>> {
        self.inner.lock().map_err(|_| {
            HermesError::Security("execution approval store is unavailable".to_owned())
        })
    }
}

fn validate_script_identifiers(
    session_id: &str,
    canonical_workspace_root: &Path,
    call_id: &str,
) -> HermesResult<()> {
    if session_id.trim().is_empty() || call_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "approval session and call identifiers must not be empty".to_owned(),
        ));
    }
    if Some(canonical_workspace_root)
        != std::fs::canonicalize(canonical_workspace_root)
            .ok()
            .as_deref()
    {
        return Err(HermesError::Security(
            "approval workspace root is not canonical".to_owned(),
        ));
    }
    Ok(())
}

fn find_script_request(
    inner: &GrantStoreInner,
    session_id: &str,
    canonical_workspace_root: &Path,
    call_id: &str,
) -> HermesResult<ExecApprovalRequest> {
    let matches: Vec<_> = inner
        .grants
        .keys()
        .filter(|request| {
            request.session_id == session_id
                && request.canonical_workspace_root == canonical_workspace_root
                && request.call_id == call_id
        })
        .cloned()
        .collect();
    let [request] = matches.as_slice() else {
        return Err(HermesError::Security(
            "no unique unconsumed script grant matches this call".to_owned(),
        ));
    };
    Ok(request.clone())
}

/// Canonical workspace root used as the exec-approval grant identity.
///
/// [`ExecApprovalRequest`] requires the exact `std::fs::canonicalize` result, so
/// the pinned policy root is canonicalized again here: on Windows the policy
/// stores the plain drive form (`C:\...`) while grant identities and every
/// external caller use the raw canonical spelling (`\\?\C:\...`), and both must
/// be byte-identical for a grant to be found again. Canonicalization failure is
/// fail-closed: the uncanonicalized policy root is never used as a grant
/// identity, because it could alias a path an attacker rebound after approval.
fn canonical_workspace_root(ctx: &ToolContext) -> HermesResult<PathBuf> {
    let root = ctx.path_policy.root();
    std::fs::canonicalize(root).map_err(|error| {
        HermesError::Security(format!(
            "browser exec workspace root cannot be canonicalized: {error}"
        ))
    })
}

fn prune_grants(inner: &mut GrantStoreInner, now: Instant) {
    let ttl = inner.ttl;
    inner
        .grants
        .retain(|_, entry| now.saturating_duration_since(entry.issued_at) < ttl);
    // Closed identities block re-issue only inside their bounded replay
    // window; beyond it they are pruned so the tombstone set cannot grow
    // without bound and permanently deny new issuance.
    inner.closed.retain(|_, closed_at| {
        now.saturating_duration_since(*closed_at) < CLOSED_TOMBSTONE_RETENTION
    });
}

/// Record `request` as closed by call identity so a revoked or consumed
/// invocation can never be re-issued with a different invocation digest.
///
/// Every close of a still-outstanding grant (`reserved`) lands unconditionally:
/// a grant is never removed without its closed identity being recorded, and
/// issuance reserved that tombstone slot by failing closed once
/// `closed + grants` reaches the tombstone bound, so a reserved close can
/// never displace another grant's tombstone. A close for an identity with no
/// outstanding grant — a revocation of a request that was never issued
/// through this store — is capacity-checked after pruning genuinely expired
/// tombstones and fails closed once the bound is reached, so it can never
/// evict an unexpired consumed or revoked tombstone and reopen that call
/// identity's replay window.
fn record_closed(
    inner: &mut GrantStoreInner,
    request: &ExecApprovalRequest,
    now: Instant,
) -> HermesResult<()> {
    let identity = call_identity_key(request);
    let reserved = inner.grants.remove(request).is_some();
    if !reserved && !inner.closed.contains_key(&identity) {
        prune_grants(inner, now);
        if inner.closed.len().saturating_add(inner.grants.len()) >= MAX_CLOSED_TOMBSTONES {
            return Err(HermesError::Conflict(format!(
                "closed execution approval tombstone limit of {MAX_CLOSED_TOMBSTONES} has been reached"
            )));
        }
    }
    inner.closed.insert(identity.clone(), now);
    evict_closed_overflow(inner, &identity, now);
    Ok(())
}

/// Restore the hard tombstone bound after a close lands in a set already
/// past its reservation.
///
/// Through the public API this backstop never runs: every unreserved close is
/// capacity-checked before inserting, and every reserved close fits the slot
/// its issuance reserved. It exists only for states that bypass the store's
/// own accounting, and then it evicts expired tombstones first — never the
/// identity just recorded — so a fresh close always lands, memory stays
/// bounded, and unexpired tombstones survive every state the store itself
/// can produce.
fn evict_closed_overflow(inner: &mut GrantStoreInner, keep: &CallIdentityKey, now: Instant) {
    // Evicted tombstones prefer already-expired entries first, then the
    // oldest remaining entry; `keep` is never evicted.
    let expired = |closed_at: &&Instant| {
        now.saturating_duration_since(**closed_at) >= CLOSED_TOMBSTONE_RETENTION
    };
    while inner.closed.len() > MAX_CLOSED_TOMBSTONES {
        let oldest = inner
            .closed
            .iter()
            .filter(|(key, _)| *key != keep)
            .min_by_key(|(_, closed_at)| (!expired(closed_at), **closed_at))
            .map(|(key, _)| (*key).clone());
        match oldest {
            Some(key) => {
                inner.closed.remove(&key);
            }
            None => break,
        }
    }
}

/// Fail-closed approval gate shared by approval producers and script execution.
#[derive(Debug, Clone, Default)]
pub struct ExecApprovalGate {
    store: ExecGrantStore,
}

impl ExecApprovalGate {
    /// Wrap a grant store.
    #[must_use]
    pub const fn new(store: ExecGrantStore) -> Self {
        Self { store }
    }

    /// Return the shared store used by this gate.
    #[must_use]
    pub const fn store(&self) -> &ExecGrantStore {
        &self.store
    }

    /// Issue a grant through this gate's shared store.
    pub fn issue(&self, request: ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        self.store.issue(request)
    }

    fn issue_with_script(
        &self,
        request: ExecApprovalRequest,
        script: Arc<ResolvedExecScript>,
    ) -> HermesResult<ExecApprovalGrant> {
        self.store.issue_with_script(request, script)
    }

    fn issue_with_script_identity(
        &self,
        request: ExecApprovalRequest,
        script: Arc<ResolvedExecScript>,
        cwd_identity: Option<(u64, u64)>,
    ) -> HermesResult<ExecApprovalGrant> {
        self.store
            .issue_with_script_identity(request, script, cwd_identity)
    }

    /// Consume a grant immediately, denying when no exact match exists.
    pub fn consume(&self, request: &ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        self.store.consume(request)
    }

    /// Consume a script grant using authoritative invocation identifiers.
    ///
    /// The bound `invocation_sha256` is verified inside
    /// [`ExecGrantStore::consume_script`]; a mismatched invocation is rejected
    /// without removing or closing the outstanding grant.
    pub fn consume_script(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
        invocation_sha256: &str,
    ) -> HermesResult<ExecApprovalGrant> {
        self.store.consume_script(
            session_id,
            canonical_workspace_root,
            call_id,
            invocation_sha256,
        )
    }

    fn peek_script_request(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
    ) -> HermesResult<ExecApprovalRequest> {
        self.store
            .peek_script_request(session_id, canonical_workspace_root, call_id)
    }

    /// Await an approval result and consume its grant exactly once.
    ///
    /// Deadline expiry, cancellation, source errors, mismatches, missing grants,
    /// and destruction of this future all close the invocation to late issuance.
    pub async fn wait_and_consume<F>(
        &self,
        request: &ExecApprovalRequest,
        approval: F,
        wait: Duration,
        cancel: &watch::Receiver<bool>,
    ) -> HermesResult<ExecApprovalGrant>
    where
        F: Future<Output = HermesResult<ExecApprovalGrant>>,
    {
        let request = request.clone();
        let mut wait_guard = ApprovalWaitGuard::new(self.store.clone(), request.clone());
        let mut cancel = cancel.clone();
        let operation = async {
            if *cancel.borrow() {
                return Err(HermesError::Cancelled(
                    "execution approval was cancelled".to_owned(),
                ));
            }
            tokio::select! {
                biased;
                changed = cancel.changed() => {
                    let detail = if changed.is_ok() {
                        "execution approval was cancelled"
                    } else {
                        "execution approval cancellation channel closed"
                    };
                    Err(HermesError::Cancelled(detail.to_owned()))
                }
                result = approval => {
                    let grant = result?;
                    if grant.request() != &request {
                        return Err(HermesError::Security(
                            "approval grant does not match the requested invocation".to_owned(),
                        ));
                    }
                    self.store.consume(&request)
                }
            }
        };
        match tokio::time::timeout(wait, operation).await {
            Ok(Ok(grant)) => {
                wait_guard.disarm();
                Ok(grant)
            }
            Ok(Err(error)) => {
                // The primary error is preserved; a refused close means the
                // closed set is saturated, which already fails every new
                // issuance fail-closed.
                let _ = self.store.revoke(&request);
                Err(error)
            }
            Err(_) => {
                let _ = self.store.revoke(&request);
                Err(HermesError::Timeout(
                    "execution approval wait exceeded its deadline".to_owned(),
                ))
            }
        }
    }
}

struct ApprovalWaitGuard {
    store: ExecGrantStore,
    request: ExecApprovalRequest,
    armed: bool,
}

impl ApprovalWaitGuard {
    const fn new(store: ExecGrantStore, request: ExecApprovalRequest) -> Self {
        Self {
            store,
            request,
            armed: true,
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ApprovalWaitGuard {
    fn drop(&mut self) {
        if self.armed {
            // Best effort: drop cannot propagate, and a refused close means
            // the closed set is saturated, which already fails every new
            // issuance fail-closed.
            let _ = self.store.revoke(&self.request);
        }
    }
}

fn validate_approval_request(request: &ExecApprovalRequest) -> HermesResult<()> {
    if request.session_id.trim().is_empty() || request.call_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "approval session and call identifiers must not be empty".to_owned(),
        ));
    }
    if !is_sha256_digest(&request.script_sha256) {
        return Err(HermesError::Validation(
            "approval script digest must be 64 lowercase hexadecimal characters".to_owned(),
        ));
    }
    if !is_sha256_digest(&request.invocation_sha256) {
        return Err(HermesError::Validation(
            "approval invocation digest must be 64 lowercase hexadecimal characters".to_owned(),
        ));
    }
    if !request.canonical_workspace_root.is_absolute() {
        return Err(HermesError::Validation(
            "approval workspace root must be absolute".to_owned(),
        ));
    }
    let canonical = std::fs::canonicalize(&request.canonical_workspace_root).map_err(|error| {
        HermesError::Security(format!(
            "approval workspace root cannot be canonicalized: {error}"
        ))
    })?;
    if canonical != request.canonical_workspace_root {
        return Err(HermesError::Security(
            "approval workspace root is not canonical".to_owned(),
        ));
    }
    Ok(())
}

fn is_sha256_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

struct PreparedExecInvocation {
    working_dir: PinnedWorkingDir,
    cwd: PathBuf,
    cwd_identity: Option<(u64, u64)>,
    script_args: Vec<String>,
    environment: Vec<(OsString, OsString)>,
    timeout_secs: u64,
    max_output_bytes: usize,
    invocation_sha256: String,
}

fn prepare_exec_invocation(
    args: &Value,
    ctx: &ToolContext,
    script_sha256: &str,
) -> HermesResult<PreparedExecInvocation> {
    let cwd = optional_exec_string(args, "cwd")?.unwrap_or(".");
    let working_dir = pin_working_dir(&ctx.path_policy, Path::new(cwd))?;
    let _command_path = working_dir.command_path()?;
    #[cfg(target_os = "linux")]
    let cwd_identity = Some(working_dir.identity()?);
    #[cfg(not(target_os = "linux"))]
    let cwd_identity = None;
    let cwd = working_dir.path().to_path_buf();
    let script_args = exec_script_args(args)?;
    let environment = exec_environment(args)?;
    let timeout_secs = exec_timeout_secs(args)?;
    let max_output_bytes = exec_output_cap(args)?;
    let invocation_sha256 = canonical_invocation_sha256(
        script_sha256,
        &script_args,
        &cwd,
        &environment,
        timeout_secs,
        max_output_bytes,
    );
    Ok(PreparedExecInvocation {
        working_dir,
        cwd,
        cwd_identity,
        script_args,
        environment,
        timeout_secs,
        max_output_bytes,
        invocation_sha256,
    })
}

fn hash_invocation_field(hasher: &mut Sha256, bytes: &[u8]) {
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(byte_len.to_be_bytes());
    hasher.update(bytes);
}

fn canonical_invocation_sha256(
    script_sha256: &str,
    script_args: &[String],
    canonical_cwd: &Path,
    sorted_environment: &[(OsString, OsString)],
    timeout_secs: u64,
    max_output_bytes: usize,
) -> String {
    let mut hasher = Sha256::new();
    hash_invocation_field(&mut hasher, b"hermes-browser-exec-invocation-v1");
    hash_invocation_field(&mut hasher, script_sha256.as_bytes());
    let argument_count = u64::try_from(script_args.len()).unwrap_or(u64::MAX);
    hasher.update(argument_count.to_be_bytes());
    for argument in script_args {
        hash_invocation_field(&mut hasher, argument.as_bytes());
    }
    hash_invocation_field(&mut hasher, canonical_cwd.as_os_str().as_encoded_bytes());
    let environment_count = u64::try_from(sorted_environment.len()).unwrap_or(u64::MAX);
    hasher.update(environment_count.to_be_bytes());
    for (key, value) in sorted_environment {
        hash_invocation_field(&mut hasher, key.as_encoded_bytes());
        hash_invocation_field(&mut hasher, value.as_encoded_bytes());
    }
    hasher.update(timeout_secs.to_be_bytes());
    let output_cap = u64::try_from(max_output_bytes).unwrap_or(u64::MAX);
    hasher.update(output_cap.to_be_bytes());
    hex::encode(hasher.finalize())
}

/// One direct argv invocation with a clean environment and bounded pipes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptInvocation {
    /// Executable followed by literal arguments; no command string is interpreted.
    pub argv: Vec<OsString>,
    /// Validated working directory retained across process creation.
    pub cwd: PathBuf,
    /// Maximum time spent waiting for the direct child.
    pub timeout: Duration,
    /// Complete child environment after [`Command::env_clear`].
    pub env_allowlist: Vec<(OsString, OsString)>,
    /// Combined standard output and standard error retention limit.
    pub max_output_bytes: usize,
    approved_script: Option<MaterializedApprovedScript>,
}

impl ScriptInvocation {
    /// Construct an invocation with default deadline, empty environment, and cap.
    #[must_use]
    pub fn new(argv: Vec<OsString>, cwd: PathBuf) -> Self {
        Self {
            argv,
            cwd,
            timeout: DEFAULT_EXEC_TIMEOUT,
            env_allowlist: Vec::new(),
            max_output_bytes: MAX_EXEC_OUTPUT_BYTES,
            approved_script: None,
        }
    }

    fn with_approved_script(mut self, approved_script: MaterializedApprovedScript) -> Self {
        self.approved_script = Some(approved_script);
        self
    }
}

/// Captured direct-child result with raw output bounded before UTF-8 decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptOutput {
    /// Portable exit code, absent after signal termination or an incomplete reap.
    pub exit_code: Option<i32>,
    /// Retained standard output bytes.
    pub stdout: Vec<u8>,
    /// Retained standard error bytes.
    pub stderr: Vec<u8>,
    /// Whether output was omitted or complete pipe drainage timed out.
    pub truncated: bool,
    /// Whether the execution deadline elapsed.
    pub timed_out: bool,
}

impl ScriptOutput {
    /// Construct a completed output value.
    #[must_use]
    pub const fn completed(exit_code: Option<i32>, stdout: Vec<u8>, stderr: Vec<u8>) -> Self {
        Self {
            exit_code,
            stdout,
            stderr,
            truncated: false,
            timed_out: false,
        }
    }

    /// Enforce a deterministic combined cap, retaining standard output first.
    #[must_use]
    pub fn bounded(mut self, max_output_bytes: usize) -> Self {
        let original_len = self.stdout.len().saturating_add(self.stderr.len());
        if self.stdout.len() > max_output_bytes {
            self.stdout.truncate(max_output_bytes);
            self.stderr.clear();
        } else {
            let remaining = max_output_bytes.saturating_sub(self.stdout.len());
            self.stderr.truncate(remaining);
        }
        self.truncated = self.truncated || original_len > max_output_bytes;
        self
    }
}

/// Object-safe asynchronous script execution boundary.
#[async_trait]
pub trait ScriptRunner: Send + Sync {
    /// Invoke one argv exactly once.
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput>;
}

/// Linux process-group runner with concurrent bounded pipe drains.
///
/// The child starts in a dedicated process group. Normal exit, timeout,
/// cancellation, and spawn errors release all owned resources, with best-effort
/// descendant containment as described at the module level.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokioScriptRunner;

impl TokioScriptRunner {
    /// Construct a process-group-contained runner.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// Serializes every approved spawn window.
///
/// A `#!` script's per-spawn descriptor is opened without `O_CLOEXEC`
/// because the child's interpreter reopens the script through it after
/// `execve`, so any other spawn racing on another thread would inherit that
/// descriptor. [`prepare_approved_spawn`] therefore takes this lock for
/// every spawn — interpreter and direct-exec alike — and holds it from
/// before any descriptor is opened until the spawn completes and the
/// descriptor is dropped, so concurrent `TokioScriptRunner::run` calls on
/// other Tokio threads can never inherit an approved script's descriptor.
/// The module forbids `unsafe`, so the close-on-exec flag cannot be flipped
/// in a `pre_exec`; the narrow lock is the confinement boundary instead.
#[cfg(target_os = "linux")]
static SCRIPT_SPAWN_LOCK: Mutex<()> = Mutex::new(());

/// The serialized spawn window of one approved spawn.
///
/// The window owns the inheritable per-spawn descriptor — `Some` for a `#!`
/// interpreter script, `None` for a direct-exec spawn, which opens no
/// inheritable descriptor — together with the [`SCRIPT_SPAWN_LOCK`] guard
/// held across its whole lifetime; fields drop in declaration order, so
/// dropping the window closes the descriptor before the lock guard releases
/// the serialization window.
#[cfg(target_os = "linux")]
struct ScriptSpawnWindow {
    #[allow(dead_code)]
    descriptor: Option<OwnedFd>,
    _guard: MutexGuard<'static, ()>,
}

/// Serialize one approved spawn, opening its per-spawn descriptor.
///
/// Every spawn — interpreter or direct-exec — acquires
/// [`SCRIPT_SPAWN_LOCK`] before any inheritable descriptor is opened and
/// keeps it across the whole open-descriptor, `command.spawn()`,
/// drop-descriptor window, so a spawn racing on another thread can never
/// inherit an open non-`O_CLOEXEC` descriptor. An interpreter script's argv
/// program is additionally replaced with its per-spawn descriptor path; the
/// returned window carries that descriptor (`None` for direct-exec spawns)
/// and must be dropped as soon as the spawn completes.
#[cfg(target_os = "linux")]
fn prepare_approved_spawn(invocation: &mut ScriptInvocation) -> HermesResult<ScriptSpawnWindow> {
    let guard = SCRIPT_SPAWN_LOCK
        .lock()
        .map_err(|_| HermesError::Tool("approved script spawn lock is unavailable".to_owned()))?;
    let spawned = match invocation.approved_script.as_ref() {
        Some(approved) => approved.spawn_program()?,
        None => None,
    };
    match spawned {
        Some((path, descriptor)) => {
            invocation.argv[0] = path.into_os_string();
            Ok(ScriptSpawnWindow {
                descriptor: Some(descriptor),
                _guard: guard,
            })
        }
        None => Ok(ScriptSpawnWindow {
            descriptor: None,
            _guard: guard,
        }),
    }
}

/// Run `command.spawn()` inside the approved spawn's serialization window,
/// dropping the window — which closes its inheritable descriptor, when
/// present, before the guard releases the serialization lock — and the
/// sealed parent script as soon as the spawn returns. An interpreter
/// script's child holds its own descriptor copy from the moment the spawn
/// completes.
#[cfg(target_os = "linux")]
fn spawn_under_window(
    command: &mut Command,
    spawn_window: ScriptSpawnWindow,
    invocation: &mut ScriptInvocation,
) -> std::io::Result<Child> {
    let spawned = command.spawn();
    drop(spawn_window);
    drop(invocation.approved_script.take());
    spawned
}

#[async_trait]
impl ScriptRunner for TokioScriptRunner {
    async fn run(&self, mut invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        if !cfg!(target_os = "linux") {
            return Err(HermesError::Security(
                "process-group-contained approved execution is supported only on Linux".to_owned(),
            ));
        }
        validate_invocation(&invocation)?;
        #[cfg(target_os = "linux")]
        let spawn_window = prepare_approved_spawn(&mut invocation)?;
        let (program, arguments) = invocation.argv.split_first().ok_or_else(|| {
            HermesError::Validation("script invocation argv must not be empty".to_owned())
        })?;
        let mut command = Command::new(program);
        command
            .args(arguments)
            .current_dir(&invocation.cwd)
            .env_clear()
            .envs(
                invocation
                    .env_allowlist
                    .iter()
                    .map(|(key, value)| (key, value)),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        #[cfg(target_os = "linux")]
        let spawned = spawn_under_window(&mut command, spawn_window, &mut invocation);
        #[cfg(not(target_os = "linux"))]
        let spawned = command.spawn();
        let mut child = spawned.map_err(|error| {
            HermesError::Tool(format!("failed to start approved script: {error}"))
        })?;
        let mut process_group = ProcessGroupGuard::new(child.id());
        let stdout = child.stdout.take().ok_or_else(|| {
            HermesError::Tool("approved script standard output pipe was unavailable".to_owned())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            HermesError::Tool("approved script standard error pipe was unavailable".to_owned())
        })?;
        let capture = Arc::new(AsyncMutex::new(OutputCapture::new(
            invocation.max_output_bytes,
        )));
        let mut stdout_task =
            tokio::spawn(drain_pipe(stdout, PipeKind::Stdout, Arc::clone(&capture)));
        let mut stderr_task =
            tokio::spawn(drain_pipe(stderr, PipeKind::Stderr, Arc::clone(&capture)));
        let mut reader_cleanup = ReaderCleanup::new(&stdout_task, &stderr_task);

        let wait = wait_and_cleanup_group(&mut child, &mut process_group);
        let (status, timed_out) = match tokio::time::timeout(invocation.timeout, wait).await {
            Ok(Ok(status)) => (Some(status), false),
            Ok(Err(error)) => {
                terminate_and_reap(&mut child, &mut process_group).await;
                return Err(error.into());
            }
            Err(_) => {
                let status = terminate_and_reap(&mut child, &mut process_group).await;
                (status, true)
            }
        };

        drain_readers(&mut stdout_task, &mut stderr_task, &capture).await?;
        reader_cleanup.disarm();
        let output = capture.lock().await.finish(status, timed_out);
        Ok(output.bounded(invocation.max_output_bytes))
    }
}

#[derive(Debug)]
struct ProcessGroupGuard {
    pgid: Option<u32>,
}

impl ProcessGroupGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid }
    }

    /// Disarm the guard without signaling the group.
    ///
    /// The leader must still be unreaped when this is called: once the leader
    /// is reaped, its process-group ID may be recycled by an unrelated process
    /// group, so the guard must never signal afterwards.
    const fn disarm(&mut self) {
        self.pgid = None;
    }

    fn kill_group(&mut self) {
        if let Some(pgid) = self.pgid {
            kill_exec_process_group(pgid);
            self.pgid = None;
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_group();
    }
}

#[cfg(unix)]
fn kill_exec_process_group(group_id: u32) {
    use rustix::process::{Pid, Signal, kill_process_group};

    if group_id <= 1 {
        return;
    }
    let Some(pid) = i32::try_from(group_id).ok().and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pid, Signal::KILL)
        && error != rustix::io::Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal approved script process group");
    }
}

#[cfg(not(unix))]
fn kill_exec_process_group(_group_id: u32) {}

/// Wait for the direct child while keeping it unreaped, signal surviving group
/// members while the leader still pins the process-group ID, then reap.
///
/// Invariant: the guard is disarmed before the leader is reaped on every
/// path, so a reaped process-group ID (which the kernel may already have
/// recycled onto an unrelated process group) is never signaled afterwards.
/// On the unreaped-exit path the group is killed (which disarms the guard)
/// before the reap. On the direct-wait fallback, when `waitid(WNOWAIT)`
/// cannot observe the exit, the guard is disarmed without signaling before
/// `child.wait()` reaps: containment degrades rather than racing a kill
/// against group-ID recycling.
#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    )),
))]
async fn wait_and_cleanup_group(
    child: &mut Child,
    process_group: &mut ProcessGroupGuard,
) -> std::io::Result<ExitStatus> {
    use rustix::process::Pid;

    let pgid = process_group.pgid;
    let target = child
        .id()
        .filter(|&id| pgid == Some(id) && id > 1)
        .and_then(|id| {
            i32::try_from(id)
                .ok()
                .and_then(Pid::from_raw)
                .map(|pid| (id, pid))
        });
    if let Some((raw_pid, pid)) = target
        && wait_for_exit_unreaped(pid).await
    {
        kill_exec_process_group(raw_pid);
        process_group.kill_group();
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
    }
    // Direct-wait fallback: the leader is about to be reaped unseen, so the
    // guard must be disarmed first (see the invariant above).
    process_group.disarm();
    child.wait().await
}

#[cfg(not(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    )),
)))]
async fn wait_and_cleanup_group(
    child: &mut Child,
    process_group: &mut ProcessGroupGuard,
) -> std::io::Result<ExitStatus> {
    // Group signaling is unavailable here anyway; disarming keeps the
    // never-signal-after-reap invariant uniform across platforms.
    process_group.disarm();
    child.wait().await
}

#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
))]
async fn wait_for_exit_unreaped(pid: rustix::process::Pid) -> bool {
    use rustix::io::Errno;
    use rustix::process::{WaitId, WaitIdOptions, waitid};
    use tokio::signal::unix::{SignalKind, signal};

    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG;
    let Ok(mut sigchld) = signal(SignalKind::child()) else {
        loop {
            match waitid(WaitId::Pid(pid), options) {
                Ok(status) => return status.is_some(),
                Err(Errno::INTR) => {}
                Err(_) => return false,
            }
        }
    };
    loop {
        match waitid(WaitId::Pid(pid), options) {
            Ok(Some(_)) => return true,
            Ok(None) => {
                if sigchld.recv().await.is_none() {
                    return false;
                }
            }
            Err(Errno::INTR) => {}
            Err(error) => {
                tracing::debug!(%error, "waitid(WNOWAIT) unavailable; falling back to direct wait");
                return false;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum PipeKind {
    Stdout,
    Stderr,
}

fn validate_invocation(invocation: &ScriptInvocation) -> HermesResult<()> {
    let Some(program) = invocation.argv.first() else {
        return Err(HermesError::Validation(
            "script invocation argv must not be empty".to_owned(),
        ));
    };
    if program.is_empty() || invocation.argv.len() > 1024 {
        return Err(HermesError::Validation(
            "script invocation has an empty program or too many arguments".to_owned(),
        ));
    }
    let argument_bytes = invocation.argv.iter().try_fold(0_usize, |total, argument| {
        let total = total.saturating_add(argument.len());
        (total <= MAX_EXEC_ARGUMENT_BYTES).then_some(total)
    });
    if argument_bytes.is_none() {
        return Err(HermesError::Validation(format!(
            "script argv exceeds {MAX_EXEC_ARGUMENT_BYTES} bytes"
        )));
    }
    if !invocation.cwd.is_absolute() {
        return Err(HermesError::Validation(
            "script working directory must be absolute".to_owned(),
        ));
    }
    if invocation.timeout.is_zero() || invocation.timeout > MAX_EXEC_TIMEOUT {
        return Err(HermesError::Validation(format!(
            "script timeout must be nonzero and at most {} seconds",
            MAX_EXEC_TIMEOUT.as_secs()
        )));
    }
    if invocation.max_output_bytes == 0 || invocation.max_output_bytes > MAX_EXEC_OUTPUT_BYTES {
        return Err(HermesError::Validation(format!(
            "script output cap must be between 1 and {MAX_EXEC_OUTPUT_BYTES} bytes"
        )));
    }
    if invocation.env_allowlist.len() > MAX_EXEC_ENVIRONMENT_ENTRIES {
        return Err(HermesError::Validation(format!(
            "script environment exceeds {MAX_EXEC_ENVIRONMENT_ENTRIES} entries"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut environment_bytes = 0_usize;
    for (key, value) in &invocation.env_allowlist {
        let key_text = key.to_str().ok_or_else(|| {
            HermesError::Validation("script environment keys must be UTF-8".to_owned())
        })?;
        let value_text = value.to_str().ok_or_else(|| {
            HermesError::Validation("script environment values must be UTF-8".to_owned())
        })?;
        if key_text.len() > MAX_EXEC_ENV_KEY_BYTES || value_text.len() > MAX_EXEC_ENV_VALUE_BYTES {
            return Err(HermesError::Validation(format!(
                "script environment entries are limited to {MAX_EXEC_ENV_KEY_BYTES} key bytes and {MAX_EXEC_ENV_VALUE_BYTES} value bytes"
            )));
        }
        environment_bytes = environment_bytes
            .saturating_add(key_text.len())
            .saturating_add(value_text.len());
        if environment_bytes > MAX_EXEC_ENV_BYTES {
            return Err(HermesError::Validation(format!(
                "script environment exceeds {MAX_EXEC_ENV_BYTES} total bytes"
            )));
        }
        validate_env_entry(key_text, value_text).map_err(HermesError::Security)?;
        if is_dangerous_env_key(key_text) {
            return Err(HermesError::Security(format!(
                "script environment variable '{key_text}' is forbidden"
            )));
        }
        if !seen.insert(key) {
            return Err(HermesError::Validation(format!(
                "script environment variable '{key_text}' is duplicated"
            )));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct OutputCapture {
    limit: usize,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    truncated: bool,
}

impl OutputCapture {
    const fn new(limit: usize) -> Self {
        Self {
            limit,
            stdout: Vec::new(),
            stderr: Vec::new(),
            truncated: false,
        }
    }

    fn push(&mut self, kind: PipeKind, bytes: &[u8]) -> bool {
        let buffer = match kind {
            PipeKind::Stdout => &mut self.stdout,
            PipeKind::Stderr => &mut self.stderr,
        };
        let remaining = self.limit.saturating_sub(buffer.len());
        let count = remaining.min(bytes.len());
        buffer.extend_from_slice(&bytes[..count]);
        if count != bytes.len() {
            self.truncated = true;
        }
        buffer.len() < self.limit
    }

    fn finish(&mut self, status: Option<ExitStatus>, timed_out: bool) -> ScriptOutput {
        ScriptOutput {
            exit_code: status.and_then(|status| status.code()),
            stdout: std::mem::take(&mut self.stdout),
            stderr: std::mem::take(&mut self.stderr),
            truncated: self.truncated,
            timed_out,
        }
    }
}

async fn drain_pipe<R>(
    mut pipe: R,
    kind: PipeKind,
    capture: Arc<AsyncMutex<OutputCapture>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin,
{
    let mut chunk = [0_u8; PIPE_CHUNK_BYTES];
    let mut saturated = false;
    let mut skipped = false;
    loop {
        let count = pipe.read(&mut chunk).await?;
        if count == 0 {
            if skipped {
                capture.lock().await.truncated = true;
            }
            return Ok(());
        }
        if saturated {
            skipped = true;
        } else {
            saturated = !capture.lock().await.push(kind, &chunk[..count]);
        }
    }
}

struct ReaderCleanup {
    abort: [AbortHandle; 2],
    armed: bool,
}

impl ReaderCleanup {
    fn new(
        stdout: &JoinHandle<std::io::Result<()>>,
        stderr: &JoinHandle<std::io::Result<()>>,
    ) -> Self {
        Self {
            abort: [stdout.abort_handle(), stderr.abort_handle()],
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ReaderCleanup {
    fn drop(&mut self) {
        if self.armed {
            for handle in &self.abort {
                handle.abort();
            }
        }
    }
}

async fn terminate_and_reap(
    child: &mut Child,
    process_group: &mut ProcessGroupGuard,
) -> Option<ExitStatus> {
    process_group.kill_group();
    if child.id().is_some() {
        let _ = child.start_kill();
    }
    match tokio::time::timeout(CHILD_REAP_GRACE, child.wait()).await {
        Ok(Ok(status)) => Some(status),
        Ok(Err(_)) | Err(_) => None,
    }
}

async fn drain_readers(
    stdout: &mut JoinHandle<std::io::Result<()>>,
    stderr: &mut JoinHandle<std::io::Result<()>>,
    capture: &AsyncMutex<OutputCapture>,
) -> HermesResult<()> {
    if let Ok((stdout_result, stderr_result)) = tokio::time::timeout(PIPE_DRAIN_GRACE, async {
        tokio::join!(&mut *stdout, &mut *stderr)
    })
    .await
    {
        stdout_result
            .map_err(|error| HermesError::Tool(format!("output reader failed: {error}")))??;
        stderr_result
            .map_err(|error| HermesError::Tool(format!("error reader failed: {error}")))??;
    } else {
        stdout.abort();
        stderr.abort();
        capture.lock().await.truncated = true;
    }
    Ok(())
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    let mut end = 0;
    for (index, character) in text.char_indices() {
        let next = index.saturating_add(character.len_utf8());
        if next > max_bytes {
            break;
        }
        end = next;
    }
    &text[..end]
}

/// Credential-signaling words that force unconditional value redaction in the
/// environment preview, regardless of how short the value is.
const SENSITIVE_ENV_KEY_WORDS: &[&str] = &[
    "SECRET",
    "TOKEN",
    "KEY",
    "PASS",
    "PASSWORD",
    "AUTH",
    "CREDENTIAL",
    "PRIVATE",
    "COOKIE",
    "SESSION",
    "JWT",
    "BEARER",
    "PAT",
    "SIGNING",
    "HMAC",
    "CERT",
];

/// Whether an environment key signals a credential by its uppercase name.
fn is_credential_env_key(key: &str) -> bool {
    let uppercase = key.to_ascii_uppercase();
    SENSITIVE_ENV_KEY_WORDS
        .iter()
        .any(|word| uppercase.contains(word))
}

fn redacted_env_preview(
    environment: &[(OsString, OsString)],
    secrets: &SecretScope,
) -> Vec<String> {
    let mut preview = Vec::new();
    let mut used = 0_usize;
    for (key, value) in environment {
        let remaining = MAX_ENV_PREVIEW_BYTES.saturating_sub(used);
        if remaining == 0 {
            break;
        }
        let key_text = key.to_string_lossy();
        // A credential-signaling key always previews fully redacted, no
        // matter how short its value is: `PASSWORD=abc` is as much a secret as
        // a long token, while the shape-based redactor replaces only longer
        // assignment values. Every other value still passes through the
        // redactor so embedded credential patterns under benign key names
        // are caught as well.
        let line = if is_credential_env_key(&key_text) {
            format!("{key_text}=[REDACTED]")
        } else {
            let line = format!("{}={}", key_text, value.to_string_lossy());
            Redactor::redact_text(&line, Some(secrets))
        };
        let line = truncate_utf8_bytes(&line, remaining).to_owned();
        used = used.saturating_add(line.len());
        preview.push(line);
    }
    preview
}

/// Approval-gated browser script tool.
pub struct BrowserExecTool {
    runner: Arc<dyn ScriptRunner>,
    approvals: Arc<ExecApprovalGate>,
}

impl BrowserExecTool {
    /// Construct the tool with explicit execution and approval boundaries.
    #[must_use]
    pub fn new(runner: Arc<dyn ScriptRunner>, approvals: impl Into<Arc<ExecApprovalGate>>) -> Self {
        Self {
            runner,
            approvals: approvals.into(),
        }
    }

    /// Construct the tool with the process-group-contained Tokio runner.
    #[must_use]
    pub fn with_tokio_runner(approvals: impl Into<Arc<ExecApprovalGate>>) -> Self {
        Self::new(Arc::new(TokioScriptRunner::new()), approvals)
    }

    /// Return the shared approval gate used to issue bound grants.
    #[must_use]
    pub const fn approvals(&self) -> &Arc<ExecApprovalGate> {
        &self.approvals
    }
}

struct BrowserExecApproval {
    approvals: Arc<ExecApprovalGate>,
    request: ExecApprovalRequest,
    script: Arc<ResolvedExecScript>,
    cwd_identity: Option<(u64, u64)>,
    issued: Mutex<Option<ExecApprovalGrant>>,
}

impl ApprovalGrantHandle for BrowserExecApproval {
    fn issue(&self) -> HermesResult<()> {
        let mut issued = self.issued.lock().map_err(|_| {
            HermesError::Security("prepared execution approval is unavailable".to_owned())
        })?;
        if issued.is_some() {
            return Err(HermesError::Conflict(
                "the prepared execution grant was already issued".to_owned(),
            ));
        }
        let grant = if let Some(cwd_identity) = self.cwd_identity {
            self.approvals.issue_with_script_identity(
                self.request.clone(),
                Arc::clone(&self.script),
                Some(cwd_identity),
            )?
        } else {
            self.approvals
                .issue_with_script(self.request.clone(), Arc::clone(&self.script))?
        };
        *issued = Some(grant);
        Ok(())
    }
}

#[allow(clippy::unnecessary_literal_bound)]
#[async_trait]
impl Tool for BrowserExecTool {
    fn name(&self) -> &str {
        "browser_exec"
    }

    fn description(&self) -> &str {
        "Rust direct-script harness: run one approved workspace `script` (not Python `code=...`) with bounded output and no shell interpretation."
    }

    fn toolset(&self) -> &str {
        "browser"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Workspace-confined executable script."
                },
                "script_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 1023,
                    "description": "Literal argv entries following the script."
                },
                "cwd": {"type": "string", "description": "Workspace-confined working directory."},
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_EXEC_TIMEOUT.as_secs(),
                    "default": DEFAULT_EXEC_TIMEOUT.as_secs()
                },
                "env": {
                    "type": "object",
                    "propertyNames": {"type": "string", "maxLength": MAX_EXEC_ENV_KEY_BYTES},
                    "additionalProperties": {
                        "type": "string",
                        "maxLength": MAX_EXEC_ENV_VALUE_BYTES
                    },
                    "maxProperties": MAX_EXEC_ENVIRONMENT_ENTRIES,
                    "description": "Complete explicit child environment after clearing inherited values."
                },
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_EXEC_OUTPUT_BYTES,
                    "default": MAX_EXEC_OUTPUT_BYTES
                }
            },
            "required": ["script"],
            "additionalProperties": false
        })
    }

    fn prepare_approval(
        &self,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        validate_exec_args(args)?;
        let call_id = authoritative_call_id(ctx)?;
        let script_path = required_exec_string(args, "script")?;
        let script = Arc::new(resolve_and_read_script(
            &ctx.path_policy,
            Path::new(script_path),
        )?);
        let prepared_invocation = prepare_exec_invocation(args, ctx, script.sha256())?;
        let env_keys: Vec<_> = prepared_invocation
            .environment
            .iter()
            .map(|(key, _)| key.to_string_lossy().into_owned())
            .collect();
        let env_preview = redacted_env_preview(&prepared_invocation.environment, &ctx.secrets);
        let request = ExecApprovalRequest::new(
            ctx.session_id.as_str(),
            canonical_workspace_root(ctx)?,
            script.sha256(),
            &prepared_invocation.invocation_sha256,
            call_id,
        );
        let summary_fields = Map::from_iter([
            ("call_id".to_owned(), json!(call_id)),
            ("script_path".to_owned(), json!(script.path())),
            ("script_sha256".to_owned(), json!(script.sha256())),
            ("script_size_bytes".to_owned(), json!(script.size_bytes())),
            ("cwd".to_owned(), json!(prepared_invocation.cwd)),
            (
                "script_args".to_owned(),
                json!(prepared_invocation.script_args),
            ),
            ("env_keys".to_owned(), json!(env_keys)),
            ("env_preview".to_owned(), json!(env_preview)),
            (
                "timeout_secs".to_owned(),
                json!(prepared_invocation.timeout_secs),
            ),
            (
                "max_output_bytes".to_owned(),
                json!(prepared_invocation.max_output_bytes),
            ),
            (
                "invocation_sha256".to_owned(),
                json!(prepared_invocation.invocation_sha256),
            ),
        ]);
        Ok(Some(PreparedApproval {
            summary_fields,
            grant: Box::new(BrowserExecApproval {
                approvals: Arc::clone(&self.approvals),
                request,
                script,
                cwd_identity: prepared_invocation.cwd_identity,
                issued: Mutex::new(None),
            }),
        }))
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        validate_exec_args(&args)?;
        let call_id = authoritative_call_id(ctx)?;
        let workspace_root = canonical_workspace_root(ctx)?;
        let approved_request = self.approvals.peek_script_request(
            ctx.session_id.as_str(),
            &workspace_root,
            call_id,
        )?;
        let prepared_invocation =
            prepare_exec_invocation(&args, ctx, &approved_request.script_sha256)?;
        let grant = self.approvals.consume_script(
            ctx.session_id.as_str(),
            &workspace_root,
            call_id,
            &prepared_invocation.invocation_sha256,
        )?;
        let script = grant.script().ok_or_else(|| {
            HermesError::Security("approved execution grant has no script snapshot".to_owned())
        })?;
        let script_sha256 = script.sha256().to_owned();
        if hex::encode(Sha256::digest(script.bytes())) != grant.request().script_sha256 {
            return Err(HermesError::Security(
                "approved script snapshot no longer matches the grant".to_owned(),
            ));
        }
        if let Some(approved_cwd) = grant.cwd_identity()
            && prepared_invocation.cwd_identity != Some(approved_cwd)
        {
            return Err(HermesError::Security(
                "approved execution working directory changed before execution".to_owned(),
            ));
        }
        let materialized = materialize_approved_script(script)?;
        let command_cwd = prepared_invocation.working_dir.command_path()?;
        if !command_cwd.starts_with("/proc/self/fd") {
            return Err(HermesError::Security(
                "approved execution working directory is not descriptor-pinned".to_owned(),
            ));
        }
        let mut command = Vec::with_capacity(1 + prepared_invocation.script_args.len());
        command.push(materialized.path().as_os_str().to_owned());
        command.extend(
            prepared_invocation
                .script_args
                .into_iter()
                .map(OsString::from),
        );
        let mut invocation = ScriptInvocation::new(command, command_cwd);
        invocation.timeout = Duration::from_secs(prepared_invocation.timeout_secs);
        invocation.max_output_bytes = prepared_invocation.max_output_bytes;
        invocation.env_allowlist = prepared_invocation.environment;
        invocation = invocation.with_approved_script(materialized);
        let output_cap = invocation.max_output_bytes;
        let output = self.runner.run(invocation).await?.bounded(output_cap);

        let metadata = VaultPreviewRedactor::new().redact_json_with_scope(
            &json!({
                "call_id": call_id,
                "script_sha256": script_sha256,
                "exit_code": output.exit_code,
                "stdout": String::from_utf8_lossy(&output.stdout),
                "stderr": String::from_utf8_lossy(&output.stderr),
                "stdout_bytes": output.stdout.len(),
                "stderr_bytes": output.stderr.len(),
                "combined_output_bytes": output.stdout.len().saturating_add(output.stderr.len()),
                "truncated": output.truncated,
                "timed_out": output.timed_out,
            }),
            &ctx.secrets,
        );
        let is_error = output.timed_out || output.exit_code != Some(0);
        Ok(ToolResult {
            output: metadata.to_string(),
            is_error,
            metadata,
        })
    }
}

fn authoritative_call_id(ctx: &ToolContext) -> HermesResult<&str> {
    ctx.call_id
        .as_deref()
        .filter(|call_id| !call_id.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Security(
                "browser_exec requires a nonblank authoritative upstream call ID".to_owned(),
            )
        })
}

fn validate_exec_args(args: &Value) -> HermesResult<()> {
    const ALLOWED: &[&str] = &[
        "script",
        "script_args",
        "cwd",
        "timeout_secs",
        "env",
        "max_output_bytes",
    ];
    let fields = exec_object(args)?;
    if fields.contains_key("code") {
        return Err(HermesError::Validation(
            "unknown browser_exec argument 'code' (Rust harness accepts 'script' paths, not inline Python code)".to_owned(),
        ));
    }
    if let Some(field) = fields
        .keys()
        .find(|field| !ALLOWED.contains(&field.as_str()))
    {
        return Err(HermesError::Validation(format!(
            "unknown browser_exec argument '{field}'"
        )));
    }
    required_exec_string(args, "script")?;
    if fields.contains_key("script_args") {
        exec_script_args(args)?;
    }
    if fields.contains_key("timeout_secs") {
        exec_timeout_secs(args)?;
    }
    if fields.contains_key("max_output_bytes") {
        exec_output_cap(args)?;
    }
    if fields.contains_key("env") {
        exec_environment(args)?;
    }
    if let Some(cwd) = optional_exec_string(args, "cwd")?
        && cwd.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "browser_exec cwd contains a control character".to_owned(),
        ));
    }
    Ok(())
}

fn exec_object(args: &Value) -> HermesResult<&Map<String, Value>> {
    args.as_object().ok_or_else(|| {
        HermesError::Validation("browser_exec arguments must be a JSON object".to_owned())
    })
}

fn required_exec_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Validation(format!("browser_exec '{key}' must be a nonempty string"))
        })
}

fn optional_exec_string<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    match args.get(key) {
        None => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value)),
        Some(_) => Err(HermesError::Validation(format!(
            "browser_exec '{key}' must be a nonempty string"
        ))),
    }
}

fn exec_script_args(args: &Value) -> HermesResult<Vec<String>> {
    let Some(value) = args.get("script_args") else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("browser_exec 'script_args' must be an array".to_owned())
    })?;
    if values.len() > 1023 {
        return Err(HermesError::Validation(
            "browser_exec has too many script arguments".to_owned(),
        ));
    }
    let mut result = Vec::with_capacity(values.len());
    let mut total_bytes = 0_usize;
    for value in values {
        let argument = value.as_str().ok_or_else(|| {
            HermesError::Validation("browser_exec script arguments must all be strings".to_owned())
        })?;
        if argument.contains('\0') {
            return Err(HermesError::Validation(
                "browser_exec script arguments must not contain NUL".to_owned(),
            ));
        }
        total_bytes = total_bytes.saturating_add(argument.len());
        if total_bytes > MAX_EXEC_ARGUMENT_BYTES {
            return Err(HermesError::Validation(format!(
                "browser_exec script arguments exceed {MAX_EXEC_ARGUMENT_BYTES} bytes"
            )));
        }
        result.push(argument.to_owned());
    }
    Ok(result)
}

fn exec_timeout_secs(args: &Value) -> HermesResult<u64> {
    match args.get("timeout_secs") {
        None => Ok(DEFAULT_EXEC_TIMEOUT.as_secs()),
        Some(Value::Number(value)) => {
            let seconds = value
                .as_u64()
                .filter(|seconds| *seconds > 0 && *seconds <= MAX_EXEC_TIMEOUT.as_secs());
            seconds.ok_or_else(|| {
                HermesError::Validation(format!(
                    "browser_exec timeout must be between 1 and {} seconds",
                    MAX_EXEC_TIMEOUT.as_secs()
                ))
            })
        }
        Some(_) => Err(HermesError::Validation(
            "browser_exec timeout must be an integer".to_owned(),
        )),
    }
}

fn exec_output_cap(args: &Value) -> HermesResult<usize> {
    match args.get("max_output_bytes") {
        None => Ok(MAX_EXEC_OUTPUT_BYTES),
        Some(Value::Number(value)) => {
            let cap = value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|cap| *cap > 0 && *cap <= MAX_EXEC_OUTPUT_BYTES);
            cap.ok_or_else(|| {
                HermesError::Validation(format!(
                    "browser_exec output cap must be between 1 and {MAX_EXEC_OUTPUT_BYTES} bytes"
                ))
            })
        }
        Some(_) => Err(HermesError::Validation(
            "browser_exec output cap must be an integer".to_owned(),
        )),
    }
}

fn exec_environment(args: &Value) -> HermesResult<Vec<(OsString, OsString)>> {
    let Some(value) = args.get("env") else {
        return Ok(Vec::new());
    };
    let values = value.as_object().ok_or_else(|| {
        HermesError::Validation("browser_exec 'env' must be an object".to_owned())
    })?;
    if values.len() > MAX_EXEC_ENVIRONMENT_ENTRIES {
        return Err(HermesError::Validation(format!(
            "browser_exec environment exceeds {MAX_EXEC_ENVIRONMENT_ENTRIES} entries"
        )));
    }
    let mut environment = BTreeMap::new();
    for (key, value) in values {
        let value = value.as_str().ok_or_else(|| {
            HermesError::Validation(
                "browser_exec environment values must all be strings".to_owned(),
            )
        })?;
        environment.insert(OsString::from(key), OsString::from(value));
    }
    let mut probe = ScriptInvocation::new(vec![OsString::from("probe")], std::env::temp_dir());
    probe.env_allowlist = environment.into_iter().collect();
    validate_invocation(&probe)?;
    Ok(probe.env_allowlist)
}

/// Deterministic test runner which records invocations and never retries.
#[cfg(test)]
#[derive(Debug)]
pub struct MockScriptRunner {
    result: Mutex<MockScriptResult>,
    calls: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
#[derive(Debug, Clone)]
enum MockScriptResult {
    Output(ScriptOutput),
    Cancelled,
}

#[cfg(test)]
impl MockScriptRunner {
    /// Return a clone of `output`, bounded by each invocation.
    pub fn new(output: ScriptOutput) -> Self {
        Self {
            result: Mutex::new(MockScriptResult::Output(output)),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Return a cancellation error without spawning or retrying.
    pub fn cancelled() -> Self {
        Self {
            result: Mutex::new(MockScriptResult::Cancelled),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Return the number of invocation attempts.
    #[must_use]
    pub fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(test)]
#[async_trait]
impl ScriptRunner for MockScriptRunner {
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        validate_invocation(&invocation)?;
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let result = self.result.lock().map_err(|_| {
            HermesError::Tool("deterministic runner state is unavailable".to_owned())
        })?;
        match result.clone() {
            MockScriptResult::Output(output) => Ok(output.bounded(invocation.max_output_bytes)),
            MockScriptResult::Cancelled => Err(HermesError::Cancelled(
                "deterministic script invocation cancelled".to_owned(),
            )),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn request(root: &Path, call_id: &str) -> ExecApprovalRequest {
        ExecApprovalRequest::new(
            "session",
            std::fs::canonicalize(root).unwrap(),
            "00".repeat(32),
            "11".repeat(32),
            call_id,
        )
    }

    #[test]
    fn mock_output_uses_the_combined_cap_once() {
        let runner = MockScriptRunner::new(ScriptOutput::completed(
            Some(0),
            vec![b'o'; MAX_EXEC_OUTPUT_BYTES],
            vec![b'e'; 128],
        ));
        let directory = tempfile::tempdir().unwrap();
        let invocation = ScriptInvocation::new(
            vec![OsString::from("program")],
            directory.path().to_path_buf(),
        );
        let output = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(runner.run(invocation))
            .unwrap();
        assert_eq!(output.stdout.len(), MAX_EXEC_OUTPUT_BYTES);
        assert_eq!(output.stderr, [] as [u8; 0]);
        assert!(output.truncated);
        assert_eq!(runner.calls(), 1);
    }

    #[test]
    fn output_capture_push_reports_saturation_and_preserves_truncation() {
        let mut capture = OutputCapture::new(8);
        assert!(capture.push(PipeKind::Stdout, b"12345"));
        assert!(!capture.truncated);
        assert!(!capture.push(PipeKind::Stdout, b"678"));
        assert!(!capture.truncated);
        assert_eq!(capture.stdout, b"12345678".to_vec());
        assert!(capture.push(PipeKind::Stderr, b"9"));
        assert!(!capture.truncated);
        assert_eq!(capture.stderr, b"9".to_vec());
        assert!(!capture.push(PipeKind::Stderr, b"2345678"));
        assert!(!capture.truncated);
        assert_eq!(capture.stderr, b"92345678".to_vec());
        assert!(!capture.push(PipeKind::Stdout, b"x"));
        assert!(capture.truncated);

        let mut capture = OutputCapture::new(4);
        assert!(!capture.push(PipeKind::Stdout, b"abcdef"));
        assert!(capture.truncated);
        assert_eq!(capture.stdout, b"abcd".to_vec());
    }

    #[test]
    fn grant_drop_revokes_and_ttl_expires() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let dropped = request(directory.path(), "dropped");
        let grant = store.issue(dropped.clone()).unwrap();
        drop(grant);
        assert!(store.consume(&dropped).is_err());
        assert!(store.issue(dropped).is_err());

        let store = ExecGrantStore::default();
        let expiring = request(directory.path(), "expiring");
        let _grant = store.issue(expiring.clone()).unwrap();
        {
            let mut inner = store.inner.lock().unwrap();
            let entry = inner.grants.get_mut(&expiring).unwrap();
            entry.issued_at = Instant::now()
                .checked_sub(DEFAULT_GRANT_TTL.saturating_add(Duration::from_secs(1)))
                .unwrap();
        }
        assert!(matches!(
            store.consume(&expiring),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn grant_capacity_is_bounded() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let mut grants = Vec::new();
        for index in 0..MAX_OUTSTANDING_GRANTS {
            grants.push(
                store
                    .issue(request(directory.path(), &format!("call-{index}")))
                    .unwrap(),
            );
        }
        assert!(store.issue(request(directory.path(), "overflow")).is_err());
        drop(grants);
    }

    #[test]
    fn consumed_grants_are_closed_against_reissue_and_reconsumption() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let request = request(directory.path(), "call-consumed");
        let issued = store.issue(request.clone()).unwrap();
        let consumed = store.consume(&request).unwrap();
        assert_eq!(consumed.request(), &request);

        // The consumed invocation is closed: it can be neither re-issued nor
        // consumed a second time.
        let error = store.issue(request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(store.consume(&request).is_err());
        drop(issued);
        drop(consumed);
    }

    #[test]
    fn consumed_script_grants_are_closed_against_reissue_and_reconsumption() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("run.sh"), b"approved").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let script = Arc::new(resolve_and_read_script(&policy, Path::new("run.sh")).unwrap());
        let store = ExecGrantStore::default();
        let request = ExecApprovalRequest::new(
            "session",
            std::fs::canonicalize(directory.path()).unwrap(),
            script.sha256(),
            "33".repeat(32),
            "call-script-closed",
        );
        let issued = store
            .issue_with_script(request.clone(), Arc::clone(&script))
            .unwrap();
        let root = directory.path().canonicalize().unwrap();

        // A mismatched invocation digest never consumes the outstanding grant.
        let error = store
            .consume_script("session", &root, "call-script-closed", &"44".repeat(32))
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("approved argument digest")),
            "{error}"
        );
        assert!(
            store
                .consume_script(
                    "session",
                    &root,
                    "call-script-closed",
                    &request.invocation_sha256
                )
                .is_ok(),
            "the digest mismatch must not have closed the outstanding grant"
        );

        let error = store.issue(request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(
            store
                .consume_script("session", &root, "call-script-closed", &"33".repeat(32))
                .is_err()
        );
        drop(issued);
    }

    #[test]
    fn closed_tombstones_are_pruned_only_after_their_replay_window() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let initial_request = request(directory.path(), "tombstone-prune");
        let issued = store.issue(initial_request.clone()).unwrap();
        let consumed = store.consume(&initial_request).unwrap();

        // Inside the replay window the closed identity still blocks re-issue.
        {
            let mut inner = store.inner.lock().unwrap();
            let closed_at = inner
                .closed
                .get_mut(&call_identity_key(&initial_request))
                .unwrap();
            *closed_at = Instant::now()
                .checked_sub(DEFAULT_GRANT_TTL.saturating_add(Duration::from_hours(1)))
                .unwrap();
        }
        let error = store.issue(initial_request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        // Beyond the retention window the tombstone is pruned instead of
        // wedging issuance forever.
        {
            let mut inner = store.inner.lock().unwrap();
            let closed_at = inner
                .closed
                .get_mut(&call_identity_key(&initial_request))
                .unwrap();
            *closed_at = Instant::now()
                .checked_sub(CLOSED_TOMBSTONE_RETENTION.saturating_add(Duration::from_secs(1)))
                .unwrap();
        }
        store
            .issue(request(directory.path(), "post-prune"))
            .unwrap();
        store.issue(initial_request).unwrap();
        drop(issued);
        drop(consumed);
    }

    #[test]
    fn closed_tombstone_saturation_fails_unreserved_closes_closed() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        {
            let mut inner = store.inner.lock().unwrap();
            for index in 0..MAX_CLOSED_TOMBSTONES {
                inner.closed.insert(
                    call_identity_key(&request(directory.path(), &format!("noise-{index}"))),
                    Instant::now(),
                );
            }
        }
        // Closing an identity without a live grant fails closed at capacity
        // instead of evicting an unexpired tombstone: the close is refused
        // and the set is left untouched.
        let saturated = request(directory.path(), "saturated-close");
        let error = store.revoke(&saturated).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        {
            let inner = store.inner.lock().unwrap();
            assert!(!inner.closed.contains_key(&call_identity_key(&saturated)));
            assert_eq!(inner.closed.len(), MAX_CLOSED_TOMBSTONES);
        }
        // A saturated, fully fresh set still fails new issuance closed.
        let error = store
            .issue(request(directory.path(), "post-saturation"))
            .unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn unissued_revocations_cannot_evict_an_unexpired_closed_tombstone() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        // A consumed grant records an unexpired closed tombstone.
        let consumed = request(directory.path(), "consumed-replay");
        let issued = store.issue(consumed.clone()).unwrap();
        let used = store.consume(&consumed).unwrap();
        drop(issued);
        drop(used);

        // A storm of revocations for requests that were never issued through
        // this store fills the closed set up to the bound and then fails
        // closed; none of them may evict the consumed identity's unexpired
        // tombstone and reopen its replay window.
        let mut last_outcome = Ok(());
        for index in 0..MAX_CLOSED_TOMBSTONES {
            last_outcome = store.revoke(&request(directory.path(), &format!("unissued-{index}")));
        }
        assert!(
            matches!(last_outcome, Err(HermesError::Conflict(_))),
            "the closing revocation must fail closed at the tombstone bound"
        );
        {
            let inner = store.inner.lock().unwrap();
            assert!(inner.closed.contains_key(&call_identity_key(&consumed)));
            assert_eq!(inner.closed.len(), MAX_CLOSED_TOMBSTONES);
        }
        let mut replayed = consumed;
        replayed.invocation_sha256 = "77".repeat(32);
        let error = store.issue(replayed).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn closed_call_identity_survives_grant_ttl() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let request = request(directory.path(), "tombstone-ttl");
        let issued = store.issue(request.clone()).unwrap();
        let consumed = store.consume(&request).unwrap();
        {
            let mut inner = store.inner.lock().unwrap();
            assert!(inner.closed.contains_key(&call_identity_key(&request)));
            inner.ttl = Duration::ZERO;
            // Where the monotonic clock starts at boot, a recently started
            // machine cannot represent a moment this old; the zero TTL above
            // already puts the closed identity past its lifetime there.
            if let Some(long_ago) = Instant::now()
                .checked_sub(DEFAULT_GRANT_TTL.saturating_add(Duration::from_hours(24)))
            {
                inner.closed.insert(call_identity_key(&request), long_ago);
            }
        }

        let error = store.issue(request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        drop(issued);
        drop(consumed);
    }

    #[test]
    fn closed_call_identity_rejects_a_different_invocation_digest() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let revoked = request(directory.path(), "identity-reuse");
        drop(store.issue(revoked.clone()).unwrap());

        let mut changed = revoked;
        changed.invocation_sha256 = "22".repeat(32);
        let error = store.issue(changed).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        let consumed = request(directory.path(), "identity-consumed");
        let issued = store.issue(consumed.clone()).unwrap();
        let used = store.consume(&consumed).unwrap();
        let mut changed = consumed;
        changed.invocation_sha256 = "33".repeat(32);
        let error = store.issue(changed).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        drop(issued);
        drop(used);
    }

    #[test]
    fn duplicate_active_call_id_is_rejected_at_issue() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let first = request(directory.path(), "duplicate-call");
        let issued = store.issue(first.clone()).unwrap();

        let mut second = first;
        second.invocation_sha256 = "44".repeat(32);
        let error = store.issue(second).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        drop(issued);
    }

    #[test]
    fn tombstone_saturation_fails_issue_closed() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        for index in 0..MAX_CLOSED_TOMBSTONES {
            drop(
                store
                    .issue(request(directory.path(), &format!("saturate-{index}")))
                    .unwrap(),
            );
        }

        // A saturated closed set fails issuance closed: a grant whose closing
        // tombstone has no reserved slot is never issued, so it can never be
        // issued, revoked, and re-issued with a different invocation digest.
        let error = store
            .issue(request(directory.path(), "post-saturation"))
            .unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        let mut changed = request(directory.path(), "saturate-0");
        changed.invocation_sha256 = "55".repeat(32);
        let error = store.issue(changed).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn saturated_closed_set_still_tombstones_an_active_grant() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let reserved = request(directory.path(), "reserved-close");
        let grant = store.issue(reserved.clone()).unwrap();
        // Saturate the closed set past the issued grant's reservation, the way
        // a storm of late revocations of expired grants can.
        {
            let mut inner = store.inner.lock().unwrap();
            for index in 0..MAX_CLOSED_TOMBSTONES {
                inner.closed.insert(
                    call_identity_key(&request(directory.path(), &format!("noise-{index}"))),
                    Instant::now(),
                );
            }
        }

        // Dropping the still-active grant must record its tombstone even at
        // saturation: the closed identity can never be re-issued afterwards.
        drop(grant);
        let mut changed = reserved;
        changed.invocation_sha256 = "66".repeat(32);
        let error = store.issue(changed).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn same_owner_string_scopes_cannot_double_claim() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut first =
            ExecTabOwnership::with_registry("same-owner", Arc::clone(&registry)).unwrap();
        let mut second = ExecTabOwnership::with_registry("same-owner", registry).unwrap();
        first.record_created("shared-target").unwrap();
        first.record_created("shared-target").unwrap();

        let error = second.record_created("shared-target").unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn current_target_is_validated_and_cleared_when_removed_or_drained() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut ownership = ExecTabOwnership::with_registry("owner", registry).unwrap();

        ownership.set_current("   ").unwrap();
        assert_eq!(ownership.current(), None);

        ownership.set_current("target-1").unwrap();
        ownership.record_created("target-1").unwrap();
        assert!(ownership.remove_created("target-1"));
        assert_eq!(ownership.current(), None);

        ownership.set_current("target-2").unwrap();
        ownership.record_created("target-2").unwrap();
        assert_eq!(
            ownership.drain_owned_for_teardown(),
            vec!["target-2".to_owned()]
        );
        assert_eq!(ownership.current(), None);

        ownership.set_current("sibling").unwrap();
        ownership.record_created("owned").unwrap();
        assert_eq!(
            ownership.drain_owned_for_teardown(),
            vec!["owned".to_owned()]
        );
        assert_eq!(ownership.current(), Some("sibling"));
    }

    #[test]
    fn set_current_refuses_targets_claimed_by_another_owner() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut first = ExecTabOwnership::with_registry("owner-a", Arc::clone(&registry)).unwrap();
        let mut second = ExecTabOwnership::with_registry("owner-b", registry).unwrap();
        first.record_created("foreign-target").unwrap();

        // The current pointer can never be hijacked onto another owner's tab.
        let error = second.set_current("foreign-target").unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert_eq!(second.current(), None);

        // Releasing the claim makes the target settable again.
        assert!(first.remove_created("foreign-target"));
        second.set_current("foreign-target").unwrap();
        assert_eq!(second.current(), Some("foreign-target"));

        // An owner may still point at its own target.
        first.record_created("own-target").unwrap();
        first.set_current("own-target").unwrap();
        assert_eq!(first.current(), Some("own-target"));
    }

    #[test]
    fn set_current_claims_its_target_atomically_and_releases_it_on_move() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut first = ExecTabOwnership::with_registry("owner-a", Arc::clone(&registry)).unwrap();
        let mut second = ExecTabOwnership::with_registry("owner-b", Arc::clone(&registry)).unwrap();

        // Pointing at a previously unclaimed target claims it for this
        // owner, so a foreign owner can neither point at it nor claim it by
        // creation afterwards: there is no window between the check and the
        // claim in which another owner could take the target.
        first.set_current("shared-target").unwrap();
        for error in [
            second.set_current("shared-target").unwrap_err(),
            second.record_created("shared-target").unwrap_err(),
        ] {
            assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        }
        assert_eq!(first.current(), Some("shared-target"));

        // Moving the pointer releases the previous target's claim, so the
        // target becomes claimable by another owner again.
        first.set_current("moved-target").unwrap();
        second.set_current("shared-target").unwrap();
        assert_eq!(second.current(), Some("shared-target"));

        // Taking the current clears the pointer and releases its claim too.
        assert_eq!(second.take_current().as_deref(), Some("shared-target"));
        assert_eq!(second.current(), None);
        first.set_current("shared-target").unwrap();

        // A created target keeps its claim through the created lifecycle
        // even after it stops being current.
        first.record_created("created-target").unwrap();
        first.set_current("created-target").unwrap();
        first.set_current("moved-target").unwrap();
        let error = second.record_created("created-target").unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn exec_tab_ownership_serializes_without_the_live_registry() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut ownership = ExecTabOwnership::with_registry("owner-x", registry).unwrap();
        ownership.record_created("target-1").unwrap();
        ownership.set_current("target-1").unwrap();
        let value = serde_json::to_value(&ownership).unwrap();
        let rendered = value.to_string();
        assert!(rendered.contains("owner-x"), "{rendered}");
        assert!(rendered.contains("target-1"), "{rendered}");
        assert!(!rendered.contains("registry"), "{rendered}");
        assert_eq!(value["current"], "target-1");
    }

    #[test]
    fn exec_tab_ownership_claims_are_shared_through_one_registry() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut first = ExecTabOwnership::with_registry("owner-a", Arc::clone(&registry)).unwrap();
        let mut second = ExecTabOwnership::with_registry("owner-b", Arc::clone(&registry)).unwrap();
        first.record_created("shared-target").unwrap();
        let error = second.record_created("shared-target").unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        // Releasing through one owner makes the target claimable by the other.
        assert!(first.remove_created("shared-target"));
        second.record_created("shared-target").unwrap();
    }

    #[tokio::test]
    async fn wait_timeout_cancellation_and_channel_close_deny_late_issue() {
        let directory = tempfile::tempdir().unwrap();
        let gate = ExecApprovalGate::default();

        let timeout_request = request(directory.path(), "timeout");
        let (_sender, receiver) = watch::channel(false);
        let error = gate
            .wait_and_consume(
                &timeout_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_millis(5),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)));
        assert!(gate.store().issue(timeout_request).is_err());

        let cancel_request = request(directory.path(), "cancel");
        let (sender, receiver) = watch::channel(false);
        sender.send(true).unwrap();
        let error = gate
            .wait_and_consume(
                &cancel_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(gate.store().issue(cancel_request).is_err());

        let closed_request = request(directory.path(), "closed");
        let (sender, receiver) = watch::channel(false);
        drop(sender);
        let error = gate
            .wait_and_consume(
                &closed_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(gate.store().issue(closed_request).is_err());
    }

    #[tokio::test]
    async fn aborted_waiter_revokes_and_rejects_late_issue() {
        let directory = tempfile::tempdir().unwrap();
        let gate = ExecApprovalGate::default();
        let waiter_request = request(directory.path(), "aborted");
        let waiting_gate = gate.clone();
        let waiting_request = waiter_request.clone();
        let (_sender, receiver) = watch::channel(false);
        let task = tokio::spawn(async move {
            waiting_gate
                .wait_and_consume(
                    &waiting_request,
                    std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                    Duration::from_secs(60),
                    &receiver,
                )
                .await
        });
        tokio::task::yield_now().await;
        task.abort();
        let _ = task.await;
        assert!(gate.store().issue(waiter_request).is_err());
    }

    #[tokio::test]
    async fn wait_rejects_mismatch_and_consumes_exact_grant_once() {
        let directory = tempfile::tempdir().unwrap();
        let gate = ExecApprovalGate::default();
        let expected = request(directory.path(), "expected");
        let mismatched = request(directory.path(), "mismatched");
        let wrong_grant = gate.store().issue(mismatched).unwrap();
        let (_sender, receiver) = watch::channel(false);
        let error = gate
            .wait_and_consume(
                &expected,
                async move { Ok(wrong_grant) },
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));

        let gate = ExecApprovalGate::default();
        let exact = request(directory.path(), "exact");
        let grant = gate.store().issue(exact.clone()).unwrap();
        let consumed = gate
            .wait_and_consume(
                &exact,
                async move { Ok(grant) },
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap();
        assert_eq!(consumed.request(), &exact);
        assert!(gate.store().consume(&exact).is_err());
    }
}

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::unwrap_used)]
mod memfd_tests {
    use super::*;

    #[test]
    fn materialized_memfd_keeps_cloexec_and_spawn_descriptors_are_per_spawn() {
        use std::os::fd::{AsFd as _, AsRawFd as _};

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let script = resolve_and_read_script(&policy, Path::new("run.sh")).unwrap();
        let materialized = materialize_approved_script(&script).unwrap();
        assert!(
            rustix::io::fcntl_getfd(materialized.descriptor.as_ref())
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC),
            "the sealed descriptor must keep close-on-exec for its lifetime"
        );

        // A `#!` script spawns through a transient descriptor opened without
        // close-on-exec atomically at open time; the sealed descriptor is
        // never mutated and keeps its flags after the transient one drops.
        let (path, descriptor) = materialized.spawn_program().unwrap().unwrap();
        assert!(path.starts_with("/proc/self/fd/"));
        assert_eq!(
            path.to_str().unwrap(),
            format!("/proc/self/fd/{}", descriptor.as_raw_fd())
        );
        assert!(
            !rustix::io::fcntl_getfd(descriptor.as_fd())
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
        drop(descriptor);
        assert!(
            rustix::io::fcntl_getfd(materialized.descriptor.as_ref())
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC),
            "dropping the transient spawn descriptor must not touch the sealed one"
        );
        assert_eq!(std::fs::read(materialized.path()).unwrap(), script.bytes());

        // Direct-exec bytes need no inheritable descriptor at all.
        std::fs::write(directory.path().join("run.bin"), b"\x7fELF-payload").unwrap();
        let direct = resolve_and_read_script(&policy, Path::new("run.bin")).unwrap();
        let materialized_direct = materialize_approved_script(&direct).unwrap();
        assert!(
            materialized_direct.spawn_program().unwrap().is_none(),
            "non-interpreter scripts spawn through the sealed descriptor itself"
        );
    }

    #[test]
    fn interpreter_spawn_windows_serialize_the_inheritable_descriptor() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let script = resolve_and_read_script(&policy, Path::new("run.sh")).unwrap();
        let mut invocation = ScriptInvocation::new(
            vec![OsString::from("program")],
            directory.path().to_path_buf(),
        )
        .with_approved_script(materialize_approved_script(&script).unwrap());

        // While the window exists, its descriptor is open without
        // close-on-exec and the serialization lock is held, so a concurrent
        // spawn on another thread can never inherit the descriptor.
        let window = prepare_approved_spawn(&mut invocation).unwrap();
        assert!(window.descriptor.is_some());
        assert!(SCRIPT_SPAWN_LOCK.try_lock().is_err());
        assert!(
            invocation.argv[0]
                .to_str()
                .unwrap()
                .starts_with("/proc/self/fd/"),
            "the program must be rewritten to the descriptor path"
        );

        // Dropping the window closes the descriptor and releases the lock.
        drop(window);
        assert!(SCRIPT_SPAWN_LOCK.try_lock().is_ok());

        // Direct-exec scripts open no inheritable descriptor but still
        // take the lock, so a direct-exec spawn on another thread blocks
        // instead of racing an interpreter spawn window's open descriptor.
        std::fs::write(directory.path().join("run.bin"), b"\x7fELF-payload").unwrap();
        let direct = resolve_and_read_script(&policy, Path::new("run.bin")).unwrap();
        let mut direct_invocation = ScriptInvocation::new(
            vec![OsString::from("program")],
            directory.path().to_path_buf(),
        )
        .with_approved_script(materialize_approved_script(&direct).unwrap());
        let direct_window = prepare_approved_spawn(&mut direct_invocation).unwrap();
        assert!(direct_window.descriptor.is_none());
        assert_eq!(
            direct_invocation.argv[0].to_str().unwrap(),
            "program",
            "a direct-exec spawn must not rewrite its program"
        );
        assert!(
            SCRIPT_SPAWN_LOCK.try_lock().is_err(),
            "a direct-exec spawn must hold the serialization lock"
        );

        // Dropping the direct-exec window releases the lock.
        drop(direct_window);
        assert!(SCRIPT_SPAWN_LOCK.try_lock().is_ok());
    }

    #[test]
    fn seal_and_verify_memfd_rejects_pre_seal_tamper() {
        use rustix::fs::{MemfdFlags, memfd_create};

        let descriptor = memfd_create(
            c"hermes-browser-exec-test",
            MemfdFlags::ALLOW_SEALING | MemfdFlags::CLOEXEC,
        )
        .unwrap();
        let mut file = std::fs::File::from(descriptor);
        let expected_bytes = b"approved bytes";
        let expected_sha256 = hex::encode(Sha256::digest(expected_bytes));
        file.write_all(expected_bytes).unwrap();
        let mut tamper = file.try_clone().unwrap();
        tamper.seek(SeekFrom::Start(0)).unwrap();
        tamper.write_all(b"tampered bytes").unwrap();
        assert!(matches!(
            seal_and_verify_memfd(file, expected_bytes, &expected_sha256),
            Err(HermesError::Security(_))
        ));
    }
}
