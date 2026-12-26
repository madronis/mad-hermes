//! Confined, approval-gated argv execution primitives for browser workflows.
//!
//! [`PathPolicy`] protects harness file access but does not sandbox the spawned
//! program. Descriptor-pinned working directories, kernel-sealed approved-script
//! materialization, and process-group containment are supported only on Linux;
//! other platforms fail closed. Process-group teardown stops normal background
//! descendants, but same-UID `setsid` or job-control (`set -m`) escapes require
//! cgroup v2 or PID-namespace sandboxing.

#![forbid(unsafe_code)]

use std::borrow::Cow;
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
pub use crate::page_refs::redact_browser_input as redact_browser_input_for_display;
use crate::real_profile::ensure_real_profile_route;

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

/// Extra bytes retained per stream beyond [`MAX_EXEC_OUTPUT_BYTES`] when an
/// invocation carries a redaction scope.
///
/// The lookahead gives the redactor enough of a secret straddling the
/// model-visible cap to recognize and substitute it before the captured stream
/// is cut. A secret longer than this window is still handled by the trailing
/// prefix clamp at the cut.
const EXEC_REDACTION_LOOKAHEAD_BYTES: usize = 4 * 1024;
/// How far back from a redaction cut to look for a straddling credential
/// marker or token prefix.
const EXEC_CREDENTIAL_LOOKBACK_BYTES: usize = 4 * 1024;

/// Credential and token markers which must not be left cut mid-prefix at an
/// output truncation boundary.
const EXEC_INCOMPLETE_CREDENTIAL_MARKERS: &[&str] = &[
    "-----BEGIN ",
    "-----BEGIN",
    "-----END ",
    "-----END",
    "sk-",
    "pk-",
    "rk-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "AKIA",
    "ASIA",
    "AIza",
    "xoxb-",
    "xoxp-",
    "xapp-",
    "eyJ",
];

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
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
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
/// The sealed descriptor keeps `FD_CLOEXEC` for its entire lifetime; its
/// flags are never mutated with a post-open `fcntl`. Direct-exec
/// formats spawn through the sealed descriptor's `/proc/self/fd` path (the
/// kernel resolves it during `execve` before closing close-on-exec
/// descriptors), and `#!` interpreter scripts spawn through a per-invocation
/// read-only descriptor opened with `O_CLOEXEC` and cleared only under
/// `SCRIPT_SPAWN_LOCK` (see `spawn_program` on Linux).
#[derive(Clone, Debug)]
pub struct MaterializedApprovedScript {
    path: PathBuf,
    sha256: String,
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
    /// descriptor with `O_CLOEXEC`, clears that flag only while
    /// [`SCRIPT_SPAWN_LOCK`] is held, returns its `/proc/self/fd` path as the
    /// child program, and the caller drops the descriptor as soon as the
    /// spawn completes, so the inheritable descriptor exists only for the
    /// single serialized spawn that needs it.
    #[cfg(target_os = "linux")]
    fn spawn_program(&self) -> HermesResult<Option<(PathBuf, OwnedFd)>> {
        use std::os::fd::AsRawFd as _;

        use rustix::fs::{CWD, Mode, OFlags, openat};
        use rustix::io::{FdFlags, fcntl_setfd};

        if !self.interpreter_script {
            return Ok(None);
        }
        let descriptor = openat(
            CWD,
            self.path.as_path(),
            OFlags::RDONLY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            HermesError::Tool(format!(
                "failed to prepare approved script descriptor: {error}"
            ))
        })?;
        // `prepare_approved_spawn` holds SCRIPT_SPAWN_LOCK across this clear,
        // the serialized spawn, and the descriptor drop, so no other spawning
        // thread can inherit the transient descriptor after its close-on-exec
        // flag is removed.
        fcntl_setfd(&descriptor, FdFlags::empty()).map_err(|error| {
            HermesError::Tool(format!(
                "failed to enable approved script inheritance: {error}"
            ))
        })?;
        let path = PathBuf::from(format!("/proc/self/fd/{}", descriptor.as_raw_fd()));
        Ok(Some((path, descriptor)))
    }
}

impl PartialEq for MaterializedApprovedScript {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.sha256 == other.sha256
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
        sha256: script.sha256().to_owned(),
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

    /// Return the pinned directory device and inode identity, when the
    /// platform supports descriptor-pinned directories.
    #[cfg(target_os = "linux")]
    pub fn identity(&self) -> HermesResult<Option<(u64, u64)>> {
        use std::os::fd::AsFd as _;

        let stat = rustix::fs::fstat(self.directory.as_fd()).map_err(std::io::Error::from)?;
        Ok(Some((stat.st_dev, stat.st_ino)))
    }

    /// Refuse path-based working directories on unsupported platforms.
    #[cfg(not(target_os = "linux"))]
    pub fn command_path(&self) -> HermesResult<PathBuf> {
        Err(HermesError::Security(
            "descriptor-pinned working directories are supported only on Linux".to_owned(),
        ))
    }

    /// Report no descriptor identity on platforms without pinned directories.
    #[cfg(not(target_os = "linux"))]
    pub fn identity(&self) -> HermesResult<Option<(u64, u64)>> {
        Ok(None)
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
        if !self.created.remove(target_id) {
            return false;
        }
        if self.current.as_deref() == Some(target_id) {
            self.current = None;
        }
        self.registry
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
        }
        // A current target that was never created survives as a record and
        // keeps its registry claim: clearing the pointer would make the
        // registry release it here, while keeping an unclaimed pointer would
        // violate the ownership invariant. Drop releases that final claim.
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
        if let Some(current) = self.current.as_deref() {
            let _ = self.registry.release(self.scope_id, current);
        }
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

/// Whether any outstanding grant carries `identity`.
fn grant_identity_exists(inner: &GrantStoreInner, identity: &CallIdentityKey) -> bool {
    inner
        .grants
        .keys()
        .any(|request| identity == &call_identity_key(request))
}

/// Every slot that must fit under [`MAX_CLOSED_TOMBSTONES`]: closed identities,
/// outstanding grants, and pending approval waiters each reserve one future or
/// existing tombstone.
fn reserved_tombstone_slots(inner: &GrantStoreInner) -> usize {
    inner
        .closed
        .len()
        .saturating_add(inner.grants.len())
        .saturating_add(inner.pending.len())
}

#[derive(Debug)]
struct GrantStoreInner {
    grants: BTreeMap<ExecApprovalRequest, GrantEntry>,
    /// Absolute monotonic deadline after which each closed call identity may be
    /// re-issued. Expiration is stored forward from the close so a fresh-boot
    /// monotonic clock never needs to represent a time before process start.
    closed: BTreeMap<CallIdentityKey, Instant>,
    /// Call identities whose `wait_and_consume` waiter reserved the eventual
    /// closing tombstone before any grant was issued. A reservation counts
    /// against both the outstanding-grant and tombstone bounds, so a timeout,
    /// cancellation, or dropped future can always convert it into a closed
    /// identity instead of losing the tombstone to saturation.
    pending: BTreeSet<CallIdentityKey>,
    ttl: Duration,
}

impl Default for GrantStoreInner {
    fn default() -> Self {
        Self {
            grants: BTreeMap::new(),
            closed: BTreeMap::new(),
            pending: BTreeSet::new(),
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
            || grant_identity_exists(&inner, &call_identity)
        {
            return Err(HermesError::Conflict(
                "the approval call identity is already issued or closed".to_owned(),
            ));
        }
        // A pending `wait_and_consume` waiter already reserved this call
        // identity's tombstone slot; issuing its grant converts that
        // reservation instead of consuming a fresh slot. Every other issuance
        // must fit a new grant and its future tombstone under both bounds.
        let reserved = inner.pending.remove(&call_identity);
        if !reserved
            && inner.grants.len().saturating_add(inner.pending.len()) >= MAX_OUTSTANDING_GRANTS
        {
            return Err(HermesError::Conflict(format!(
                "execution approval grant limit of {MAX_OUTSTANDING_GRANTS} has been reached"
            )));
        }
        // Reserve the eventual closing tombstone before admitting the grant:
        // issuance fails closed once closed identities, grants, and pending
        // waiters reach the tombstone bound, so revoke, consume, and drop can
        // always record the closed identity and the call can never be
        // re-issued with a different invocation digest after its grant is
        // gone.
        if !reserved && reserved_tombstone_slots(&inner) >= MAX_CLOSED_TOMBSTONES {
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
        validate_approval_request(request)?;
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        if inner.closed.contains_key(&call_identity_key(request)) {
            return Err(HermesError::Security(
                "the approval call identity is already closed".to_owned(),
            ));
        }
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
        validate_approval_request(&request)?;
        if inner.closed.contains_key(&call_identity_key(&request)) {
            return Err(HermesError::Security(
                "the approval call identity is already closed".to_owned(),
            ));
        }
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

    /// Reserve the tombstone slot a pending approval wait will close into.
    ///
    /// Called before `wait_and_consume` waits for its approval future. The
    /// reservation counts against the outstanding-grant and tombstone bounds,
    /// so timeout, cancellation, or a dropped future can always convert it
    /// into a closed call identity instead of losing the tombstone to
    /// saturation. When a grant for the identity was already issued, that
    /// grant already reserved its tombstone and no pending slot is added.
    fn reserve_pending(&self, request: &ExecApprovalRequest) -> HermesResult<()> {
        validate_approval_request(request)?;
        let identity = call_identity_key(request);
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        if inner.closed.contains_key(&identity) {
            return Err(HermesError::Security(
                "the approval call identity is already closed".to_owned(),
            ));
        }
        if inner.pending.contains(&identity) {
            return Err(HermesError::Conflict(
                "the approval call identity already has a pending waiter".to_owned(),
            ));
        }
        if grant_identity_exists(&inner, &identity) {
            return Ok(());
        }
        if inner.grants.len().saturating_add(inner.pending.len()) >= MAX_OUTSTANDING_GRANTS {
            return Err(HermesError::Conflict(format!(
                "execution approval grant limit of {MAX_OUTSTANDING_GRANTS} has been reached"
            )));
        }
        if reserved_tombstone_slots(&inner) >= MAX_CLOSED_TOMBSTONES {
            return Err(HermesError::Conflict(format!(
                "closed execution approval tombstone limit of {MAX_CLOSED_TOMBSTONES} has been reached"
            )));
        }
        inner.pending.insert(identity);
        Ok(())
    }

    /// Convert a pending waiter reservation into a closed call identity.
    ///
    /// The reservation made by [`Self::reserve_pending`] is removed and
    /// recorded as a tombstone in one locked step, which `record_closed`
    /// treats as pre-reserved and therefore capacity-exempt.
    fn close_pending(&self, request: &ExecApprovalRequest) -> HermesResult<()> {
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
    let mut expired_identities = Vec::new();
    inner.grants.retain(|request, entry| {
        let expired = now.saturating_duration_since(entry.issued_at) >= ttl;
        if expired {
            expired_identities.push(call_identity_key(request));
        }
        !expired
    });
    // An expired grant must still tombstone its call identity: without this,
    // the same `call_id` could be replayed with an altered payload inside the
    // 24-hour replay window after its original grant ages out.
    for identity in expired_identities {
        let expires_at = now.checked_add(CLOSED_TOMBSTONE_RETENTION).unwrap_or(now);
        inner
            .closed
            .entry(identity)
            .and_modify(|existing| *existing = (*existing).max(expires_at))
            .or_insert(expires_at);
    }
    // Closed identities block re-issue only inside their bounded replay
    // window; beyond it they are pruned so the tombstone set cannot grow
    // without bound and permanently deny new issuance.
    inner.closed.retain(|_, expires_at| now < *expires_at);
}

/// Record `request` as closed by call identity so a revoked or consumed
/// invocation can never be re-issued with a different invocation digest.
///
/// Every close of a still-outstanding grant or pending approval waiter
/// (`reserved`) lands unconditionally: a grant or waiter is never removed
/// without its closed identity being recorded, and issuance or waiter
/// reservation reserved that tombstone slot by failing closed once closed
/// identities, grants, and pending waiters reach the tombstone bound, so a
/// reserved close can never displace another entry's tombstone. A close for
/// an identity with no outstanding grant or pending waiter - a revocation of
/// a request that was never issued through this store - prunes first, so a
/// tombstone whose retention lapsed without an intervening prune is removed
/// and re-recorded fresh and the close still blocks re-issue for a full grant
/// TTL instead of expiring in the past. It is capacity-checked after that
/// pruning and fails closed once the bound is reached, so it can never evict
/// an unexpired consumed or revoked tombstone and reopen that call identity's
/// replay window.
fn record_closed(
    inner: &mut GrantStoreInner,
    request: &ExecApprovalRequest,
    now: Instant,
) -> HermesResult<()> {
    validate_approval_request(request)?;
    let identity = call_identity_key(request);
    // Grants are keyed by the complete request, but a call identity is closed
    // by `(session, workspace, call_id)`. Remove every grant carrying the
    // identity, including one with a mismatched invocation digest, so a
    // revocation can never leave a live grant behind under a different key.
    let mut reserved = false;
    inner.grants.retain(|existing, _| {
        let matches = call_identity_key(existing) == identity;
        reserved |= matches;
        !matches
    });
    // A waiting `wait_and_consume` call reserved this tombstone before its
    // grant was issued; converting the reservation is always within capacity.
    reserved |= inner.pending.remove(&identity);
    if reserved {
        let expires_at = now.checked_add(CLOSED_TOMBSTONE_RETENTION).unwrap_or(now);
        inner
            .closed
            .entry(identity.clone())
            .and_modify(|existing| *existing = (*existing).max(expires_at))
            .or_insert(expires_at);
    } else {
        prune_grants(inner, now);
        if !inner.closed.contains_key(&identity) {
            if reserved_tombstone_slots(inner) >= MAX_CLOSED_TOMBSTONES {
                return Err(HermesError::Conflict(format!(
                    "closed execution approval tombstone limit of {MAX_CLOSED_TOMBSTONES} has been reached"
                )));
            }
            // A revocation for an identity that was never issued only needs to
            // survive one grant TTL, not the full consumed-grant replay window.
            // Expire forward so a fresh-boot monotonic clock can always represent
            // the deadline. Pruning first also refreshes a tombstone whose
            // retention already lapsed without an intervening prune, so the
            // close never leaves the identity closed only in the past.
            let expires_at = now.checked_add(inner.ttl).unwrap_or(now);
            inner.closed.insert(identity.clone(), expires_at);
        }
    }
    evict_closed_overflow(inner, &identity, now);
    Ok(())
}

/// Restore the hard tombstone bound after a close lands in a set already
/// past its reservation.
///
/// Through the public API this backstop never runs: every unreserved close is
/// capacity-checked before inserting, and every reserved close fits the slot
/// its issuance or waiter reservation reserved. It exists only for states that
/// bypass the store's own accounting, and then it evicts expired tombstones
/// first - never the identity just recorded - so a fresh close always lands,
/// memory stays bounded, and unexpired tombstones survive every state the
/// store itself can produce.
fn evict_closed_overflow(inner: &mut GrantStoreInner, keep: &CallIdentityKey, now: Instant) {
    // Evicted tombstones prefer already-expired entries first, then the
    // entry with the earliest expiration; `keep` is never evicted.
    let expired = |expires_at: &&Instant| now >= **expires_at;
    while reserved_tombstone_slots(inner) > MAX_CLOSED_TOMBSTONES {
        let oldest = inner
            .closed
            .iter()
            .filter(|(key, _)| *key != keep)
            .min_by_key(|(_, expires_at)| (!expired(expires_at), **expires_at))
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
        let mut wait_guard = ApprovalWaitGuard::reserve(self.store.clone(), request.clone())?;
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
                // The reservation is converted into a closed tombstone; the
                // primary error is preserved.
                wait_guard.close();
                Err(error)
            }
            Err(_) => {
                wait_guard.close();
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
    /// Reserve this waiter's tombstone before the approval future can issue.
    ///
    /// Reserving first makes timeout, cancellation, and drop closes
    /// capacity-exempt, so they can always convert the slot into a closed
    /// identity even when the store is otherwise saturated.
    fn reserve(store: ExecGrantStore, request: ExecApprovalRequest) -> HermesResult<Self> {
        store.reserve_pending(&request)?;
        Ok(Self {
            store,
            request,
            armed: true,
        })
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }

    /// Convert the reservation into a closed tombstone immediately.
    fn close(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        if let Err(error) = self.store.close_pending(&self.request) {
            tracing::debug!(%error, "failed to close an approval waiter reservation");
        }
    }
}

impl Drop for ApprovalWaitGuard {
    fn drop(&mut self) {
        self.close();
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
    working_dir: Arc<PinnedWorkingDir>,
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
    script_path: &Path,
    script_sha256: &str,
) -> HermesResult<PreparedExecInvocation> {
    let cwd = optional_exec_string(args, "cwd")?.unwrap_or(".");
    let working_dir = Arc::new(pin_working_dir(&ctx.path_policy, Path::new(cwd))?);
    // Fail preparation closed unless the descriptor exposes a live
    // `/proc/self/fd` command path; the runner spawns through that path rather
    // than the caller's mutable plain directory path.
    let _command_path = working_dir.command_path()?;
    let cwd_identity = working_dir.identity()?;
    let cwd = working_dir.path().to_path_buf();
    let script_args = exec_script_args(args)?;
    let environment = exec_environment(args)?;
    let timeout_secs = exec_timeout_secs(args)?;
    let max_output_bytes = exec_output_cap(args)?;
    let invocation_sha256 = canonical_invocation_sha256(
        script_path,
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
    script_path: &Path,
    script_sha256: &str,
    script_args: &[String],
    canonical_cwd: &Path,
    sorted_environment: &[(OsString, OsString)],
    timeout_secs: u64,
    max_output_bytes: usize,
) -> String {
    let mut hasher = Sha256::new();
    hash_invocation_field(&mut hasher, b"hermes-browser-exec-invocation-v1");
    hash_invocation_field(&mut hasher, script_path.as_os_str().as_encoded_bytes());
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
#[derive(Debug, Clone)]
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
    /// Descriptor-pinned working directory retained through process creation.
    ///
    /// When present, the runner spawns through this descriptor's
    /// `/proc/self/fd` path on Unix, so renaming or replacing the plain
    /// [`Self::cwd`] path cannot redirect the child outside the directory the
    /// approval bound.
    pinned_cwd: Option<Arc<PinnedWorkingDir>>,
    approved_script: Option<MaterializedApprovedScript>,
    redaction_scope: Option<Arc<SecretScope>>,
    capture_limit: usize,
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
            pinned_cwd: None,
            approved_script: None,
            redaction_scope: None,
            capture_limit: MAX_EXEC_OUTPUT_BYTES,
        }
    }

    /// Retain a validated descriptor-pinned working directory across spawn.
    ///
    /// The pinned descriptor must outlive process creation; the runner holds
    /// it while spawning and uses its live `/proc/self/fd` path rather than
    /// the mutable [`Self::cwd`] path.
    #[must_use]
    pub fn with_pinned_cwd(mut self, pinned_cwd: Arc<PinnedWorkingDir>) -> Self {
        self.pinned_cwd = Some(pinned_cwd);
        self
    }

    fn with_approved_script(mut self, approved_script: MaterializedApprovedScript) -> Self {
        self.approved_script = Some(approved_script);
        self
    }

    fn with_redaction_scope(mut self, scope: Arc<SecretScope>) -> Self {
        self.redaction_scope = Some(scope);
        self.capture_limit = MAX_EXEC_OUTPUT_BYTES.saturating_add(EXEC_REDACTION_LOOKAHEAD_BYTES);
        self
    }
}

impl PartialEq for ScriptInvocation {
    fn eq(&self, other: &Self) -> bool {
        self.argv == other.argv
            && self.cwd == other.cwd
            && self.timeout == other.timeout
            && self.env_allowlist == other.env_allowlist
            && self.max_output_bytes == other.max_output_bytes
            && self.approved_script == other.approved_script
    }
}

impl Eq for ScriptInvocation {}

/// Captured direct-child result with bounded, optionally redacted streams.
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
    ///
    /// A valid UTF-8 stream is cut only on a character boundary, while a
    /// non-UTF-8 byte stream falls back to the exact byte cap.
    #[must_use]
    pub fn bounded(mut self, max_output_bytes: usize) -> Self {
        let original_len = self.stdout.len().saturating_add(self.stderr.len());
        if self.stdout.len() > max_output_bytes {
            truncate_output_bytes(&mut self.stdout, max_output_bytes);
            self.stderr.clear();
        } else {
            let remaining = max_output_bytes.saturating_sub(self.stdout.len());
            truncate_output_bytes(&mut self.stderr, remaining);
        }
        self.truncated = self.truncated || original_len > max_output_bytes;
        self
    }
}

fn truncate_output_bytes(bytes: &mut Vec<u8>, max_bytes: usize) {
    if bytes.len() <= max_bytes {
        return;
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let bounded = truncate_utf8_bytes(text, max_bytes).len();
        bytes.truncate(bounded);
    } else {
        bytes.truncate(max_bytes);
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
pub struct TokioScriptRunner {
    require_approved_script: bool,
}

impl TokioScriptRunner {
    /// Construct a process-group-contained runner.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            require_approved_script: false,
        }
    }

    /// Construct a runner that refuses invocations without a materialized
    /// approved script snapshot.
    #[must_use]
    pub const fn requiring_approved_script() -> Self {
        Self {
            require_approved_script: true,
        }
    }
}

/// Serializes every approved spawn window.
///
/// A `#!` script's per-spawn descriptor is opened with `O_CLOEXEC` and then
/// has that flag cleared because the child's interpreter reopens the script
/// through it after `execve`, so any other spawn racing on another thread
/// could inherit that descriptor. [`prepare_approved_spawn`] therefore takes
/// this lock for
/// every spawn - interpreter and direct-exec alike - and holds it from
/// before any descriptor is opened until the spawn completes and the
/// descriptor is dropped, so concurrent `TokioScriptRunner::run` calls on
/// other Tokio threads can never inherit an approved script's descriptor.
/// The module forbids `unsafe`, so the close-on-exec flag cannot be changed
/// in a `pre_exec`; clearing it just before the serialized spawn makes the
/// narrow lock the confinement boundary instead.
#[cfg(target_os = "linux")]
static SCRIPT_SPAWN_LOCK: Mutex<()> = Mutex::new(());

/// The serialized spawn window of one approved spawn.
///
/// The window owns the inheritable per-spawn descriptor - `Some` for a `#!`
/// interpreter script, `None` for a direct-exec spawn, which opens no
/// inheritable descriptor - together with the [`SCRIPT_SPAWN_LOCK`] guard
/// held across its whole lifetime; fields drop in declaration order, so
/// dropping the window closes the descriptor before the lock guard releases
/// the serialization window. In both cases the invocation's `argv[0]` has
/// already been rewritten to the materialized approved path, so the caller's
/// original program path can never be executed.
#[cfg(target_os = "linux")]
struct ScriptSpawnWindow {
    #[allow(dead_code)]
    descriptor: Option<OwnedFd>,
    _guard: MutexGuard<'static, ()>,
}

/// Serialize one approved spawn, opening its per-spawn descriptor and
/// pinning `argv[0]` to the materialized approved copy.
///
/// Every spawn - interpreter or direct-exec - acquires
/// [`SCRIPT_SPAWN_LOCK`] before the per-spawn descriptor is opened and keeps
/// it across the whole open, flag-clear, `command.spawn()`, and
/// drop-descriptor window, so a spawn racing on another thread can never
/// inherit an open non-`O_CLOEXEC` descriptor. The invocation's `argv[0]` is
/// always replaced: interpreter scripts use their per-spawn descriptor path,
/// while direct-exec payloads use the sealed memfd descriptor path held by
/// [`MaterializedApprovedScript`]. The returned window carries an inheritable
/// descriptor only for interpreter scripts (`None` for direct-exec spawns)
/// and must be dropped as soon as the spawn completes.
#[cfg(target_os = "linux")]
fn prepare_approved_spawn(invocation: &mut ScriptInvocation) -> HermesResult<ScriptSpawnWindow> {
    let guard = SCRIPT_SPAWN_LOCK
        .lock()
        .map_err(|_| HermesError::Tool("approved script spawn lock is unavailable".to_owned()))?;
    let Some(approved) = invocation.approved_script.clone() else {
        return Ok(ScriptSpawnWindow {
            descriptor: None,
            _guard: guard,
        });
    };
    let program = invocation.argv.first_mut().ok_or_else(|| {
        HermesError::Validation("script invocation argv must not be empty".to_owned())
    })?;
    // Never leave an approved spawn bound to the caller's `argv[0]`: the
    // caller may point it at a mutable workspace path, while the approved
    // bytes live in the sealed memfd. Interpreter scripts need a transient
    // inheritable descriptor after `execve`; every other payload executes
    // directly through the sealed descriptor path, which the kernel resolves
    // before closing close-on-exec descriptors.
    if let Some((path, descriptor)) = approved.spawn_program()? {
        *program = path.into_os_string();
        Ok(ScriptSpawnWindow {
            descriptor: Some(descriptor),
            _guard: guard,
        })
    } else {
        approved.path().as_os_str().clone_into(program);
        Ok(ScriptSpawnWindow {
            descriptor: None,
            _guard: guard,
        })
    }
}

/// Run `command.spawn()` inside the approved spawn's serialization window,
/// dropping the window - which closes its inheritable descriptor, when
/// present, before the guard releases the serialization lock - and the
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
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        if !cfg!(target_os = "linux") {
            return Err(HermesError::Security(
                "process-group-contained approved execution is supported only on Linux".to_owned(),
            ));
        }
        if self.require_approved_script && invocation.approved_script.is_none() {
            return Err(HermesError::Security(
                "approved script execution requires a materialized approved script".to_owned(),
            ));
        }
        validate_invocation(&invocation)?;
        #[cfg(target_os = "linux")]
        let mut invocation = invocation;
        #[cfg(target_os = "linux")]
        let spawn_window = prepare_approved_spawn(&mut invocation)?;
        // Spawn from the pinned descriptor's live path on Unix, never from the
        // caller-mutable plain path. `invocation` stays alive across
        // `spawn_under_window`, so the pinned directory descriptor cannot be
        // closed before the child is created.
        #[cfg(unix)]
        let command_cwd = match invocation.pinned_cwd.as_deref() {
            Some(pinned) => pinned.command_path()?,
            None => invocation.cwd.clone(),
        };
        #[cfg(not(unix))]
        let command_cwd = match invocation.pinned_cwd.as_deref() {
            // Unreachable: `run` fails closed before spawning off Unix.
            Some(pinned) => pinned.path().to_path_buf(),
            None => invocation.cwd.clone(),
        };
        let (program, arguments) = invocation.argv.split_first().ok_or_else(|| {
            HermesError::Validation("script invocation argv must not be empty".to_owned())
        })?;
        let mut command = Command::new(program);
        command
            .args(arguments)
            .current_dir(&command_cwd)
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
        let capture_limit = if invocation.redaction_scope.is_some() {
            invocation.capture_limit
        } else {
            invocation.max_output_bytes
        };
        let capture = Arc::new(AsyncMutex::new(OutputCapture::new(capture_limit)));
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
        Ok(finish_script_output(output, &invocation))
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
/// Invariant: the guard stays armed while `child.wait()` is pending and is
/// disarmed immediately after that wait returns, so teardown can still signal
/// the group on timeout or cancellation while never signaling a reaped
/// process-group ID that the kernel may have recycled onto an unrelated
/// process group. On the unreaped-exit path the group is killed (which
/// disarms the guard) before the reap. When `waitid(WNOWAIT)` is blocked or
/// the SIGCHLD stream closes, a Linux `/proc/<pid>/stat` zombie probe still
/// detects the unreaped exit so the group is killed before the reap. When
/// neither probe observed the exit, the group is never signaled after the
/// reap: the reaped leader no longer pins the process-group ID, so signaling
/// it then could hit an unrelated recycled group, and that invariant takes
/// precedence over last-resort cleanup of surviving members.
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
        .and_then(|id| i32::try_from(id).ok().and_then(Pid::from_raw));
    if let Some(pid) = target {
        if wait_for_exit_unreaped(pid).await {
            process_group.kill_group();
            if let Some(status) = child.try_wait()? {
                return Ok(status);
            }
        }
        // Under seccomp or a closed SIGCHLD stream `waitid(WNOWAIT)` can be
        // unavailable. On Linux `/proc/<pid>/stat` still proves the leader is
        // an unreaped zombie, so surviving group members are killed while the
        // leader still pins the process-group ID instead of escaping cleanup.
        #[cfg(target_os = "linux")]
        if let Some(raw_pid) = child.id()
            && wait_for_unreaped_exit_fallback(raw_pid).await
        {
            process_group.kill_group();
            if let Some(status) = child.try_wait()? {
                return Ok(status);
            }
        }
    }
    // Keep the guard armed while the direct wait is pending: a timeout or
    // cancellation may drop this future while the child is still alive, and
    // teardown must still be able to kill its whole process group. Disarm
    // immediately after the leader is reaped, before any later signal can
    // target a recycled process-group ID. A platform where neither
    // `waitid(WNOWAIT)` nor the zombie probe observed the exit gets no
    // last-resort group kill here: once `child.wait()` reaps the leader its
    // process-group ID is recyclable, and never signaling a reaped group
    // takes precedence over cleaning up surviving members.
    let status = child.wait().await;
    process_group.disarm();
    status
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
    // Group signaling is unavailable here anyway, but keep the same
    // never-signal-after-reap ordering: disarm only after the wait returns.
    let status = child.wait().await;
    process_group.disarm();
    status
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
                Ok(Some(_)) => return true,
                Ok(None) => tokio::time::sleep(Duration::from_millis(10)).await,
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
                tracing::debug!(%error, "waitid(WNOWAIT) unavailable; using the cleanup fallback");
                return false;
            }
        }
    }
}

/// Observed lifecycle state of a direct child that has not been reaped.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnreapedChildState {
    Alive,
    Zombie,
    Gone,
}

/// Poll `/proc/<pid>/stat` until the direct child exits without reaping it.
///
/// Used when `waitid(WNOWAIT)` is unavailable (seccomp `ENOSYS`/`EPERM`) or
/// the SIGCHLD stream closes. Observing `Z` (zombie) proves the leader has
/// exited but not been reaped, so its process-group ID is still pinned when
/// the caller kills surviving group members.
#[cfg(target_os = "linux")]
async fn wait_for_unreaped_exit_fallback(pid: u32) -> bool {
    loop {
        match unreaped_child_state(pid) {
            UnreapedChildState::Zombie => return true,
            UnreapedChildState::Alive => tokio::time::sleep(Duration::from_millis(10)).await,
            UnreapedChildState::Gone => return false,
        }
    }
}

/// Read the state field from `/proc/<pid>/stat`.
#[cfg(target_os = "linux")]
fn unreaped_child_state(pid: u32) -> UnreapedChildState {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return UnreapedChildState::Gone;
    };
    // The command name is parenthesized and may itself contain spaces or
    // parentheses; the state is the first field after the final `)`.
    let Some((_, after_name)) = stat.rsplit_once(')') else {
        return UnreapedChildState::Gone;
    };
    match after_name.trim_start().as_bytes().first().copied() {
        Some(b'Z' | b'X' | b'x') => UnreapedChildState::Zombie,
        Some(_) => UnreapedChildState::Alive,
        None => UnreapedChildState::Gone,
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
    if invocation
        .argv
        .iter()
        .any(|argument| argument.as_encoded_bytes().contains(&0))
    {
        return Err(HermesError::Validation(
            "script invocation arguments must not contain NUL".to_owned(),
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
    validate_environment(&invocation.env_allowlist)
}

fn validate_environment(environment: &[(OsString, OsString)]) -> HermesResult<()> {
    if environment.len() > MAX_EXEC_ENVIRONMENT_ENTRIES {
        return Err(HermesError::Validation(format!(
            "script environment exceeds {MAX_EXEC_ENVIRONMENT_ENTRIES} entries"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut environment_bytes = 0_usize;
    for (key, value) in environment {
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

/// Redact both complete captured streams in place.
///
/// Redaction runs over everything the capture retained, including the
/// lookahead beyond [`MAX_EXEC_OUTPUT_BYTES`], so a secret straddling the
/// caller's cap is substituted before any truncation is applied. The pass
/// uses the streaming surface, so an unclosed PEM block stays available for
/// the capture-window clamps, which strip a truncated block back to its
/// `-----BEGIN` marker instead of collapsing it early;
/// [`finish_redacted_script_output`] redacts whatever block survives the
/// clamps intact. A capture-truncated stream first loses any incomplete
/// trailing UTF-8 sequence: `String::from_utf8_lossy` would otherwise append
/// U+FFFD and hide a secret prefix that the trailing-prefix clamp must still
/// recognize.
fn redact_script_output(mut output: ScriptOutput, scope: &SecretScope) -> ScriptOutput {
    let redactor = VaultPreviewRedactor::new();
    let stdout_bytes = if output.truncated {
        trim_incomplete_utf8_tail(&output.stdout)
    } else {
        output.stdout.as_slice()
    };
    let stderr_bytes = if output.truncated {
        trim_incomplete_utf8_tail(&output.stderr)
    } else {
        output.stderr.as_slice()
    };
    let stdout =
        redactor.redact_streaming_with_scope(&String::from_utf8_lossy(stdout_bytes), scope);
    let stderr =
        redactor.redact_streaming_with_scope(&String::from_utf8_lossy(stderr_bytes), scope);
    output.stdout = stdout.into_bytes();
    output.stderr = stderr.into_bytes();
    output
}

/// Drop an incomplete trailing UTF-8 sequence from a truncated byte stream.
///
/// Only the final one to three bytes can be an incomplete sequence, because a
/// four-byte lead already needs three continuation bytes to be present. A
/// complete sequence, a trailing ASCII byte, and an invalid lead byte are all
/// left untouched for `from_utf8_lossy` to handle.
fn trim_incomplete_utf8_tail(bytes: &[u8]) -> &[u8] {
    let mut index = bytes.len();
    let mut continuations = 0_usize;
    while index > 0 && continuations < 4 {
        index -= 1;
        let byte = bytes[index];
        if byte & 0xC0 == 0x80 {
            continuations += 1;
            continue;
        }
        let expected = match byte {
            0x00..=0x7F => 1,
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => return bytes,
        };
        let available = bytes.len().saturating_sub(index);
        if available < expected {
            return bytes.get(..index).unwrap_or_default();
        }
        return bytes;
    }
    bytes
}

/// Redact a complete captured result, then bound it without splitting a
/// secret, an encoded secret variant, or a structured credential prefix.
///
/// The pre-redaction byte length is retained so a stream that exceeded the
/// caller's cap keeps reporting truncation even when redaction made the
/// visible text shorter, and the combined secret surface is collected once
/// for both the redaction pass and the trailing-prefix clamp. After the
/// bounded cut, any unclosed PEM block that survived the clamps intact is
/// shrunk to `[REDACTED]` by [`Redactor::redact_incomplete_pem_blocks`],
/// which only ever shortens the stream, so the caller's cap keeps holding.
fn finish_redacted_script_output(
    output: ScriptOutput,
    scope: &SecretScope,
    max_output_bytes: usize,
) -> ScriptOutput {
    let redactor = VaultPreviewRedactor::new();
    let secret_values = redactor.combined_secret_values(scope);
    let raw_output_bytes = output.stdout.len().saturating_add(output.stderr.len());
    let capture_truncated = output.truncated;
    let mut output = redact_script_output(output, scope);
    output = bounded_redacted_script_output(
        output,
        max_output_bytes,
        &secret_values,
        capture_truncated,
        raw_output_bytes,
    );
    output.stdout = redact_incomplete_pem_bytes(output.stdout);
    output.stderr = redact_incomplete_pem_bytes(output.stderr);
    output
}

/// Apply [`Redactor::redact_incomplete_pem_blocks`] to one captured stream.
///
/// A valid UTF-8 stream the pass leaves unchanged is returned byte-for-byte,
/// so the common no-op path never re-encodes or reallocates. A stream the
/// capture left non-UTF-8 is decoded with `String::from_utf8_lossy` first, so
/// an unclosed PEM block can never dodge the final pass behind an invalid
/// byte, and the redacted lossy text is re-encoded for the caller.
fn redact_incomplete_pem_bytes(bytes: Vec<u8>) -> Vec<u8> {
    match String::from_utf8_lossy(&bytes) {
        Cow::Borrowed(text) => {
            let redacted = Redactor::redact_incomplete_pem_blocks(text);
            if redacted == text {
                bytes
            } else {
                redacted.into_bytes()
            }
        }
        Cow::Owned(text) => Redactor::redact_incomplete_pem_blocks(&text).into_bytes(),
    }
}

/// Redact the complete captured streams before applying the caller's output
/// cap, so varying that cap cannot bisect a secret and leak its prefix.
///
/// Without a redaction scope this delegates directly to
/// [`ScriptOutput::bounded`] and preserves its byte-for-byte behavior.
fn finish_script_output(output: ScriptOutput, invocation: &ScriptInvocation) -> ScriptOutput {
    match invocation.redaction_scope.as_deref() {
        Some(scope) => finish_redacted_script_output(output, scope, invocation.max_output_bytes),
        None => output.bounded(invocation.max_output_bytes),
    }
}

/// Apply [`ScriptOutput::bounded`] semantics to already-redacted streams while
/// moving every cut left off a secret payload.
///
/// Output remains prioritized over error output exactly as in
/// [`ScriptOutput::bounded`]: when standard output exceeds the cap, standard
/// error is discarded; otherwise it receives the remaining budget. Every cut
/// is passed through [`safe_redacted_cut`], and the result is marked truncated
/// whenever capture, redaction, or either cut omitted bytes. Each stream is
/// decoded independently with `String::from_utf8_lossy` after its incomplete
/// UTF-8 tail is trimmed, so one undecodable stream can no longer push both
/// streams onto the raw byte fallback of [`ScriptOutput::bounded`] and past
/// every secret-aware cut; valid UTF-8 stays a zero-copy borrow.
fn bounded_redacted_script_output(
    mut output: ScriptOutput,
    max_output_bytes: usize,
    secret_values: &[String],
    capture_truncated: bool,
    raw_output_bytes: usize,
) -> ScriptOutput {
    let original_stdout_len = output.stdout.len();
    let original_stderr_len = output.stderr.len();
    let original_len = original_stdout_len.saturating_add(original_stderr_len);

    let stdout_text = String::from_utf8_lossy(trim_incomplete_utf8_tail(&output.stdout));
    let stdout_cut = safe_redacted_cut(
        &stdout_text,
        original_stdout_len.min(max_output_bytes),
        secret_values,
        capture_truncated,
    );
    let mut trimmed = stdout_cut < original_stdout_len;
    let stdout = stdout_text
        .get(..stdout_cut)
        .unwrap_or_default()
        .to_owned()
        .into_bytes();

    let stderr = if original_stdout_len > max_output_bytes {
        trimmed |= original_stderr_len > 0;
        Vec::new()
    } else {
        let remaining = max_output_bytes.saturating_sub(original_stdout_len);
        let stderr_text = String::from_utf8_lossy(trim_incomplete_utf8_tail(&output.stderr));
        let stderr_cut = safe_redacted_cut(
            &stderr_text,
            original_stderr_len.min(remaining),
            secret_values,
            capture_truncated,
        );
        trimmed |= stderr_cut < original_stderr_len;
        stderr_text
            .get(..stderr_cut)
            .unwrap_or_default()
            .to_owned()
            .into_bytes()
    };

    output.stdout = stdout;
    output.stderr = stderr;
    output.truncated = capture_truncated
        || raw_output_bytes > max_output_bytes
        || original_len > max_output_bytes
        || trimmed;
    output
}

/// Return the safe byte cut for an already-redacted stream.
///
/// A cut inside the retained text is moved left off complete secret
/// occurrences, trailing incomplete secret prefixes, and straddling
/// credential/PEM markers. The two interior clamps re-run until the cut is
/// stable, mirroring [`clamp_truncated_redacted_tail`]: a credential marker
/// can pull the cut left into a prefix of an earlier secret, and that prefix
/// must be stripped by the next pass instead of leaking. A cut at the end of
/// the retained text is also moved left when capture itself was truncated,
/// because that end is then an arbitrary byte boundary inside a possibly
/// longer secret or credential.
fn safe_redacted_cut(
    input: &str,
    desired_cut: usize,
    secret_values: &[String],
    capture_truncated: bool,
) -> usize {
    let desired = input.floor_char_boundary(desired_cut.min(input.len()));
    if desired < input.len() {
        let mut cut = desired;
        loop {
            let previous = cut;
            cut = clamp_split_for_secret_values(input, cut, secret_values);
            cut = strip_trailing_incomplete_credential(input, cut);
            if cut == previous || cut == 0 {
                return cut;
            }
        }
    } else if capture_truncated {
        clamp_truncated_redacted_tail(input, secret_values)
    } else {
        desired
    }
}

/// Move the end of a capture-truncated stream left past any trailing secret
/// prefix or unterminated credential marker.
///
/// Every clamp only moves the cut left, and the loop re-runs the secret-prefix
/// clamp against the shortened visible prefix after a credential marker moves
/// the cut, so a prefix that ends right at the new cut is stripped too.
fn clamp_truncated_redacted_tail(input: &str, secret_values: &[String]) -> usize {
    let mut cut = input.len();
    loop {
        let previous = cut;
        cut = clamp_trailing_secret_prefix(input, cut, secret_values);
        cut = strip_truncated_credential_tail(input, cut);
        cut = clamp_split_for_secret_values(input, cut, secret_values);
        cut = strip_trailing_incomplete_credential(input, cut);
        if cut == previous || cut == 0 {
            return cut;
        }
    }
}

/// Move `cut` left to the start of any secret value prefix that ends exactly
/// at `cut`.
///
/// The check inspects only the visible `input[..cut]`: when the cut is at the
/// end of the retained capture this is the whole capture window, and when an
/// earlier clamp has already shortened the cut it is exactly the text that
/// would remain visible.
fn clamp_trailing_secret_prefix(input: &str, cut: usize, secret_values: &[String]) -> usize {
    let cut = input.floor_char_boundary(cut.min(input.len()));
    let Some(visible) = input.get(..cut) else {
        return cut;
    };
    let mut clamped = cut;
    for secret in secret_values {
        if let Some(start) = trailing_secret_prefix_start(visible, secret) {
            clamped = clamped.min(start);
        }
    }
    clamped
}

/// Move `split` left so the visible prefix cannot end inside any secret value
/// or any trailing prefix of a secret value that has not fully arrived yet.
///
/// Mirrors the browser preview invariant: every complete occurrence that
/// starts before `split` contributes an interval, overlapping or adjacent
/// occurrences are merged into maximal covered intervals, and a trailing
/// prefix of a value at the end of the visible `input[..split]` is merged in
/// as well. A secret longer than the lookahead therefore moves the cut to its
/// start instead of exposing an incomplete prefix. The returned index is
/// always a UTF-8 character boundary and never exceeds `split`.
fn clamp_split_for_secret_values(input: &str, split: usize, secret_values: &[String]) -> usize {
    let mut split = input.floor_char_boundary(split.min(input.len()));
    if split == 0 {
        return 0;
    }
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for secret in secret_values {
        if secret.is_empty() {
            continue;
        }
        let mut search = 0_usize;
        while let Some(found) = input
            .get(search..)
            .and_then(|rest| rest.find(secret.as_str()))
        {
            let start = search.saturating_add(found);
            if start >= split {
                break;
            }
            let Some(end) = start.checked_add(secret.len()) else {
                break;
            };
            spans.push((start, end));
            let advance = input
                .get(start..)
                .and_then(|rest| rest.chars().next())
                .map_or(1, char::len_utf8);
            search = start.saturating_add(advance);
        }
        if let Some(visible) = input.get(..split)
            && let Some(start) = trailing_secret_prefix_start(visible, secret)
            && start < split
        {
            // The prefix continues past the cut (or ends exactly at it), so
            // the visible interval always extends beyond `split`.
            spans.push((start, input.len().max(split.saturating_add(1))));
        }
    }
    spans.sort_unstable();
    let mut merged: Option<(usize, usize)> = None;
    for (start, end) in spans {
        match merged {
            Some((merged_start, merged_end)) if start <= merged_end => {
                merged = Some((merged_start, merged_end.max(end)));
            }
            _ => {
                if let Some((merged_start, merged_end)) = merged.take()
                    && merged_start < split
                    && split < merged_end
                {
                    split = merged_start;
                }
                merged = Some((start, end));
            }
        }
    }
    if let Some((merged_start, merged_end)) = merged
        && merged_start < split
        && split < merged_end
    {
        split = merged_start;
    }
    split
}

/// Return the byte start of the longest non-empty prefix of `secret` that is a
/// suffix of `input`, or `None` when no such prefix exists.
///
/// The prefix table keeps a very long secret that is still arriving from
/// triggering a quadratic suffix comparison.
fn trailing_secret_prefix_start(input: &str, secret: &str) -> Option<usize> {
    let needle = secret.as_bytes();
    if needle.is_empty() || input.is_empty() {
        return None;
    }
    let mut prefix = vec![0_usize; needle.len()];
    let mut border = 0_usize;
    for index in 1..needle.len() {
        let Some(&current) = needle.get(index) else {
            break;
        };
        while border > 0 {
            match needle.get(border) {
                Some(&previous) if current != previous => {
                    border = prefix.get(border.saturating_sub(1)).copied().unwrap_or(0);
                }
                _ => break,
            }
        }
        if needle
            .get(border)
            .is_some_and(|&previous| current == previous)
        {
            border += 1;
        }
        if let Some(slot) = prefix.get_mut(index) {
            *slot = border;
        }
    }
    let mut matched = 0_usize;
    for (index, byte) in input.bytes().enumerate() {
        while matched > 0 {
            match needle.get(matched) {
                Some(&expected) if byte != expected => {
                    matched = prefix.get(matched.saturating_sub(1)).copied().unwrap_or(0);
                }
                _ => break,
            }
        }
        if needle
            .get(matched)
            .is_some_and(|&expected| byte == expected)
        {
            matched += 1;
        }
        if matched == needle.len() && index.saturating_add(1) < input.len() {
            matched = prefix.get(matched.saturating_sub(1)).copied().unwrap_or(0);
        }
    }
    if matched == 0 {
        return None;
    }
    let start = input.len().checked_sub(matched)?;
    let suffix = input.get(start..)?;
    secret.starts_with(suffix).then_some(start)
}

/// Move `cut` left to the start of a credential token whose prefix straddles
/// the cut, so truncation cannot leave `-----BEGIN`, `sk-`, `ghp_`, `AKIA`,
/// or a similar marker dangling for a later step to complete.
fn strip_trailing_incomplete_credential(input: &str, cut: usize) -> usize {
    if cut == 0 || cut >= input.len() {
        return cut;
    }
    let window_start =
        input.floor_char_boundary(cut.saturating_sub(EXEC_CREDENTIAL_LOOKBACK_BYTES));
    let Some(window) = input.get(window_start..cut) else {
        return cut;
    };
    let mut best = cut;
    for &marker in EXEC_INCOMPLETE_CREDENTIAL_MARKERS {
        let mut search = 0_usize;
        while let Some(found) = window.get(search..).and_then(|rest| rest.find(marker)) {
            let start = window_start.saturating_add(search).saturating_add(found);
            if start >= cut {
                break;
            }
            let token_end = credential_token_end(input, start, marker);
            if token_end > cut {
                best = best.min(start);
            }
            search = search.saturating_add(found).saturating_add(1);
            if search >= window.len() {
                break;
            }
        }
        for length in (2..marker.len()).rev() {
            let Some(prefix) = marker.get(..length) else {
                continue;
            };
            if window.ends_with(prefix) {
                best = best.min(cut.saturating_sub(length));
                break;
            }
        }
    }
    best
}

/// Move `cut` left past an unterminated credential token at a capture-truncated
/// stream end, where the missing terminator is itself evidence of truncation.
fn strip_truncated_credential_tail(input: &str, cut: usize) -> usize {
    let cut = input.floor_char_boundary(cut.min(input.len()));
    if cut == 0 {
        return 0;
    }
    let window_start =
        input.floor_char_boundary(cut.saturating_sub(EXEC_CREDENTIAL_LOOKBACK_BYTES));
    let Some(window) = input.get(window_start..cut) else {
        return cut;
    };
    let mut best = cut;
    for &marker in EXEC_INCOMPLETE_CREDENTIAL_MARKERS {
        for length in (2..marker.len()).rev() {
            let Some(prefix) = marker.get(..length) else {
                continue;
            };
            if window.ends_with(prefix) {
                best = best.min(cut.saturating_sub(length));
                break;
            }
        }
        let mut search = 0_usize;
        while let Some(found) = window.get(search..).and_then(|rest| rest.find(marker)) {
            let start = window_start.saturating_add(search).saturating_add(found);
            if start >= cut {
                break;
            }
            let token_end = credential_token_end(input, start, marker);
            if token_end >= cut {
                best = best.min(start);
            }
            search = search.saturating_add(found).saturating_add(1);
            if search >= window.len() {
                break;
            }
        }
    }
    best
}

/// Return the byte offset at which the credential token starting at `start`
/// ends, or the input length when no terminator is present.
///
/// A `-----BEGIN` marker opens a multi-line PEM block whose entire body is
/// secret: the token ends only after the matching `-----END` line and its
/// trailing newline, so a capture that stops anywhere inside the body clamps
/// back to the `BEGIN` marker. When the captured input ends before the `END`
/// line, the whole remainder is treated as the unterminated token.
fn credential_token_end(input: &str, start: usize, marker: &str) -> usize {
    let Some(rest) = input.get(start..) else {
        return start;
    };
    if marker.starts_with("-----") {
        let Some(line_end) = rest.find('\n') else {
            return input.len();
        };
        let marker_line_end = start.saturating_add(line_end).saturating_add(1);
        if marker.starts_with("-----END") {
            return marker_line_end;
        }
        let Some(after_marker_line) = input.get(marker_line_end..) else {
            return input.len();
        };
        let end_line_start = if after_marker_line.starts_with("-----END ") {
            Some(marker_line_end)
        } else {
            after_marker_line
                .find("\n-----END ")
                .map(|offset| marker_line_end.saturating_add(offset).saturating_add(1))
        };
        let Some(end_line_start) = end_line_start else {
            return input.len();
        };
        let Some(end_rest) = input.get(end_line_start..) else {
            return input.len();
        };
        return end_rest.find('\n').map_or(input.len(), |offset| {
            end_line_start.saturating_add(offset).saturating_add(1)
        });
    }
    rest.char_indices()
        .find(|(_, character)| character.is_whitespace())
        .map_or(input.len(), |(offset, _)| start.saturating_add(offset))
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

/// Explicit marker appended when the environment preview omits any content.
const ENV_PREVIEW_TRUNCATION_MARKER: &str = "[truncated]";

fn redacted_env_preview(
    environment: &[(OsString, OsString)],
    secrets: &SecretScope,
) -> Vec<String> {
    let content_budget = MAX_ENV_PREVIEW_BYTES.saturating_sub(ENV_PREVIEW_TRUNCATION_MARKER.len());
    let mut preview = Vec::new();
    let mut used = 0_usize;
    let mut truncated = false;
    for (key, value) in environment {
        let remaining = content_budget.saturating_sub(used);
        if remaining == 0 {
            truncated = true;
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
        if line.len() > remaining {
            let mut line = truncate_utf8_bytes(&line, remaining).to_owned();
            trim_partial_redaction_marker(&mut line);
            preview.push(line);
            truncated = true;
            break;
        }
        used = used.saturating_add(line.len());
        preview.push(line);
    }
    if truncated {
        preview.push(ENV_PREVIEW_TRUNCATION_MARKER.to_owned());
    }
    preview
}

/// Drop a trailing fragment of `[REDACTED]` so truncation never turns a
/// complete redaction marker into an apparently unredacted prefix.
fn trim_partial_redaction_marker(text: &mut String) {
    const MARKER: &str = "[REDACTED]";
    let Some(start) = text.rfind('[') else {
        return;
    };
    let Some(suffix) = text.get(start..) else {
        return;
    };
    if suffix.len() < MARKER.len() && MARKER.starts_with(suffix) {
        text.truncate(start);
    }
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
        Self::new(
            Arc::new(TokioScriptRunner::requiring_approved_script()),
            approvals,
        )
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
        ensure_real_profile_route(&ctx.hermes_home)?;
        validate_exec_args(args)?;
        let call_id = authoritative_call_id(ctx)?;
        let script_path = required_exec_string(args, "script")?;
        let script = Arc::new(resolve_and_read_script(
            &ctx.path_policy,
            Path::new(script_path),
        )?);
        let prepared_invocation =
            prepare_exec_invocation(args, ctx, Path::new(script_path), script.sha256())?;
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
            routine_offer: false,
        }))
    }

    fn redact_preview_arguments(&self, arguments: &mut Value) {
        if let Some(code) = arguments.get("code").and_then(Value::as_str) {
            let redacted = redact_browser_input_for_display(code);
            if let Some(fields) = arguments.as_object_mut() {
                fields.insert("code".to_owned(), Value::String(redacted));
            }
        }
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_real_profile_route(&ctx.hermes_home)?;
        validate_exec_args(&args)?;
        let call_id = authoritative_call_id(ctx)?;
        let workspace_root = canonical_workspace_root(ctx)?;
        let approved_request = self.approvals.peek_script_request(
            ctx.session_id.as_str(),
            &workspace_root,
            call_id,
        )?;
        let prepared_invocation = (|| -> HermesResult<PreparedExecInvocation> {
            let script_path = required_exec_string(&args, "script")?;
            prepare_exec_invocation(
                &args,
                ctx,
                Path::new(script_path),
                &approved_request.script_sha256,
            )
        })();
        let prepared_invocation = match prepared_invocation {
            Ok(prepared_invocation) => prepared_invocation,
            Err(error) => {
                // A preparation failure after the grant was peeked must close
                // the identity, or the single-use approval could be retried.
                let _ = self.approvals.store().revoke(&approved_request);
                return Err(error);
            }
        };
        let grant = match self.approvals.consume_script(
            ctx.session_id.as_str(),
            &workspace_root,
            call_id,
            &prepared_invocation.invocation_sha256,
        ) {
            Ok(grant) => grant,
            Err(error) => {
                let _ = self.approvals.store().revoke(&approved_request);
                return Err(error);
            }
        };
        let script = grant.script().ok_or_else(|| {
            HermesError::Security("approved execution grant has no script snapshot".to_owned())
        })?;
        let script_sha256 = script.sha256().to_owned();
        if hex::encode(Sha256::digest(script.bytes())) != grant.request().script_sha256 {
            return Err(HermesError::Security(
                "approved script snapshot no longer matches the grant".to_owned(),
            ));
        }
        // Keep the descriptor that was opened while preparing this execution
        // alive through the spawn, and verify its live identity against the
        // identity bound by the approval immediately before use.
        let pinned_cwd = Arc::clone(&prepared_invocation.working_dir);
        if let Some(approved_cwd) = grant.cwd_identity()
            && pinned_cwd.identity()? != Some(approved_cwd)
        {
            return Err(HermesError::Security(
                "approved execution working directory changed before execution".to_owned(),
            ));
        }
        let materialized = materialize_approved_script(script)?;
        let command_cwd = pinned_cwd.command_path()?;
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
        invocation = invocation
            .with_pinned_cwd(pinned_cwd)
            .with_approved_script(materialized)
            .with_redaction_scope(Arc::clone(&ctx.secrets));
        let output_cap = invocation.max_output_bytes;
        let output = self.runner.run(invocation).await?;
        let output = finish_redacted_script_output(output, &ctx.secrets, output_cap);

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
    let environment = environment.into_iter().collect::<Vec<_>>();
    validate_environment(&environment)?;
    Ok(environment)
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
            MockScriptResult::Output(output) => Ok(finish_script_output(output, &invocation)),
            MockScriptResult::Cancelled => Err(HermesError::Cancelled(
                "deterministic script invocation cancelled".to_owned(),
            )),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    #[cfg(target_os = "linux")]
    use hermes_core::{ApprovalConfig, ApprovalMode, HermesHome, SessionId};
    #[cfg(target_os = "linux")]
    use hermes_security::ApprovalEngine;
    #[cfg(target_os = "linux")]
    use hermes_skills::SkillManager;
    #[cfg(target_os = "linux")]
    use hermes_storage::StateStore;
    #[cfg(target_os = "linux")]
    use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
    use serde_json::json;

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

    #[cfg(target_os = "linux")]
    fn tool_context(root: &Path, call_id: &str, secrets: SecretScope) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: Some(call_id.to_owned()),
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId("session".to_owned()),
            secrets: Arc::new(secrets),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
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
    fn script_output_bounded_preserves_utf8_character_boundaries() {
        let output = ScriptOutput::completed(Some(0), "éé".as_bytes().to_vec(), Vec::new());
        let bounded = output.bounded(3);
        assert_eq!(bounded.stdout, "é".as_bytes().to_vec());
        assert!(bounded.truncated);

        let output = ScriptOutput::completed(Some(0), b"ok".to_vec(), "éé".as_bytes().to_vec());
        let bounded = output.bounded(4);
        assert_eq!(bounded.stderr, "é".as_bytes().to_vec());
        assert!(bounded.truncated);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn pinned_working_dir_cannot_be_redirected_by_path_rebinding() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        std::fs::create_dir(root.join("inside")).unwrap();
        std::fs::create_dir(root.join("outside")).unwrap();
        let policy = PathPolicy::new(&root).unwrap();
        let pinned = Arc::new(pin_working_dir(&policy, Path::new("inside")).unwrap());
        let pinned_path = pinned.path().to_path_buf();
        assert!(pinned_path.is_dir());

        // Rebind the approved plain path: the original directory is renamed
        // away and a symlink to an unapproved sibling is planted in its place.
        std::fs::rename(root.join("inside"), root.join("inside-moved")).unwrap();
        std::os::unix::fs::symlink(root.join("outside"), root.join("inside")).unwrap();

        let invocation = ScriptInvocation::new(
            vec![
                OsString::from("/bin/sh"),
                OsString::from("-c"),
                OsString::from("printf pinned > marker.txt"),
            ],
            pinned_path,
        )
        .with_pinned_cwd(pinned);
        let output = TokioScriptRunner::new().run(invocation).await.unwrap();
        assert_eq!(output.exit_code, Some(0));
        assert!(
            root.join("inside-moved").join("marker.txt").exists(),
            "the child must have run in the descriptor-pinned directory"
        );
        assert!(
            !root.join("outside").join("marker.txt").exists(),
            "a rebound cwd path must not redirect child execution"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn cancelled_wait_keeps_the_process_group_armed_until_teardown() {
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg("sleep 30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .process_group(0);
        let mut child = command.spawn().unwrap();
        let mut process_group = ProcessGroupGuard::new(child.id());
        assert!(process_group.pgid.is_some());

        let timed_out = tokio::time::timeout(
            Duration::from_millis(20),
            wait_and_cleanup_group(&mut child, &mut process_group),
        )
        .await;
        assert!(timed_out.is_err());
        assert!(
            process_group.pgid.is_some(),
            "a cancelled direct wait must leave the group armed for teardown"
        );

        let status = terminate_and_reap(&mut child, &mut process_group).await;
        assert!(status.is_some());
        assert!(process_group.pgid.is_none());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn proc_zombie_fallback_cleans_background_group_members_before_reap() {
        let directory = tempfile::tempdir().unwrap();
        let pid_file = directory.path().join("background.pid");
        let script = format!(
            "sleep 30 & printf '%s' \"$!\" > '{}'; exit 0",
            pid_file.display()
        );
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .process_group(0);
        let mut child = command.spawn().unwrap();
        let leader = child.id().unwrap();

        // Simulate the waitid-blocked path: observe the leader as an
        // unreaped zombie through /proc, then kill the group before reaping.
        let observed = tokio::time::timeout(
            Duration::from_secs(5),
            wait_for_unreaped_exit_fallback(leader),
        )
        .await
        .unwrap();
        assert!(
            observed,
            "the /proc probe must observe the unreaped leader as a zombie"
        );
        assert_eq!(unreaped_child_state(leader), UnreapedChildState::Zombie);

        let mut process_group = ProcessGroupGuard::new(Some(leader));
        process_group.kill_group();
        assert!(process_group.pgid.is_none());
        assert!(child.try_wait().unwrap().is_some());

        let background = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse::<u32>()
            .unwrap();
        let deadline = Instant::now().checked_add(Duration::from_secs(5)).unwrap();
        while unreaped_child_state(background) == UnreapedChildState::Alive {
            assert!(
                Instant::now() < deadline,
                "a background descendant escaped process-group cleanup"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[test]
    fn sidecar_names_starting_with_punctuation_are_hashed() {
        for name in ["-leading", ".leading", "_leading"] {
            let derived = derive_sidecar_name(name).unwrap();
            assert!(derived.starts_with('h'), "{derived}");
            assert_eq!(derived.len(), 64, "{derived}");
            assert!(
                derived
                    .get(1..)
                    .is_some_and(|digest| digest.bytes().all(|byte| byte.is_ascii_hexdigit())),
                "{derived}"
            );
        }
        assert_eq!(derive_sidecar_name("safe-name").unwrap(), "safe-name");
    }

    #[test]
    fn environment_preview_marks_truncation_and_never_cuts_a_redaction_token() {
        let environment = vec![(
            OsString::from("BIG_VALUE"),
            OsString::from("x".repeat(MAX_ENV_PREVIEW_BYTES.saturating_mul(2))),
        )];
        let preview = redacted_env_preview(&environment, &SecretScope::in_memory());
        assert_eq!(
            preview.last().map(String::as_str),
            Some(ENV_PREVIEW_TRUNCATION_MARKER)
        );
        assert!(preview.iter().map(String::len).sum::<usize>() <= MAX_ENV_PREVIEW_BYTES);

        let mut partial = String::from("PASSWORD=[REDA");
        trim_partial_redaction_marker(&mut partial);
        assert_eq!(partial, "PASSWORD=");
        let mut complete = String::from("PASSWORD=[REDACTED]");
        trim_partial_redaction_marker(&mut complete);
        assert_eq!(complete, "PASSWORD=[REDACTED]");
    }

    #[test]
    fn invocation_validation_rejects_nul_in_any_argument() {
        let directory = tempfile::tempdir().unwrap();
        let invocation = ScriptInvocation::new(
            vec![OsString::from("program"), OsString::from("bad\0argument")],
            directory.path().to_path_buf(),
        );
        let error = validate_invocation(&invocation).unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("NUL")),
            "{error}"
        );
    }

    #[test]
    fn environment_validation_is_independent_of_the_process_temp_directory() {
        let environment = vec![(OsString::from("SAFE_KEY"), OsString::from("safe"))];
        assert!(validate_environment(&environment).is_ok());
        let args = json!({"env": {"SAFE_KEY": "safe"}});
        assert_eq!(exec_environment(&args).unwrap(), environment);
    }

    #[test]
    fn redaction_runs_before_the_caller_selected_output_cap() {
        let secret = "s3cr3t-active-value";
        let mut scope = SecretScope::in_memory();
        scope.set("EXEC_ACTIVE_SECRET", secret).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let mut invocation = ScriptInvocation::new(
            vec![OsString::from("program")],
            directory.path().to_path_buf(),
        )
        .with_redaction_scope(Arc::new(scope));
        invocation.max_output_bytes = 12;
        let output = ScriptOutput::completed(
            Some(0),
            format!("{secret} stdout").into_bytes(),
            format!("{secret} stderr").into_bytes(),
        );

        let bounded = finish_script_output(output, &invocation);
        assert!(bounded.stdout.len() <= 12);
        assert!(
            !String::from_utf8_lossy(&bounded.stdout).contains(&secret[..6]),
            "{}",
            String::from_utf8_lossy(&bounded.stdout)
        );
        assert_eq!(bounded.stderr, [] as [u8; 0]);
    }

    fn exec_redaction_invocation(scope: SecretScope) -> ScriptInvocation {
        let mut invocation =
            ScriptInvocation::new(vec![OsString::from("program")], std::env::temp_dir())
                .with_redaction_scope(Arc::new(scope));
        invocation.max_output_bytes = MAX_EXEC_OUTPUT_BYTES;
        invocation
    }

    #[test]
    fn redaction_lookahead_removes_a_secret_straddling_the_output_cap() {
        let secret = "z".repeat(32);
        assert_eq!(secret.len(), 32);
        let mut scope = SecretScope::in_memory();
        scope.set("EXEC_BOUNDARY_SECRET", secret.as_str()).unwrap();
        let invocation = exec_redaction_invocation(scope);

        let filler_len = MAX_EXEC_OUTPUT_BYTES.saturating_sub(secret.len().saturating_sub(1));
        assert_eq!(filler_len, 65_505);
        let mut payload = vec![b'#'; filler_len];
        payload.extend_from_slice(secret.as_bytes());
        assert_eq!(payload.len(), MAX_EXEC_OUTPUT_BYTES + 1);

        let mut capture = OutputCapture::new(invocation.capture_limit);
        assert!(capture.push(PipeKind::Stdout, &payload));
        assert!(!capture.truncated);
        let output = capture.finish(None, false);
        let output = finish_script_output(output, &invocation);

        let mut expected = vec![b'#'; filler_len];
        expected.extend_from_slice(b"[REDACTED]");
        assert!(output.truncated);
        assert_eq!(output.stdout, expected);
        assert_eq!(output.stderr, Vec::<u8>::new());
        assert!(
            !output
                .stdout
                .windows(secret.len())
                .any(|window| window == secret.as_bytes())
        );
    }

    #[test]
    fn redaction_removes_a_secret_straddling_the_error_output_cap() {
        let secret = "y".repeat(32);
        assert_eq!(secret.len(), 32);
        let mut scope = SecretScope::in_memory();
        scope
            .set("EXEC_STDERR_BOUNDARY_SECRET", secret.as_str())
            .unwrap();
        let invocation = exec_redaction_invocation(scope);

        let filler_len = MAX_EXEC_OUTPUT_BYTES.saturating_sub(secret.len().saturating_sub(1));
        let mut payload = vec![b'#'; filler_len];
        payload.extend_from_slice(secret.as_bytes());
        assert_eq!(payload.len(), MAX_EXEC_OUTPUT_BYTES + 1);

        let mut capture = OutputCapture::new(invocation.capture_limit);
        assert!(capture.push(PipeKind::Stderr, &payload));
        assert!(!capture.truncated);
        let output = capture.finish(None, false);
        let output = finish_script_output(output, &invocation);

        let mut expected = vec![b'#'; filler_len];
        expected.extend_from_slice(b"[REDACTED]");
        assert!(output.truncated);
        assert_eq!(output.stdout, Vec::<u8>::new());
        assert_eq!(output.stderr, expected);
    }

    #[test]
    fn redaction_removes_a_secret_longer_than_the_lookahead_window() {
        let secret = "q".repeat(5 * 1024);
        let mut scope = SecretScope::in_memory();
        scope.set("EXEC_LONG_SECRET", secret.as_str()).unwrap();
        let invocation = exec_redaction_invocation(scope);

        let filler_len = MAX_EXEC_OUTPUT_BYTES.saturating_sub(31);
        let mut payload = vec![b'#'; filler_len];
        payload.extend_from_slice(secret.as_bytes());
        assert!(payload.len() > invocation.capture_limit);

        let mut capture = OutputCapture::new(invocation.capture_limit);
        assert!(!capture.push(PipeKind::Stdout, &payload));
        assert!(capture.truncated);
        let output = capture.finish(None, false);
        assert_eq!(output.stdout.len(), invocation.capture_limit);
        let output = finish_script_output(output, &invocation);

        assert!(output.truncated);
        assert_eq!(output.stderr, Vec::<u8>::new());
        assert_eq!(output.stdout, vec![b'#'; filler_len]);
    }

    #[test]
    fn multibyte_secret_truncated_mid_codepoint_is_fully_clamped() {
        let secret = "秘密のトークン";
        assert_eq!(secret.len(), 21);
        let mut scope = SecretScope::in_memory();
        scope.set("EXEC_MULTIBYTE_SECRET", secret).unwrap();
        let invocation = exec_redaction_invocation(scope);

        let filler = vec![b'#'; 64];
        // Stop one byte before the secret ends: the final three-byte character
        // is captured as a lead byte plus one continuation byte.
        let cut = filler.len() + secret.len() - 1;
        let mut payload = filler.clone();
        payload.extend_from_slice(secret.as_bytes());
        let mut capture = OutputCapture::new(cut);
        assert!(!capture.push(PipeKind::Stdout, &payload));
        assert!(capture.truncated);
        let output = capture.finish(None, false);
        assert_eq!(output.stdout.len(), cut);
        let output = finish_script_output(output, &invocation);

        assert!(output.truncated);
        assert_eq!(output.stdout, filler);
        assert_eq!(output.stderr, Vec::<u8>::new());
        let visible = String::from_utf8_lossy(&output.stdout);
        assert!(
            !visible.contains(&secret[..secret.len() - 3]),
            "a mid-codepoint truncation must not expose the secret prefix: {visible}"
        );
    }

    #[test]
    fn secret_prefix_ending_at_an_interior_split_is_clamped() {
        let secret = "TOPSECRETVALUE".to_owned();
        let input = "helloTOPSECRETtrailing";
        let split = "helloTOPSECRET".len();
        assert!(split < input.len());
        // The full input does not end with a secret prefix, but the visible
        // prefix does, so the cut must still move to the secret's start.
        assert_eq!(
            clamp_split_for_secret_values(input, split, std::slice::from_ref(&secret)),
            "hello".len()
        );
    }

    #[test]
    fn secret_prefix_ending_at_a_shrunken_truncated_cut_is_clamped() {
        let secret = "TOPSECRETVALUE".to_owned();
        let input = "prefixTOPSECRETsk-";
        assert_eq!(input.len(), "prefixTOPSECRET".len() + "sk-".len());
        // The credential tail first moves the cut left to the end of the
        // secret prefix; the re-run prefix clamp must then strip that prefix.
        assert_eq!(
            safe_redacted_cut(input, input.len(), std::slice::from_ref(&secret), true),
            "prefix".len()
        );
        assert_eq!(
            clamp_truncated_redacted_tail(input, std::slice::from_ref(&secret)),
            "prefix".len()
        );
    }

    #[test]
    fn credential_strip_pulled_into_a_secret_prefix_clamps_back_to_its_start() {
        let marker = ["sk", "-"].concat();
        let secret = ["z", marker.as_str(), "SAMPLEVALUE"].concat();
        let prefix = "neutral-fill";
        let input = [prefix, secret.as_str(), "qq"].concat();
        // One byte past the secret end: the prefix clamps have nothing to
        // move at this cut yet.
        let split = prefix.len() + secret.len() + 1;
        assert_eq!(
            clamp_split_for_secret_values(input.as_str(), split, std::slice::from_ref(&secret)),
            split
        );
        // The credential strip pulls the cut left to the marker inside the
        // secret, one byte past the secret's start.
        assert_eq!(
            strip_trailing_incomplete_credential(input.as_str(), split),
            prefix.len() + 1
        );
        // A single pass would stop inside the secret and leak its first
        // byte; the fixpoint loop must keep clamping to the secret's start
        // so zero prefix bytes of the secret survive the cut.
        assert_eq!(
            safe_redacted_cut(input.as_str(), split, std::slice::from_ref(&secret), false),
            prefix.len()
        );
    }

    #[test]
    fn redacted_output_at_the_exact_cap_is_not_truncated() {
        let invocation = exec_redaction_invocation(SecretScope::in_memory());
        let payload = vec![b'x'; MAX_EXEC_OUTPUT_BYTES];
        let mut capture = OutputCapture::new(invocation.capture_limit);
        assert!(capture.push(PipeKind::Stdout, &payload));
        assert!(!capture.truncated);

        let output = capture.finish(None, false);
        let output = finish_script_output(output, &invocation);

        assert_eq!(output.stdout, payload);
        assert_eq!(output.stderr, Vec::<u8>::new());
        assert!(!output.truncated);
    }

    #[test]
    fn redaction_strips_an_incomplete_credential_prefix_at_the_output_cap() {
        let invocation = exec_redaction_invocation(SecretScope::in_memory());
        let filler_len = MAX_EXEC_OUTPUT_BYTES.saturating_sub(8);
        let mut payload = vec![b'#'; filler_len];
        let pem_header = concat!("-----BEGIN ", "PRIVATE KEY-----\n");
        payload.extend_from_slice(pem_header.as_bytes());
        let output = ScriptOutput::completed(Some(0), payload, Vec::new());

        let output = finish_script_output(output, &invocation);
        assert!(output.truncated);
        assert_eq!(output.stdout, vec![b'#'; filler_len]);
        assert_eq!(output.stderr, Vec::<u8>::new());
    }

    #[test]
    fn truncated_multiline_pem_private_key_body_is_fully_stripped() {
        let invocation = exec_redaction_invocation(SecretScope::in_memory());
        let filler = vec![b'#'; 32];
        let pem_body = concat!(
            "-----BEGIN ",
            "PRIVATE KEY-----\n",
            "placeholder-body-line-one\n",
            "placeholder-body-line-two\n"
        );
        let mut payload = filler.clone();
        payload.extend_from_slice(pem_body.as_bytes());
        let mut extra = payload.clone();
        extra.extend_from_slice(b"tail");

        // The capture stops inside the private-key body, before any END line:
        // the entire block must clamp back to the BEGIN marker.
        let mut capture = OutputCapture::new(payload.len());
        assert!(!capture.push(PipeKind::Stdout, &extra));
        assert!(capture.truncated);
        let output = finish_script_output(capture.finish(None, false), &invocation);

        assert!(output.truncated);
        assert_eq!(output.stdout, filler);
        assert_eq!(output.stderr, Vec::<u8>::new());
        assert!(!String::from_utf8_lossy(&output.stdout).contains("placeholder-body"));
    }

    #[test]
    fn non_utf8_stderr_cannot_bypass_the_stdout_safe_cut() {
        let secret = "u".repeat(48);
        let secret_values = [secret];
        let filler = vec![b'#'; 64];
        // A redacted stream whose capture stopped mid-secret keeps a trailing
        // prefix of the secret, exactly as the longer-than-lookahead pipeline
        // leaves it; only the trailing-prefix clamp can remove it.
        let partial_secret_bytes = 28;
        let mut stdout = filler.clone();
        stdout.extend_from_slice(&secret_values[0].as_bytes()[..partial_secret_bytes]);
        let stderr = b"err\xFF".to_vec();
        let raw_output_bytes = stdout.len() + stderr.len();
        let output = ScriptOutput::completed(Some(0), stdout, stderr);

        let bounded = bounded_redacted_script_output(
            output,
            MAX_EXEC_OUTPUT_BYTES,
            &secret_values,
            true,
            raw_output_bytes,
        );

        assert!(bounded.truncated);
        assert_eq!(bounded.stdout, filler);
        // The undecodable error stream is decoded and cut like any other
        // stream instead of pushing both streams past every secret-aware cut.
        assert_eq!(bounded.stderr, b"err".to_vec());
    }

    #[test]
    fn non_utf8_stdout_cannot_bypass_the_incomplete_pem_pass() {
        let mut stdout = Vec::new();
        stdout.extend_from_slice(b"prefix ");
        stdout.extend_from_slice(b"-----BEGIN ");
        stdout.extend_from_slice(b"PRIVATE KEY-----\n");
        stdout.extend_from_slice(b"syntheticbody\n");
        stdout.push(0xFF);

        let redacted = redact_incomplete_pem_bytes(stdout);

        let mut expected = b"prefix [REDACTED]\n".to_vec();
        expected.extend_from_slice(String::from_utf8_lossy(&[0xFF]).as_bytes());
        assert_eq!(redacted, expected);
    }

    #[test]
    fn truncated_two_byte_credential_prefixes_are_stripped() {
        for suffix in ["sk", "pk", "rk", "gh", "ey"] {
            let filler = vec![b'#'; 16];
            let mut payload = filler.clone();
            payload.extend_from_slice(suffix.as_bytes());
            let mut extra = payload.clone();
            extra.push(b'x');

            let invocation = exec_redaction_invocation(SecretScope::in_memory());
            let mut capture = OutputCapture::new(payload.len());
            assert!(!capture.push(PipeKind::Stdout, &extra));
            assert!(capture.truncated);
            let output = finish_script_output(capture.finish(None, false), &invocation);

            assert_eq!(output.stdout, filler, "prefix {suffix:?} leaked");
            assert_eq!(output.stderr, Vec::<u8>::new());
        }
    }

    #[test]
    fn canonical_invocation_digest_binds_the_script_path() {
        let environment = Vec::new();
        let first = canonical_invocation_sha256(
            Path::new("/workspace/first.sh"),
            &"00".repeat(32),
            &[],
            Path::new("/workspace"),
            &environment,
            30,
            1024,
        );
        let second = canonical_invocation_sha256(
            Path::new("/workspace/second.sh"),
            &"00".repeat(32),
            &[],
            Path::new("/workspace"),
            &environment,
            30,
            1024,
        );
        assert_ne!(first, second);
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
            inner.ttl = Duration::ZERO;
        }
        assert!(matches!(
            store.consume(&expiring),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn expired_grants_leave_a_replay_blocking_tombstone() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let original = request(directory.path(), "expired-replay");
        let issued = store.issue(original.clone()).unwrap();
        {
            let mut inner = store.inner.lock().unwrap();
            inner.ttl = Duration::ZERO;
        }

        let mut replay = original;
        replay.invocation_sha256 = "22".repeat(32);
        let error = store.issue(replay.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        let inner = store.inner.lock().unwrap();
        assert!(inner.closed.contains_key(&call_identity_key(&replay)));
        drop(inner);
        drop(issued);
    }

    #[test]
    fn unissued_revocation_expires_after_one_grant_ttl() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let revoked = request(directory.path(), "unissued-ttl");
        let before_revoke = Instant::now();
        store.revoke(&revoked).unwrap();

        let now = Instant::now();
        let tolerance = Duration::from_secs(1);
        let mut inner = store.inner.lock().unwrap();
        let identity = call_identity_key(&revoked);
        let expires_at = *inner.closed.get(&identity).unwrap();
        assert!(
            expires_at
                <= before_revoke
                    .checked_add(DEFAULT_GRANT_TTL.saturating_add(tolerance))
                    .unwrap()
        );
        assert!(expires_at < now.checked_add(CLOSED_TOMBSTONE_RETENTION).unwrap());

        prune_grants(&mut inner, now);
        assert!(inner.closed.contains_key(&identity));

        let after_ttl = now
            .checked_add(DEFAULT_GRANT_TTL.saturating_add(tolerance))
            .unwrap();
        prune_grants(&mut inner, after_ttl);
        assert!(!inner.closed.contains_key(&identity));
    }

    #[test]
    fn record_closed_re_records_a_lapsed_tombstone_for_a_fresh_ttl() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let revoked = request(directory.path(), "lapsed-tombstone-refresh");
        let identity = call_identity_key(&revoked);
        let now = Instant::now();
        {
            let mut inner = store.inner.lock().unwrap();
            // A tombstone whose retention already lapsed, with no intervening
            // store operation having pruned it away yet.
            inner.closed.insert(
                identity.clone(),
                now.checked_sub(Duration::from_millis(1)).unwrap(),
            );
        }
        {
            let mut inner = store.inner.lock().unwrap();
            record_closed(&mut inner, &revoked, now).unwrap();
            assert_eq!(
                inner.closed.get(&identity).copied(),
                now.checked_add(DEFAULT_GRANT_TTL)
            );
        }
        // The refreshed tombstone keeps refusing a re-issue inside the new
        // grant TTL window instead of expiring in the past.
        let error = store.issue(revoked).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    }

    #[test]
    fn key_mismatched_revocation_closes_the_identity_and_blocks_consume() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let original = request(directory.path(), "key-mismatch-close");
        let issued = store.issue(original.clone()).unwrap();
        let mut altered = original.clone();
        altered.invocation_sha256 = "77".repeat(32);

        store.revoke(&altered).unwrap();

        assert!(store.consume(&original).is_err());
        let inner = store.inner.lock().unwrap();
        assert!(
            !inner
                .grants
                .keys()
                .any(|request| call_identity_key(request) == call_identity_key(&original))
        );
        assert!(inner.closed.contains_key(&call_identity_key(&original)));
        drop(inner);
        drop(issued);
    }

    #[test]
    fn consume_rejects_an_explicitly_closed_identity_without_removing_its_grant() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let original = request(directory.path(), "explicitly-closed");
        let issued = store.issue(original.clone()).unwrap();
        store.inner.lock().unwrap().closed.insert(
            call_identity_key(&original),
            Instant::now()
                .checked_add(CLOSED_TOMBSTONE_RETENTION)
                .unwrap(),
        );

        let error = store.consume(&original).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("already closed")),
            "{error}"
        );
        assert!(store.inner.lock().unwrap().grants.contains_key(&original));
        drop(issued);
    }

    #[test]
    fn invalid_unissued_revocation_is_rejected_before_any_tombstone() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let invalid = ExecApprovalRequest::new(
            "session",
            std::fs::canonicalize(directory.path()).unwrap(),
            "not-a-digest",
            "11".repeat(32),
            "invalid-revocation",
        );

        let error = store.revoke(&invalid).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(store.inner.lock().unwrap().closed.is_empty());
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
            let expires_at = inner
                .closed
                .get_mut(&call_identity_key(&initial_request))
                .unwrap();
            *expires_at = Instant::now()
                .checked_add(CLOSED_TOMBSTONE_RETENTION)
                .unwrap();
        }
        let error = store.issue(initial_request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        // Beyond the retention window the tombstone is pruned instead of
        // wedging issuance forever. `Instant::now()` is representable even on
        // a freshly booted monotonic clock.
        {
            let mut inner = store.inner.lock().unwrap();
            let expires_at = inner
                .closed
                .get_mut(&call_identity_key(&initial_request))
                .unwrap();
            *expires_at = Instant::now();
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
                    Instant::now()
                        .checked_add(CLOSED_TOMBSTONE_RETENTION)
                        .unwrap(),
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
            // A consumed-grant tombstone expires on its own retention window,
            // independent of the grant TTL.
            inner.ttl = Duration::ZERO;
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
                    Instant::now()
                        .checked_add(CLOSED_TOMBSTONE_RETENTION)
                        .unwrap(),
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
    fn removing_a_non_created_target_keeps_the_current_claim_until_drop() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut first = ExecTabOwnership::with_registry("owner-a", Arc::clone(&registry)).unwrap();
        let mut second = ExecTabOwnership::with_registry("owner-b", Arc::clone(&registry)).unwrap();
        first.set_current("current-only").unwrap();

        assert!(!first.remove_created("not-created"));
        assert_eq!(first.current(), Some("current-only"));
        let error = second.set_current("current-only").unwrap_err();
        assert!(
            matches!(error, HermesError::Conflict(_)),
            "a refused creation removal must not release the current claim: {error}"
        );

        drop(first);
        second.set_current("current-only").unwrap();
        assert_eq!(second.current(), Some("current-only"));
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
    async fn approval_wait_reserves_a_tombstone_slot_at_saturation() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        {
            let mut inner = store.inner.lock().unwrap();
            for index in 0..MAX_CLOSED_TOMBSTONES.saturating_sub(1) {
                inner.closed.insert(
                    call_identity_key(&request(directory.path(), &format!("noise-{index}"))),
                    Instant::now()
                        .checked_add(CLOSED_TOMBSTONE_RETENTION)
                        .unwrap(),
                );
            }
        }
        let gate = ExecApprovalGate::new(store.clone());
        let waiter_request = request(directory.path(), "reserved-waiter");
        let (sender, receiver) = watch::channel(false);
        let waiting_gate = gate.clone();
        let waiting_request = waiter_request.clone();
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

        // The waiter reserves its tombstone before waiting for approval.
        let deadline = Instant::now().checked_add(Duration::from_secs(2)).unwrap();
        loop {
            {
                let inner = store.inner.lock().unwrap();
                if inner.pending.contains(&call_identity_key(&waiter_request)) {
                    break;
                }
            }
            assert!(
                Instant::now() < deadline,
                "the waiter never recorded its pending reservation"
            );
            tokio::task::yield_now().await;
        }

        // The reservation counts toward the bound: the closed set holds
        // MAX - 1 tombstones and the pending waiter consumes the last slot,
        // so a fresh issuance fails closed.
        let blocked = request(directory.path(), "blocked-by-reservation");
        let error = store.issue(blocked).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        sender.send(true).unwrap();
        let error = task.await.unwrap().unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        {
            let inner = store.inner.lock().unwrap();
            assert!(inner.pending.is_empty());
            assert_eq!(inner.closed.len(), MAX_CLOSED_TOMBSTONES);
            assert!(
                inner
                    .closed
                    .contains_key(&call_identity_key(&waiter_request))
            );
        }
        assert!(store.issue(waiter_request).is_err());
    }

    #[tokio::test]
    async fn approval_wait_converts_its_reserved_slot_into_the_issued_grant() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        {
            let mut inner = store.inner.lock().unwrap();
            for index in 0..MAX_CLOSED_TOMBSTONES.saturating_sub(1) {
                inner.closed.insert(
                    call_identity_key(&request(directory.path(), &format!("noise-{index}"))),
                    Instant::now()
                        .checked_add(CLOSED_TOMBSTONE_RETENTION)
                        .unwrap(),
                );
            }
        }
        let gate = ExecApprovalGate::new(store.clone());
        let waiter_request = request(directory.path(), "converted-waiter");
        let issuing_gate = gate.clone();
        let issuing_request = waiter_request.clone();
        let (_sender, receiver) = watch::channel(false);
        let grant = gate
            .wait_and_consume(
                &waiter_request,
                async move { issuing_gate.store().issue(issuing_request) },
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap();
        assert_eq!(grant.request(), &waiter_request);

        let inner = store.inner.lock().unwrap();
        assert!(inner.pending.is_empty());
        assert!(inner.grants.is_empty());
        assert_eq!(inner.closed.len(), MAX_CLOSED_TOMBSTONES);
        assert!(
            inner
                .closed
                .contains_key(&call_identity_key(&waiter_request))
        );
    }

    #[tokio::test]
    async fn approval_wait_fails_closed_at_full_tombstone_saturation() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        {
            let mut inner = store.inner.lock().unwrap();
            for index in 0..MAX_CLOSED_TOMBSTONES {
                inner.closed.insert(
                    call_identity_key(&request(directory.path(), &format!("noise-{index}"))),
                    Instant::now()
                        .checked_add(CLOSED_TOMBSTONE_RETENTION)
                        .unwrap(),
                );
            }
        }
        let gate = ExecApprovalGate::new(store.clone());
        let waiter_request = request(directory.path(), "saturated-waiter");
        let (_sender, receiver) = watch::channel(false);
        let error = gate
            .wait_and_consume(
                &waiter_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        let inner = store.inner.lock().unwrap();
        assert!(inner.pending.is_empty());
        assert_eq!(inner.closed.len(), MAX_CLOSED_TOMBSTONES);
        assert!(
            !inner
                .closed
                .contains_key(&call_identity_key(&waiter_request))
        );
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

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn browser_exec_rejects_a_tampered_script_and_revokes_the_grant() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("approved.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::write(directory.path().join("tampered.sh"), b"#!/bin/sh\nexit 1\n").unwrap();
        let ctx = tool_context(
            directory.path(),
            "tampered-script",
            SecretScope::in_memory(),
        );
        let gate = Arc::new(ExecApprovalGate::default());
        let tool = BrowserExecTool::new(
            Arc::new(MockScriptRunner::new(ScriptOutput::completed(
                Some(0),
                Vec::new(),
                Vec::new(),
            ))),
            Arc::clone(&gate),
        );
        let approved_args = json!({"script": "approved.sh"});
        let prepared = tool
            .prepare_approval(&approved_args, &ctx)
            .unwrap()
            .unwrap();
        prepared.grant.issue().unwrap();

        let error = tool
            .execute(json!({"script": "tampered.sh"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let inner = gate.store().inner.lock().unwrap();
        assert!(inner.grants.is_empty());
        assert!(
            inner
                .closed
                .keys()
                .any(|(session, _, call)| session == "session" && call == "tampered-script")
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn browser_exec_revokes_the_grant_when_preparation_fails_after_peek() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("approved.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
        let ctx = tool_context(
            directory.path(),
            "failed-preparation",
            SecretScope::in_memory(),
        );
        let gate = Arc::new(ExecApprovalGate::default());
        let tool = BrowserExecTool::new(
            Arc::new(MockScriptRunner::new(ScriptOutput::completed(
                Some(0),
                Vec::new(),
                Vec::new(),
            ))),
            Arc::clone(&gate),
        );
        let approved_args = json!({"script": "approved.sh"});
        let prepared = tool
            .prepare_approval(&approved_args, &ctx)
            .unwrap()
            .unwrap();
        prepared.grant.issue().unwrap();

        assert!(
            tool.execute(
                json!({"script": "approved.sh", "cwd": "missing-directory"}),
                &ctx
            )
            .await
            .is_err()
        );
        let inner = gate.store().inner.lock().unwrap();
        assert!(inner.grants.is_empty());
        assert!(
            inner
                .closed
                .keys()
                .any(|(session, _, call)| session == "session" && call == "failed-preparation")
        );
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

        // A `#!` script spawns through a transient descriptor opened with
        // close-on-exec and cleared only under the spawn lock; the sealed
        // descriptor is never mutated and keeps its flags after it drops.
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
    fn materialized_script_equality_binds_the_approved_digest() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let script = resolve_and_read_script(&policy, Path::new("run.sh")).unwrap();
        let materialized = materialize_approved_script(&script).unwrap();
        let clone = materialized.clone();
        assert_eq!(materialized, clone);

        let mut distinct = materialized.clone();
        distinct.sha256 = "11".repeat(32);
        assert_ne!(materialized, distinct);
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
        // Their argv[0] is still pinned to the sealed memfd path: a caller's
        // mutable program path must never reach `execve`.
        std::fs::write(directory.path().join("run.bin"), b"\x7fELF-payload").unwrap();
        let direct = resolve_and_read_script(&policy, Path::new("run.bin")).unwrap();
        let materialized_direct = materialize_approved_script(&direct).unwrap();
        let materialized_direct_path = materialized_direct.path().to_path_buf();
        let mut direct_invocation = ScriptInvocation::new(
            vec![OsString::from("program")],
            directory.path().to_path_buf(),
        )
        .with_approved_script(materialized_direct);
        let direct_window = prepare_approved_spawn(&mut direct_invocation).unwrap();
        assert!(direct_window.descriptor.is_none());
        assert_eq!(
            direct_invocation.argv[0].as_os_str(),
            materialized_direct_path.as_os_str(),
            "a direct-exec spawn must rewrite its program to the approved copy"
        );
        assert_ne!(direct_invocation.argv[0], OsString::from("program"));
        assert!(
            SCRIPT_SPAWN_LOCK.try_lock().is_err(),
            "a direct-exec spawn must hold the serialization lock"
        );

        // Dropping the direct-exec window releases the lock.
        drop(direct_window);
        assert!(SCRIPT_SPAWN_LOCK.try_lock().is_ok());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn direct_exec_argv0_cannot_bypass_the_materialized_copy() {
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("bypass-marker");
        let bypass = directory.path().join("bypass.sh");
        std::fs::write(
            &bypass,
            format!("#!/bin/sh\nprintf bypass > '{}'\n", marker.display()),
        )
        .unwrap();
        std::fs::set_permissions(&bypass, std::fs::Permissions::from_mode(0o755)).unwrap();

        // `/bin/sh` is a genuine ELF payload, so it takes the direct-exec
        // branch. Its bytes are sealed in a memfd while argv[0] deliberately
        // points at the attacker-controlled script.
        let executable = PathBuf::from("/bin/sh");
        let bytes = std::fs::read(&executable).unwrap();
        assert!(!bytes.starts_with(b"#!"));
        let sha256 = hex::encode(Sha256::digest(&bytes));
        let script = ResolvedExecScript {
            path: executable.clone(),
            bytes,
            sha256,
            _source_file: std::fs::File::open(&executable).unwrap(),
        };
        let approved = materialize_approved_script(&script).unwrap();
        assert!(approved.spawn_program().unwrap().is_none());
        assert!(approved.path().starts_with("/proc/self/fd/"));

        let arguments = [
            bypass.as_os_str().to_owned(),
            OsString::from("-c"),
            OsString::from("exit 0"),
        ];
        let mut invocation =
            ScriptInvocation::new(arguments.to_vec(), directory.path().to_path_buf())
                .with_approved_script(approved.clone());
        let window = prepare_approved_spawn(&mut invocation).unwrap();
        assert_eq!(invocation.argv[0].as_os_str(), approved.path().as_os_str());
        assert_ne!(invocation.argv[0].as_os_str(), bypass.as_os_str());
        drop(window);

        // End to end: a bypassed argv[0] would run the on-disk script and
        // create the marker; the pinned direct-exec payload cannot.
        let invocation = ScriptInvocation::new(arguments.to_vec(), directory.path().to_path_buf())
            .with_approved_script(approved);
        let output = TokioScriptRunner::new().run(invocation).await.unwrap();
        assert_eq!(output.exit_code, Some(0));
        assert!(!output.timed_out);
        assert!(
            !marker.exists(),
            "direct-exec spawned the caller's mutable argv[0]"
        );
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

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn approved_script_runner_refuses_unapproved_invocation() {
        let directory = tempfile::tempdir().unwrap();
        let runner = TokioScriptRunner::requiring_approved_script();
        let invocation = ScriptInvocation::new(
            vec![
                OsString::from("/bin/sh"),
                OsString::from("-c"),
                OsString::from("true"),
            ],
            directory.path().to_path_buf(),
        );
        let error = runner.run(invocation).await.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }
}
