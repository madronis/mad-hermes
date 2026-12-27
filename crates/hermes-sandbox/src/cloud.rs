//! SSRF-guarded cloud sandbox terminal backends.
//!
//! Three production-hardened [`hermes_terminal::TerminalBackend`]
//! implementations - [`ModalTerminal`], [`DaytonaTerminal`], and
//! [`VercelSandboxTerminal`] - run commands inside remote sandbox services.
//! Every backend:
//!
//! - validates its API base URL against the fail-closed
//!   [`hermes_security::SsrfPolicy`] at construction and re-resolves and
//!   pins each request URL, refusing redirects entirely
//!   (`reqwest::redirect::Policy::none()`);
//! - never exposes credentials through `Debug`, which renders every token
//!   as `[REDACTED]`;
//! - redacts the backend's own credentials from every lifecycle failure and
//!   health-probe failure, so a provider echoing a configured credential back
//!   inside an error body preview can never leak it through the returned
//!   [`HermesError`] (health probes send no authentication headers, but their
//!   errors are scoped to the configured credentials for URL/body redaction);
//! - coalesces blocking DNS lookups per host, port, and SSRF posture and
//!   supervises every blocking resolver, so one stalled host holds at most
//!   one permit and is abandoned at the lookup timeout instead of wedging
//!   the shared pool;
//! - bounds response bodies to [`MAX_CLOUD_BODY_BYTES`] with combined
//!   head-and-tail output capture and secret redaction; and
//! - tracks an explicit sandbox lifecycle through
//!   [`CloudSandboxBackend::create_sandbox`] and
//!   [`CloudSandboxBackend::destroy_sandbox`], failing closed to an
//!   `Uncertain` state when a dispatched creation cannot be confirmed,
//!   treating a deletion retry's `404 Not Found` as success, and refusing
//!   executions while a sandbox is creating, destroying, or uncertain
//!   instead of silently routing them to a configured or missing sandbox
//!   id.
//!
//! The default SSRF posture refuses loopback, private, and metadata
//! destinations. `ModalTerminal::with_allow_loopback_for_tests` (and its
//! test-only siblings, available only inside this crate's own tests)
//! relaxes the address checks so local Axum mock servers can exercise the
//! full request/response lifecycle; it must never be enabled against
//! untrusted input.

use std::collections::HashMap;
use std::fmt::{self, Formatter};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope, TerminalBackendKind};
use hermes_security::{Redactor, SsrfPolicy, reqwest_client_builder_with_extra_ca};
use hermes_terminal::{
    ExecOutput, ExecRequest, MAX_TIMEOUT_SECS, TerminalBackend, capture_bounded,
};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Method, Response, StatusCode, redirect};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use url::{Host, Url};
use zeroize::{Zeroize, Zeroizing};

/// Maximum bytes read from a single cloud sandbox HTTP response body.
///
/// The envelope bound is deliberately larger than the combined output default
/// so a response carrying two near-limit streams still parses.
pub const MAX_CLOUD_BODY_BYTES: usize = 1024 * 1024;

/// Default combined `stdout` + `stderr` output capture bound for cloud
/// executions, used when an [`ExecRequest`] carries no explicit
/// `max_output_bytes`.
pub const DEFAULT_CLOUD_OUTPUT_BYTES: usize = 256 * 1024;

/// Default request timeout in seconds for cloud sandbox calls.
pub const DEFAULT_CLOUD_TIMEOUT_SECS: u64 = 60;

/// Placeholder rendered for every credential field in `Debug` output.
const REDACTED: &str = "[REDACTED]";

/// Maximum concurrent blocking DNS lookups across cloud sandbox requests.
const DNS_LOOKUP_CONCURRENCY: usize = 16;

/// Timeout applied separately to acquiring a DNS lookup slot, awaiting DNS
/// resolution, and supervising the blocking resolver once it stalls.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum number of distinct hosts with an in-flight blocking DNS lookup.
///
/// Concurrent callers for the same host, port, and SSRF posture share one
/// lookup and one semaphore permit, so a single stalled host can never occupy
/// more than one of the [`DNS_LOOKUP_CONCURRENCY`] global permits, and every
/// stalled lookup is abandoned at the supervision timeout so the registry
/// drains instead of wedging new hosts out.
const MAX_INFLIGHT_DNS_HOSTS: usize = 16;

/// Supervision deadline override, in milliseconds, for blocking DNS lookups.
/// Zero keeps [`DNS_LOOKUP_TIMEOUT`]; tests shrink it so the abandonment
/// path is exercised deterministically instead of after real seconds.
#[cfg(test)]
static TEST_DNS_SUPERVISION_TIMEOUT_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Deadline after which a stalled blocking DNS lookup is abandoned: its
/// registry entry is evicted and its permit released, even though the OS
/// lookup may still hang.
fn dns_supervision_timeout() -> Duration {
    #[cfg(test)]
    let override_millis = TEST_DNS_SUPERVISION_TIMEOUT_MS.load(Ordering::SeqCst);
    #[cfg(not(test))]
    let override_millis = 0_u64;
    if override_millis > 0 {
        Duration::from_millis(override_millis)
    } else {
        DNS_LOOKUP_TIMEOUT
    }
}

/// TCP/TLS connect timeout applied to pinned cloud sandbox HTTP clients.
const CLOUD_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Lifecycle and execution surface shared by every cloud sandbox backend.
///
/// Backends additionally implement [`hermes_terminal::TerminalBackend`], so
/// they can be wired anywhere a terminal is accepted; [`CloudSandboxBackend`]
/// adds the cloud-specific lifecycle (named execution, health probes, and
/// sandbox creation or destruction) on top.
#[async_trait]
pub trait CloudSandboxBackend: TerminalBackend {
    /// Stable backend label used in diagnostics, errors, and structured
    /// output.
    fn name(&self) -> &str;

    /// Execute `req` on the backend and return bounded, redacted output.
    ///
    /// Request `timeout_secs` and `max_output_bytes` overrides are clamped to
    /// the backend limits. Caller-supplied working directories and environment
    /// overrides are rejected because they refer to the caller's host, not the
    /// remote sandbox.
    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput>;

    /// Probe the backend health endpoint.
    ///
    /// Fails with an error when the endpoint is unreachable or answers with a
    /// non-success status.
    async fn health_check(&self) -> HermesResult<()>;

    /// Create a fresh server-side sandbox and start tracking it.
    ///
    /// Refuses to run while a sandbox created earlier is active,
    /// transitioning, or in an uncertain creation state; reconcile and clear
    /// the uncertain state first.
    async fn create_sandbox(&self) -> HermesResult<String>;

    /// Destroy the tracked sandbox, returning whether one existed.
    ///
    /// When the destroy request fails, the sandbox stays tracked so the
    /// caller can retry, except for `404 Not Found`, which confirms an
    /// already-completed deletion and cleanly releases the slot.
    async fn destroy_sandbox(&self) -> HermesResult<bool>;

    /// Identifier of the sandbox created by
    /// [`CloudSandboxBackend::create_sandbox`], if one is active.
    fn sandbox_id(&self) -> Option<String>;

    /// Clear an uncertain creation state after reconciling the provider out
    /// of band.
    ///
    /// A create that was dispatched but produced no confirmed identifier
    /// leaves the backend refusing further creates. Callers must inspect and
    /// clean up any provider-side sandbox first, then call this to allow a new
    /// creation attempt. Returns `true` when an uncertain state was cleared.
    fn clear_uncertain_state(&self) -> bool {
        false
    }
}

/// Wire contract for execution responses shared by all backends.
///
/// Accepts snake-case (`stdout`, `exit_code`) as well as camel-case
/// (`exitCode`) envelopes, and `output`/`result` as aliases for the standard
/// output stream. `exit_code` is required; missing streams default to empty.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CloudExecResponse {
    #[serde(default, alias = "output", alias = "result")]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(alias = "exit_code")]
    exit_code: i32,
}

/// Limits and request-scoped redaction applied to one cloud execution.
struct CloudExecOptions<'a> {
    timeout_secs: u64,
    max_output_bytes: usize,
    secrets: Option<&'a SecretScope>,
}

/// Wire contract for sandbox creation responses.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateSandboxResponse {
    #[serde(alias = "id", alias = "sandbox_id")]
    sandbox_id: String,
}

/// Body bytes retained from one cloud HTTP response.
struct BoundedBody {
    bytes: Vec<u8>,
    truncated: bool,
}

/// Server-side sandbox tracked across create/destroy lifecycle calls.
///
/// State transitions are reserved atomically via RAII guards so concurrent
/// calls cannot race and dropped futures cannot wedge the slot:
/// `Idle -> Creating -> Active(id)` is used when creation is confirmed. A
/// creation request that was never dispatched, or that the provider
/// definitely rejected, rolls back to `Idle`; a dispatched creation whose
/// outcome is unknown transitions to `Uncertain` so another create cannot
/// silently spawn an orphaned sandbox. Destruction is
/// `Active(id) -> Destroying -> Idle`, restored to `Active(id)` on failure.
#[derive(Default)]
struct SandboxSlot {
    state: Mutex<SandboxState>,
}

#[derive(Default)]
enum SandboxState {
    #[default]
    Idle,
    Creating,
    Active(String),
    Destroying,
    Uncertain(String),
}

/// Diagnostic reason recorded when a dispatched creation has no confirmed id.
const UNCONFIRMED_CREATION_REASON: &str =
    "sandbox creation request was dispatched but no sandbox id was confirmed";

/// Classification of a reserved creation attempt when its guard is dropped.
enum CreationOutcome {
    NotDispatched,
    DefinitelyRejected,
    Uncertain(String),
}

/// Rolls a `Creating` [`SandboxSlot`] back to `Idle` unless the creation
/// request was dispatched without proof that no sandbox was created, in which
/// case it leaves the slot `Uncertain`.
struct ReserveGuard<'a> {
    slot: &'a SandboxSlot,
    armed: bool,
    dispatched: Arc<AtomicBool>,
    outcome: CreationOutcome,
}

impl ReserveGuard<'_> {
    /// Record that the creation request is being dispatched to the provider.
    ///
    /// Until a successful response is committed or a definite rejection is
    /// recorded, dropping the guard now leaves the slot `Uncertain`.
    fn mark_dispatched(&mut self) {
        self.dispatched.store(true, Ordering::SeqCst);
        if matches!(&self.outcome, CreationOutcome::NotDispatched) {
            self.outcome = CreationOutcome::Uncertain(UNCONFIRMED_CREATION_REASON.to_owned());
        }
    }

    /// Record that the provider explicitly rejected creation, so no sandbox
    /// exists and the slot can safely return to `Idle`.
    fn mark_definitely_rejected(&mut self) {
        self.outcome = CreationOutcome::DefinitelyRejected;
    }

    /// Record why the dispatched creation cannot be confirmed.
    fn mark_uncertain(&mut self, reason: impl Into<String>) {
        self.outcome = CreationOutcome::Uncertain(reason.into());
    }

    /// Shared flag set immediately before the creation request is sent.
    fn dispatch_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.dispatched)
    }

    /// Promote the reserved slot to `Active` with the created identifier.
    fn commit(mut self, sandbox_id: String) {
        self.armed = false;
        self.slot.commit(sandbox_id);
    }
}

impl Drop for ReserveGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        match &self.outcome {
            CreationOutcome::DefinitelyRejected => self.slot.rollback(),
            CreationOutcome::Uncertain(reason) => self.slot.mark_uncertain(reason.clone()),
            CreationOutcome::NotDispatched => {
                if self.dispatched.load(Ordering::SeqCst) {
                    self.slot
                        .mark_uncertain(UNCONFIRMED_CREATION_REASON.to_owned());
                } else {
                    self.slot.rollback();
                }
            }
        }
    }
}

/// Restores a `Destroying` [`SandboxSlot`] back to `Active` unless finished.
struct DestroyGuard<'a> {
    slot: &'a SandboxSlot,
    sandbox_id: Option<String>,
}

impl DestroyGuard<'_> {
    /// Identifier of the sandbox currently being destroyed.
    fn sandbox_id(&self) -> &str {
        self.sandbox_id.as_deref().unwrap_or("")
    }

    /// Complete destruction and transition the slot to `Idle`.
    fn finish(mut self) {
        self.sandbox_id = None;
        self.slot.finish_destroy();
    }
}

impl Drop for DestroyGuard<'_> {
    fn drop(&mut self) {
        if let Some(sandbox_id) = self.sandbox_id.take() {
            self.slot.restore(sandbox_id);
        }
    }
}

impl SandboxSlot {
    /// Reserve the slot for creation, refusing when one is already active,
    /// transitioning, or uncertain.
    ///
    /// Dropping the returned guard without calling [`ReserveGuard::commit`]
    /// rolls the slot back to `Idle` only when the request was never
    /// dispatched or was definitely rejected.
    fn reserve(&self) -> HermesResult<ReserveGuard<'_>> {
        let mut state = self.lock()?;
        if matches!(*state, SandboxState::Idle) {
            *state = SandboxState::Creating;
            Ok(ReserveGuard {
                slot: self,
                armed: true,
                dispatched: Arc::new(AtomicBool::new(false)),
                outcome: CreationOutcome::NotDispatched,
            })
        } else if let SandboxState::Uncertain(reason) = &*state {
            Err(HermesError::Conflict(format!(
                "a previous sandbox creation outcome is uncertain ({reason}); reconcile the provider and call clear_uncertain_state before creating another sandbox"
            )))
        } else {
            Err(HermesError::Validation(
                "a cloud sandbox is already active or transitioning; wait or call destroy_sandbox first"
                    .to_owned(),
            ))
        }
    }

    /// Promote a reserved slot to `Active` with the created identifier.
    fn commit(&self, sandbox_id: String) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Creating)
        {
            *state = SandboxState::Active(sandbox_id);
        }
    }

    /// Return a creation attempt that definitely created nothing to `Idle`.
    fn rollback(&self) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Creating)
        {
            *state = SandboxState::Idle;
        }
    }

    /// Mark a dispatched creation as unconfirmed so further creates fail
    /// closed until an operator reconciles the provider.
    fn mark_uncertain(&self, reason: String) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Creating)
        {
            *state = SandboxState::Uncertain(reason);
        }
    }

    /// Clear an `Uncertain` state after out-of-band provider reconciliation.
    ///
    /// Returns `true` when an uncertain state was cleared. A poisoned state
    /// lock is recovered instead of being reported as "nothing to clear",
    /// because this is the operator-driven recovery path for a slot a
    /// panicked lifecycle call left wedged in `Uncertain`.
    fn clear_uncertain(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*state, SandboxState::Uncertain(_)) {
            *state = SandboxState::Idle;
            self.state.clear_poison();
            true
        } else {
            false
        }
    }

    /// Identifier of the sandbox an execution must target, refusing to
    /// guess while the slot is transitioning or its creation outcome is
    /// unknown.
    ///
    /// Returns `Ok(None)` only when the slot is `Idle` and `Ok(Some(id))`
    /// when one sandbox is active. `Creating`, `Destroying`, and `Uncertain`
    /// fail with `Conflict` so an execution can never silently fall back to
    /// a configured or missing sandbox id mid-transition, and a poisoned
    /// state lock fails the same way instead of reporting no sandbox.
    fn execution_id(&self) -> HermesResult<Option<String>> {
        let state = self
            .state
            .lock()
            .map_err(|_| HermesError::Conflict("cloud sandbox state lock poisoned".to_owned()))?;
        match &*state {
            SandboxState::Idle => Ok(None),
            SandboxState::Active(id) => Ok(Some(id.clone())),
            SandboxState::Creating | SandboxState::Destroying => Err(HermesError::Conflict(
                "a cloud sandbox is transitioning between lifecycle states; wait for the creation or destruction to finish before executing"
                    .to_owned(),
            )),
            SandboxState::Uncertain(_) => Err(HermesError::Conflict(
                "a previous sandbox creation outcome is uncertain; reconcile the provider and call clear_uncertain_state before executing"
                    .to_owned(),
            )),
        }
    }

    /// Identifier of the active sandbox, if any.
    fn active_id(&self) -> Option<String> {
        let Ok(state) = self.state.lock() else {
            return None;
        };
        match &*state {
            SandboxState::Active(id) => Some(id.clone()),
            _ => None,
        }
    }

    /// Take the active sandbox for destruction, marking the slot `Destroying`.
    ///
    /// Returns `Ok(None)` (without touching the state) when no sandbox is active.
    /// Dropping the returned guard without calling [`DestroyGuard::finish`]
    /// restores the slot to `Active`. A poisoned state lock is an error.
    fn take_active(&self) -> HermesResult<Option<DestroyGuard<'_>>> {
        let mut state = self.lock()?;
        match std::mem::replace(&mut *state, SandboxState::Destroying) {
            SandboxState::Active(id) => Ok(Some(DestroyGuard {
                slot: self,
                sandbox_id: Some(id),
            })),
            other => {
                *state = other;
                Ok(None)
            }
        }
    }

    /// Transition a `Destroying` slot to `Idle` once deletion succeeds.
    fn finish_destroy(&self) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Destroying)
        {
            *state = SandboxState::Idle;
        }
    }

    /// Restore a sandbox whose destruction request failed or was cancelled.
    fn restore(&self, sandbox_id: String) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Destroying)
        {
            *state = SandboxState::Active(sandbox_id);
        }
    }

    fn lock(&self) -> HermesResult<std::sync::MutexGuard<'_, SandboxState>> {
        self.state
            .lock()
            .map_err(|_| HermesError::Tool("cloud sandbox state lock poisoned".to_owned()))
    }
}

/// Connection settings for the Modal serverless sandbox backend.
#[derive(Clone)]
pub struct ModalConfig {
    /// Modal REST API base URL, for example `https://api.modal.com`.
    pub api_base_url: String,
    /// Modal workspace name used in run paths.
    pub workspace: String,
    /// Modal app name used in run paths.
    pub app_name: String,
    /// Container image requested for created sandboxes.
    pub image: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Modal key id sent as the `modal-key-id` header.
    pub token_id: Option<String>,
    /// Modal key secret sent as the `modal-key-secret` header.
    pub token_secret: Option<String>,
    /// Bearer token used when the key id/secret pair is absent.
    pub bearer_token: Option<String>,
}

impl ModalConfig {
    /// Create a config with the default image, timeout, and no credentials.
    pub fn new(
        api_base_url: impl Into<String>,
        workspace: impl Into<String>,
        app_name: impl Into<String>,
    ) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            workspace: workspace.into(),
            app_name: app_name.into(),
            image: "python:3.12".to_owned(),
            timeout_secs: DEFAULT_CLOUD_TIMEOUT_SECS,
            token_id: None,
            token_secret: None,
            bearer_token: None,
        }
    }

    /// Set the container image for created sandboxes.
    #[must_use]
    pub fn with_image(mut self, image: impl Into<String>) -> Self {
        self.image = image.into();
        self
    }

    /// Set the request timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Authenticate with a Modal key id/secret pair, clearing any bearer token.
    #[must_use]
    pub fn with_modal_keys(
        mut self,
        token_id: impl Into<String>,
        token_secret: impl Into<String>,
    ) -> Self {
        self.token_id = Some(token_id.into());
        self.token_secret = Some(token_secret.into());
        self.bearer_token = None;
        self
    }

    /// Authenticate with a bearer token instead of a key pair, clearing any key pair.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self.token_id = None;
        self.token_secret = None;
        self
    }

    /// API base URL without a trailing slash.
    fn base_prefix(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// Validate the config against the SSRF policy and path rules.
    ///
    /// When any credential field is set, the authentication headers and
    /// credential scope are validated too, so a blank or partial key pair
    /// surfaces at construction instead of wedging the first authenticated
    /// request; a config with no credentials at all still constructs so
    /// unauthenticated health probes keep working.
    fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_base_url("modal", &self.api_base_url, allow_private)?;
        validate_path_segment("modal", "workspace", &self.workspace)?;
        validate_path_segment("modal", "app name", &self.app_name)?;
        validate_label("modal", "image", &self.image)?;
        validate_timeout("modal", self.timeout_secs)?;
        if self.token_id.is_some() || self.token_secret.is_some() || self.bearer_token.is_some() {
            self.auth_headers()?;
            self.credential_scope()?;
        }
        Ok(())
    }

    /// Build the authentication headers, refusing configurations without
    /// credentials. A complete manually populated key pair takes precedence
    /// over a bearer token; builder methods keep the modes mutually exclusive.
    fn auth_headers(&self) -> HermesResult<HeaderMap> {
        if let (Some(token_id), Some(token_secret)) = (&self.token_id, &self.token_secret) {
            let token_id = non_empty_trimmed(token_id, "modal token id")?;
            let token_secret = non_empty_trimmed(token_secret, "modal token secret")?;
            let mut headers = HeaderMap::new();
            insert_header(&mut headers, "modal-key-id", token_id)?;
            insert_header(&mut headers, "modal-key-secret", token_secret)?;
            Ok(headers)
        } else if self.token_id.is_some() || self.token_secret.is_some() {
            Err(HermesError::Validation(
                "modal backend requires both a token id and a token secret".to_owned(),
            ))
        } else if let Some(token) = &self.bearer_token {
            bearer_headers(non_empty_trimmed(token, "modal bearer token")?)
        } else {
            Err(HermesError::Validation(
                "modal backend requires credentials: configure a token id/secret pair or a bearer token"
                    .to_owned(),
            ))
        }
    }

    /// In-memory redaction scope covering every credential the active
    /// authentication mode can send, mirroring [`ModalConfig::auth_headers`]
    /// precedence: a complete key pair excludes a leftover bearer token, so
    /// an ignored token - blank or not - can never wedge the scope.
    ///
    /// Authenticated sandbox lifecycle requests redact their failures against
    /// this scope, so a provider echoing one of the credentials back inside
    /// an error body preview always returns `[REDACTED]`.
    fn credential_scope(&self) -> HermesResult<SecretScope> {
        let credentials: &[(&'static str, Option<&str>)] =
            if self.token_id.is_some() && self.token_secret.is_some() {
                &[
                    ("MODAL_TOKEN_ID", self.token_id.as_deref()),
                    ("MODAL_TOKEN_SECRET", self.token_secret.as_deref()),
                ]
            } else {
                &[
                    ("MODAL_TOKEN_ID", self.token_id.as_deref()),
                    ("MODAL_TOKEN_SECRET", self.token_secret.as_deref()),
                    ("MODAL_BEARER_TOKEN", self.bearer_token.as_deref()),
                ]
            };
        build_credential_scope(credentials)
    }
}

impl fmt::Debug for ModalConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalConfig")
            .field("api_base_url", &RedactedUrlDebug(&self.api_base_url))
            .field("workspace", &self.workspace)
            .field("app_name", &self.app_name)
            .field("image", &self.image)
            .field("timeout_secs", &self.timeout_secs)
            .field("token_id", &RedactedDebug(&self.token_id))
            .field("token_secret", &RedactedDebug(&self.token_secret))
            .field("bearer_token", &RedactedDebug(&self.bearer_token))
            .finish()
    }
}

impl Drop for ModalConfig {
    fn drop(&mut self) {
        // Overwrite every credential buffer so freed memory does not retain
        // keys after the config goes away, while the public fields stay
        // plain `Option<String>` for source compatibility.
        if let Some(secret) = &mut self.token_id {
            secret.zeroize();
        }
        if let Some(secret) = &mut self.token_secret {
            secret.zeroize();
        }
        if let Some(secret) = &mut self.bearer_token {
            secret.zeroize();
        }
    }
}

/// Modal serverless sandbox backend.
///
/// Execution posts to `/v1/run/{workspace}/{app_name}`; sandbox lifecycle
/// calls use `/v1/sandboxes` and health probes use `/v1/health`.
pub struct ModalTerminal {
    config: ModalConfig,
    allow_private: bool,
    sandbox: SandboxSlot,
}

impl ModalTerminal {
    /// Construct a Modal backend with the fail-closed SSRF policy.
    ///
    /// Refuses loopback, private, and metadata API base URLs.
    pub fn new(config: ModalConfig) -> HermesResult<Self> {
        Self::build(config, false)
    }

    /// Construct a Modal backend allowing loopback and private targets.
    ///
    /// Intended exclusively for local mock-server tests; scheme and embedded
    /// credential checks still apply. Compiled only for this crate's own
    /// tests so production builds can never relax the SSRF policy.
    #[cfg(test)]
    pub fn with_allow_loopback_for_tests(
        config: ModalConfig,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        Self::build(config, allow_loopback)
    }

    fn build(config: ModalConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            sandbox: SandboxSlot::default(),
        })
    }

    /// Configuration backing this terminal (credentials redacted in `Debug`).
    #[must_use]
    pub fn config(&self) -> &ModalConfig {
        &self.config
    }

    /// Clear an uncertain creation state after reconciling Modal out of band.
    ///
    /// Returns `true` when an uncertain state was cleared.
    pub fn clear_uncertain_state(&self) -> bool {
        self.sandbox.clear_uncertain()
    }
}

impl fmt::Debug for ModalTerminal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalTerminal")
            .field("config", &self.config)
            .field("allow_private", &self.allow_private)
            .field("sandbox_id", &self.sandbox.active_id())
            .finish()
    }
}

#[async_trait]
impl TerminalBackend for ModalTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Modal
    }

    fn max_timeout_secs(&self) -> u64 {
        self.config.timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(DEFAULT_CLOUD_OUTPUT_BYTES)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        self.exec(req.clone()).await
    }
}

#[async_trait]
impl CloudSandboxBackend for ModalTerminal {
    fn name(&self) -> &str {
        "modal"
    }

    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput> {
        validate_cloud_exec_request(&req, "modal")?;
        let headers = self.config.auth_headers()?;
        let timeout_secs = clamp_cloud_timeout(req.timeout_secs, self.max_timeout_secs());
        let bound = clamp_cloud_output(
            req.max_output_bytes,
            self.max_output_bytes()
                .unwrap_or(DEFAULT_CLOUD_OUTPUT_BYTES),
        );
        let merged_secrets =
            merge_secret_scopes(&self.config.credential_scope()?, req.secrets.as_deref())?;
        let mut body = json!({
            "command": req.command,
            "env": req.env,
            "timeout_secs": timeout_secs,
        });
        if let Some(sandbox_id) = self.sandbox.execution_id()?
            && let Some(fields) = body.as_object_mut()
        {
            fields.insert("sandbox_id".to_owned(), json!(sandbox_id));
        }
        let url = format!(
            "{}/v1/run/{}/{}",
            self.config.base_prefix(),
            self.config.workspace,
            self.config.app_name
        );
        exec_via_cloud(
            "modal",
            url,
            self.allow_private,
            headers,
            body,
            CloudExecOptions {
                timeout_secs,
                max_output_bytes: bound,
                secrets: Some(&merged_secrets),
            },
        )
        .await
    }

    async fn health_check(&self) -> HermesResult<()> {
        let credentials = self.config.credential_scope()?;
        let url = format!("{}/v1/health", self.config.base_prefix());
        send_json_request(JsonRequest {
            backend: "modal",
            raw_url: &url,
            allow_private: self.allow_private,
            method: Method::GET,
            headers: HeaderMap::new(),
            body: None,
            timeout_secs: self.max_timeout_secs(),
            secrets: Some(&credentials),
        })
        .await?;
        Ok(())
    }

    async fn create_sandbox(&self) -> HermesResult<String> {
        create_sandbox_on_cloud(
            "modal",
            &self.sandbox,
            format!("{}/v1/sandboxes", self.config.base_prefix()),
            self.allow_private,
            self.config.auth_headers()?,
            &self.config.credential_scope()?,
            json!({
                "workspace": self.config.workspace,
                "app_name": self.config.app_name,
                "image": self.config.image,
            }),
            self.max_timeout_secs(),
        )
        .await
    }

    async fn destroy_sandbox(&self) -> HermesResult<bool> {
        destroy_sandbox_on_cloud(
            "modal",
            &self.sandbox,
            self.config.base_prefix(),
            self.allow_private,
            self.config.auth_headers()?,
            &self.config.credential_scope()?,
            self.max_timeout_secs(),
        )
        .await
    }

    fn sandbox_id(&self) -> Option<String> {
        self.sandbox.active_id()
    }

    fn clear_uncertain_state(&self) -> bool {
        self.sandbox.clear_uncertain()
    }
}

/// Connection settings for the Daytona workspace sandbox backend.
#[derive(Clone)]
pub struct DaytonaConfig {
    /// Daytona REST API base URL.
    pub api_base_url: String,
    /// Default sandbox (or target) identifier commands are routed to.
    pub sandbox_id: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Bearer token sent as the `Authorization` header.
    pub bearer_token: Option<String>,
}

impl DaytonaConfig {
    /// Create a config with the default timeout and no credentials.
    pub fn new(api_base_url: impl Into<String>, sandbox_id: impl Into<String>) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            sandbox_id: sandbox_id.into(),
            timeout_secs: DEFAULT_CLOUD_TIMEOUT_SECS,
            bearer_token: None,
        }
    }

    /// Set the request timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Authenticate with a bearer token.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// API base URL without a trailing slash.
    fn base_prefix(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// Validate the config against the SSRF policy and path rules.
    fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_base_url("daytona", &self.api_base_url, allow_private)?;
        validate_path_segment("daytona", "sandbox id", &self.sandbox_id)?;
        validate_timeout("daytona", self.timeout_secs)?;
        if self.bearer_token.is_some() {
            self.auth_headers()?;
            self.credential_scope()?;
        }
        Ok(())
    }

    /// Build the authentication headers, refusing configurations without a
    /// token.
    fn auth_headers(&self) -> HermesResult<HeaderMap> {
        let Some(token) = &self.bearer_token else {
            return Err(HermesError::Validation(
                "daytona backend requires a bearer token".to_owned(),
            ));
        };
        bearer_headers(non_empty_trimmed(token, "daytona bearer token")?)
    }

    /// In-memory redaction scope covering the configured credential.
    ///
    /// Authenticated sandbox lifecycle requests redact their failures against
    /// this scope, so a provider echoing the credential back inside an error
    /// body preview always returns `[REDACTED]`.
    fn credential_scope(&self) -> HermesResult<SecretScope> {
        build_credential_scope(&[("DAYTONA_BEARER_TOKEN", self.bearer_token.as_deref())])
    }
}

impl fmt::Debug for DaytonaConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaytonaConfig")
            .field("api_base_url", &RedactedUrlDebug(&self.api_base_url))
            .field("sandbox_id", &self.sandbox_id)
            .field("timeout_secs", &self.timeout_secs)
            .field("bearer_token", &RedactedDebug(&self.bearer_token))
            .finish()
    }
}

impl Drop for DaytonaConfig {
    fn drop(&mut self) {
        // Overwrite the credential buffer so freed memory does not retain the
        // token after the config goes away, while the public field stays a
        // plain `Option<String>` for source compatibility.
        if let Some(secret) = &mut self.bearer_token {
            secret.zeroize();
        }
    }
}

/// Daytona workspace sandbox backend.
///
/// Execution posts to `/v1/sandboxes/{sandbox_id}/execute`, preferring a
/// sandbox created through [`CloudSandboxBackend::create_sandbox`] over the
/// configured target; lifecycle calls use `/v1/sandboxes` and health probes
/// use `/health`.
pub struct DaytonaTerminal {
    config: DaytonaConfig,
    allow_private: bool,
    sandbox: SandboxSlot,
}

impl DaytonaTerminal {
    /// Construct a Daytona backend with the fail-closed SSRF policy.
    ///
    /// Refuses loopback, private, and metadata API base URLs.
    pub fn new(config: DaytonaConfig) -> HermesResult<Self> {
        Self::build(config, false)
    }

    /// Construct a Daytona backend allowing loopback and private targets.
    ///
    /// Intended exclusively for local mock-server tests; scheme and embedded
    /// credential checks still apply. Compiled only for this crate's own
    /// tests so production builds can never relax the SSRF policy.
    #[cfg(test)]
    pub fn with_allow_loopback_for_tests(
        config: DaytonaConfig,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        Self::build(config, allow_loopback)
    }

    fn build(config: DaytonaConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            sandbox: SandboxSlot::default(),
        })
    }

    /// Configuration backing this terminal (credentials redacted in `Debug`).
    #[must_use]
    pub fn config(&self) -> &DaytonaConfig {
        &self.config
    }

    /// Clear an uncertain creation state after reconciling Daytona out of band.
    ///
    /// Returns `true` when an uncertain state was cleared.
    pub fn clear_uncertain_state(&self) -> bool {
        self.sandbox.clear_uncertain()
    }
}

impl fmt::Debug for DaytonaTerminal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaytonaTerminal")
            .field("config", &self.config)
            .field("allow_private", &self.allow_private)
            .field("sandbox_id", &self.sandbox.active_id())
            .finish()
    }
}

#[async_trait]
impl TerminalBackend for DaytonaTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Daytona
    }

    fn max_timeout_secs(&self) -> u64 {
        self.config.timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(DEFAULT_CLOUD_OUTPUT_BYTES)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        self.exec(req.clone()).await
    }
}

#[async_trait]
impl CloudSandboxBackend for DaytonaTerminal {
    fn name(&self) -> &str {
        "daytona"
    }

    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput> {
        validate_cloud_exec_request(&req, "daytona")?;
        let headers = self.config.auth_headers()?;
        let timeout_secs = clamp_cloud_timeout(req.timeout_secs, self.max_timeout_secs());
        let bound = clamp_cloud_output(
            req.max_output_bytes,
            self.max_output_bytes()
                .unwrap_or(DEFAULT_CLOUD_OUTPUT_BYTES),
        );
        let merged_secrets =
            merge_secret_scopes(&self.config.credential_scope()?, req.secrets.as_deref())?;
        let target = self
            .sandbox
            .execution_id()?
            .unwrap_or_else(|| self.config.sandbox_id.clone());
        validate_path_segment("daytona", "sandbox id", &target)?;
        let url = format!(
            "{}/v1/sandboxes/{target}/execute",
            self.config.base_prefix()
        );
        let body = json!({
            "command": req.command,
            "env": req.env,
            "timeout_secs": timeout_secs,
        });
        exec_via_cloud(
            "daytona",
            url,
            self.allow_private,
            headers,
            body,
            CloudExecOptions {
                timeout_secs,
                max_output_bytes: bound,
                secrets: Some(&merged_secrets),
            },
        )
        .await
    }

    async fn health_check(&self) -> HermesResult<()> {
        let credentials = self.config.credential_scope()?;
        let url = format!("{}/health", self.config.base_prefix());
        send_json_request(JsonRequest {
            backend: "daytona",
            raw_url: &url,
            allow_private: self.allow_private,
            method: Method::GET,
            headers: HeaderMap::new(),
            body: None,
            timeout_secs: self.max_timeout_secs(),
            secrets: Some(&credentials),
        })
        .await?;
        Ok(())
    }

    async fn create_sandbox(&self) -> HermesResult<String> {
        create_sandbox_on_cloud(
            "daytona",
            &self.sandbox,
            format!("{}/v1/sandboxes", self.config.base_prefix()),
            self.allow_private,
            self.config.auth_headers()?,
            &self.config.credential_scope()?,
            json!({"target": self.config.sandbox_id}),
            self.max_timeout_secs(),
        )
        .await
    }

    async fn destroy_sandbox(&self) -> HermesResult<bool> {
        destroy_sandbox_on_cloud(
            "daytona",
            &self.sandbox,
            self.config.base_prefix(),
            self.allow_private,
            self.config.auth_headers()?,
            &self.config.credential_scope()?,
            self.max_timeout_secs(),
        )
        .await
    }

    fn sandbox_id(&self) -> Option<String> {
        self.sandbox.active_id()
    }

    fn clear_uncertain_state(&self) -> bool {
        self.sandbox.clear_uncertain()
    }
}

/// Connection settings for the Vercel Sandbox backend.
#[derive(Clone)]
pub struct VercelSandboxConfig {
    /// Vercel Sandbox REST API base URL.
    pub api_base_url: String,
    /// Project identifier sent as the `x-vercel-project-id` header and used
    /// in execution paths.
    pub project_id: String,
    /// Team identifier sent as the `x-vercel-team-id` header.
    pub team_id: String,
    /// Runtime requested for executions, for example `node` or `python`.
    pub runtime: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Bearer token sent as the `Authorization` header.
    pub bearer_token: Option<String>,
}

impl VercelSandboxConfig {
    /// Create a config with the default runtime, timeout, and no credentials.
    pub fn new(
        api_base_url: impl Into<String>,
        project_id: impl Into<String>,
        team_id: impl Into<String>,
    ) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            project_id: project_id.into(),
            team_id: team_id.into(),
            runtime: "node".to_owned(),
            timeout_secs: DEFAULT_CLOUD_TIMEOUT_SECS,
            bearer_token: None,
        }
    }

    /// Set the runtime requested for executions.
    #[must_use]
    pub fn with_runtime(mut self, runtime: impl Into<String>) -> Self {
        self.runtime = runtime.into();
        self
    }

    /// Set the request timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Authenticate with a bearer token.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// API base URL without a trailing slash.
    fn base_prefix(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// Validate the config against the SSRF policy and path rules.
    fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_base_url("vercel sandbox", &self.api_base_url, allow_private)?;
        validate_path_segment("vercel sandbox", "project id", &self.project_id)?;
        validate_label("vercel sandbox", "team id", &self.team_id)?;
        validate_label("vercel sandbox", "runtime", &self.runtime)?;
        validate_timeout("vercel sandbox", self.timeout_secs)?;
        if self.bearer_token.is_some() {
            self.request_headers()?;
            self.credential_scope()?;
        } else {
            let mut headers = HeaderMap::new();
            insert_header(&mut headers, "x-vercel-project-id", &self.project_id)?;
            insert_header(&mut headers, "x-vercel-team-id", &self.team_id)?;
        }
        Ok(())
    }

    /// Build the authentication and project/team headers shared by Vercel
    /// sandbox API calls.
    fn request_headers(&self) -> HermesResult<HeaderMap> {
        let mut headers = self.auth_headers()?;
        insert_header(&mut headers, "x-vercel-project-id", &self.project_id)?;
        insert_header(&mut headers, "x-vercel-team-id", &self.team_id)?;
        Ok(headers)
    }

    /// Build the authentication headers, refusing configurations without a
    /// token.
    fn auth_headers(&self) -> HermesResult<HeaderMap> {
        let Some(token) = &self.bearer_token else {
            return Err(HermesError::Validation(
                "vercel sandbox backend requires a bearer token".to_owned(),
            ));
        };
        bearer_headers(non_empty_trimmed(token, "vercel sandbox bearer token")?)
    }

    /// In-memory redaction scope covering the configured credential.
    ///
    /// Authenticated sandbox lifecycle requests redact their failures against
    /// this scope, so a provider echoing the credential back inside an error
    /// body preview always returns `[REDACTED]`.
    fn credential_scope(&self) -> HermesResult<SecretScope> {
        build_credential_scope(&[("VERCEL_BEARER_TOKEN", self.bearer_token.as_deref())])
    }
}

impl fmt::Debug for VercelSandboxConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelSandboxConfig")
            .field("api_base_url", &RedactedUrlDebug(&self.api_base_url))
            .field("project_id", &self.project_id)
            .field("team_id", &self.team_id)
            .field("runtime", &self.runtime)
            .field("timeout_secs", &self.timeout_secs)
            .field("bearer_token", &RedactedDebug(&self.bearer_token))
            .finish()
    }
}

impl Drop for VercelSandboxConfig {
    fn drop(&mut self) {
        // Overwrite the credential buffer so freed memory does not retain the
        // token after the config goes away, while the public field stays a
        // plain `Option<String>` for source compatibility.
        if let Some(secret) = &mut self.bearer_token {
            secret.zeroize();
        }
    }
}

/// Vercel Sandbox backend.
///
/// Execution posts to `/v1/sandboxes/{project_id}/execute` with
/// `x-vercel-project-id` and `x-vercel-team-id` headers; lifecycle calls use
/// `/v1/sandboxes` and health probes use `/v1/health`.
pub struct VercelSandboxTerminal {
    config: VercelSandboxConfig,
    allow_private: bool,
    sandbox: SandboxSlot,
}

impl VercelSandboxTerminal {
    /// Construct a Vercel Sandbox backend with the fail-closed SSRF policy.
    ///
    /// Refuses loopback, private, and metadata API base URLs.
    pub fn new(config: VercelSandboxConfig) -> HermesResult<Self> {
        Self::build(config, false)
    }

    /// Construct a Vercel Sandbox backend allowing loopback and private
    /// targets.
    ///
    /// Intended exclusively for local mock-server tests; scheme and embedded
    /// credential checks still apply. Compiled only for this crate's own
    /// tests so production builds can never relax the SSRF policy.
    #[cfg(test)]
    pub fn with_allow_loopback_for_tests(
        config: VercelSandboxConfig,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        Self::build(config, allow_loopback)
    }

    fn build(config: VercelSandboxConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            sandbox: SandboxSlot::default(),
        })
    }

    /// Configuration backing this terminal (credentials redacted in `Debug`).
    #[must_use]
    pub fn config(&self) -> &VercelSandboxConfig {
        &self.config
    }

    /// Clear an uncertain creation state after reconciling Vercel out of band.
    ///
    /// Returns `true` when an uncertain state was cleared.
    pub fn clear_uncertain_state(&self) -> bool {
        self.sandbox.clear_uncertain()
    }
}

impl fmt::Debug for VercelSandboxTerminal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelSandboxTerminal")
            .field("config", &self.config)
            .field("allow_private", &self.allow_private)
            .field("sandbox_id", &self.sandbox.active_id())
            .finish()
    }
}

#[async_trait]
impl TerminalBackend for VercelSandboxTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Vercel
    }

    fn max_timeout_secs(&self) -> u64 {
        self.config.timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(DEFAULT_CLOUD_OUTPUT_BYTES)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        self.exec(req.clone()).await
    }
}

#[async_trait]
impl CloudSandboxBackend for VercelSandboxTerminal {
    fn name(&self) -> &str {
        "vercel-sandbox"
    }

    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput> {
        validate_cloud_exec_request(&req, "vercel sandbox")?;
        let headers = self.config.request_headers()?;
        let timeout_secs = clamp_cloud_timeout(req.timeout_secs, self.max_timeout_secs());
        let bound = clamp_cloud_output(
            req.max_output_bytes,
            self.max_output_bytes()
                .unwrap_or(DEFAULT_CLOUD_OUTPUT_BYTES),
        );
        let merged_secrets =
            merge_secret_scopes(&self.config.credential_scope()?, req.secrets.as_deref())?;
        let mut body = json!({
            "command": req.command,
            "env": req.env,
            "timeout_secs": timeout_secs,
        });
        if let Some(sandbox_id) = self.sandbox.execution_id()?
            && let Some(fields) = body.as_object_mut()
        {
            fields.insert("sandbox_id".to_owned(), json!(sandbox_id));
        }
        let url = format!(
            "{}/v1/sandboxes/{}/execute",
            self.config.base_prefix(),
            self.config.project_id
        );
        exec_via_cloud(
            "vercel sandbox",
            url,
            self.allow_private,
            headers,
            body,
            CloudExecOptions {
                timeout_secs,
                max_output_bytes: bound,
                secrets: Some(&merged_secrets),
            },
        )
        .await
    }

    async fn health_check(&self) -> HermesResult<()> {
        let credentials = self.config.credential_scope()?;
        let url = format!("{}/v1/health", self.config.base_prefix());
        send_json_request(JsonRequest {
            backend: "vercel sandbox",
            raw_url: &url,
            allow_private: self.allow_private,
            method: Method::GET,
            headers: HeaderMap::new(),
            body: None,
            timeout_secs: self.max_timeout_secs(),
            secrets: Some(&credentials),
        })
        .await?;
        Ok(())
    }

    async fn create_sandbox(&self) -> HermesResult<String> {
        create_sandbox_on_cloud(
            "vercel sandbox",
            &self.sandbox,
            format!("{}/v1/sandboxes", self.config.base_prefix()),
            self.allow_private,
            self.config.request_headers()?,
            &self.config.credential_scope()?,
            json!({
                "project_id": self.config.project_id,
                "team_id": self.config.team_id,
                "runtime": self.config.runtime,
            }),
            self.max_timeout_secs(),
        )
        .await
    }

    async fn destroy_sandbox(&self) -> HermesResult<bool> {
        destroy_sandbox_on_cloud(
            "vercel sandbox",
            &self.sandbox,
            self.config.base_prefix(),
            self.allow_private,
            self.config.request_headers()?,
            &self.config.credential_scope()?,
            self.max_timeout_secs(),
        )
        .await
    }

    fn sandbox_id(&self) -> Option<String> {
        self.sandbox.active_id()
    }

    fn clear_uncertain_state(&self) -> bool {
        self.sandbox.clear_uncertain()
    }
}

/// Clamp an optional request timeout to the backend's configured maximum.
fn clamp_cloud_timeout(requested: Option<u64>, maximum: u64) -> u64 {
    let maximum = maximum.clamp(1, MAX_TIMEOUT_SECS);
    requested.map_or(maximum, |value| value.clamp(1, maximum))
}

/// Clamp an optional request output limit to the backend's maximum.
fn clamp_cloud_output(requested: Option<usize>, maximum: usize) -> usize {
    requested.unwrap_or(maximum).clamp(1, maximum.max(1))
}

/// Reject host-local execution settings before any cloud request is sent.
fn validate_cloud_exec_request(req: &ExecRequest, backend: &str) -> HermesResult<()> {
    if !req.env.is_empty() {
        return Err(HermesError::Security(format!(
            "custom environment variables are not supported by the {backend} terminal backend"
        )));
    }
    if req.cwd.is_some() {
        return Err(HermesError::Security(format!(
            "custom working directories are not supported by the {backend} terminal backend"
        )));
    }
    Ok(())
}

/// Redact request-scoped secrets from every error variant while preserving
/// the error category.
///
/// Every variant carrying a message is redacted so a secret surfacing
/// through an unexpected category (validation, configuration, I/O, and so
/// on) can never escape a cloud execution.
fn redact_cloud_error(error: HermesError, secrets: Option<&SecretScope>) -> HermesError {
    fn redacted(message: &str, secrets: Option<&SecretScope>) -> String {
        Redactor::redact_text(message, secrets)
    }
    match error {
        HermesError::Config(message) => HermesError::Config(redacted(&message, secrets)),
        HermesError::Io(io_error) => HermesError::Io(std::io::Error::new(
            io_error.kind(),
            redacted(&io_error.to_string(), secrets),
        )),
        HermesError::Serialization(message) => {
            HermesError::Serialization(redacted(&message, secrets))
        }
        HermesError::NotFound(message) => HermesError::NotFound(redacted(&message, secrets)),
        HermesError::Security(message) => HermesError::Security(redacted(&message, secrets)),
        HermesError::Provider(message) => HermesError::Provider(redacted(&message, secrets)),
        HermesError::Tool(message) => HermesError::Tool(redacted(&message, secrets)),
        HermesError::Storage(message) => HermesError::Storage(redacted(&message, secrets)),
        HermesError::Conflict(message) => HermesError::Conflict(redacted(&message, secrets)),
        HermesError::Protocol(message) => HermesError::Protocol(redacted(&message, secrets)),
        HermesError::Validation(message) => HermesError::Validation(redacted(&message, secrets)),
        HermesError::Cancelled(message) => HermesError::Cancelled(redacted(&message, secrets)),
        HermesError::Timeout(message) => HermesError::Timeout(redacted(&message, secrets)),
    }
}

/// Execute one command against a cloud sandbox and map the response.
async fn exec_via_cloud(
    backend: &str,
    raw_url: String,
    allow_private: bool,
    headers: HeaderMap,
    body: Value,
    options: CloudExecOptions<'_>,
) -> HermesResult<ExecOutput> {
    let started = Instant::now();
    let response = send_json_request(JsonRequest {
        backend,
        raw_url: &raw_url,
        allow_private,
        method: Method::POST,
        headers,
        body: Some(&body),
        timeout_secs: options.timeout_secs,
        secrets: options.secrets,
    })
    .await
    .map_err(|error| redact_cloud_error(error, options.secrets))?;
    let parsed: CloudExecResponse = serde_json::from_slice(&response.bytes).map_err(|error| {
        let message = format!(
            "{backend} execution response was not valid JSON (the body bound may have been exceeded): {error}"
        );
        HermesError::Protocol(Redactor::redact_text(&message, options.secrets))
    })?;
    let (stdout, stderr, output_truncated) = bounded_streams(
        &parsed.stdout,
        &parsed.stderr,
        options.max_output_bytes,
        options.secrets,
    );
    Ok(ExecOutput {
        exit_code: parsed.exit_code,
        stdout,
        stderr,
        truncated: response.truncated || output_truncated,
        timed_out: false,
        duration_ms: duration_millis(started.elapsed()),
    })
}

/// Build an in-memory [`SecretScope`] holding every configured backend
/// credential.
///
/// Authenticated sandbox lifecycle requests pass this scope to every error
/// redaction, so a provider echoing a credential back - inside an HTTP error
/// body preview, a transport failure, or a body-read failure - always returns
/// `[REDACTED]`, even though lifecycle requests carry no caller-supplied
/// scope of their own.
fn build_credential_scope(
    credentials: &[(&'static str, Option<&str>)],
) -> HermesResult<SecretScope> {
    let mut scope = SecretScope::in_memory();
    for &(key, value) in credentials {
        if let Some(value) = value {
            scope.set(key, non_empty_trimmed(value, key)?)?;
        }
    }
    Ok(scope)
}

/// Combine backend credentials with request secrets without allowing a key
/// collision to discard either value from the redaction surface.
fn merge_secret_scopes(
    backend_scope: &SecretScope,
    request_scope: Option<&SecretScope>,
) -> HermesResult<SecretScope> {
    let Some(req_scope) = request_scope else {
        return Ok(backend_scope.clone());
    };
    let mut merged = req_scope.clone();
    let mut internal_index = 0_usize;
    for key in backend_scope.keys() {
        let Some(value) = backend_scope.get(&key) else {
            continue;
        };
        match merged.get_respecting_empty(&key) {
            Some(existing) if existing.as_str() == value.as_str() => continue,
            Some(_) => {}
            None => {
                merged.set(&key, value.as_str())?;
                continue;
            }
        }

        let internal_key = loop {
            let prefixed = format!("__BACKEND_SECRET_{internal_index}_{key}");
            let candidate = if prefixed.len() <= 128 {
                prefixed
            } else {
                format!("__BACKEND_SECRET_{internal_index}")
            };
            if merged.get_respecting_empty(&candidate).is_none() {
                break candidate;
            }
            internal_index = internal_index.checked_add(1).ok_or_else(|| {
                HermesError::Tool("exhausted backend-secret redaction keys".to_owned())
            })?;
        };
        merged.set(&internal_key, value.as_str())?;
    }
    Ok(merged)
}

/// Client statuses that deterministically prove the provider rejected a
/// creation request without creating anything.
///
/// Ambiguous client failures - a request timeout (`408`), a conflict or rate
/// limit (`409`, `429`), or a client-closed connection (`499`) - may have
/// been rejected only after the sandbox was created, so like server errors
/// and missing statuses they leave the slot `Uncertain`.
fn creation_definitely_rejected(status: Option<StatusCode>) -> bool {
    matches!(
        status,
        Some(
            StatusCode::BAD_REQUEST
                | StatusCode::UNAUTHORIZED
                | StatusCode::FORBIDDEN
                | StatusCode::NOT_FOUND
                | StatusCode::METHOD_NOT_ALLOWED
                | StatusCode::UNPROCESSABLE_ENTITY,
        )
    )
}

/// Create a sandbox server-side and commit it into the tracked slot.
///
/// `credentials` holds every configured backend credential; the authenticated
/// request redacts its errors against that scope so a provider echoing a
/// credential back inside an error body preview cannot leak it.
///
/// A creation request that is never dispatched, or that the provider
/// definitely rejects with an unambiguous client error, rolls the slot back
/// to `Idle`. Once the request is dispatched, only a confirmed sandbox
/// identifier commits the slot; timeouts, cancellations, server errors,
/// ambiguous client errors such as `408`, `409`, or `429`, and unusable
/// success bodies leave it `Uncertain` so a retry cannot silently create a
/// second sandbox.
async fn create_sandbox_on_cloud(
    backend: &str,
    slot: &SandboxSlot,
    raw_url: String,
    allow_private: bool,
    headers: HeaderMap,
    credentials: &SecretScope,
    body: Value,
    timeout_secs: u64,
) -> HermesResult<String> {
    let mut guard = slot.reserve()?;
    let response = match send_json_request_detailed(
        JsonRequest {
            backend,
            raw_url: &raw_url,
            allow_private,
            method: Method::POST,
            headers,
            body: Some(&body),
            timeout_secs,
            secrets: Some(credentials),
        },
        Some(guard.dispatch_flag()),
    )
    .await
    {
        Ok(response) => {
            guard.mark_dispatched();
            response
        }
        Err(failure) => {
            if failure.dispatched {
                guard.mark_dispatched();
                if creation_definitely_rejected(failure.status) {
                    guard.mark_definitely_rejected();
                } else {
                    guard.mark_uncertain(UNCONFIRMED_CREATION_REASON);
                }
            }
            return Err(failure.error);
        }
    };
    if response.truncated {
        guard.mark_uncertain("sandbox creation response exceeded the body limit");
        return Err(HermesError::Protocol(format!(
            "{backend} sandbox creation response exceeded the body limit"
        )));
    }
    let parsed: CreateSandboxResponse = match serde_json::from_slice(&response.bytes) {
        Ok(parsed) => parsed,
        Err(error) => {
            let message =
                format!("{backend} sandbox creation response was not valid JSON: {error}");
            guard.mark_uncertain("sandbox creation response was not valid JSON");
            return Err(HermesError::Protocol(Redactor::redact_text(
                &message,
                Some(credentials),
            )));
        }
    };
    if let Err(error) = validate_path_segment(backend, "sandbox id", &parsed.sandbox_id) {
        guard.mark_uncertain("sandbox creation response carried an invalid sandbox id");
        return Err(redact_cloud_error(error, Some(credentials)));
    }
    guard.commit(parsed.sandbox_id.clone());
    Ok(parsed.sandbox_id)
}

/// Destroy the tracked sandbox, restoring it when the request fails or is
/// cancelled.
///
/// `credentials` holds every configured backend credential; the authenticated
/// request redacts its errors against that scope so a provider echoing a
/// credential back inside an error body preview cannot leak it.
async fn destroy_sandbox_on_cloud(
    backend: &str,
    slot: &SandboxSlot,
    base_prefix: &str,
    allow_private: bool,
    headers: HeaderMap,
    credentials: &SecretScope,
    timeout_secs: u64,
) -> HermesResult<bool> {
    let Some(guard) = slot.take_active()? else {
        return Ok(false);
    };
    let sandbox_id = guard.sandbox_id();
    validate_path_segment(backend, "sandbox id", sandbox_id)?;
    let url = format!("{base_prefix}/v1/sandboxes/{sandbox_id}");
    let result = send_json_request_detailed(
        JsonRequest {
            backend,
            raw_url: &url,
            allow_private,
            method: Method::DELETE,
            headers,
            body: None,
            timeout_secs,
            secrets: Some(credentials),
        },
        None,
    )
    .await;
    match result {
        Ok(_) => {
            guard.finish();
            Ok(true)
        }
        // Deletion is idempotent: a provider that already removed the sandbox
        // (for example after a lost first response) reports 404, which confirms
        // the slot is clean rather than restoring a sandbox that no longer exists.
        Err(failure) if failure.status == Some(StatusCode::NOT_FOUND) => {
            guard.finish();
            Ok(true)
        }
        Err(failure) => Err(failure.error),
    }
}

/// Validate `raw_url` against [`SsrfPolicy`] and require HTTPS when private
/// targets are disallowed.
///
/// Base URLs must be bare authorities (optionally with a path): any query
/// string or fragment is refused, because request paths such as `/v1/...`
/// are appended by the backend and would otherwise land inside a
/// caller-controlled query or fragment instead of the URL path.
fn validate_base_url(backend: &str, raw_url: &str, allow_private: bool) -> HermesResult<()> {
    validate_base_url_with_secrets(backend, raw_url, allow_private, None)
}

fn validate_base_url_with_secrets(
    backend: &str,
    raw_url: &str,
    allow_private: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<()> {
    let url = SsrfPolicy::validate_url(raw_url, allow_private)
        .map_err(|error| sanitize_url_error(error, raw_url, secrets))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Security(format!(
            "{backend} API base URL must not include a query string or fragment"
        )));
    }
    if !allow_private && url.scheme() != "https" {
        return Err(HermesError::Security(format!(
            "{backend} API base URL must use https when private targets are disallowed"
        )));
    }
    Ok(())
}

/// Key shared by concurrent lookups for one host, port, and SSRF posture.
///
/// Host names resolve case-insensitively, so [`DnsLookupKey::new`]
/// normalizes the host to ASCII lowercase and callers using different
/// letter cases for one host join a single coalesced lookup.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct DnsLookupKey {
    host: String,
    port: u16,
    allow_private: bool,
}

impl DnsLookupKey {
    fn new(host: &str, port: u16, allow_private: bool) -> Self {
        Self {
            host: host.to_ascii_lowercase(),
            port,
            allow_private,
        }
    }
}

/// Outcome broadcast to every caller waiting on one blocking DNS lookup.
#[derive(Clone)]
enum DnsLookupState {
    Pending,
    Resolved(Vec<SocketAddr>),
    Failed(DnsLookupFailure),
}

#[derive(Clone, Copy)]
enum DnsFailureKind {
    Security,
    Timeout,
    Tool,
}

#[derive(Clone)]
struct DnsLookupFailure {
    kind: DnsFailureKind,
    message: String,
}

impl DnsLookupFailure {
    fn into_error(self) -> HermesError {
        match self.kind {
            DnsFailureKind::Security => HermesError::Security(self.message),
            DnsFailureKind::Timeout => HermesError::Timeout(self.message),
            DnsFailureKind::Tool => HermesError::Tool(self.message),
        }
    }
}

/// One host's in-flight blocking lookup, bounded so distinct stalled hosts
/// cannot accumulate unbounded tasks.
static INFLIGHT_DNS_LOOKUPS: LazyLock<Mutex<HashMap<DnsLookupKey, watch::Sender<DnsLookupState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

struct DnsLookupClaim {
    receiver: watch::Receiver<DnsLookupState>,
    leader_sender: Option<watch::Sender<DnsLookupState>>,
}

/// Owns one in-flight lookup's registry entry and semaphore permit while a
/// supervising task runs the blocking resolver. The supervisor publishes the
/// outcome - including abandonment when the lookup stalls past
/// [`dns_supervision_timeout`]; dropping the guard - on success, error,
/// cancellation, or panic - publishes a terminal state when necessary,
/// removes the registry entry, and releases the permit.
struct DnsInflightGuard {
    key: DnsLookupKey,
    sender: watch::Sender<DnsLookupState>,
    permit: Option<tokio::sync::SemaphorePermit<'static>>,
    published: bool,
}

impl DnsInflightGuard {
    fn new(key: DnsLookupKey, sender: watch::Sender<DnsLookupState>) -> Self {
        Self {
            key,
            sender,
            permit: None,
            published: false,
        }
    }

    fn attach_permit(&mut self, permit: tokio::sync::SemaphorePermit<'static>) {
        self.permit = Some(permit);
    }

    fn publish(mut self, state: DnsLookupState) {
        self.published = true;
        self.sender.send_replace(state);
    }

    fn publish_failure(self, kind: DnsFailureKind, message: String) {
        self.publish(DnsLookupState::Failed(DnsLookupFailure { kind, message }));
    }
}

impl Drop for DnsInflightGuard {
    fn drop(&mut self) {
        if !self.published {
            self.sender
                .send_replace(DnsLookupState::Failed(DnsLookupFailure {
                    kind: DnsFailureKind::Tool,
                    message: "DNS lookup task ended before publishing a result".to_owned(),
                }));
        }
        let mut inflight = match INFLIGHT_DNS_LOOKUPS.lock() {
            Ok(inflight) => inflight,
            Err(poisoned) => poisoned.into_inner(),
        };
        let _ = inflight.remove(&self.key);
        self.permit.take();
    }
}

/// Claim the single in-flight lookup for `key`, or join the existing one.
fn claim_inflight_dns(key: &DnsLookupKey) -> HermesResult<DnsLookupClaim> {
    let mut inflight = INFLIGHT_DNS_LOOKUPS
        .lock()
        .map_err(|_| HermesError::Tool("DNS lookup registry lock poisoned".to_owned()))?;
    if let Some(sender) = inflight.get(key) {
        return Ok(DnsLookupClaim {
            receiver: sender.subscribe(),
            leader_sender: None,
        });
    }
    if inflight.len() >= MAX_INFLIGHT_DNS_HOSTS {
        return Err(HermesError::Tool(format!(
            "refusing a new DNS lookup for '{}' while {MAX_INFLIGHT_DNS_HOSTS} distinct hosts are already resolving",
            key.host
        )));
    }
    let (sender, receiver) = watch::channel(DnsLookupState::Pending);
    inflight.insert(key.clone(), sender.clone());
    Ok(DnsLookupClaim {
        receiver,
        leader_sender: Some(sender),
    })
}

/// Wait for one coalesced DNS outcome, enforcing the caller's own timeout.
async fn await_inflight_dns(
    backend: &str,
    mut receiver: watch::Receiver<DnsLookupState>,
    raw_url: &str,
    secrets: Option<&SecretScope>,
) -> HermesResult<Vec<SocketAddr>> {
    loop {
        let state = (*receiver.borrow_and_update()).clone();
        match state {
            DnsLookupState::Resolved(addrs) => return Ok(addrs),
            DnsLookupState::Failed(failure) => {
                return Err(sanitize_url_error(failure.into_error(), raw_url, secrets));
            }
            DnsLookupState::Pending => {}
        }
        match tokio::time::timeout(DNS_LOOKUP_TIMEOUT, receiver.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                return Err(HermesError::Tool(format!(
                    "{backend} DNS lookup task ended without a result"
                )));
            }
            Err(_) => {
                return Err(HermesError::Timeout(format!(
                    "{backend} DNS lookup timed out"
                )));
            }
        }
    }
}

fn dns_failure_kind(error: &HermesError) -> DnsFailureKind {
    match error {
        HermesError::Security(_) => DnsFailureKind::Security,
        HermesError::Timeout(_) => DnsFailureKind::Timeout,
        _ => DnsFailureKind::Tool,
    }
}

/// Resolve one hostname through the shared lookup for `key`.
///
/// The first caller acquires one global DNS permit and one blocking
/// resolver; every concurrent caller for the same key waits on the same
/// watch channel and applies [`DNS_LOOKUP_TIMEOUT`] independently, so a
/// single stalled host can hold at most one permit and retries join the
/// existing task instead of spawning more stuck blocking threads.
///
/// The blocking lookup runs under a detached supervisor: when it stalls
/// past [`dns_supervision_timeout`], the supervisor publishes a timeout
/// failure, drops the in-flight guard, and releases the permit, so the
/// registry entry is evicted and the shared pool drains even though the
/// abandoned OS lookup may never return. `lookup_url` must be an
/// authority-only origin ([`origin_lookup_url`]), so no caller's path,
/// query, or secret can ever enter a broadcast lookup failure.
async fn resolve_domain_addrs(
    backend: &str,
    key: DnsLookupKey,
    lookup_url: &str,
    raw_url: &str,
    allow_private: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<Vec<SocketAddr>> {
    let claim =
        claim_inflight_dns(&key).map_err(|error| sanitize_url_error(error, raw_url, secrets))?;
    let Some(sender) = claim.leader_sender else {
        return await_inflight_dns(backend, claim.receiver, raw_url, secrets).await;
    };

    let mut guard = DnsInflightGuard::new(key, sender);
    let permit = match tokio::time::timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire()).await {
        Ok(Ok(permit)) => permit,
        Ok(Err(error)) => {
            let message = format!("{backend} DNS lookup semaphore failed: {error}");
            guard.publish_failure(DnsFailureKind::Tool, message.clone());
            return Err(HermesError::Tool(message));
        }
        Err(_) => {
            let message = format!("{backend} timed out waiting for a DNS lookup slot");
            guard.publish_failure(DnsFailureKind::Timeout, message.clone());
            return Err(HermesError::Timeout(message));
        }
    };
    guard.attach_permit(permit);

    let blocking_url = lookup_url.to_owned();
    let sanitize_url = lookup_url.to_owned();
    let owned_backend = backend.to_owned();
    tokio::spawn(async move {
        let mut blocking =
            tokio::task::spawn_blocking(move || lookup_dns_addrs(&blocking_url, allow_private));
        match tokio::time::timeout(dns_supervision_timeout(), &mut blocking).await {
            Ok(Ok(lookup)) => match lookup {
                Ok((_, addrs)) if !addrs.is_empty() => {
                    guard.publish(DnsLookupState::Resolved(addrs));
                }
                Ok(_) => {
                    guard.publish_failure(
                        DnsFailureKind::Security,
                        "URL resolved to no addresses".to_owned(),
                    );
                }
                Err(error) => {
                    let kind = dns_failure_kind(&error);
                    let message = sanitize_url_message(&error.to_string(), &sanitize_url, None);
                    guard.publish_failure(kind, message);
                }
            },
            Ok(Err(join_error)) => {
                let message = format!("{owned_backend} DNS lookup task failed: {join_error}");
                guard.publish_failure(DnsFailureKind::Tool, message);
            }
            Err(_) => {
                let message = format!("{owned_backend} DNS lookup timed out");
                guard.publish_failure(DnsFailureKind::Timeout, message);
            }
        }
    });
    await_inflight_dns(backend, claim.receiver, raw_url, secrets).await
}

/// Run the real SSRF resolver, or a host-scoped test resolver when installed.
fn lookup_dns_addrs(raw_url: &str, allow_private: bool) -> HermesResult<(Url, Vec<SocketAddr>)> {
    #[cfg(test)]
    {
        if let Some(result) = test_dns_lookup(raw_url, allow_private) {
            return result;
        }
    }
    SsrfPolicy::resolve_and_validate_url(raw_url, allow_private)
}

#[cfg(test)]
type TestDnsHook = Arc<dyn Fn(&str, u16) -> Option<HermesResult<Vec<SocketAddr>>> + Send + Sync>;

#[cfg(test)]
static TEST_DNS_HOOKS: LazyLock<Mutex<HashMap<String, TestDnsHook>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(test)]
static TEST_DNS_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
fn install_test_dns_hook(host: &str, hook: TestDnsHook) -> HermesResult<()> {
    let mut hooks = TEST_DNS_HOOKS
        .lock()
        .map_err(|_| HermesError::Tool("test DNS resolver hook lock poisoned".to_owned()))?;
    let _ = hooks.insert(host.to_ascii_lowercase(), hook);
    Ok(())
}

#[cfg(test)]
fn remove_test_dns_hook(host: &str) {
    if let Ok(mut hooks) = TEST_DNS_HOOKS.lock() {
        let _ = hooks.remove(host);
    }
}

#[cfg(test)]
fn test_dns_lookup(
    raw_url: &str,
    allow_private: bool,
) -> Option<HermesResult<(Url, Vec<SocketAddr>)>> {
    let hook = {
        let hooks = TEST_DNS_HOOKS.lock().ok()?;
        let host = Url::parse(raw_url).ok()?.host_str()?.to_ascii_lowercase();
        Arc::clone(hooks.get(&host)?)
    };
    let url = match SsrfPolicy::validate_url(raw_url, allow_private) {
        Ok(url) => url,
        Err(error) => return Some(Err(error)),
    };
    let Some(_host) = url.host_str() else {
        return Some(Err(HermesError::Security(
            "test DNS lookup URL has no host".to_owned(),
        )));
    };
    let Some(port) = url.port_or_known_default() else {
        return Some(Err(HermesError::Security(
            "test DNS lookup URL has no usable port".to_owned(),
        )));
    };
    let addrs = match hook(raw_url, port) {
        Some(Ok(addrs)) => addrs,
        Some(Err(error)) => return Some(Err(error)),
        None => return None,
    };
    if addrs.is_empty() {
        return Some(Err(HermesError::Security(
            "test DNS lookup resolved to no addresses".to_owned(),
        )));
    }
    if !allow_private {
        for addr in &addrs {
            if let Err(error) = SsrfPolicy::validate_ip(addr.ip()) {
                return Some(Err(error));
            }
        }
    }
    Some(Ok((url, addrs)))
}

#[cfg(test)]
fn inflight_dns_count() -> usize {
    INFLIGHT_DNS_LOOKUPS
        .lock()
        .map_or(0, |inflight| inflight.len())
}

/// Render the authority-only origin of `url` (`scheme://host[:port]/`),
/// stripping any path, query, fragment, and embedded credentials.
///
/// Coalesced DNS lookups hand only this origin to the resolver, so no
/// caller's path or query - and no secret carried in either - can ever
/// surface inside a broadcast lookup failure.
fn origin_lookup_url(url: &Url) -> String {
    let mut origin = url.clone();
    origin.set_path("/");
    origin.set_query(None);
    origin.set_fragment(None);
    let _ = origin.set_username("");
    let _ = origin.set_password(None);
    origin.as_str().to_owned()
}

/// Resolve and validate `raw_url` off the async executor with bounded
/// concurrency and timeouts.
///
/// Combines [`SsrfPolicy::resolve_and_validate_url`] with a 16-permit global
/// semaphore and separate 10-second acquire and resolution timeouts. Domain
/// lookups are coalesced per `(host, port, allow_private)` - the host
/// normalized to ASCII lowercase - so one stalled host can hold at most one
/// permit, and each blocking lookup is supervised so an OS-level stall
/// evicts its registry entry and releases its permit at the resolution
/// timeout instead of wedging the shared pool. Literal IP URLs are
/// validated in memory without touching the DNS semaphore.
async fn resolve_url(
    backend: &str,
    raw_url: &str,
    allow_private: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    validate_base_url_with_secrets(backend, raw_url, allow_private, secrets)?;
    let url = SsrfPolicy::validate_url(raw_url, allow_private)
        .map_err(|error| sanitize_url_error(error, raw_url, secrets))?;
    if matches!(url.host(), Some(Host::Ipv4(_) | Host::Ipv6(_))) {
        return SsrfPolicy::resolve_and_validate_url(raw_url, allow_private)
            .map_err(|error| sanitize_url_error(error, raw_url, secrets));
    }
    let Some(domain) = url.host_str() else {
        return Err(HermesError::Security(format!(
            "{backend} URL has no host component"
        )));
    };
    let port = url.port_or_known_default().ok_or_else(|| {
        HermesError::Security(format!("{backend} URL has no usable default port"))
    })?;
    let key = DnsLookupKey::new(domain, port, allow_private);
    let lookup_url = origin_lookup_url(&url);
    let addrs =
        resolve_domain_addrs(backend, key, &lookup_url, raw_url, allow_private, secrets).await?;
    Ok((url, addrs))
}

/// Strip credentials, paths, query strings, and fragments for `raw_url` from
/// `message` and apply built-in and request-scoped secret redaction.
fn sanitize_url_message(message: &str, raw_url: &str, secrets: Option<&SecretScope>) -> String {
    let mut sanitized = message.to_owned();
    let trimmed = raw_url.trim();
    if !trimmed.is_empty() {
        let parsed = Url::parse(trimmed).ok();
        let replacement = parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() {
                    return "[REDACTED_URL]".to_owned();
                }
                match url.host_str() {
                    Some(host) => match url.port() {
                        Some(port) => format!("{}://{host}:{port}", url.scheme()),
                        None => format!("{}://{host}", url.scheme()),
                    },
                    None => "[REDACTED_URL]".to_owned(),
                }
            },
        );
        sanitized = sanitized.replace(raw_url, &replacement);
        if trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, REDACTED);
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, REDACTED);
            }
            if !url.username().is_empty() {
                let username = url.username();
                let decoded_username =
                    percent_decode_url_component(username).filter(|decoded| decoded != username);
                let authority = match url.password() {
                    Some(password) => format!("{username}:{password}@"),
                    None => format!("{username}@"),
                };
                sanitized = sanitized.replace(&authority, "");
                sanitized = sanitized.replace(username, REDACTED);
                if let Some(decoded) = decoded_username {
                    sanitized = sanitized.replace(&decoded, REDACTED);
                }
            } else if let Some(password) = url.password() {
                sanitized = sanitized.replace(&format!(":{password}@"), "");
            }
            if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(password, REDACTED);
            }
        }
    }
    Redactor::redact_text(&sanitized, secrets)
}

fn percent_decode_url_component(value: &str) -> Option<String> {
    fn hex_value(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }

    let mut input = value.bytes();
    let mut decoded = Vec::with_capacity(value.len());
    while let Some(byte) = input.next() {
        if byte != b'%' {
            decoded.push(byte);
            continue;
        }
        let high = input.next().and_then(hex_value)?;
        let low = input.next().and_then(hex_value)?;
        decoded.push((high << 4) | low);
    }
    String::from_utf8(decoded).ok()
}

/// Sanitize any occurrence of `raw_url` embedded inside `error`.
fn sanitize_url_error(
    error: HermesError,
    raw_url: &str,
    secrets: Option<&SecretScope>,
) -> HermesError {
    let sanitize = |message: &str| sanitize_url_message(message, raw_url, secrets);
    match error {
        HermesError::Config(message) => HermesError::Config(sanitize(&message)),
        HermesError::Io(io_error) => HermesError::Io(std::io::Error::new(
            io_error.kind(),
            sanitize(&io_error.to_string()),
        )),
        HermesError::Serialization(message) => HermesError::Serialization(sanitize(&message)),
        HermesError::NotFound(message) => HermesError::NotFound(sanitize(&message)),
        HermesError::Security(message) => HermesError::Security(sanitize(&message)),
        HermesError::Provider(message) => HermesError::Provider(sanitize(&message)),
        HermesError::Tool(message) => HermesError::Tool(sanitize(&message)),
        HermesError::Storage(message) => HermesError::Storage(sanitize(&message)),
        HermesError::Conflict(message) => HermesError::Conflict(sanitize(&message)),
        HermesError::Protocol(message) => HermesError::Protocol(sanitize(&message)),
        HermesError::Validation(message) => HermesError::Validation(sanitize(&message)),
        HermesError::Cancelled(message) => HermesError::Cancelled(sanitize(&message)),
        HermesError::Timeout(message) => HermesError::Timeout(sanitize(&message)),
    }
}

/// Build a proxy-free, redirect-refusing client pinned to the resolved addresses.
fn pinned_client(url: &Url, addrs: &[SocketAddr], timeout_secs: u64) -> HermesResult<Client> {
    let mut builder = reqwest_client_builder_with_extra_ca()
        .no_proxy()
        .redirect(redirect::Policy::none())
        .connect_timeout(CLOUD_CONNECT_TIMEOUT)
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .user_agent(concat!("hermes-sandbox/", env!("CARGO_PKG_VERSION")));
    if let Some(url::Host::Domain(domain)) = url.host() {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    builder.build().map_err(|error| {
        HermesError::Tool(format!(
            "failed to build cloud HTTP client: {}",
            error.without_url()
        ))
    })
}

/// Parameters for one SSRF-guarded JSON request to a cloud sandbox backend.
struct JsonRequest<'a> {
    backend: &'a str,
    raw_url: &'a str,
    allow_private: bool,
    method: Method,
    headers: HeaderMap,
    body: Option<&'a Value>,
    timeout_secs: u64,
    secrets: Option<&'a SecretScope>,
}

/// Failure from one cloud request, including whether the request may have
/// reached the provider and any HTTP status that was received.
struct JsonRequestFailure {
    error: HermesError,
    dispatched: bool,
    status: Option<StatusCode>,
}

/// Send one JSON request and return its bounded response body.
///
/// Non-success statuses fail with a redacted body preview (redacting before
/// truncating to 256 chars); redirects are never followed and each URL is
/// re-resolved through the SSRF policy.
async fn send_json_request(spec: JsonRequest<'_>) -> HermesResult<BoundedBody> {
    send_json_request_detailed(spec, None)
        .await
        .map_err(|failure| failure.error)
}

/// Send one request while retaining the evidence needed to classify a sandbox
/// creation outcome.
///
/// `dispatch_flag` is set immediately before the request is handed to the HTTP
/// client, so a future cancelled during send can be distinguished from one
/// cancelled during local validation, DNS resolution, or client construction.
async fn send_json_request_detailed(
    spec: JsonRequest<'_>,
    dispatch_flag: Option<Arc<AtomicBool>>,
) -> Result<BoundedBody, JsonRequestFailure> {
    let (url, addrs) =
        match resolve_url(spec.backend, spec.raw_url, spec.allow_private, spec.secrets).await {
            Ok(resolved) => resolved,
            Err(error) => {
                return Err(JsonRequestFailure {
                    error,
                    dispatched: false,
                    status: None,
                });
            }
        };
    let client = match pinned_client(&url, &addrs, spec.timeout_secs) {
        Ok(client) => client,
        Err(error) => {
            return Err(JsonRequestFailure {
                error,
                dispatched: false,
                status: None,
            });
        }
    };
    let mut request = client.request(spec.method, url).headers(spec.headers);
    if let Some(payload) = spec.body {
        request = request.json(payload);
    }
    if let Some(flag) = dispatch_flag.as_ref() {
        flag.store(true, Ordering::SeqCst);
    }
    let response = match request.send().await {
        Ok(response) => response,
        Err(error) => {
            return Err(JsonRequestFailure {
                error: transport_error(spec.backend, spec.timeout_secs, error, spec.secrets),
                dispatched: true,
                status: None,
            });
        }
    };
    let status = response.status();
    let bounded = match read_bounded_response(response, spec.secrets).await {
        Ok(bounded) => bounded,
        Err(error) => {
            return Err(JsonRequestFailure {
                error,
                dispatched: true,
                status: Some(status),
            });
        }
    };
    if !status.is_success() {
        let decoded = String::from_utf8_lossy(&bounded.bytes);
        let preview = char_preview(&Redactor::redact_text(&decoded, spec.secrets), 256);
        return Err(JsonRequestFailure {
            error: HermesError::Tool(format!(
                "{} sandbox request failed with HTTP status {status}: {preview}",
                spec.backend
            )),
            dispatched: true,
            status: Some(status),
        });
    }
    Ok(bounded)
}

const MAX_EMPTY_CHUNKS: usize = 64;

struct BoundedBodyState {
    bytes: Vec<u8>,
    truncated: bool,
    empty_chunks: usize,
}

impl BoundedBodyState {
    fn new(content_length: Option<u64>) -> Self {
        Self {
            bytes: Vec::new(),
            truncated: content_length.is_some_and(|length| length > MAX_CLOUD_BODY_BYTES as u64),
            empty_chunks: 0,
        }
    }

    fn push_chunk(&mut self, chunk: &[u8]) -> HermesResult<bool> {
        if chunk.is_empty() {
            self.empty_chunks = self.empty_chunks.saturating_add(1);
            if self.empty_chunks > MAX_EMPTY_CHUNKS {
                return Err(HermesError::Tool(format!(
                    "cloud response body exceeded {MAX_EMPTY_CHUNKS} empty chunks"
                )));
            }
            return Ok(true);
        }
        self.empty_chunks = 0;
        if self.bytes.len() == MAX_CLOUD_BODY_BYTES {
            self.truncated = true;
            return Ok(false);
        }

        let remaining = MAX_CLOUD_BODY_BYTES.saturating_sub(self.bytes.len());
        let take = chunk.len().min(remaining);
        let (retained, overflow) = chunk.split_at(take);
        self.bytes.extend_from_slice(retained);
        if !overflow.is_empty() {
            self.truncated = true;
            return Ok(false);
        }
        Ok(self.bytes.len() < MAX_CLOUD_BODY_BYTES || !self.truncated)
    }

    fn finish(self) -> BoundedBody {
        BoundedBody {
            bytes: self.bytes,
            truncated: self.truncated,
        }
    }
}

/// Read at most [`MAX_CLOUD_BODY_BYTES`] from `response`.
async fn read_bounded_response(
    mut response: Response,
    secrets: Option<&SecretScope>,
) -> HermesResult<BoundedBody> {
    let mut state = BoundedBodyState::new(response.content_length());
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        let sanitized = Redactor::redact_text(&error.without_url().to_string(), secrets);
        HermesError::Tool(format!("cloud response body read failed: {sanitized}"))
    })? {
        if !state.push_chunk(&chunk)? {
            break;
        }
    }
    Ok(state.finish())
}

/// Classify a transport failure, mapping request timeouts to the timeout
/// error category.
fn transport_error(
    backend: &str,
    timeout_secs: u64,
    error: reqwest::Error,
    secrets: Option<&SecretScope>,
) -> HermesError {
    if error.is_timeout() {
        HermesError::Timeout(format!(
            "{backend} sandbox request timed out after {}s",
            timeout_secs.max(1)
        ))
    } else {
        let sanitized = Redactor::redact_text(&error.without_url().to_string(), secrets);
        HermesError::Tool(format!("{backend} sandbox request failed: {sanitized}"))
    }
}

/// Apply one combined output budget, redacting the complete body-bounded streams
/// before truncating so no secret is split and capture retains the true tail.
fn bounded_streams(
    stdout: &str,
    stderr: &str,
    max_bytes: usize,
    secrets: Option<&SecretScope>,
) -> (String, String, bool) {
    let stdout_redacted = Redactor::redact_text(stdout, secrets);
    let stderr_redacted = Redactor::redact_text(stderr, secrets);
    let stderr_max_bytes = max_bytes.saturating_sub(stdout_redacted.len().min(max_bytes));
    let (stdout, stdout_truncated) = capture_bounded(stdout_redacted.as_bytes(), max_bytes);
    let (stderr, stderr_truncated) = capture_bounded(stderr_redacted.as_bytes(), stderr_max_bytes);
    (stdout, stderr, stdout_truncated || stderr_truncated)
}

/// Build a bearer `Authorization` header map.
fn bearer_headers(token: &str) -> HermesResult<HeaderMap> {
    let mut headers = HeaderMap::new();
    let header = Zeroizing::new(format!("Bearer {token}"));
    let value = HeaderValue::from_str(header.as_str()).map_err(|_| {
        HermesError::Validation("bearer token contains invalid header characters".to_owned())
    })?;
    value.to_str().map_err(|_| {
        HermesError::Validation("bearer token contains invalid header characters".to_owned())
    })?;
    headers.insert(AUTHORIZATION, value);
    Ok(headers)
}

/// Insert one static-named header with a validated value.
fn insert_header(headers: &mut HeaderMap, name: &'static str, value: &str) -> HermesResult<()> {
    let header_name = HeaderName::from_static(name);
    let header_value = HeaderValue::from_str(value).map_err(|_| {
        HermesError::Validation(format!("{name} contains invalid header characters"))
    })?;
    header_value.to_str().map_err(|_| {
        HermesError::Validation(format!("{name} contains invalid header characters"))
    })?;
    headers.insert(header_name, header_value);
    Ok(())
}

/// Reject URL path segments that could escape or rewrite the request target.
fn validate_path_segment(backend: &str, label: &str, value: &str) -> HermesResult<()> {
    let invalid = value.is_empty()
        || value.len() > 128
        || matches!(value, "." | "..")
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
    if invalid {
        return Err(HermesError::Validation(format!(
            "{backend} {label} must contain only 1-128 ASCII alphanumeric, '-', '_', or '.' characters and must not be '.' or '..'"
        )));
    }
    Ok(())
}

/// Reject free-form labels (used in request bodies) that are empty or carry
/// control characters.
fn validate_label(backend: &str, label: &str, value: &str) -> HermesResult<()> {
    let invalid =
        value.trim().is_empty() || value.len() > 256 || value.chars().any(char::is_control);
    if invalid {
        return Err(HermesError::Validation(format!(
            "{backend} {label} must be 1-256 characters without control characters"
        )));
    }
    Ok(())
}

/// Reject zero timeouts, which would produce busy-failing requests.
fn validate_timeout(backend: &str, timeout_secs: u64) -> HermesResult<()> {
    if timeout_secs == 0 {
        return Err(HermesError::Validation(format!(
            "{backend} timeout must be at least one second"
        )));
    }
    Ok(())
}

/// Render a trimmed credential, rejecting empty and whitespace-only values.
fn non_empty_trimmed<'a>(value: &'a str, label: &str) -> HermesResult<&'a str> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Err(HermesError::Validation(format!(
            "{label} must not be empty or whitespace-only"
        )))
    } else {
        Ok(trimmed)
    }
}

/// Render a URL only when it is parseable and carries no credentials, query,
/// fragment, or opaque data.
struct RedactedUrlDebug<'a>(&'a str);

impl fmt::Debug for RedactedUrlDebug<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let can_emit = !self.0.contains('@')
            && Url::parse(self.0).is_ok_and(|url| {
                url.username().is_empty()
                    && url.password().is_none()
                    && url.query().is_none()
                    && url.fragment().is_none()
                    && !url.cannot_be_a_base()
            });
        if can_emit {
            fmt::Debug::fmt(self.0, f)
        } else {
            fmt::Debug::fmt(REDACTED, f)
        }
    }
}

/// Render an optional credential as `Some("[REDACTED]")` or `None` in Debug
/// output.
struct RedactedDebug<'a>(&'a Option<String>);

impl fmt::Debug for RedactedDebug<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(_) => write!(f, "Some(\"{REDACTED}\")"),
            None => f.write_str("None"),
        }
    }
}

/// Retain at most `max_chars` Unicode scalar values from a string.
fn char_preview(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value
)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::extract::{Request, State};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Json};
    use axum::routing::{delete, get, post};
    use hermes_terminal::TRUNCATION_MARKER;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    type SharedRequests = Arc<Mutex<Vec<RecordedRequest>>>;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Value,
    }

    impl RecordedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }
    }

    fn exec_request(command: &str) -> ExecRequest {
        ExecRequest {
            command: command.to_owned(),
            ..ExecRequest::default()
        }
    }

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}")
    }

    async fn record(state: &SharedRequests, request: Request) {
        let method = request.method().to_string();
        let path = request.uri().path().to_string();
        let headers = request
            .headers()
            .iter()
            .filter_map(|(name, value)| Some((name.to_string(), value.to_str().ok()?.to_string())))
            .collect();
        let bytes = axum::body::to_bytes(request.into_body(), MAX_CLOUD_BODY_BYTES + 4096)
            .await
            .unwrap_or_default();
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        state.lock().unwrap().push(RecordedRequest {
            method,
            path,
            headers,
            body,
        });
    }

    async fn modal_run(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"stdout": "modal-out", "stderr": "modal-err", "exit_code": 0}))
    }

    async fn modal_create(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"sandbox_id": "sb-modal-1"}))
    }

    async fn modal_delete(State(state): State<SharedRequests>, request: Request) -> StatusCode {
        record(&state, request).await;
        StatusCode::OK
    }

    async fn modal_broken(
        State(state): State<SharedRequests>,
        request: Request,
    ) -> (StatusCode, &'static str) {
        record(&state, request).await;
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "backend exploded: opaque-cloud-error-secret",
        )
    }

    /// Fail with HTTP 500 after reflecting the request's authentication
    /// headers back in the body, mirroring providers that echo credential
    /// material inside error bodies.
    async fn reflected_credentials_500(
        State(state): State<SharedRequests>,
        request: Request,
    ) -> (StatusCode, String) {
        let mut body = String::from("upstream failed while validating credentials");
        for (name, value) in request.headers() {
            let name = name.as_str();
            if (name.eq_ignore_ascii_case("authorization")
                || name.contains("key")
                || name.contains("token"))
                && let Ok(value) = value.to_str()
            {
                body.push(' ');
                body.push_str(name);
                body.push(' ');
                body.push_str(value);
            }
        }
        record(&state, request).await;
        (StatusCode::INTERNAL_SERVER_ERROR, body)
    }

    async fn modal_secret(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(
            json!({"stdout": "token=leaked-secret-value-987", "stderr": "opaque-cloud-request-secret", "exit_code": 0}),
        )
    }

    async fn modal_large(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"stdout": "x".repeat(512 * 1024), "stderr": "", "exit_code": 0}))
    }

    async fn modal_huge(State(state): State<SharedRequests>, request: Request) -> String {
        record(&state, request).await;
        "y".repeat(MAX_CLOUD_BODY_BYTES + 8192)
    }

    async fn ok_health(State(state): State<SharedRequests>, request: Request) -> StatusCode {
        record(&state, request).await;
        StatusCode::OK
    }

    async fn daytona_execute(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"result": "daytona-out", "stderr": "daytona-err", "exit_code": 4}))
    }

    async fn daytona_create(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"id": "sbx-daytona-7"}))
    }

    async fn vercel_execute(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"output": "vercel-out", "exitCode": 2}))
    }

    async fn vercel_create(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"sandboxId": "sb-vercel-9"}))
    }

    fn modal_terminal(endpoint: &str) -> ModalTerminal {
        ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo")
                .with_modal_keys("modal-id-123", "modal-secret-456"),
            true,
        )
        .unwrap()
    }

    #[test]
    fn cloud_backends_report_configured_limits() {
        let modal = ModalTerminal::new(
            ModalConfig::new("https://api.modal.com", "ws", "app")
                .with_timeout_secs(u64::MAX)
                .with_bearer_token("modal-token"),
        )
        .unwrap();
        let daytona = DaytonaTerminal::new(
            DaytonaConfig::new("https://api.daytona.example", "sbx")
                .with_timeout_secs(u64::MAX)
                .with_bearer_token("daytona-token"),
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::new(
            VercelSandboxConfig::new("https://api.vercel.example", "project", "team")
                .with_timeout_secs(u64::MAX)
                .with_bearer_token("vercel-token"),
        )
        .unwrap();

        let backends: [&dyn TerminalBackend; 3] = [&modal, &daytona, &vercel];
        for backend in backends {
            assert_eq!(backend.max_timeout_secs(), MAX_TIMEOUT_SECS);
            assert_eq!(backend.max_output_bytes(), Some(DEFAULT_CLOUD_OUTPUT_BYTES));
        }
    }

    #[test]
    fn cloud_request_limits_are_clamped() {
        assert_eq!(clamp_cloud_timeout(None, 30), 30);
        assert_eq!(clamp_cloud_timeout(Some(0), 30), 1);
        assert_eq!(clamp_cloud_timeout(Some(u64::MAX), 30), 30);
        assert_eq!(clamp_cloud_output(None, 128), 128);
        assert_eq!(clamp_cloud_output(Some(0), 128), 1);
        assert_eq!(clamp_cloud_output(Some(usize::MAX), 128), 128);
    }

    #[test]
    fn cloud_output_limit_is_shared_by_stdout_and_stderr() {
        let stdout = "x".repeat(32);
        let stderr = "y".repeat(32);
        let (stdout, stderr, truncated) = bounded_streams(&stdout, &stderr, 16, None);
        assert!(truncated);
        assert!(stdout.contains(TRUNCATION_MARKER));
        assert_eq!(stderr, TRUNCATION_MARKER);
        let retained = stdout.replace(TRUNCATION_MARKER, "").len()
            + stderr.replace(TRUNCATION_MARKER, "").len();
        assert_eq!(retained, 16);

        // Redaction runs before truncation so a tight max_output_bytes cannot
        // split a secret across TRUNCATION_MARKER and leak its halves.
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets
            .set("CLOUD_SPLIT_SECRET", "opaque-cloud-request-secret")
            .unwrap();
        let (out, err, _) = bounded_streams(
            "opaque-cloud-request-secret",
            "opaque-cloud-request-secret",
            26,
            Some(&secrets),
        );
        assert!(!out.contains("opaque-cloud"), "{out}");
        assert!(!out.contains("equest-secret"), "{out}");
        assert!(!err.contains("opaque-cloud"), "{err}");
        assert!(!err.contains("equest-secret"), "{err}");
        assert_eq!(out, "[REDACTED]");
        assert_eq!(err, "[REDACTED]");
    }

    #[tokio::test]
    async fn cloud_backends_reject_host_cwd_and_environment() {
        let modal = ModalTerminal::new(
            ModalConfig::new("https://api.modal.com", "ws", "app").with_bearer_token("t"),
        )
        .unwrap();
        let daytona = DaytonaTerminal::new(
            DaytonaConfig::new("https://api.daytona.example", "sbx").with_bearer_token("t"),
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::new(
            VercelSandboxConfig::new("https://api.vercel.example", "project", "team")
                .with_bearer_token("t"),
        )
        .unwrap();

        let backends: [&dyn TerminalBackend; 3] = [&modal, &daytona, &vercel];
        for backend in backends {
            let mut cwd_request = exec_request("printf should-not-run");
            cwd_request.cwd = Some("/tmp".into());
            let error = backend.execute(&cwd_request).await.unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)));
            assert!(error.to_string().contains("working directories"));

            let mut env_request = exec_request("printf should-not-run");
            env_request
                .env
                .insert("CUSTOM_VALUE".to_owned(), "host-input".to_owned());
            let error = backend.execute(&env_request).await.unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)));
            assert!(error.to_string().contains("environment variables"));
        }
    }

    #[tokio::test]
    async fn modal_exec_roundtrip_against_mock_server() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_run))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        assert_eq!(terminal.name(), "modal");

        let output = terminal.exec(exec_request("echo modal")).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "modal-out");
        assert_eq!(output.stderr, "modal-err");
        assert!(!output.truncated);
        assert!(!output.timed_out);

        // The TerminalBackend trait object routes through the same path.
        let backend: &dyn TerminalBackend = &terminal;
        assert_eq!(backend.kind(), TerminalBackendKind::Modal);
        let mut clamped = exec_request("echo clamped");
        clamped.timeout_secs = Some(u64::MAX);
        clamped.max_output_bytes = Some(usize::MAX);
        let output = backend.execute(&clamped).await.unwrap();
        assert_eq!(output.stdout, "modal-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.starts_with("/v1/run/"))
            .unwrap();
        assert_eq!(run.method, "POST");
        assert_eq!(run.path, "/v1/run/ws-demo/app-demo");
        assert_eq!(run.header("modal-key-id"), Some("modal-id-123"));
        assert_eq!(run.header("modal-key-secret"), Some("modal-secret-456"));
        assert_eq!(run.header("authorization"), None);
        assert_eq!(run.body["command"], "echo modal");
        assert_eq!(run.body["env"], serde_json::json!({}));
        assert_eq!(run.body["timeout_secs"], DEFAULT_CLOUD_TIMEOUT_SECS);
        assert_eq!(recorded.len(), 2);
        let clamped_run = &recorded[1];
        assert_eq!(clamped_run.body["command"], "echo clamped");
        assert_eq!(clamped_run.body["timeout_secs"], DEFAULT_CLOUD_TIMEOUT_SECS);
    }

    #[tokio::test]
    async fn modal_create_and_destroy_sandbox_lifecycle() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_run))
            .route("/v1/sandboxes", post(modal_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo").with_bearer_token("modal-bearer-789"),
            true,
        )
        .unwrap();

        assert_eq!(terminal.sandbox_id(), None);
        assert!(!terminal.destroy_sandbox().await.unwrap());

        let sandbox_id = terminal.create_sandbox().await.unwrap();
        assert_eq!(sandbox_id, "sb-modal-1");
        assert_eq!(terminal.sandbox_id(), Some("sb-modal-1".to_owned()));

        // A second create is refused without a second HTTP call.
        let before = requests.lock().unwrap().len();
        assert!(terminal.create_sandbox().await.is_err());
        assert_eq!(requests.lock().unwrap().len(), before);

        // Exec carries the active sandbox id and bearer credentials.
        terminal.exec(exec_request("echo hi")).await.unwrap();
        {
            let recorded = requests.lock().unwrap();
            let run = recorded
                .iter()
                .find(|entry| entry.path.starts_with("/v1/run/"))
                .unwrap();
            assert_eq!(run.body["sandbox_id"], "sb-modal-1");
            assert_eq!(run.header("authorization"), Some("Bearer modal-bearer-789"));
        }

        assert!(terminal.destroy_sandbox().await.unwrap());
        assert_eq!(terminal.sandbox_id(), None);
        {
            let recorded = requests.lock().unwrap();
            let delete = recorded
                .iter()
                .find(|entry| entry.method == "DELETE")
                .unwrap();
            assert_eq!(delete.path, "/v1/sandboxes/sb-modal-1");
        }
        assert!(!terminal.destroy_sandbox().await.unwrap());
    }

    #[tokio::test]
    async fn modal_health_check_reports_status() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/health", get(ok_health))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        terminal.health_check().await.unwrap();
        {
            let recorded = requests.lock().unwrap();
            assert_eq!(recorded[0].method, "GET");
            assert_eq!(recorded[0].path, "/v1/health");
            assert!(recorded[0].header("authorization").is_none());
        }

        let bare = serve(Router::new()).await;
        let failing = modal_terminal(&bare);
        assert!(failing.health_check().await.is_err());
    }

    #[tokio::test]
    async fn modal_exec_maps_http_failure_to_error() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_broken))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets
            .set("CLOUD_ERROR_VALUE", "opaque-cloud-error-secret")
            .unwrap();
        let request = exec_request("echo modal").with_secrets(Arc::new(secrets));
        let error = terminal.exec(request).await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("opaque-cloud-error-secret"));
        assert!(error.to_string().contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn modal_exec_truncates_large_streams() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_large))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let output = terminal.exec(exec_request("yes")).await.unwrap();
        assert!(output.truncated);
        assert!(output.stdout.contains(TRUNCATION_MARKER));
        assert!(output.stdout.starts_with("xxxx"));
        assert!(output.stdout.len() < 512 * 1024);
    }

    #[tokio::test]
    async fn modal_exec_fails_closed_when_body_bound_is_exceeded() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_huge))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let error = terminal.exec(exec_request("yes")).await.unwrap_err();
        assert!(error.to_string().contains("modal"), "{error}");
    }

    #[tokio::test]
    async fn modal_exec_redacts_secret_shapes_from_streams() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_secret))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets
            .set("CLOUD_REQUEST_VALUE", "opaque-cloud-request-secret")
            .unwrap();
        let request = exec_request("env").with_secrets(Arc::new(secrets));
        let output = terminal.exec(request).await.unwrap();
        assert_eq!(output.stdout.trim(), "token=[REDACTED]");
        assert!(!output.stdout.contains("leaked-secret-value-987"));
        assert_eq!(output.stderr, "[REDACTED]");
        assert!(!output.stderr.contains("opaque-cloud-request-secret"));
    }

    #[tokio::test]
    async fn daytona_exec_roundtrip_against_mock_server() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{id}/execute", post(daytona_execute))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("daytona-bearer-42"),
            true,
        )
        .unwrap();
        assert_eq!(terminal.name(), "daytona");

        let output = terminal.exec(exec_request("echo daytona")).await.unwrap();
        assert_eq!(output.exit_code, 4);
        assert_eq!(output.stdout, "daytona-out");
        assert_eq!(output.stderr, "daytona-err");
        assert!(!output.truncated);

        let backend: &dyn TerminalBackend = &terminal;
        assert_eq!(backend.kind(), TerminalBackendKind::Daytona);
        let output = backend
            .execute(&exec_request("echo daytona"))
            .await
            .unwrap();
        assert_eq!(output.stdout, "daytona-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.ends_with("/execute"))
            .unwrap();
        assert_eq!(run.path, "/v1/sandboxes/sbx-demo/execute");
        assert_eq!(
            run.header("authorization"),
            Some("Bearer daytona-bearer-42")
        );
        assert_eq!(run.body["command"], "echo daytona");
    }

    #[tokio::test]
    async fn daytona_create_destroy_and_routing_lifecycle() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{id}/execute", post(daytona_execute))
            .route("/v1/sandboxes", post(daytona_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("daytona-bearer-42"),
            true,
        )
        .unwrap();

        // Before creation, exec targets the configured sandbox id.
        terminal.exec(exec_request("echo one")).await.unwrap();
        assert_eq!(
            requests.lock().unwrap()[0].path,
            "/v1/sandboxes/sbx-demo/execute"
        );

        let sandbox_id = terminal.create_sandbox().await.unwrap();
        assert_eq!(sandbox_id, "sbx-daytona-7");

        // After creation, exec is routed to the created sandbox.
        terminal.exec(exec_request("echo two")).await.unwrap();
        assert_eq!(
            requests.lock().unwrap().last().unwrap().path,
            "/v1/sandboxes/sbx-daytona-7/execute"
        );

        assert!(terminal.destroy_sandbox().await.unwrap());
        {
            let recorded = requests.lock().unwrap();
            let delete = recorded
                .iter()
                .find(|entry| entry.method == "DELETE")
                .unwrap();
            assert_eq!(delete.path, "/v1/sandboxes/sbx-daytona-7");
        }
        assert_eq!(terminal.sandbox_id(), None);

        // The create request body carries the configured target.
        let recorded = requests.lock().unwrap();
        let create = recorded
            .iter()
            .find(|entry| entry.method == "POST" && entry.path == "/v1/sandboxes")
            .unwrap();
        assert_eq!(create.body["target"], "sbx-demo");
    }

    #[tokio::test]
    async fn daytona_health_check_reports_status() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/health", get(ok_health))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("t"),
            true,
        )
        .unwrap();
        terminal.health_check().await.unwrap();
        assert_eq!(requests.lock().unwrap()[0].path, "/health");

        let bare = serve(Router::new()).await;
        let failing = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(bare, "sbx-demo").with_bearer_token("t"),
            true,
        )
        .unwrap();
        assert!(failing.health_check().await.is_err());
    }

    #[tokio::test]
    async fn vercel_exec_roundtrip_against_mock_server() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{project}/execute", post(vercel_execute))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        assert_eq!(terminal.name(), "vercel-sandbox");

        let output = terminal.exec(exec_request("echo vercel")).await.unwrap();
        assert_eq!(output.exit_code, 2);
        assert_eq!(output.stdout, "vercel-out");
        assert!(!output.truncated);

        let backend: &dyn TerminalBackend = &terminal;
        assert_eq!(backend.kind(), TerminalBackendKind::Vercel);
        let output = backend.execute(&exec_request("echo vercel")).await.unwrap();
        assert_eq!(output.stdout, "vercel-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.ends_with("/execute"))
            .unwrap();
        assert_eq!(run.path, "/v1/sandboxes/proj-demo/execute");
        assert_eq!(run.header("authorization"), Some("Bearer vercel-bearer-77"));
        assert_eq!(run.header("x-vercel-project-id"), Some("proj-demo"));
        assert_eq!(run.header("x-vercel-team-id"), Some("team-demo"));
        assert_eq!(run.body["command"], "echo vercel");
    }

    #[tokio::test]
    async fn vercel_create_and_destroy_lifecycle() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{project}/execute", post(vercel_execute))
            .route("/v1/sandboxes", post(vercel_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();

        let sandbox_id = terminal.create_sandbox().await.unwrap();
        assert_eq!(sandbox_id, "sb-vercel-9");
        assert_eq!(terminal.sandbox_id(), Some("sb-vercel-9".to_owned()));

        terminal.exec(exec_request("echo hi")).await.unwrap();
        {
            let recorded = requests.lock().unwrap();
            let run = recorded
                .iter()
                .find(|entry| entry.path.ends_with("/execute"))
                .unwrap();
            assert_eq!(run.body["sandbox_id"], "sb-vercel-9");
            assert_eq!(run.header("x-vercel-project-id"), Some("proj-demo"));
        }

        assert!(terminal.destroy_sandbox().await.unwrap());
        assert_eq!(terminal.sandbox_id(), None);

        let recorded = requests.lock().unwrap();
        let create = recorded
            .iter()
            .find(|entry| entry.method == "POST" && entry.path == "/v1/sandboxes")
            .unwrap();
        assert_eq!(create.body["project_id"], "proj-demo");
        assert_eq!(create.body["team_id"], "team-demo");
        assert_eq!(create.body["runtime"], "node");
    }

    #[tokio::test]
    async fn vercel_health_check_reports_status() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/health", get(ok_health))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        terminal.health_check().await.unwrap();
        assert_eq!(requests.lock().unwrap()[0].path, "/v1/health");

        let bare = serve(Router::new()).await;
        let failing = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(bare, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        assert!(failing.health_check().await.is_err());
    }

    #[tokio::test]
    async fn modal_health_check_errors_redact_backend_credentials() {
        let app = Router::new().route(
            "/v1/health",
            get(|| async {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "provider rejected modal-health-opaque-value",
                )
            }),
        );
        let endpoint = serve(app).await;
        let terminal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo")
                .with_modal_keys("modal-health-id", "modal-health-opaque-value"),
            true,
        )
        .unwrap();

        let error = terminal.health_check().await.unwrap_err().to_string();
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(!error.contains("modal-health-opaque-value"), "{error}");
    }

    #[tokio::test]
    async fn daytona_health_check_errors_redact_backend_credentials() {
        let app = Router::new().route(
            "/health",
            get(|| async {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "provider rejected daytona-health-opaque-value",
                )
            }),
        );
        let endpoint = serve(app).await;
        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo")
                .with_bearer_token("daytona-health-opaque-value"),
            true,
        )
        .unwrap();

        let error = terminal.health_check().await.unwrap_err().to_string();
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(!error.contains("daytona-health-opaque-value"), "{error}");
    }

    #[tokio::test]
    async fn vercel_health_check_errors_redact_backend_credentials() {
        let app = Router::new().route(
            "/v1/health",
            get(|| async {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "provider rejected vercel-health-opaque-value",
                )
            }),
        );
        let endpoint = serve(app).await;
        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-health-opaque-value"),
            true,
        )
        .unwrap();

        let error = terminal.health_check().await.unwrap_err().to_string();
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(!error.contains("vercel-health-opaque-value"), "{error}");
    }

    #[test]
    fn debug_impls_redact_all_credentials() {
        let modal = ModalConfig::new("https://api.modal.com", "ws-demo", "app-demo")
            .with_modal_keys("modal-id-123", "modal-secret-456")
            .with_bearer_token("modal-bearer-789");
        for text in [format!("{modal:?}"), format!("{:?}", modal.clone())] {
            assert!(text.contains("[REDACTED]"), "{text}");
            assert!(!text.contains("modal-id-123"), "{text}");
            assert!(!text.contains("modal-secret-456"), "{text}");
            assert!(!text.contains("modal-bearer-789"), "{text}");
            assert!(text.contains("ws-demo"), "{text}");
        }

        let terminal = ModalTerminal::new(modal).unwrap();
        let text = format!("{terminal:?}");
        assert!(!text.contains("modal-secret-456"), "{text}");
        assert!(text.contains("ModalTerminal"), "{text}");

        let daytona = DaytonaConfig::new("https://api.daytona.example", "sbx-demo")
            .with_bearer_token("daytona-bearer-42");
        assert!(!format!("{daytona:?}").contains("daytona-bearer-42"));
        let daytona_terminal = DaytonaTerminal::new(daytona).unwrap();
        assert!(!format!("{daytona_terminal:?}").contains("daytona-bearer-42"));

        let vercel = VercelSandboxConfig::new("https://api.vercel.example", "p", "t")
            .with_bearer_token("vercel-bearer-77");
        assert!(!format!("{vercel:?}").contains("vercel-bearer-77"));
        let vercel_terminal = VercelSandboxTerminal::new(vercel).unwrap();
        assert!(!format!("{vercel_terminal:?}").contains("vercel-bearer-77"));
    }

    #[test]
    fn debug_redacts_url_userinfo_for_valid_and_malformed_urls() {
        for raw_url in [
            "https://url-user:url-password@example.com/base",
            "https://:url-password@example.com/base",
            "https://url-user:url-password@[::1",
            "not a URL containing url-user:url-password@example.com",
            "://url-user:url-password@example.com",
            "user:pass@example.com",
            "https://proxy.example.com/https://user:pass@api.modal.com",
        ] {
            let modal = format!("{:?}", ModalConfig::new(raw_url, "ws", "app"));
            let daytona = format!("{:?}", DaytonaConfig::new(raw_url, "sandbox"));
            let vercel = format!("{:?}", VercelSandboxConfig::new(raw_url, "project", "team"));
            for rendered in [modal, daytona, vercel] {
                assert!(!rendered.contains("user"), "{rendered}");
                assert!(!rendered.contains("pass"), "{rendered}");
                assert!(rendered.contains("[REDACTED]"), "{rendered}");
            }
        }

        let plain = "https://api.modal.com";
        assert_eq!(
            format!("{:?}", RedactedUrlDebug(plain)),
            format!("{plain:?}")
        );
    }

    #[test]
    fn blank_credentials_fail_closed_in_headers_and_scopes() {
        for blank in ["", " \t\r\n"] {
            let modal_configs = [
                ModalConfig::new("https://api.modal.com", "ws", "app")
                    .with_modal_keys(blank, "modal-secret"),
                ModalConfig::new("https://api.modal.com", "ws", "app")
                    .with_modal_keys("modal-id", blank),
                ModalConfig::new("https://api.modal.com", "ws", "app").with_bearer_token(blank),
            ];
            for config in modal_configs {
                assert!(matches!(
                    config.auth_headers(),
                    Err(HermesError::Validation(_))
                ));
                assert!(matches!(
                    config.credential_scope(),
                    Err(HermesError::Validation(_))
                ));
            }

            let daytona = DaytonaConfig::new("https://api.daytona.example", "sandbox")
                .with_bearer_token(blank);
            assert!(matches!(
                daytona.auth_headers(),
                Err(HermesError::Validation(_))
            ));
            assert!(matches!(
                daytona.credential_scope(),
                Err(HermesError::Validation(_))
            ));

            let vercel = VercelSandboxConfig::new("https://api.vercel.example", "project", "team")
                .with_bearer_token(blank);
            assert!(matches!(
                vercel.auth_headers(),
                Err(HermesError::Validation(_))
            ));
            assert!(matches!(
                vercel.credential_scope(),
                Err(HermesError::Validation(_))
            ));
        }
    }

    #[test]
    fn modal_auth_builders_clear_competing_fields() {
        let bearer = ModalConfig::new("https://api.modal.com", "ws", "app")
            .with_modal_keys("modal-id", "modal-secret")
            .with_bearer_token("modal-bearer");
        assert_eq!(bearer.token_id, None);
        assert_eq!(bearer.token_secret, None);
        let headers = bearer.auth_headers().unwrap();
        assert_eq!(
            headers
                .get(AUTHORIZATION)
                .and_then(|value| value.to_str().ok()),
            Some("Bearer modal-bearer")
        );
        assert!(headers.get("modal-key-id").is_none());
        assert!(headers.get("modal-key-secret").is_none());

        let keys = ModalConfig::new("https://api.modal.com", "ws", "app")
            .with_bearer_token("modal-bearer")
            .with_modal_keys("modal-id", "modal-secret");
        assert_eq!(keys.bearer_token, None);
        let headers = keys.auth_headers().unwrap();
        assert!(headers.get(AUTHORIZATION).is_none());
        assert_eq!(
            headers
                .get("modal-key-id")
                .and_then(|value| value.to_str().ok()),
            Some("modal-id")
        );
        assert_eq!(
            headers
                .get("modal-key-secret")
                .and_then(|value| value.to_str().ok()),
            Some("modal-secret")
        );
    }

    #[test]
    fn ssrf_refuses_private_and_metadata_targets() {
        for base in [
            "http://127.0.0.1:9911",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5:8080",
            "http://192.168.1.10/",
            "http://[::1]:1/",
            "http://localhost:9911",
        ] {
            assert!(
                ModalTerminal::new(ModalConfig::new(base, "ws", "app").with_bearer_token("t"))
                    .is_err(),
                "modal accepted {base}"
            );
            assert!(
                DaytonaTerminal::new(DaytonaConfig::new(base, "sbx").with_bearer_token("t"))
                    .is_err(),
                "daytona accepted {base}"
            );
            assert!(
                VercelSandboxTerminal::new(
                    VercelSandboxConfig::new(base, "p", "t").with_bearer_token("t")
                )
                .is_err(),
                "vercel accepted {base}"
            );
        }

        // Scheme and embedded-credential rules still apply when loopback is
        // explicitly allowed for tests.
        assert!(
            ModalTerminal::with_allow_loopback_for_tests(
                ModalConfig::new("http://user:pass@127.0.0.1:1", "ws", "app"),
                true
            )
            .is_err()
        );
        assert!(
            ModalTerminal::with_allow_loopback_for_tests(
                ModalConfig::new("ftp://127.0.0.1:1", "ws", "app"),
                true
            )
            .is_err()
        );

        // Path injection through config fields is refused.
        assert!(
            ModalTerminal::new(ModalConfig::new(
                "https://api.modal.com",
                "bad/workspace",
                "app"
            ))
            .is_err()
        );
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", "a/b")).is_err()
        );
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new(
                "https://api.daytona.example",
                "bad?query=1"
            ))
            .is_err()
        );
    }

    #[tokio::test]
    async fn missing_or_partial_credentials_fail_at_request_setup() {
        // Construction stays credential-agnostic so health probes work
        // without secrets; execution demands complete credentials.
        let bare =
            ModalTerminal::new(ModalConfig::new("https://api.modal.com", "ws", "app")).unwrap();
        assert!(bare.exec(exec_request("echo hi")).await.is_err());

        // A partial key pair is refused at construction instead of wedging
        // the first authenticated request.
        let mut partial = ModalConfig::new("https://api.modal.com", "ws", "app");
        partial.token_id = Some("only-id".to_owned());
        assert!(matches!(
            ModalTerminal::new(partial),
            Err(HermesError::Validation(_))
        ));

        let daytona =
            DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", "sbx")).unwrap();
        assert!(daytona.exec(exec_request("echo hi")).await.is_err());

        let vercel = VercelSandboxTerminal::new(VercelSandboxConfig::new(
            "https://api.vercel.example",
            "proj",
            "team",
        ))
        .unwrap();
        assert!(vercel.exec(exec_request("echo hi")).await.is_err());
    }

    #[tokio::test]
    async fn malicious_server_sandbox_id_is_rejected_and_fails_closed() {
        async fn malicious_create(
            State(state): State<SharedRequests>,
            request: Request,
        ) -> Json<Value> {
            record(&state, request).await;
            Json(json!({"sandbox_id": "../v1/admin?action=delete"}))
        }

        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(malicious_create))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;
        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-configured").with_bearer_token("test-bearer"),
            true,
        )
        .unwrap();

        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(terminal.sandbox_id(), None);
        assert_eq!(requests.lock().unwrap().len(), 1);

        // A 2xx response with an unusable identifier may still have created a
        // provider-side sandbox, so retries fail closed until reconciliation.
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
            "{error}"
        );
        assert_eq!(requests.lock().unwrap().len(), 1);

        assert!(terminal.clear_uncertain_state());
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert!(
            requests
                .lock()
                .unwrap()
                .iter()
                .all(|request| { request.method == "POST" && request.path == "/v1/sandboxes" })
        );
    }

    #[tokio::test]
    async fn transport_errors_strip_request_urls_and_secret_material() {
        let secret = "sk-test-1234567890abcdef";
        let raw_url = format!("http://127.0.0.1:9/v1/sandboxes?token={secret}");
        let error = Client::new()
            .get(raw_url)
            .header("invalid header", "value")
            .send()
            .await
            .unwrap_err();
        let rendered = transport_error("test backend", 5, error, None).to_string();
        assert!(!rendered.contains("127.0.0.1"), "{rendered}");
        assert!(!rendered.contains("/v1/sandboxes"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
    }

    #[test]
    #[ignore = "spawned with isolated proxy variables by pinned_client_ignores_ambient_proxy"]
    fn pinned_client_proxy_child() {
        let Ok(raw_url) = std::env::var("HERMES_SANDBOX_TEST_DIRECT_URL") else {
            return;
        };
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let url = Url::parse(&raw_url).unwrap();
                let addrs = url.socket_addrs(|| None).unwrap();
                let client = pinned_client(&url, &addrs, 5).unwrap();
                let response = client
                    .get(url)
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap();
                assert_eq!(response.text().await.unwrap(), "direct");
            });
    }

    #[tokio::test]
    async fn pinned_client_ignores_ambient_proxy() {
        let direct = serve(Router::new().route("/direct", get(|| async { "direct" }))).await;
        let proxy = serve(Router::new().fallback(|| async { StatusCode::BAD_GATEWAY })).await;
        let test_binary = std::env::current_exe().unwrap();
        let output = tokio::task::spawn_blocking(move || {
            std::process::Command::new(test_binary)
                .args([
                    "--exact",
                    "cloud::tests::pinned_client_proxy_child",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env("HERMES_SANDBOX_TEST_DIRECT_URL", format!("{direct}/direct"))
                .env("HTTP_PROXY", &proxy)
                .env("HTTPS_PROXY", &proxy)
                .env("ALL_PROXY", &proxy)
                .env("http_proxy", &proxy)
                .env("https_proxy", &proxy)
                .env("all_proxy", &proxy)
                .env("NO_PROXY", "")
                .env("no_proxy", "")
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert!(
            output.status.success(),
            "child stdout:\n{}\nchild stderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn validate_base_url_rejects_queries_and_fragments() {
        for base in [
            "https://api.modal.com?token=1",
            "https://api.modal.com#fragment",
            "https://api.modal.com/v1?",
            "https://api.modal.com#",
            "http://127.0.0.1:9911?next=/v1/admin",
        ] {
            let error = validate_base_url("modal", base, true).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{base}: {error}");
            assert!(
                error.to_string().contains("query string or fragment"),
                "{base}: {error}"
            );
            assert!(
                ModalTerminal::new(ModalConfig::new(base, "ws", "app").with_bearer_token("t"))
                    .is_err(),
                "modal accepted {base}"
            );
        }
        // A bare authority (and one carrying only a path) stays valid.
        assert!(validate_base_url("modal", "https://api.modal.com", false).is_ok());
        assert!(validate_base_url("modal", "https://api.modal.com/", false).is_ok());
    }

    #[test]
    fn redact_cloud_error_redacts_every_variant() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CLOUD_ERROR_SECRET", "opaque-cloud-error-value")
            .unwrap();
        let message = || "boom opaque-cloud-error-value".to_owned();
        let errors = [
            HermesError::Config(message()),
            HermesError::Io(std::io::Error::other(message())),
            HermesError::Serialization(message()),
            HermesError::NotFound(message()),
            HermesError::Security(message()),
            HermesError::Provider(message()),
            HermesError::Tool(message()),
            HermesError::Storage(message()),
            HermesError::Conflict(message()),
            HermesError::Protocol(message()),
            HermesError::Validation(message()),
            HermesError::Cancelled(message()),
            HermesError::Timeout(message()),
        ];
        for error in errors {
            let rendered = redact_cloud_error(error, Some(&secrets)).to_string();
            assert!(!rendered.contains("opaque-cloud-error-value"), "{rendered}");
            assert!(rendered.contains("[REDACTED]"), "{rendered}");
        }
        // Without a secret scope the message text still round-trips intact.
        let plain = redact_cloud_error(HermesError::Validation("kept".to_owned()), None);
        assert_eq!(plain.to_string(), "validation error: kept");
    }

    #[test]
    fn validate_path_segment_rejects_dot_segments() {
        for segment in [".", ".."] {
            let error = validate_path_segment("modal", "sandbox id", segment).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", segment))
                    .is_err()
            );
        }
        assert!(validate_path_segment("modal", "sandbox id", "sb.1").is_ok());
    }

    #[test]
    fn sandbox_slot_guards_roll_back_and_restore_on_drop() {
        let slot = SandboxSlot::default();
        let guard = slot.reserve().unwrap();
        assert!(slot.reserve().is_err());
        assert!(slot.take_active().unwrap().is_none());
        drop(guard);

        let guard = slot.reserve().unwrap();
        guard.commit("sb-42".to_owned());
        assert_eq!(slot.active_id(), Some("sb-42".to_owned()));

        let destroy_guard = slot.take_active().unwrap().unwrap();
        assert_eq!(destroy_guard.sandbox_id(), "sb-42");
        assert_eq!(slot.active_id(), None);
        assert!(slot.reserve().is_err());
        drop(destroy_guard);

        assert_eq!(slot.active_id(), Some("sb-42".to_owned()));
        let destroy_guard = slot.take_active().unwrap().unwrap();
        destroy_guard.finish();
        assert_eq!(slot.active_id(), None);
        assert!(slot.reserve().is_ok());
    }

    #[tokio::test]
    async fn destroy_sandbox_propagates_poisoned_state_lock() {
        let terminal = ModalTerminal::new(
            ModalConfig::new("https://api.modal.com", "ws", "app").with_bearer_token("t"),
        )
        .unwrap();
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _state = terminal.sandbox.state.lock().unwrap();
            panic!("intentionally poison sandbox state lock");
        }));
        assert!(poisoned.is_err());

        let error = terminal.destroy_sandbox().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Tool(message) if message.contains("state lock poisoned")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn dropped_create_sandbox_future_fails_closed_until_reconciled() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let gate = Arc::new(tokio::sync::Notify::new());
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let entered_handler = Arc::clone(&entered);
        let gate_handler = Arc::clone(&gate);
        let attempts_handler = Arc::clone(&attempts);
        let app = Router::new().route(
            "/v1/sandboxes",
            post(move || {
                let entered = Arc::clone(&entered_handler);
                let gate = Arc::clone(&gate_handler);
                let attempts = Arc::clone(&attempts_handler);
                async move {
                    if attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                        entered.notify_one();
                        gate.notified().await;
                    }
                    Json(json!({"sandbox_id": "sb-recovered"}))
                }
            }),
        );
        let endpoint = serve(app).await;
        let terminal = modal_terminal(&endpoint);

        {
            let mut create_fut = Box::pin(terminal.create_sandbox());
            tokio::select! {
                _ = &mut create_fut => panic!("first create unexpectedly completed"),
                () = entered.notified() => {}
            }
        }

        // The request reached the provider before the future was dropped, so
        // retries fail closed instead of creating another paid sandbox.
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
            "{error}"
        );
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);

        assert!(terminal.clear_uncertain_state());
        gate.notify_one();
        let created = terminal.create_sandbox().await.unwrap();
        assert_eq!(created, "sb-recovered");
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stalled_dns_host_holds_one_permit_and_does_not_block_healthy_host() {
        struct ReleaseOnDrop {
            release: Arc<(Mutex<bool>, std::sync::Condvar)>,
        }

        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                let (lock, condvar) = &*self.release;
                if let Ok(mut released) = lock.lock() {
                    *released = true;
                }
                condvar.notify_all();
                remove_test_dns_hook("stalled.dns.test");
                remove_test_dns_hook("healthy.dns.test");
            }
        }

        let _dns_lock = TEST_DNS_LOCK.lock().await;
        let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let stalled_calls = Arc::new(AtomicUsize::new(0));
        let release_hook = Arc::clone(&release);
        let calls_hook = Arc::clone(&stalled_calls);
        install_test_dns_hook(
            "stalled.dns.test",
            Arc::new(
                move |_raw_url: &str, _port: u16| -> Option<HermesResult<Vec<SocketAddr>>> {
                    calls_hook.fetch_add(1, Ordering::SeqCst);
                    let (lock, condvar) = &*release_hook;
                    let mut released = lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    while !*released {
                        released = condvar
                            .wait(released)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(Ok(vec![SocketAddr::from(([1, 1, 1, 1], 443))]))
                },
            ),
        )
        .unwrap();
        install_test_dns_hook(
            "healthy.dns.test",
            Arc::new(
                |_raw_url: &str, _port: u16| -> Option<HermesResult<Vec<SocketAddr>>> {
                    Some(Ok(vec![SocketAddr::from(([1, 1, 1, 1], 443))]))
                },
            ),
        )
        .unwrap();

        let _release_on_drop = ReleaseOnDrop {
            release: Arc::clone(&release),
        };

        let before = DNS_SEMAPHORE.available_permits();
        let mut tasks = Vec::new();
        for _ in 0..20 {
            tasks.push(tokio::spawn(async {
                tokio::time::timeout(
                    Duration::from_secs(1),
                    resolve_url("modal", "https://stalled.dns.test/v1/health", false, None),
                )
                .await
            }));
        }
        tokio::time::timeout(Duration::from_secs(2), async {
            while stalled_calls.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        for task in tasks {
            let outcome = task.await.unwrap();
            assert!(outcome.is_err(), "stalled lookup unexpectedly completed");
        }
        assert_eq!(stalled_calls.load(Ordering::SeqCst), 1);
        let consumed = before.saturating_sub(DNS_SEMAPHORE.available_permits());
        assert!(
            consumed <= 1,
            "stalled host consumed {consumed} DNS permits"
        );

        // A retry for the same stalled host joins the in-flight lookup rather
        // than spawning another blocking resolver or acquiring another permit.
        let retry = tokio::time::timeout(
            Duration::from_millis(50),
            resolve_url("modal", "https://stalled.dns.test/v1/health", false, None),
        )
        .await;
        assert!(retry.is_err(), "stalled retry unexpectedly completed");
        assert_eq!(stalled_calls.load(Ordering::SeqCst), 1);

        // A second healthy host resolves while the stalled lookup still holds
        // its single permit.
        let resolved = tokio::time::timeout(
            Duration::from_secs(5),
            resolve_url("modal", "https://healthy.dns.test/v1/health", false, None),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(resolved.1, vec![SocketAddr::from(([1, 1, 1, 1], 443))]);

        // Releasing the stalled resolver cleans up its registry entry and
        // permit, including after every original caller timed out.
        {
            let (lock, condvar) = &*release;
            let mut released = lock.lock().unwrap();
            *released = true;
            condvar.notify_all();
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if inflight_dns_count() == 0 && DNS_SEMAPHORE.available_permits() >= before {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        remove_test_dns_hook("stalled.dns.test");
        remove_test_dns_hook("healthy.dns.test");
    }

    #[tokio::test]
    async fn creation_pre_send_failures_roll_back_to_idle_and_allow_retry() {
        let _dns_lock = TEST_DNS_LOCK.lock().await;
        let slot = SandboxSlot::default();
        let credentials = SecretScope::in_memory();

        let error = create_sandbox_on_cloud(
            "modal",
            &slot,
            "https://api.modal.example/v1/sandboxes?token=query".to_owned(),
            false,
            HeaderMap::new(),
            &credentials,
            json!({}),
            5,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        drop(slot.reserve().unwrap());

        install_test_dns_hook(
            "create-failure.dns.test",
            Arc::new(
                |_raw_url: &str, _port: u16| -> Option<HermesResult<Vec<SocketAddr>>> {
                    Some(Err(HermesError::Security(
                        "test resolver rejected host".to_owned(),
                    )))
                },
            ),
        )
        .unwrap();
        let error = create_sandbox_on_cloud(
            "modal",
            &slot,
            "https://create-failure.dns.test/v1/sandboxes".to_owned(),
            false,
            HeaderMap::new(),
            &credentials,
            json!({}),
            5,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        remove_test_dns_hook("create-failure.dns.test");
        drop(slot.reserve().unwrap());

        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(modal_create))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;
        let created = create_sandbox_on_cloud(
            "modal",
            &slot,
            format!("{endpoint}/v1/sandboxes"),
            true,
            HeaderMap::new(),
            &credentials,
            json!({}),
            5,
        )
        .await
        .unwrap();
        assert_eq!(created, "sb-modal-1");
        assert_eq!(slot.active_id(), Some("sb-modal-1".to_owned()));
    }

    #[tokio::test]
    async fn creation_client_rejection_rolls_back_to_idle_and_allows_retry() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let handler_attempts = Arc::clone(&attempts);
        let app = Router::new().route(
            "/v1/sandboxes",
            post(move || {
                let attempts = Arc::clone(&handler_attempts);
                async move {
                    if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                        (StatusCode::UNPROCESSABLE_ENTITY, "creation rejected").into_response()
                    } else {
                        Json(json!({"sandbox_id": "sb-after-rejection"})).into_response()
                    }
                }
            }),
        );
        let endpoint = serve(app).await;
        let terminal = modal_terminal(&endpoint);

        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("422"), "{error}");
        assert_eq!(terminal.sandbox_id(), None);

        let created = terminal.create_sandbox().await.unwrap();
        assert_eq!(created, "sb-after-rejection");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn broken_creation_response_fails_closed_until_reconciled() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let handler_attempts = Arc::clone(&attempts);
        let app = Router::new().route(
            "/v1/sandboxes",
            post(move || {
                let attempts = Arc::clone(&handler_attempts);
                async move {
                    if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                        (StatusCode::OK, "not-json").into_response()
                    } else {
                        Json(json!({"sandbox_id": "sb-after-reconcile"})).into_response()
                    }
                }
            }),
        );
        let endpoint = serve(app).await;
        let terminal = modal_terminal(&endpoint);

        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
            "{error}"
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 1);

        assert!(terminal.clear_uncertain_state());
        let created = terminal.create_sandbox().await.unwrap();
        assert_eq!(created, "sb-after-reconcile");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn timed_out_creation_fails_closed_until_reconciled() {
        let app = Router::new().route(
            "/v1/sandboxes",
            post(|| async {
                tokio::time::sleep(Duration::from_secs(2)).await;
                Json(json!({"sandbox_id": "sb-late"}))
            }),
        );
        let endpoint = serve(app).await;
        let terminal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo")
                .with_bearer_token("modal-timeout-token")
                .with_timeout_secs(1),
            true,
        )
        .unwrap();

        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn destroy_retry_after_lost_response_is_idempotent() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut deletes = 0_u8;
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let mut buffer = Vec::new();
                let mut chunk = [0_u8; 1024];
                let mut expected_len = None;
                loop {
                    let Ok(read) = stream.read(&mut chunk).await else {
                        return;
                    };
                    if read == 0 {
                        break;
                    }
                    buffer.extend_from_slice(&chunk[..read]);
                    if expected_len.is_none()
                        && let Some(position) =
                            buffer.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        let header_end = position + 4;
                        let head = String::from_utf8_lossy(&buffer[..header_end]);
                        let content_length = head
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                if name.eq_ignore_ascii_case("content-length") {
                                    value.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        expected_len = Some(header_end.saturating_add(content_length));
                    }
                    if expected_len.is_some_and(|length| buffer.len() >= length) {
                        break;
                    }
                    if buffer.len() > 64 * 1024 {
                        break;
                    }
                }
                let request = String::from_utf8_lossy(&buffer);
                if request.starts_with("POST ") {
                    let body = "{\"sandbox_id\":\"sb-delete-retry\"}";
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                } else if request.starts_with("DELETE ") {
                    deletes += 1;
                    if deletes == 1 {
                        // The provider deletes the sandbox but the response is
                        // lost before the client can observe it.
                        let _ = stream.shutdown().await;
                    } else {
                        let body = "not found";
                        let response = format!(
                            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(response.as_bytes()).await;
                    }
                }
            }
        });

        let terminal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(format!("http://{address}"), "ws-demo", "app-demo")
                .with_bearer_token("modal-delete-retry-token"),
            true,
        )
        .unwrap();

        assert_eq!(terminal.create_sandbox().await.unwrap(), "sb-delete-retry");
        assert!(terminal.destroy_sandbox().await.is_err());
        assert_eq!(terminal.sandbox_id(), Some("sb-delete-retry".to_owned()));

        // The retry receives 404 because the sandbox is already gone; that
        // confirms the deletion and cleanly releases the slot.
        assert!(terminal.destroy_sandbox().await.unwrap());
        assert_eq!(terminal.sandbox_id(), None);
        assert_eq!(terminal.create_sandbox().await.unwrap(), "sb-delete-retry");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn public_cloud_endpoints_require_https() {
        assert!(ModalTerminal::new(ModalConfig::new("http://api.modal.com", "ws", "app")).is_err());
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new("http://api.daytona.example", "sbx")).is_err()
        );
        assert!(
            VercelSandboxTerminal::new(VercelSandboxConfig::new(
                "http://api.vercel.example",
                "proj",
                "team"
            ))
            .is_err()
        );
        let error = resolve_url("modal", "http://1.1.1.1/v1/health", false, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[tokio::test]
    async fn send_json_request_redacts_secrets_before_truncating_preview() {
        let secret = "opaque-boundary-split-secret-999";
        let payload = format!("{}{secret}-tail", "x".repeat(245));
        let app = Router::new().route(
            "/v1/run/{workspace}/{app}",
            post(move || {
                let body = payload.clone();
                async move { (StatusCode::INTERNAL_SERVER_ERROR, body) }
            }),
        );
        let endpoint = serve(app).await;
        let terminal = modal_terminal(&endpoint);
        let mut secrets = SecretScope::in_memory();
        secrets.set("BOUNDARY_SECRET", secret).unwrap();
        let request = exec_request("echo hi").with_secrets(Arc::new(secrets));
        let rendered = terminal.exec(request).await.unwrap_err().to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("opaque-boundary"), "{rendered}");
        assert!(!rendered.contains("split-secret"), "{rendered}");
    }

    #[tokio::test]
    async fn vercel_destroy_sends_project_and_team_headers() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(vercel_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;
        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();

        terminal.create_sandbox().await.unwrap();
        assert!(terminal.destroy_sandbox().await.unwrap());

        let recorded = requests.lock().unwrap();
        let delete_req = recorded
            .iter()
            .find(|entry| entry.method == "DELETE")
            .unwrap();
        assert_eq!(delete_req.path, "/v1/sandboxes/sb-vercel-9");
        assert_eq!(
            delete_req.header("authorization"),
            Some("Bearer vercel-bearer-77")
        );
        assert_eq!(delete_req.header("x-vercel-project-id"), Some("proj-demo"));
        assert_eq!(delete_req.header("x-vercel-team-id"), Some("team-demo"));
    }

    #[tokio::test]
    async fn modal_create_and_delete_failures_redact_backend_credentials() {
        // The Modal key secret is a non-standard provider token: no built-in
        // credential shape matches it, so only the backend's credential
        // scope can redact it from the echoed error body.
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(reflected_credentials_500))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("modal-secret-456"), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
        assert_eq!(terminal.sandbox_id(), None);
        {
            let recorded = requests.lock().unwrap();
            assert_eq!(
                recorded[0].header("modal-key-secret"),
                Some("modal-secret-456")
            );
        }

        // A fresh terminal creates successfully after the failed redacted
        // attempt, and a failing destroy exercises the tracked-sandbox path.
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(modal_create))
            .route("/v1/sandboxes/{id}", delete(reflected_credentials_500))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        assert_eq!(terminal.create_sandbox().await.unwrap(), "sb-modal-1");
        let error = terminal.destroy_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("modal-secret-456"), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
        // A failed destroy keeps the sandbox tracked so the caller can retry.
        assert_eq!(terminal.sandbox_id(), Some("sb-modal-1".to_owned()));
    }

    #[tokio::test]
    async fn daytona_create_and_delete_failures_redact_backend_credentials() {
        // A short, non-standard token: no bearer-header or assignment shape
        // matches it, so only the backend's credential scope can redact it.
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(reflected_credentials_500))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("daytona-key-77"),
            true,
        )
        .unwrap();
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("daytona-key-77"), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
        {
            let recorded = requests.lock().unwrap();
            assert_eq!(
                recorded[0].header("authorization"),
                Some("Bearer daytona-key-77")
            );
        }

        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(daytona_create))
            .route("/v1/sandboxes/{id}", delete(reflected_credentials_500))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("daytona-key-77"),
            true,
        )
        .unwrap();
        assert_eq!(terminal.create_sandbox().await.unwrap(), "sbx-daytona-7");
        let error = terminal.destroy_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("daytona-key-77"), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
        assert_eq!(terminal.sandbox_id(), Some("sbx-daytona-7".to_owned()));
    }

    #[tokio::test]
    async fn vercel_create_and_delete_failures_redact_backend_credentials() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(reflected_credentials_500))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-key-77"),
            true,
        )
        .unwrap();
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("vercel-key-77"), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
        {
            let recorded = requests.lock().unwrap();
            assert_eq!(
                recorded[0].header("authorization"),
                Some("Bearer vercel-key-77")
            );
        }

        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(vercel_create))
            .route("/v1/sandboxes/{id}", delete(reflected_credentials_500))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-key-77"),
            true,
        )
        .unwrap();
        assert_eq!(terminal.create_sandbox().await.unwrap(), "sb-vercel-9");
        let error = terminal.destroy_sandbox().await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("vercel-key-77"), "{error}");
        assert!(error.to_string().contains("[REDACTED]"), "{error}");
        assert_eq!(terminal.sandbox_id(), Some("sb-vercel-9".to_owned()));
    }

    #[tokio::test]
    async fn resolve_url_and_read_bounded_response_sanitize_errors() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let raw = "https://user:pw_cloud_secret@10.0.0.9/v1?token=tok_cloud_55#frag";
        let err = resolve_url("modal", raw, false, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("pw_cloud_secret"), "{err}");
        assert!(!err.contains("tok_cloud_55"), "{err}");
        assert!(!err.contains("user:pw"), "{err}");
        assert!(!err.contains("frag"), "{err}");

        let synthesized =
            sanitize_url_error(HermesError::Security(format!("rejected {raw}")), raw, None)
                .to_string();
        assert!(synthesized.contains("https://10.0.0.9"), "{synthesized}");
        assert!(!synthesized.contains("pw_cloud_secret"), "{synthesized}");
        assert!(!synthesized.contains("tok_cloud_55"), "{synthesized}");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0_u8; 512];
                let _ = stream.read(&mut buf).await;
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\nhi")
                    .await;
                let _ = stream.shutdown().await;
            }
        });
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("BODY_URL_TOKEN", "tok_body_err_secret")
            .unwrap();
        let response = Client::new()
            .get(format!("http://{addr}/v1/stream?token=tok_body_err_secret"))
            .send()
            .await
            .unwrap();
        let body_err = match read_bounded_response(response, Some(&secrets)).await {
            Ok(_) => panic!("expected truncated response body error"),
            Err(error) => error.to_string(),
        };
        assert!(!body_err.contains("127.0.0.1"), "{body_err}");
        assert!(!body_err.contains("/v1/stream"), "{body_err}");
        assert!(!body_err.contains("tok_body_err_secret"), "{body_err}");
    }

    #[test]
    fn sanitize_url_handles_whitespace_password_only_and_all_error_variants() {
        // Whitespace-only raw_url must never trigger replace("", "[REDACTED_URL]").
        assert_eq!(
            sanitize_url_message("plain error", "   ", None),
            "plain error"
        );
        assert_eq!(sanitize_url_message("a   b", "   ", None), "a   b");

        // Password-only URL strips `:pw@` and scrubs password; empty password is safe.
        let pw_only = "https://:only_pw_secret@example.com/path";
        let scrubbed =
            sanitize_url_message(&format!("failed {pw_only} (only_pw_secret)"), pw_only, None);
        assert!(!scrubbed.contains("only_pw_secret"), "{scrubbed}");
        assert!(!scrubbed.contains(":only_pw_secret@"), "{scrubbed}");

        let empty_pw = "https://:@example.com/path";
        let scrubbed_empty = sanitize_url_message("failed", empty_pw, None);
        assert_eq!(scrubbed_empty, "failed");

        // Remaining HermesError variants are all scrubbed.
        let secret_url = "https://u:sec_variant_99@example.com/x?k=v";
        let msg = || format!("boom {secret_url}");
        let errors = [
            HermesError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut, msg())),
            HermesError::Serialization(msg()),
            HermesError::Conflict(msg()),
            HermesError::NotFound(msg()),
            HermesError::Cancelled(msg()),
            HermesError::Storage(msg()),
        ];
        for err in errors {
            let rendered = sanitize_url_error(err, secret_url, None).to_string();
            assert!(!rendered.contains("sec_variant_99"), "{rendered}");
            assert!(!rendered.contains("?k=v"), "{rendered}");
            assert!(!rendered.contains("https://u"), "{rendered}");
        }
    }

    #[test]
    fn merged_secret_scopes_preserve_colliding_backend_and_request_values() {
        let backend_value = "zqvBackendCredential918273";
        let request_value = "wopRequestCredential564738";
        let internal_value = "rstInternalCredential112233";
        let mut backend = SecretScope::in_memory();
        backend.set("SHARED", backend_value).unwrap();
        let mut request = SecretScope::in_memory();
        request.set("SHARED", request_value).unwrap();
        request
            .set("__BACKEND_SECRET_0_SHARED", internal_value)
            .unwrap();

        let merged = merge_secret_scopes(&backend, Some(&request)).unwrap();
        assert_eq!(merged.get("SHARED").unwrap().as_str(), request_value);
        assert_eq!(
            merged.get("__BACKEND_SECRET_0_SHARED").unwrap().as_str(),
            internal_value
        );
        assert_eq!(
            merged.get("__BACKEND_SECRET_1_SHARED").unwrap().as_str(),
            backend_value
        );
        let redacted = merged.redact(&format!("{backend_value}|{request_value}|{internal_value}"));
        for value in [backend_value, request_value, internal_value] {
            assert!(!redacted.contains(value), "{redacted}");
        }
    }

    #[test]
    fn merged_secret_scopes_preserve_file_shadowed_values_and_process_fallback() {
        let backend_value = "zqvBackendCredential918273";
        let persistent_value = "wopPersistentCredential564738";
        let mounted_value = "rstMountedFileCredential112233";
        let directory = tempfile::tempdir().unwrap();
        let env_path = directory.path().join(".env");
        let mounted_path = directory.path().join("mounted-secret");
        std::fs::write(&env_path, format!("OPENAI_API_KEY={persistent_value}\n")).unwrap();
        std::fs::write(&mounted_path, format!("{mounted_value}\n")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            for path in [&env_path, &mounted_path] {
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
            }
        }

        let mut request = SecretScope::load(&env_path, true).unwrap();
        request
            .load_file_secrets_with(|key| {
                (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_owned())
            })
            .unwrap();
        assert!(request.allows_process_env_fallback());
        assert_eq!(
            request.get("OPENAI_API_KEY").unwrap().as_str(),
            mounted_value
        );
        let mut backend = SecretScope::in_memory();
        backend.set("OPENAI_API_KEY", backend_value).unwrap();

        let merged = merge_secret_scopes(&backend, Some(&request)).unwrap();
        assert!(merged.allows_process_env_fallback());
        assert_eq!(
            merged.get("OPENAI_API_KEY").unwrap().as_str(),
            mounted_value
        );
        assert_eq!(
            merged
                .get("__BACKEND_SECRET_0_OPENAI_API_KEY")
                .unwrap()
                .as_str(),
            backend_value
        );
        let redacted = merged.redact(&format!(
            "{backend_value}|{persistent_value}|{mounted_value}"
        ));
        for value in [backend_value, persistent_value, mounted_value] {
            assert!(!redacted.contains(value), "{redacted}");
        }
        assert_eq!(redacted, "[REDACTED]|[REDACTED]|[REDACTED]");
    }

    async fn merged_secret_exec_response() -> Json<Value> {
        Json(json!({
            "stdout": "zqvBackendCredential918273|wopRequestCredential564738",
            "stderr": "wopRequestCredential564738|zqvBackendCredential918273",
            "exit_code": 0,
        }))
    }

    #[tokio::test]
    async fn every_exec_backend_redacts_backend_and_colliding_request_secrets() {
        const BACKEND_VALUE: &str = "zqvBackendCredential918273";
        const REQUEST_VALUE: &str = "wopRequestCredential564738";

        let endpoint = serve(Router::new().fallback(merged_secret_exec_response)).await;
        let modal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint.as_str(), "ws", "app")
                .with_modal_keys("modal-id-123", BACKEND_VALUE),
            true,
        )
        .unwrap();
        let daytona = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint.as_str(), "sbx").with_bearer_token(BACKEND_VALUE),
            true,
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint.as_str(), "project", "team")
                .with_bearer_token(BACKEND_VALUE),
            true,
        )
        .unwrap();
        let backends: [(&dyn CloudSandboxBackend, &str); 3] = [
            (&modal, "MODAL_TOKEN_SECRET"),
            (&daytona, "DAYTONA_BEARER_TOKEN"),
            (&vercel, "VERCEL_BEARER_TOKEN"),
        ];

        for (backend, request_key) in backends {
            let mut secrets = SecretScope::in_memory();
            secrets.set(request_key, REQUEST_VALUE).unwrap();
            let request = exec_request("echo secrets").with_secrets(Arc::new(secrets));
            let output = backend.exec(request).await.unwrap();
            for stream in [&output.stdout, &output.stderr] {
                assert!(!stream.contains(BACKEND_VALUE), "{stream}");
                assert!(!stream.contains(REQUEST_VALUE), "{stream}");
                assert!(stream.contains(REDACTED), "{stream}");
            }
        }
    }

    async fn lifecycle_success() -> Json<Value> {
        Json(json!({"sandbox_id": "sb-lifecycle-1"}))
    }

    #[tokio::test]
    async fn every_lifecycle_backend_clamps_excessive_configured_timeouts() {
        let endpoint = serve(Router::new().fallback(lifecycle_success)).await;
        let modal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint.as_str(), "ws", "app")
                .with_bearer_token("modal-token")
                .with_timeout_secs(u64::MAX),
            true,
        )
        .unwrap();
        let daytona = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint.as_str(), "sbx")
                .with_bearer_token("daytona-token")
                .with_timeout_secs(u64::MAX),
            true,
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint.as_str(), "project", "team")
                .with_bearer_token("vercel-token")
                .with_timeout_secs(u64::MAX),
            true,
        )
        .unwrap();
        let backends: [&dyn CloudSandboxBackend; 3] = [&modal, &daytona, &vercel];

        for backend in backends {
            assert_eq!(backend.max_timeout_secs(), MAX_TIMEOUT_SECS);
            backend.health_check().await.unwrap();
            assert_eq!(backend.create_sandbox().await.unwrap(), "sb-lifecycle-1");
            assert!(backend.destroy_sandbox().await.unwrap());
        }
    }

    async fn serve_raw_chunked(chunks: Vec<Vec<u8>>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 1024];
            assert!(stream.read(&mut request).await.unwrap() > 0);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await
                .unwrap();
            for chunk in chunks {
                if chunk.is_empty() {
                    continue;
                }
                stream
                    .write_all(format!("{:X}\r\n", chunk.len()).as_bytes())
                    .await
                    .unwrap();
                stream.write_all(&chunk).await.unwrap();
                stream.write_all(b"\r\n").await.unwrap();
            }
            stream.write_all(b"0\r\n\r\n").await.unwrap();
            stream.shutdown().await.unwrap();
        });
        format!("http://{address}")
    }

    #[tokio::test]
    async fn exact_size_chunked_response_waits_for_eof_without_truncating() {
        let endpoint = serve_raw_chunked(vec![vec![b'x'; MAX_CLOUD_BODY_BYTES]]).await;
        let response = Client::new()
            .get(format!("{endpoint}/exact"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.content_length(), None);

        let body = read_bounded_response(response, None).await.unwrap();
        assert_eq!(body.bytes.len(), MAX_CLOUD_BODY_BYTES);
        assert!(body.bytes.iter().all(|byte| *byte == b'x'));
        assert!(!body.truncated);
    }

    #[tokio::test]
    async fn non_empty_chunk_after_exact_size_limit_marks_truncation() {
        let endpoint = serve_raw_chunked(vec![vec![b'x'; MAX_CLOUD_BODY_BYTES], vec![b'y']]).await;
        let response = Client::new()
            .get(format!("{endpoint}/overflow"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.content_length(), None);

        let body = read_bounded_response(response, None).await.unwrap();
        assert_eq!(body.bytes.len(), MAX_CLOUD_BODY_BYTES);
        assert!(body.bytes.iter().all(|byte| *byte == b'x'));
        assert!(body.truncated);
    }

    #[test]
    fn bounded_body_state_fails_closed_on_empty_chunk_flood() {
        let mut state = BoundedBodyState::new(None);
        for _ in 0..MAX_EMPTY_CHUNKS {
            assert!(state.push_chunk(&[]).unwrap());
        }
        let error = state.push_chunk(&[]).unwrap_err();
        assert!(
            matches!(&error, HermesError::Tool(message) if message.contains("empty chunks")),
            "{error}"
        );

        let mut resumed = BoundedBodyState::new(None);
        for _ in 0..3 {
            for _ in 0..MAX_EMPTY_CHUNKS {
                assert!(resumed.push_chunk(&[]).unwrap());
            }
            assert!(resumed.push_chunk(b"x").unwrap());
        }
        assert_eq!(resumed.bytes, vec![b'x'; 3]);
    }

    #[tokio::test]
    async fn url_errors_use_secret_scope_and_redact_raw_and_decoded_usernames() {
        let scoped = "zqvScopedUrlSecret918273";
        let mut secrets = SecretScope::in_memory();
        secrets.set("REQUEST_URL_SECRET", scoped).unwrap();
        let raw = format!(
            "https://alice%40example.com:pwUrlCredential44221@example.com/path?token={scoped}"
        );
        let message = format!(
            "failed {scoped}; raw=alice%40example.com; decoded=alice@example.com; url={raw}"
        );

        let synthesized =
            sanitize_url_error(HermesError::Tool(message.clone()), &raw, Some(&secrets))
                .to_string();
        let direct = sanitize_url_message(&message, &raw, Some(&secrets));
        let resolved = resolve_url("modal", &raw, false, Some(&secrets))
            .await
            .unwrap_err()
            .to_string();
        for rendered in [&synthesized, &direct, &resolved] {
            for secret in [
                scoped,
                "alice%40example.com",
                "alice@example.com",
                "pwUrlCredential44221",
            ] {
                assert!(!rendered.contains(secret), "{rendered}");
            }
        }
        for rendered in [synthesized, direct] {
            assert!(rendered.contains(REDACTED), "{rendered}");
        }
    }

    #[test]
    fn debug_redacts_url_queries_fragments_and_malformed_values() {
        for raw in [
            "https://api.example.com?api_key=secret",
            "https://api.example.com/path#token=secret",
            "mailto:alice@example.com",
            "data:text/plain,secret",
            "not-a-valid-url-with-secret",
        ] {
            let rendered = format!("{:?}", RedactedUrlDebug(raw));
            assert_eq!(rendered, "\"[REDACTED]\"");
            assert!(!rendered.contains("secret"), "{rendered}");
        }

        let plain = "https://api.example.com/safe/path";
        assert_eq!(
            format!("{:?}", RedactedUrlDebug(plain)),
            format!("{plain:?}")
        );
    }

    #[test]
    fn supplied_bearer_tokens_and_vercel_team_headers_validate_at_new() {
        for invalid in ["bad\nbearer", "tök en"] {
            assert!(matches!(
                DaytonaTerminal::new(
                    DaytonaConfig::new("https://api.daytona.example", "sbx")
                        .with_bearer_token(invalid)
                ),
                Err(HermesError::Validation(_))
            ));
            assert!(matches!(
                VercelSandboxTerminal::new(
                    VercelSandboxConfig::new("https://api.vercel.example", "project", "team")
                        .with_bearer_token(invalid)
                ),
                Err(HermesError::Validation(_))
            ));
        }

        assert!(matches!(
            VercelSandboxTerminal::new(VercelSandboxConfig::new(
                "https://api.vercel.example",
                "project",
                "tëam"
            )),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn bounded_redaction_covers_secrets_crossing_small_output_boundaries() {
        let secret = "zqvBoundaryRequestSecret918273645";
        let max_bytes = 32;
        let prefix_bytes = 24;
        let final_tail = "FINAL-STREAM-END";
        assert_eq!(final_tail.len(), max_bytes / 2);
        assert!(prefix_bytes < max_bytes && prefix_bytes + secret.len() > max_bytes);
        let mut secrets = SecretScope::in_memory();
        secrets.set("BOUNDARY_REQUEST_SECRET", secret).unwrap();
        let input = format!(
            "{}{}{}{}",
            "x".repeat(prefix_bytes),
            secret,
            "é".repeat(8 * 1024),
            final_tail
        );

        let (stdout, _, truncated) = bounded_streams(&input, "", max_bytes, Some(&secrets));
        assert!(truncated);
        assert!(!stdout.contains(secret), "{stdout}");
        assert!(stdout.ends_with(final_tail), "{stdout}");

        // The complete PEM extends beyond the old redaction prefix. Redaction
        // must see its closing marker before head-and-tail capture runs.
        let pem_body = "cGVtU2VjcmV0Qm9keQ";
        let pem = format!(
            "-----BEGIN PRIVATE KEY-----\n{pem_body}\n{}\n-----END PRIVATE KEY-----",
            "A".repeat(max_bytes + 4096)
        );
        assert!(pem.len() > max_bytes + 4096);
        let pem_input = format!("{pem}{}{final_tail}", "z".repeat(max_bytes + 4096));
        let (pem_stdout, _, pem_truncated) = bounded_streams(&pem_input, "", max_bytes, None);
        assert!(pem_truncated);
        assert!(pem_stdout.contains(REDACTED), "{pem_stdout}");
        assert!(!pem_stdout.contains("-----BEGIN"), "{pem_stdout}");
        assert!(!pem_stdout.contains("PRIVATE KEY"), "{pem_stdout}");
        assert!(!pem_stdout.contains(pem_body), "{pem_stdout}");
        assert!(pem_stdout.ends_with(final_tail), "{pem_stdout}");
    }

    #[test]
    fn path_segments_reject_whitespace_and_uri_sub_delimiters() {
        for invalid in [
            "has space",
            "has\ttab",
            "semi;colon",
            "at@sign",
            "colon:segment",
            "amp&segment",
            "equals=segment",
            "plus+segment",
            "comma,segment",
            "dollar$segment",
            "quote'segment",
            "paren(segment",
            "star*segment",
            "bang!segment",
        ] {
            assert!(
                validate_path_segment("modal", "sandbox id", invalid).is_err(),
                "accepted {invalid:?}"
            );
        }
        for valid in ["sandbox-1", "A_1.b", "..."] {
            assert!(validate_path_segment("modal", "sandbox id", valid).is_ok());
        }
    }

    #[test]
    fn zero_output_limits_clamp_to_one_byte() {
        assert_eq!(clamp_cloud_output(Some(0), 128), 1);
        assert_eq!(clamp_cloud_output(Some(0), 0), 1);
        assert_eq!(clamp_cloud_output(None, 0), 1);
    }

    #[test]
    fn dns_lookup_key_normalizes_host_letter_case() {
        let key = DnsLookupKey::new("MiXeD.CaSe-Dns.Test", 443, false);
        assert_eq!(key.host, "mixed.case-dns.test");
        assert_eq!(
            DnsLookupKey::new("ALREADY.lower", 8443, true),
            DnsLookupKey::new("already.LOWER", 8443, true)
        );
    }

    #[test]
    fn origin_lookup_url_strips_everything_but_the_authority() {
        let url =
            Url::parse("https://user:pass@origin.example:8443/v1/run/ws/app?token=x#frag").unwrap();
        assert_eq!(origin_lookup_url(&url), "https://origin.example:8443/");
        let url = Url::parse("http://plain.example").unwrap();
        assert_eq!(origin_lookup_url(&url), "http://plain.example/");
        // The url crate already drops an explicit default port when parsing.
        let url = Url::parse("https://default-port.example:443/v1/x").unwrap();
        assert_eq!(origin_lookup_url(&url), "https://default-port.example/");
    }

    #[tokio::test]
    async fn coalesced_dns_lookups_resolve_the_origin_only() {
        let _dns_lock = TEST_DNS_LOCK.lock().await;
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let hook_seen = Arc::clone(&seen);
        install_test_dns_hook(
            "origin-only.dns.test",
            Arc::new(
                move |raw_url: &str, _port: u16| -> Option<HermesResult<Vec<SocketAddr>>> {
                    hook_seen.lock().unwrap().push(raw_url.to_owned());
                    Some(Err(HermesError::Tool(format!("resolver saw {raw_url}"))))
                },
            ),
        )
        .unwrap();

        let error = resolve_url(
            "modal",
            "https://origin-only.dns.test/v1/run/secret-workspace/secret-app",
            false,
            None,
        )
        .await
        .unwrap_err();

        // The blocking resolver only ever received the authority-only origin.
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["https://origin-only.dns.test/".to_owned()]
        );
        assert!(matches!(error, HermesError::Tool(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("origin-only.dns.test"), "{rendered}");
        assert!(!rendered.contains("/v1/run/"), "{rendered}");
        assert!(!rendered.contains("secret-workspace"), "{rendered}");
        assert!(!rendered.contains("secret-app"), "{rendered}");

        remove_test_dns_hook("origin-only.dns.test");
    }

    #[tokio::test]
    async fn full_dns_registry_errors_are_sanitized() {
        struct RegistryCleanup(Vec<DnsLookupKey>);
        impl Drop for RegistryCleanup {
            fn drop(&mut self) {
                if let Ok(mut inflight) = INFLIGHT_DNS_LOOKUPS.lock() {
                    for key in self.0.drain(..) {
                        let _ = inflight.remove(&key);
                    }
                }
            }
        }

        let _dns_lock = TEST_DNS_LOCK.lock().await;
        let filler: Vec<DnsLookupKey> = (0..MAX_INFLIGHT_DNS_HOSTS)
            .map(|index| DnsLookupKey::new(&format!("filler-{index}.dns.test"), 443, false))
            .collect();
        {
            let mut inflight = INFLIGHT_DNS_LOOKUPS.lock().unwrap();
            for key in &filler {
                let (sender, _receiver) = watch::channel(DnsLookupState::Pending);
                inflight.insert(key.clone(), sender);
            }
        }
        let _cleanup = RegistryCleanup(filler);

        // A sensitive hostname configured as a request secret must not leak
        // through the registry-full refusal.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("DNS_SECRET_HOST", "exclusive.dns.test")
            .unwrap();
        let error = resolve_url(
            "modal",
            "https://exclusive.dns.test/v1/health",
            false,
            Some(&secrets),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Tool(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("exclusive.dns.test"), "{rendered}");
    }

    #[tokio::test]
    async fn stalled_dns_lookup_is_abandoned_at_the_supervision_timeout() {
        struct SupervisionTimeoutRestore;
        impl Drop for SupervisionTimeoutRestore {
            fn drop(&mut self) {
                TEST_DNS_SUPERVISION_TIMEOUT_MS.store(0, Ordering::SeqCst);
            }
        }
        struct ReleaseOnDrop {
            release: Arc<(Mutex<bool>, std::sync::Condvar)>,
        }
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                let (lock, condvar) = &*self.release;
                if let Ok(mut released) = lock.lock() {
                    *released = true;
                }
                condvar.notify_all();
                remove_test_dns_hook("supervised-stall.dns.test");
                remove_test_dns_hook("healthy-after-stall.dns.test");
            }
        }

        let _dns_lock = TEST_DNS_LOCK.lock().await;
        TEST_DNS_SUPERVISION_TIMEOUT_MS.store(150, Ordering::SeqCst);
        let _restore_timeout = SupervisionTimeoutRestore;
        let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let stalled_calls = Arc::new(AtomicUsize::new(0));
        let release_hook = Arc::clone(&release);
        let calls_hook = Arc::clone(&stalled_calls);
        install_test_dns_hook(
            "supervised-stall.dns.test",
            Arc::new(
                move |_raw_url: &str, _port: u16| -> Option<HermesResult<Vec<SocketAddr>>> {
                    calls_hook.fetch_add(1, Ordering::SeqCst);
                    let (lock, condvar) = &*release_hook;
                    let mut released = lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    while !*released {
                        released = condvar
                            .wait(released)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(Ok(vec![SocketAddr::from(([1, 1, 1, 1], 443))]))
                },
            ),
        )
        .unwrap();
        let _release_on_drop = ReleaseOnDrop {
            release: Arc::clone(&release),
        };

        let permits_before = DNS_SEMAPHORE.available_permits();
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            resolve_url(
                "modal",
                "https://supervised-stall.dns.test/v1/health",
                false,
                None,
            ),
        )
        .await;
        let error = match outcome {
            Ok(Err(error)) => error,
            Ok(Ok(resolved)) => panic!("stalled lookup unexpectedly resolved: {resolved:?}"),
            Err(elapsed) => {
                panic!("stalled lookup was not abandoned at the supervision timeout: {elapsed}")
            }
        };
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");

        // The stalled lookup's registry entry is evicted and its permit
        // released without the OS lookup ever returning.
        let mut drained = false;
        for _ in 0..500 {
            if inflight_dns_count() == 0 && DNS_SEMAPHORE.available_permits() >= permits_before {
                drained = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(4)).await;
        }
        assert!(
            drained,
            "abandoned lookup kept its registry entry or DNS permit"
        );
        let mut started = false;
        for _ in 0..500 {
            if stalled_calls.load(Ordering::SeqCst) >= 1 {
                started = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(4)).await;
        }
        assert!(started, "stalled resolver hook never ran");

        // A retry claims a fresh lookup for the same host instead of
        // joining the abandoned one forever, and is abandoned in turn.
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            resolve_url(
                "modal",
                "https://supervised-stall.dns.test/v1/health",
                false,
                None,
            ),
        )
        .await;
        let Ok(Err(error)) = outcome else {
            panic!("retry after abandonment unexpectedly completed");
        };
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        let mut reclaimed = false;
        for _ in 0..500 {
            if stalled_calls.load(Ordering::SeqCst) >= 2 {
                reclaimed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(4)).await;
        }
        assert!(
            reclaimed,
            "retry joined the abandoned lookup instead of claiming a fresh one"
        );

        // A different host still resolves while the abandoned lookups hang.
        install_test_dns_hook(
            "healthy-after-stall.dns.test",
            Arc::new(
                |_raw_url: &str, _port: u16| -> Option<HermesResult<Vec<SocketAddr>>> {
                    Some(Ok(vec![SocketAddr::from(([1, 1, 1, 1], 443))]))
                },
            ),
        )
        .unwrap();
        let resolved = tokio::time::timeout(
            Duration::from_secs(5),
            resolve_url(
                "modal",
                "https://healthy-after-stall.dns.test/v1/health",
                false,
                None,
            ),
        )
        .await;
        let Ok(Ok(resolved)) = resolved else {
            panic!("healthy host was wedged out by the abandoned lookups");
        };
        assert_eq!(resolved.1, vec![SocketAddr::from(([1, 1, 1, 1], 443))]);
    }

    #[test]
    fn sandbox_slot_execution_id_refuses_transitions_and_uncertainty() {
        let slot = SandboxSlot::default();
        assert_eq!(slot.execution_id().unwrap(), None);

        let guard = slot.reserve().unwrap();
        let error = slot.execution_id().unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("transitioning")),
            "{error}"
        );
        drop(guard);

        let guard = slot.reserve().unwrap();
        guard.commit("sb-exec-7".to_owned());
        assert_eq!(slot.execution_id().unwrap(), Some("sb-exec-7".to_owned()));

        let destroy_guard = slot.take_active().unwrap().unwrap();
        let error = slot.execution_id().unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("transitioning")),
            "{error}"
        );
        drop(destroy_guard);
        assert_eq!(slot.execution_id().unwrap(), Some("sb-exec-7".to_owned()));
        slot.take_active().unwrap().unwrap().finish();
        assert_eq!(slot.execution_id().unwrap(), None);

        let mut guard = slot.reserve().unwrap();
        guard.mark_dispatched();
        drop(guard);
        let error = slot.execution_id().unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
            "{error}"
        );
        assert!(slot.clear_uncertain());
        assert_eq!(slot.execution_id().unwrap(), None);
    }

    fn poison_slot_state_lock(slot: &SandboxSlot) {
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _state = slot.state.lock().unwrap();
            panic!("intentionally poison sandbox state lock");
        }));
        assert!(poisoned.is_err());
    }

    #[test]
    fn sandbox_slot_execution_id_fails_closed_on_poisoned_lock() {
        let slot = SandboxSlot::default();
        poison_slot_state_lock(&slot);
        let error = slot.execution_id().unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("poisoned")),
            "{error}"
        );
    }

    #[test]
    fn sandbox_slot_clear_uncertain_recovers_from_poisoned_lock() {
        let slot = SandboxSlot::default();
        {
            let mut guard = slot.reserve().unwrap();
            guard.mark_dispatched();
            drop(guard);
        }
        poison_slot_state_lock(&slot);

        // The operator recovery path still clears the wedged state instead
        // of silently reporting nothing to clear.
        assert!(slot.clear_uncertain());
        assert_eq!(slot.execution_id().unwrap(), None);
    }

    #[tokio::test]
    async fn exec_refuses_during_lifecycle_transitions_and_uncertainty() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let modal_endpoint = serve(
            Router::new()
                .route("/v1/run/{workspace}/{app}", post(modal_run))
                .with_state(Arc::clone(&requests)),
        )
        .await;
        let daytona_endpoint = serve(
            Router::new()
                .route("/v1/sandboxes/{id}/execute", post(daytona_execute))
                .with_state(Arc::clone(&requests)),
        )
        .await;
        let vercel_endpoint = serve(
            Router::new()
                .route("/v1/sandboxes/{project}/execute", post(vercel_execute))
                .with_state(Arc::clone(&requests)),
        )
        .await;

        let modal = modal_terminal(&modal_endpoint);
        let daytona = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(daytona_endpoint, "sbx-demo").with_bearer_token("daytona-bearer-42"),
            true,
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(vercel_endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        let backends: [&dyn CloudSandboxBackend; 3] = [&modal, &daytona, &vercel];

        let make_state = |kind: u8| match kind {
            0 => SandboxState::Creating,
            1 => SandboxState::Destroying,
            _ => SandboxState::Uncertain("creation outcome unknown".to_owned()),
        };
        let cases = [
            (0_u8, "transitioning"),
            (1_u8, "transitioning"),
            (2_u8, "uncertain"),
        ];
        for (kind, expected) in cases {
            *modal.sandbox.state.lock().unwrap() = make_state(kind);
            *daytona.sandbox.state.lock().unwrap() = make_state(kind);
            *vercel.sandbox.state.lock().unwrap() = make_state(kind);
            for backend in backends {
                let error = backend
                    .exec(exec_request("echo blocked"))
                    .await
                    .unwrap_err();
                assert!(
                    matches!(&error, HermesError::Conflict(message) if message.contains(expected)),
                    "{error}"
                );
            }
        }

        // Nothing was dispatched while the slot was transitioning: no exec
        // silently fell back to a configured or missing sandbox id.
        assert!(requests.lock().unwrap().is_empty());
    }

    #[test]
    fn creation_rejection_classification_covers_only_deterministic_statuses() {
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::NOT_FOUND,
            StatusCode::METHOD_NOT_ALLOWED,
            StatusCode::UNPROCESSABLE_ENTITY,
        ] {
            assert!(creation_definitely_rejected(Some(status)), "{status}");
        }
        for status in [
            StatusCode::REQUEST_TIMEOUT,
            StatusCode::CONFLICT,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::from_u16(499).unwrap(),
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::BAD_GATEWAY,
        ] {
            assert!(!creation_definitely_rejected(Some(status)), "{status}");
        }
        assert!(!creation_definitely_rejected(None));
    }

    #[tokio::test]
    async fn ambiguous_client_rejections_fail_closed_until_reconciled() {
        for (status, label) in [
            (StatusCode::REQUEST_TIMEOUT, "408"),
            (StatusCode::CONFLICT, "409"),
            (StatusCode::TOO_MANY_REQUESTS, "429"),
        ] {
            let attempts = Arc::new(AtomicUsize::new(0));
            let handler_attempts = Arc::clone(&attempts);
            let app = Router::new().route(
                "/v1/sandboxes",
                post(move || {
                    let attempts = Arc::clone(&handler_attempts);
                    async move {
                        attempts.fetch_add(1, Ordering::SeqCst);
                        (status, "busy").into_response()
                    }
                }),
            );
            let endpoint = serve(app).await;
            let terminal = modal_terminal(&endpoint);

            let error = terminal.create_sandbox().await.unwrap_err();
            assert!(error.to_string().contains(label), "{label}: {error}");

            // An ambiguous client error may still have created the sandbox,
            // so the retry fails closed instead of dispatching again.
            let error = terminal.create_sandbox().await.unwrap_err();
            assert!(
                matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
                "{label}: {error}"
            );
            assert_eq!(attempts.load(Ordering::SeqCst), 1, "{label}");
        }
    }

    #[tokio::test]
    async fn deterministic_client_rejections_roll_back_to_idle() {
        for (status, label) in [
            (StatusCode::BAD_REQUEST, "400"),
            (StatusCode::FORBIDDEN, "403"),
        ] {
            let attempts = Arc::new(AtomicUsize::new(0));
            let handler_attempts = Arc::clone(&attempts);
            let app = Router::new().route(
                "/v1/sandboxes",
                post(move || {
                    let attempts = Arc::clone(&handler_attempts);
                    async move {
                        if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                            (status, "rejected").into_response()
                        } else {
                            Json(json!({"sandbox_id": "sb-after-rejection"})).into_response()
                        }
                    }
                }),
            );
            let endpoint = serve(app).await;
            let terminal = modal_terminal(&endpoint);

            let error = terminal.create_sandbox().await.unwrap_err();
            assert!(error.to_string().contains(label), "{label}: {error}");
            assert_eq!(terminal.sandbox_id(), None, "{label}");

            // A deterministic rejection created nothing, so the slot rolled
            // back to Idle and the retry dispatches again.
            let created = terminal.create_sandbox().await.unwrap();
            assert_eq!(created, "sb-after-rejection", "{label}");
            assert_eq!(attempts.load(Ordering::SeqCst), 2, "{label}");
        }
    }

    #[tokio::test]
    async fn invalid_creation_sandbox_id_failure_is_redacted() {
        // The provider echoes the configured bearer credential back inside
        // an invalid sandbox id.
        async fn echoing_create(
            State(state): State<SharedRequests>,
            request: Request,
        ) -> Json<Value> {
            record(&state, request).await;
            Json(json!({"sandbox_id": "../v1/admin?token=modal-create-echo-77"}))
        }

        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(echoing_create))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;
        let terminal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo")
                .with_bearer_token("modal-create-echo-77"),
            true,
        )
        .unwrap();

        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains("modal-create-echo-77"), "{rendered}");
        assert!(rendered.contains("sandbox id"), "{rendered}");

        // A 2xx response with an unusable identifier may still have created
        // a provider-side sandbox, so the retry fails closed.
        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Conflict(message) if message.contains("uncertain")),
            "{error}"
        );
        assert_eq!(requests.lock().unwrap().len(), 1);
    }

    #[test]
    fn modal_config_validates_credentials_at_construction() {
        for config in [
            ModalConfig::new("https://api.modal.com", "ws", "app")
                .with_modal_keys(" \t ", "secret"),
            ModalConfig::new("https://api.modal.com", "ws", "app").with_modal_keys("id", " \t "),
            ModalConfig::new("https://api.modal.com", "ws", "app").with_bearer_token(" \t "),
        ] {
            assert!(
                matches!(
                    ModalTerminal::new(config.clone()),
                    Err(HermesError::Validation(_))
                ),
                "blank credentials accepted: {config:?}"
            );
        }

        let mut id_only = ModalConfig::new("https://api.modal.com", "ws", "app");
        id_only.token_id = Some("only-id".to_owned());
        assert!(matches!(
            ModalTerminal::new(id_only),
            Err(HermesError::Validation(_))
        ));
        let mut secret_only = ModalConfig::new("https://api.modal.com", "ws", "app");
        secret_only.token_secret = Some("only-secret".to_owned());
        assert!(matches!(
            ModalTerminal::new(secret_only),
            Err(HermesError::Validation(_))
        ));

        // No credentials at all still constructs so unauthenticated health
        // probes keep working.
        assert!(ModalTerminal::new(ModalConfig::new("https://api.modal.com", "ws", "app")).is_ok());
    }

    #[test]
    fn modal_credential_scope_follows_auth_header_precedence() {
        let mut config = ModalConfig::new("https://api.modal.com", "ws", "app")
            .with_modal_keys("modal-id-123", "modal-secret-456");
        // A leftover bearer token is ignored by auth_headers and must not
        // wedge the scope, even when blank.
        config.bearer_token = Some(" ".to_owned());

        let headers = config.auth_headers().unwrap();
        assert_eq!(
            headers
                .get("modal-key-id")
                .and_then(|value| value.to_str().ok()),
            Some("modal-id-123")
        );
        assert!(headers.get(AUTHORIZATION).is_none());

        let scope = config.credential_scope().unwrap();
        assert_eq!(
            scope.get("MODAL_TOKEN_ID").unwrap().as_str(),
            "modal-id-123"
        );
        assert_eq!(
            scope.get("MODAL_TOKEN_SECRET").unwrap().as_str(),
            "modal-secret-456"
        );
        assert!(scope.get("MODAL_BEARER_TOKEN").is_none());

        // A complete pair also excludes a non-blank leftover token.
        config.bearer_token = Some("modal-bearer-789".to_owned());
        let scope = config.credential_scope().unwrap();
        assert_eq!(
            scope.get("MODAL_TOKEN_ID").unwrap().as_str(),
            "modal-id-123"
        );
        assert!(scope.get("MODAL_BEARER_TOKEN").is_none());

        // A bearer-only config keeps the bearer in the scope.
        let bearer = ModalConfig::new("https://api.modal.com", "ws", "app")
            .with_bearer_token("modal-bearer-789");
        let scope = bearer.credential_scope().unwrap();
        assert_eq!(
            scope.get("MODAL_BEARER_TOKEN").unwrap().as_str(),
            "modal-bearer-789"
        );
        assert!(scope.get("MODAL_TOKEN_ID").is_none());
    }

    #[tokio::test]
    async fn modal_pair_with_leftover_bearer_token_executes() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_run))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;

        let mut config = ModalConfig::new(endpoint, "ws-demo", "app-demo")
            .with_modal_keys("modal-id-123", "modal-secret-456");
        // A blank leftover bearer token used to wedge execution at the
        // credential scope even though the key pair takes precedence.
        config.bearer_token = Some(" ".to_owned());
        let terminal = ModalTerminal::with_allow_loopback_for_tests(config, true).unwrap();

        let output = terminal.exec(exec_request("echo hi")).await.unwrap();
        assert_eq!(output.stdout, "modal-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.starts_with("/v1/run/"))
            .unwrap();
        assert_eq!(run.header("modal-key-id"), Some("modal-id-123"));
        assert_eq!(run.header("modal-key-secret"), Some("modal-secret-456"));
        assert_eq!(run.header("authorization"), None);
    }
}
