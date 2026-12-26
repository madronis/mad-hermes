//! OpenAI-compatible HTTP, JSON-RPC WebSocket, and signed webhook servers.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::fmt;
use std::io::{Read as _, Write as _};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path as StdPath, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::Bytes;
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, Request, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine;
use futures_util::{SinkExt, StreamExt, stream};
use hermes_agent::turn_policy::{SteerEvidence, SteerEvidenceLedger};
use hermes_agent::{
    AIAgent, ApprovalHandler, ApprovalRequest, CheckpointDiff, CheckpointInfo, RetryTakebackGuard,
    TurnTraceGuard, current_turn_trace, scope_turn_trace,
};
use hermes_core::{
    AgentEvent, ApprovalAudience, ApprovalChoice, ApprovalMode, GatewayConfig, HermesConfig,
    HermesError, HermesHome, HermesResult, Message, PeerUserPrompt, SecretScope, SessionId,
    SessionMetadata, TokenUsage, start_user_prompt,
};
use hermes_cron::CronScheduler;
use hermes_security::approval::{PreapprovedEnableOutcome, PreapprovedRegistry, SkippedReport};
use hermes_security::{PairingGate, Redactor};
use hermes_storage::{
    LostTurnAdmissionState, SessionOrigin, StateStore, WebhookEventClaim, WebhookEventStatus,
};
use hmac::{Hmac, Mac};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::task::JoinSet;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::set_header::SetResponseHeaderLayer;
use uuid::Uuid;
use zeroize::Zeroizing;

use crate::compress_lane::{CompressLanes, LaneFrame, starts_compress};
use crate::dashboard_api::{GatewayMessage, GatewayMessagePage};
use crate::detached::{
    DETACHED_PRUNE_INTERVAL, DETACHED_RESULT_RETENTION_SECS, DetachedDeliveryOutcome,
    DetachedDeliveryRequest, DetachedDisplayKind, DetachedResultDispatcher,
};
use crate::lost_turn::{BootRecovery, DiscardTiming, LostTurnOutcome, LostTurnRecovery};
use crate::protocol::{OpenAiChatResponse, PROTOCOL_VERSION};
use crate::session_notifications::{
    GATEWAY_STORE_PROFILE, GatewayNotificationService, LiveSession,
};
use crate::submit_truncation::{
    SubmitTruncation, TranscriptRow, TruncateBefore, TruncationRequest, truncate_history_for_submit,
};
use crate::telegram_poller::TelegramPollerHealth;

type HmacSha256 = Hmac<Sha256>;
type SharedSender = mpsc::Sender<WsMessage>;
pub(crate) type EventSender = mpsc::Sender<AgentEvent>;

/// Strict Content-Security-Policy applied to every React 19 dashboard response.
///
/// `connect-src 'self'` authorizes both the REST fetches and the same-origin
/// `/ws` upgrade: CSP Level 3 matches `ws:`/`wss:` URLs against `'self'` when
/// host and port match the protecting document, so no wildcard WebSocket
/// schemes are needed. `style-src 'self'` is sufficient because the dashboard
/// ships one bundled stylesheet and only mutates `documentElement.style`
/// through CSSOM, which CSP does not police. Dashboards rendered by a
/// CSP Level 2-only engine (or an older WebKit build that never implemented
/// scheme matching for `'self'`) load and refresh normally, but the browser
/// blocks their `/ws` upgrade, so those clients must switch to the `sse` or
/// `http` chat transport. `manifest-src 'self'` admits only the dashboard's
/// own `/manifest.webmanifest`, which the browser fetches by itself when the
/// dashboard is installed as an application.
pub const DASHBOARD_CSP: &str = "default-src 'self'; connect-src 'self'; style-src 'self'; manifest-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

/// Media type of the dashboard's installable web app manifest.
pub const WEB_APP_MANIFEST_MEDIA_TYPE: &str = "application/manifest+json; charset=utf-8";

/// Name of the installable web app manifest inside the dashboard bundle.
pub const WEB_APP_MANIFEST_FILENAME: &str = "manifest.webmanifest";

/// Upper bound for the manifest served to installing browsers.
const MAX_WEB_APP_MANIFEST_BYTES: usize = 64 * 1024;

/// Default first-frame authentication timeout for browser WebSocket connections.
pub const WS_AUTH_TIMEOUT: Duration = Duration::from_secs(5);

/// Default timeout for a parked interactive gateway approval before failing closed.
pub const DEFAULT_APPROVAL_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum number of messages accepted in a single inbound webhook batch.
const MAX_WEBHOOK_BATCH_MESSAGES: usize = hermes_platforms::webhook::MAX_WEBHOOK_BATCH_MESSAGES;
/// Maximum clock skew accepted for `x-webhook-timestamp` headers (5 minutes).
const WEBHOOK_TIMESTAMP_MAX_SKEW_SECS: u64 = 300;
/// Lease TTL after which an abandoned `processing` webhook row is reclaimed as `failed` (15 min).
const WEBHOOK_PROCESSING_LEASE_SECS: i64 = 900;
/// Interval between lease renewals for an active webhook turn.
const WEBHOOK_PROCESSING_LEASE_RENEW_INTERVAL: Duration =
    Duration::from_secs(WEBHOOK_PROCESSING_LEASE_SECS as u64 / 3);
/// Interval between periodic stale webhook processing-claim reclaim sweeps.
const WEBHOOK_RECLAIM_INTERVAL: Duration = Duration::from_mins(1);
/// Batch size matching `hermes-storage`'s `WEBHOOK_EVENT_PRUNE_LIMIT`.
const WEBHOOK_RECLAIM_BATCH_LIMIT: usize = 1_000;
/// Maximum concurrent blocking cleanup tasks spawned when abandoned webhook claim guards drop.
const MAX_CONCURRENT_WEBHOOK_CLEANUPS: usize = 16;

static WEBHOOK_CLEANUP_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_WEBHOOK_CLEANUPS)));

/// Maximum number of pure read-only RPCs executing concurrently on one WebSocket.
const WS_CONCURRENT_READ_LIMIT: usize = 2;
/// Maximum number of read-only RPCs waiting for a running slot before the socket reader applies backpressure.
const WS_WAITING_READ_LIMIT: usize = 16;

/// Maximum number of agent turns executing concurrently across the entire gateway.
const MAX_CONCURRENT_TURNS_GLOBAL: usize = 64;
/// Maximum number of agent turns executing concurrently on one WebSocket connection.
const MAX_CONCURRENT_TURNS_PER_CONN: usize = 8;
/// Maximum number of concurrent read-only RPCs executing across the entire gateway.
const MAX_CONCURRENT_READS_GLOBAL: usize = 32;
/// Maximum number of concurrent blocking `StateStore` mutation calls across the gateway.
const MAX_CONCURRENT_STORAGE_OPS_GLOBAL: usize = 32;
/// Maximum number of in-flight WebSocket control tasks (`/stop`, `/approve`) across the gateway.
const MAX_CONCURRENT_WS_CONTROLS_GLOBAL: usize = 64;
/// Maximum number of in-flight WebSocket control tasks (`/stop`, `/approve`) per connection.
const MAX_CONCURRENT_WS_CONTROLS_PER_CONN: usize = 8;
/// Maximum number of concurrent blocking control-plane cancellation calls across the gateway.
const MAX_CONCURRENT_CONTROL_OPS_GLOBAL: usize = 32;

static CONTROL_DB_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> = LazyLock::new(|| {
    Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_CONTROL_OPS_GLOBAL,
    ))
});

/// Bounded capacity of per-turn live event channels shared by SSE, WS, ACP, and Telegram.
pub(crate) const TURN_EVENT_CHANNEL_CAPACITY: usize = 256;
/// Bounded capacity of the per-stream SSE output frame channel.
const SSE_OUTPUT_CHANNEL_CAPACITY: usize = 256;
/// Bounded capacity of the per-WebSocket outgoing frame channel.
const WS_OUTGOING_CHANNEL_CAPACITY: usize = 256;
/// Maximum time a WebSocket or SSE producer waits on a full outgoing queue before aborting.
const STREAM_SEND_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum WebSocket message size accepted by the upgrade handler (2 MiB).
const WS_MAX_MESSAGE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum single WebSocket frame size accepted by the upgrade handler (1 MiB).
const WS_MAX_FRAME_BYTES: usize = 1024 * 1024;
/// Maximum text frame payload size accepted before first-frame WebSocket authentication (4 KiB).
const WS_PREAUTH_MAX_FRAME_BYTES: usize = 4 * 1024;
/// Maximum total concurrent WebSocket connections across the gateway.
const MAX_WS_CONNECTIONS_TOTAL: usize = 256;
/// Maximum concurrent unauthenticated WebSocket connections awaiting first-frame `auth`.
const MAX_WS_CONNECTIONS_PREAUTH: usize = 64;
/// Maximum byte length accepted for a JSON-RPC string `id`.
const MAX_JSON_RPC_ID_BYTES: usize = 256;
/// Maximum sessions one live WebSocket connection may own.
const MAX_OWNED_SESSIONS_PER_CONN: usize = 256;
const WS_SESSION_OWNERSHIP_ERROR: &str = "session belongs to another connection";

static NEXT_WS_CONNECTION_ID: AtomicU64 = AtomicU64::new(1);

/// Explicit safety cap on simultaneous active-turn entries inside `TurnControls`.
const MAX_ACTIVE_TURNS_TRACKED: usize = 256;
/// Bounded FIFO capacity for one principal's pre-admission cancellation tombstones.
const MAX_CANCEL_TOMBSTONES_PER_PRINCIPAL: usize = 64;
/// Maximum distinct principals retaining pre-admission cancellation tombstones.
const MAX_CANCEL_TOMBSTONE_PRINCIPALS: usize = 256;
/// Maximum number of Unicode scalar values accepted for an upstream `input_id`.
const MAX_INPUT_ID_CHARS: usize = 128;
/// Maximum number of distinct sessions holding queued steering messages.
const MAX_STEERING_SESSIONS: usize = 1_024;
/// Maximum number of queued steering messages retained per session.
const MAX_STEERING_PER_SESSION: usize = 32;
/// Maximum byte length accepted for a single queued steering instruction (64 KiB).
const MAX_STEERING_BYTES: usize = 64 * 1024;
/// Maximum settled steering admissions remembered so a repeated withdrawal is idempotent.
const MAX_WITHDRAWN_STEERS: usize = 4_096;

/// Maximum number of parked approvals and `call_id` aliases retained by `GatewayApprovalBroker`.
const MAX_PENDING_APPROVALS: usize = 512;
const MAX_APPROVAL_ALIASES: usize = 1_024;

/// Withdrawal cause recorded when a session's queued input withdraws an
/// optional suggestion prompt whose card the person had already typed past.
///
/// A card withdrawn this way never reaches the person, so it is not counted or
/// remembered as turned down: nobody got to answer it. Sibling of
/// [`hermes_security::DISMISSED_BY_INPUT`], which names the person typing over
/// an open card.
pub const INPUT_CAME_FIRST: &str = "the user's next message was already waiting";

/// Most withdrawn optional prompts remembered per broker, oldest first.
const MAX_WITHDRAWN_SUGGESTIONS: usize = 256;

/// Default and maximum row/byte bounds for `session.history` RPC reads.
const SESSION_HISTORY_DEFAULT_LIMIT: usize = 200;
const SESSION_HISTORY_MAX_LIMIT: usize = 1_000;
pub(crate) const SESSION_HISTORY_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Maximum pagination offset accepted by `session.list` and `session.history` RPCs.
const MAX_WS_PAGINATION_OFFSET: usize = 100_000;
/// Maximum Unicode scalar values accepted for a `model` identifier on HTTP and WS routes.
const MAX_MODEL_NAME_CHARS: usize = 256;
/// Maximum Unicode scalar values accepted for a WebSocket session title.
const MAX_SESSION_TITLE_CHARS: usize = 256;
/// Maximum raw UTF-8 bytes accepted before trimming or validating a WebSocket session title.
const MAX_SESSION_TITLE_BYTES: usize = 1024;

#[cfg(test)]
pub(crate) type WsReadHook = dyn Fn(&str) + Send + Sync + 'static;

/// The authenticated caller and turn that own a parked approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ApprovalTurnBinding {
    pub(crate) principal: String,
    pub(crate) turn_id: String,
}

impl ApprovalTurnBinding {
    fn allows(&self, principal: Option<&str>, turn_id: Option<&str>) -> bool {
        principal.is_some_and(|principal| principal == self.principal)
            && turn_id.is_some_and(|turn_id| turn_id == self.turn_id)
    }

    fn principal_allows(&self, principal: Option<&str>) -> bool {
        principal.is_some_and(|principal| principal == self.principal)
    }
}

struct BrokerEntry {
    entry_id: u64,
    session_id: String,
    approval_id: String,
    allow_always: bool,
    allow_session: bool,
    /// A job-suggestion prompt: the person may dismiss it by sending a
    /// message, so waiting input withdraws it instead of holding the turn.
    optional: bool,
    audience: String,
    audience_policy: ApprovalAudience,
    binding: Option<ApprovalTurnBinding>,
    sender: oneshot::Sender<ApprovalChoice>,
}

/// One optional prompt withdrawn because the person's input was waiting.
///
/// The record keeps the withdrawal cause so a card the person never saw
/// (`INPUT_CAME_FIRST`) is never counted or remembered as a refusal, while a
/// card typed over while open (`hermes_security::DISMISSED_BY_INPUT`) is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WithdrawnSuggestion {
    /// Session whose queued input withdrew the prompt.
    pub session_id: String,
    /// Per-request identifier of the withdrawn prompt.
    pub approval_id: String,
    /// Why the prompt was withdrawn.
    pub cause: String,
}

impl BrokerEntry {
    fn settled(&self, requested: ApprovalChoice) -> ApprovalChoice {
        requested.settled_for(self.allow_always, self.allow_session)
    }

    fn binding_allows(&self, principal: Option<&str>, turn_id: Option<&str>) -> bool {
        self.binding
            .as_ref()
            .is_none_or(|binding| binding.allows(principal, turn_id))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ApprovalResponse<T> {
    Settled(T),
    ActorDenied,
    NotFound,
}

impl<T> ApprovalResponse<T> {
    fn into_settled(self) -> Option<T> {
        match self {
            Self::Settled(settled) => Some(settled),
            Self::ActorDenied | Self::NotFound => None,
        }
    }
}

/// Build the collision-free pending key for one session's approval.
///
/// The session prefix makes two transports that mint the same provider call ID
/// (`call_1`) into distinct entries, so one chat can never overwrite, answer, or
/// deny another chat's prompt.
fn scoped_approval_key(session_id: &str, approval_id: &str) -> String {
    let mut key = String::with_capacity(session_id.len() + approval_id.len() + 1);
    key.push_str(session_id);
    key.push('\u{0}');
    key.push_str(approval_id);
    key
}

/// Split a composite key back into `(session_id, approval_id)`.
fn split_scoped_approval_key(key: &str) -> (&str, &str) {
    key.split_once('\u{0}').unwrap_or((key, ""))
}

#[derive(Default)]
struct BrokerInner {
    /// Pending approvals keyed by `"<session_id>\0<approval_id>"`.
    pending: HashMap<String, BrokerEntry>,
    /// Call-ID aliases keyed by `"<session_id>\0<call_id>"`.
    aliases: HashMap<String, String>,
    /// Authenticated caller and turn currently owning each session.
    turn_bindings: HashMap<String, ApprovalTurnBinding>,
    /// Optional prompts (job suggestions) withdrawn for waiting input, oldest
    /// first, so a card nobody answered is never read as a refusal.
    withdrawn: VecDeque<WithdrawnSuggestion>,
}

impl BrokerInner {
    /// Whether `entry` is still owned by the session's current turn binding.
    ///
    /// A parked prompt carries the binding that was active when it was raised.
    /// Matching that capability alone is not enough: once a newer turn binds
    /// the session, the parked entry's own binding still matches its own
    /// `turn_id`, so an `old-turn` capability would otherwise settle the
    /// abandoned prompt. The entry is live only while the session's current
    /// binding is the entry's binding; anything else is stale and retired.
    fn binding_allows_entry(
        &self,
        entry: &BrokerEntry,
        principal: Option<&str>,
        turn_id: Option<&str>,
    ) -> bool {
        let Some(binding) = entry.binding.as_ref() else {
            return true;
        };
        if self.turn_bindings.get(&entry.session_id) != Some(binding) {
            return false;
        }
        if turn_id.is_some() {
            return binding.allows(principal, turn_id);
        }
        binding.principal_allows(principal)
    }

    fn prune_closed_pending(&mut self) {
        let mut removed = std::collections::HashSet::new();
        self.pending.retain(|key, entry| {
            if entry.sender.is_closed() {
                removed.insert(key.clone());
                false
            } else {
                true
            }
        });
        if !removed.is_empty() {
            self.aliases.retain(|_, target| !removed.contains(target));
        }
    }

    fn keys_for_session(&self, session_id: &str) -> Vec<String> {
        let mut keys: Vec<_> = self
            .pending
            .iter()
            .filter(|(_, entry)| entry.session_id == session_id)
            .map(|(key, entry)| (entry.entry_id, key.clone()))
            .collect();
        keys.sort_by_key(|(entry_id, _)| *entry_id);
        keys.into_iter().map(|(_, key)| key).collect()
    }

    fn remove_entry(&mut self, key: &str) -> Option<BrokerEntry> {
        let entry = self.pending.remove(key)?;
        self.aliases.retain(|_, target| target != key);
        Some(entry)
    }

    /// Every live pending key whose per-request identifier equals `approval_id`.
    fn keys_for_approval(&self, approval_id: &str) -> Vec<String> {
        let mut keys: Vec<_> = self
            .pending
            .iter()
            .filter(|(_, entry)| entry.approval_id == approval_id)
            .map(|(key, _)| key.clone())
            .collect();
        keys.sort();
        keys
    }

    /// Every alias target whose call-ID component equals `call_id`.
    fn alias_targets_for_call(&self, call_id: &str) -> Vec<String> {
        let mut targets: Vec<_> = self
            .aliases
            .iter()
            .filter(|(alias, _)| split_scoped_approval_key(alias).1 == call_id)
            .map(|(_, target)| target.clone())
            .collect();
        targets.sort();
        targets.dedup();
        targets
    }
}

struct PendingApprovalGuard {
    inner: Arc<Mutex<BrokerInner>>,
    key: String,
    entry_id: u64,
}

impl Drop for PendingApprovalGuard {
    fn drop(&mut self) {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner
            .pending
            .get(&self.key)
            .is_some_and(|entry| entry.entry_id == self.entry_id)
        {
            inner.pending.remove(&self.key);
            inner.aliases.retain(|_, target| target != &self.key);
        }
    }
}

/// Interactive approval broker shared between an [`AIAgent`] and the gateway.
///
/// When a gated tool requires human approval, [`GatewayApprovalBroker`] parks
/// the agent turn on a [`oneshot::Receiver<ApprovalChoice>`] until the gateway
/// delivers a decision via [`GatewayApprovalBroker::respond`]. Dropping,
/// superseding, or timing out a pending prompt always fails closed to
/// [`ApprovalChoice::Deny`].
pub struct GatewayApprovalBroker {
    inner: Arc<Mutex<BrokerInner>>,
    next_id: AtomicU64,
    timeout: Duration,
    /// Turn queues checked when an optional suggestion prompt parks, so input
    /// already waiting withdraws the card instead of being held behind it.
    turn_controls: Mutex<Option<Arc<TurnControls>>>,
}

/// Validate an approval or session identifier before emitting it in audit logs.
pub(crate) fn sanitize_audit_identifier(value: &str) -> &str {
    if !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
    {
        value
    } else {
        "[invalid]"
    }
}

impl Default for GatewayApprovalBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for GatewayApprovalBroker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GatewayApprovalBroker")
            .field("pending_count", &self.pending_count())
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// Result of a session-bound approval settlement attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApprovalBrokerOutcome {
    /// A matching pending approval was settled.
    Settled,
    /// A matching pending approval failed the session ownership check.
    RefusedForeign,
    /// No settlement occurred for a reason other than foreign ownership.
    NotFound,
}

impl GatewayApprovalBroker {
    /// Create a broker using [`DEFAULT_APPROVAL_TIMEOUT`].
    pub fn new() -> Self {
        Self::with_timeout(DEFAULT_APPROVAL_TIMEOUT)
    }

    /// Create a broker whose parked approvals fail closed after `timeout`.
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BrokerInner::default())),
            next_id: AtomicU64::new(1),
            timeout,
            turn_controls: Mutex::new(None),
        }
    }

    /// Attach the turn registry whose queued user input withdraws optional
    /// suggestion prompts when their card opens.
    pub fn attach_turn_controls(&self, controls: Arc<TurnControls>) {
        *self
            .turn_controls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(controls);
    }

    fn waiting_input_for(&self, session_id: &str) -> bool {
        let controls = self
            .turn_controls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned();
        controls.is_some_and(|controls| {
            controls.has_queued_user_input(&SessionId(session_id.to_owned()))
        })
    }

    /// Bind subsequent approvals raised in `session_id` to one authenticated
    /// principal and turn.
    ///
    /// A new turn supersedes the previous binding. Prompt entries still parked
    /// under an older binding are retired here, before the new turn can raise
    /// its own prompts: they are removed from the pending map and their worker
    /// wakes with the fail-closed [`ApprovalChoice::Deny`] instead of holding a
    /// dead prompt until the timeout.
    pub(crate) fn bind_turn(
        &self,
        session_id: &str,
        principal: impl Into<String>,
        turn_id: impl Into<String>,
    ) {
        let binding = ApprovalTurnBinding {
            principal: principal.into(),
            turn_id: turn_id.into(),
        };
        let retired = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let stale = inner
                .pending
                .iter()
                .filter(|(_, entry)| {
                    entry.session_id == session_id
                        && entry
                            .binding
                            .as_ref()
                            .is_some_and(|parked| parked != &binding)
                })
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>();
            let retired = stale
                .into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>();
            inner.turn_bindings.insert(session_id.to_owned(), binding);
            retired
        };
        if retired.is_empty() {
            return;
        }
        tracing::info!(
            target: "hermes::audit::approval",
            session_key = sanitize_audit_identifier(session_id),
            retired = retired.len(),
            "Superseded approval prompts retired by a newer turn binding"
        );
        for entry in retired {
            let settled = entry.settled(ApprovalChoice::Deny);
            let _ = entry.sender.send(settled);
        }
    }

    /// Drop one turn binding only when it still belongs to `turn_id`.
    pub(crate) fn clear_turn_binding(&self, session_id: &str, turn_id: &str) {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner
            .turn_bindings
            .get(session_id)
            .is_some_and(|binding| binding.turn_id == turn_id)
        {
            inner.turn_bindings.remove(session_id);
        }
    }

    /// Return the current binding for one session.
    pub(crate) fn turn_binding(&self, session_id: &str) -> Option<ApprovalTurnBinding> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.turn_bindings.get(session_id).cloned()
    }

    /// Resolve the current turn ID for a principal already bound to a session.
    pub(crate) fn turn_id_for_principal(
        &self,
        session_id: &str,
        principal: &str,
    ) -> Option<String> {
        self.turn_binding(session_id)
            .filter(|binding| binding.principal == principal)
            .map(|binding| binding.turn_id)
    }

    /// Drop every pending approval and turn binding for a deleted session.
    pub(crate) fn clear_session(&self, session_id: &str) -> bool {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.turn_bindings.remove(session_id);
            inner
                .keys_for_session(session_id)
                .into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut denied_any = false;
        for entry in entries {
            denied_any |= entry.sender.send(ApprovalChoice::Deny).is_ok();
        }
        denied_any
    }

    /// Register a pending approval channel under `approval_id`.
    ///
    /// The legacy helper has no transport session context, so the identifier
    /// also acts as the session key. Production connectors use
    /// [`Self::register_scoped`].
    pub fn register(&self, approval_id: impl Into<String>) -> oneshot::Receiver<ApprovalChoice> {
        let approval_id = approval_id.into();
        self.register_scoped(approval_id.clone(), approval_id, true, true, String::new())
    }

    /// Register a pending approval scoped to `session_id`.
    ///
    /// `approval_id` is the per-request identifier (normally the live tool call
    /// ID). Entries are keyed by `(session_id, approval_id)`, so two sessions
    /// that mint the same provider call ID never collide or overwrite each
    /// other. Repeating the same pair supersedes only that session's request.
    pub fn register_scoped(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
    ) -> oneshot::Receiver<ApprovalChoice> {
        self.register_scoped_with_policy(
            approval_id,
            session_id,
            allow_always,
            allow_session,
            audience,
            ApprovalAudience::default(),
            false,
        )
    }

    #[cfg(test)]
    pub(crate) fn register_scoped_for_audience(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
        audience_policy: ApprovalAudience,
    ) -> oneshot::Receiver<ApprovalChoice> {
        self.register_scoped_with_policy(
            approval_id,
            session_id,
            allow_always,
            allow_session,
            audience,
            audience_policy,
            false,
        )
    }

    /// Register a pending approval scoped to `session_id` as a job
    /// suggestion.
    ///
    /// An optional prompt is one the person may answer by typing a message
    /// instead: waiting input withdraws it through
    /// [`Self::withdraw_optional_for_session`] so the queued message runs
    /// next. `allow_always`/`allow_session` stay whatever the request offered
    /// - an offered job that can act beyond the chat carries neither choice
    ///   and is still a suggestion.
    pub fn register_scoped_optional(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
    ) -> oneshot::Receiver<ApprovalChoice> {
        self.register_scoped_optional_with_policy(
            approval_id,
            session_id,
            allow_always,
            allow_session,
            audience,
            ApprovalAudience::default(),
        )
    }

    fn register_scoped_optional_with_policy(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
        audience_policy: ApprovalAudience,
    ) -> oneshot::Receiver<ApprovalChoice> {
        self.register_scoped_with_policy(
            approval_id,
            session_id,
            allow_always,
            allow_session,
            audience,
            audience_policy,
            true,
        )
    }

    fn register_scoped_with_policy(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
        audience_policy: ApprovalAudience,
        optional: bool,
    ) -> oneshot::Receiver<ApprovalChoice> {
        let (sender, receiver) = oneshot::channel();
        let entry_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let approval_id = approval_id.into();
        let session_id = session_id.into();
        let key = scoped_approval_key(&session_id, &approval_id);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.prune_closed_pending();
        if !inner.pending.contains_key(&key) && inner.pending.len() >= MAX_PENDING_APPROVALS {
            tracing::warn!(
                max = MAX_PENDING_APPROVALS,
                "gateway approval broker pending map saturated; failing closed"
            );
            drop(sender);
            return receiver;
        }
        inner.pending.insert(
            key,
            BrokerEntry {
                entry_id,
                session_id,
                approval_id,
                allow_always,
                allow_session,
                optional,
                audience: audience.into(),
                audience_policy,
                binding: None,
                sender,
            },
        );
        receiver
    }

    /// Withdraw every optional prompt parked for `session_id`.
    ///
    /// Called when the person's input is already waiting - a message queued
    /// before the card opened, or one typed over an open card - so the queued
    /// input runs next instead of being held up by a routine offer. Only
    /// optional prompts (job suggestions) go: a required approval, a job that
    /// acts outward, and an edit stay open for their own answer. Each waiter
    /// settles fail-closed to [`ApprovalChoice::Deny`] (a withdrawal never
    /// approves) outside the lock, and the withdrawal is recorded with
    /// `cause` so a card nobody answered is never counted or remembered as
    /// turned down.
    pub fn withdraw_optional_for_session(
        &self,
        session_id: &str,
        cause: &str,
    ) -> Vec<WithdrawnSuggestion> {
        let (entries, records) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let keys = inner
                .pending
                .iter()
                .filter(|(_, entry)| entry.session_id == session_id && entry.optional)
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>();
            let entries = keys
                .into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>();
            let records = entries
                .iter()
                .map(|entry| WithdrawnSuggestion {
                    session_id: entry.session_id.clone(),
                    approval_id: entry.approval_id.clone(),
                    cause: cause.to_owned(),
                })
                .collect::<Vec<_>>();
            inner.withdrawn.extend(records.iter().cloned());
            while inner.withdrawn.len() > MAX_WITHDRAWN_SUGGESTIONS {
                inner.withdrawn.pop_front();
            }
            (entries, records)
        };
        for entry in entries {
            let settled = entry.settled(ApprovalChoice::Deny);
            let _ = entry.sender.send(settled);
        }
        records
    }

    /// The optional prompts withdrawn for `session_id`, oldest first.
    #[must_use]
    pub fn withdrawn_suggestions(&self, session_id: &str) -> Vec<WithdrawnSuggestion> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner
            .withdrawn
            .iter()
            .filter(|record| record.session_id == session_id)
            .cloned()
            .collect()
    }

    /// Associate a live `call_id` with this session's parked approval.
    ///
    /// The alias key includes `session_id`, so the same call ID in another
    /// session can never overwrite or answer this prompt. When the request was
    /// parked under the call ID directly the alias targets it; otherwise this
    /// session must have exactly one live prompt, which is then the
    /// unambiguous target.
    pub fn associate_call_id(&self, session_id: &str, call_id: impl Into<String>) {
        let call_id = call_id.into();
        if session_id.is_empty()
            || call_id.is_empty()
            || session_id.eq_ignore_ascii_case("current")
            || call_id.eq_ignore_ascii_case("current")
        {
            return;
        }
        let alias = scoped_approval_key(session_id, &call_id);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.prune_closed_pending();
        let direct = scoped_approval_key(session_id, &call_id);
        let key = if inner.pending.contains_key(&direct) {
            direct
        } else {
            let mut keys = inner.keys_for_session(session_id);
            if keys.len() != 1 {
                return;
            }
            keys.remove(0)
        };
        if let Some(existing) = inner.aliases.get(&alias)
            && existing != &key
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = sanitize_audit_identifier(session_id),
                approval_id = sanitize_audit_identifier(&call_id),
                "refusing to overwrite an approval call_id alias already bound"
            );
            return;
        }
        if !inner.aliases.contains_key(&alias) && inner.aliases.len() >= MAX_APPROVAL_ALIASES {
            inner.prune_closed_pending();
            if inner.aliases.len() >= MAX_APPROVAL_ALIASES {
                let live_keys: std::collections::HashSet<String> =
                    inner.pending.keys().cloned().collect();
                inner.aliases.retain(|_, target| live_keys.contains(target));
            }
            if inner.aliases.len() >= MAX_APPROVAL_ALIASES {
                tracing::warn!(
                    max = MAX_APPROVAL_ALIASES,
                    "gateway approval broker alias map saturated; dropping new alias"
                );
                return;
            }
        }
        inner.aliases.insert(alias, key);
    }

    /// Deliver `choice` to a pending approval identified only by `approval_id`.
    ///
    /// This legacy surface carries no session scope, so it succeeds only when
    /// exactly one live prompt matches the direct approval key, a recorded
    /// `call_id` alias, or the `"current"` shorthand. When two sessions happen
    /// to use the same provider call ID the match is ambiguous and the decision
    /// is rejected instead of stealing another chat's prompt.
    pub fn respond(&self, approval_id: &str, choice: ApprovalChoice) -> bool {
        let safe_approval = sanitize_audit_identifier(approval_id);
        if approval_id.is_empty() || safe_approval == "[invalid]" {
            let safe_session = "[invalid]";
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because its identifier is invalid"
            );
            return false;
        }
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut candidates = if approval_id.eq_ignore_ascii_case("current") {
                if inner.pending.len() == 1 {
                    inner.pending.keys().cloned().collect::<Vec<_>>()
                } else {
                    Vec::new()
                }
            } else {
                let mut keys = inner.keys_for_approval(approval_id);
                keys.extend(
                    inner
                        .alias_targets_for_call(approval_id)
                        .into_iter()
                        .filter(|target| inner.pending.contains_key(target)),
                );
                keys.sort();
                keys.dedup();
                keys
            };
            let ambiguous = candidates.len() > 1;
            if candidates.len() == 1 {
                let key = candidates.remove(0);
                if inner.pending.get(&key).is_some_and(|entry| {
                    !entry.audience_policy.actor_allowed(None) || !entry.binding_allows(None, None)
                }) {
                    (None, None, false)
                } else if let Some(entry) = inner.remove_entry(&key) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        let accepted = entry.is_some_and(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).is_ok()
        });
        if accepted {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision accepted"
            );
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending"
            );
        }
        accepted
    }

    /// Deliver `choice` only when every matching pending session is allowed.
    pub fn respond_if_allowed<F>(
        &self,
        approval_id: &str,
        choice: ApprovalChoice,
        allow_session: F,
    ) -> bool
    where
        F: FnMut(&str) -> bool,
    {
        matches!(
            self.respond_if_allowed_bound(approval_id, choice, None, None, allow_session),
            ApprovalBrokerOutcome::Settled
        )
    }

    pub(crate) fn respond_if_allowed_bound<F>(
        &self,
        approval_id: &str,
        choice: ApprovalChoice,
        principal: Option<&str>,
        explicit_turn: Option<&str>,
        mut allow_session: F,
    ) -> ApprovalBrokerOutcome
    where
        F: FnMut(&str) -> bool,
    {
        let safe_approval = sanitize_audit_identifier(approval_id);
        if approval_id.is_empty() || safe_approval == "[invalid]" {
            let safe_session = "[invalid]";
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because its identifier is invalid"
            );
            return ApprovalBrokerOutcome::NotFound;
        }
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut candidates = if approval_id.eq_ignore_ascii_case("current") {
                if inner.pending.len() == 1 {
                    inner.pending.keys().cloned().collect::<Vec<_>>()
                } else {
                    Vec::new()
                }
            } else {
                let mut keys = inner.keys_for_approval(approval_id);
                keys.extend(
                    inner
                        .alias_targets_for_call(approval_id)
                        .into_iter()
                        .filter(|target| inner.pending.contains_key(target)),
                );
                keys.sort();
                keys.dedup();
                keys
            };
            for key in &candidates {
                if let Some(entry) = inner.pending.get(key)
                    && !allow_session(&entry.session_id)
                {
                    tracing::warn!(
                        approval_id = %approval_id,
                        "refusing cross-session approval settlement attempt"
                    );
                    return ApprovalBrokerOutcome::RefusedForeign;
                }
            }
            let ambiguous = candidates.len() > 1;
            if candidates.len() == 1 {
                let key = candidates.remove(0);
                let blocked = inner.pending.get(&key).is_some_and(|entry| {
                    let resolved_turn = explicit_turn.or_else(|| {
                        principal.and_then(|p| {
                            inner
                                .turn_bindings
                                .get(&entry.session_id)
                                .filter(|binding| binding.principal == p)
                                .map(|binding| binding.turn_id.as_str())
                        })
                    });
                    !entry.audience_policy.actor_allowed(None)
                        || !inner.binding_allows_entry(entry, principal, resolved_turn)
                });
                if blocked {
                    (None, None, false)
                } else if let Some(entry) = inner.remove_entry(&key) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        let accepted = entry.is_some_and(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).is_ok()
        });
        if accepted {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision accepted"
            );
            ApprovalBrokerOutcome::Settled
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending"
            );
            ApprovalBrokerOutcome::NotFound
        }
    }

    /// Deliver `choice` only to the approval parked under `(session_id, approval_id)`.
    ///
    /// `approval_id` may be the exact per-request identifier or a call alias
    /// recorded for this session. The global `"current"` shorthand and every
    /// foreign key are rejected, so this can never answer another chat.
    pub fn respond_for_session(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
    ) -> bool {
        self.respond_for_session_settled(session_id, approval_id, choice)
            .is_some()
    }

    /// Session-scoped settlement that reports the tier actually granted.
    ///
    /// A request that withheld permanent or session approval downgrades the
    /// requested choice, and the caller receives that effective tier so its
    /// acknowledgement can state what really happened.
    pub fn respond_for_session_settled(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
    ) -> Option<ApprovalChoice> {
        self.respond_for_session_settled_by_actor(session_id, approval_id, choice, None)
            .into_settled()
    }

    pub(crate) fn respond_for_session_settled_by_actor(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        self.respond_for_session_settled_scoped(
            session_id,
            approval_id,
            choice,
            actor_id,
            None,
            None,
        )
    }

    pub(crate) fn respond_for_session_settled_bound(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
        principal: &str,
        turn_id: &str,
    ) -> ApprovalResponse<ApprovalChoice> {
        self.respond_for_session_settled_scoped(
            session_id,
            approval_id,
            choice,
            None,
            Some(principal),
            Some(turn_id),
        )
    }

    fn respond_for_session_settled_scoped(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
        principal: Option<&str>,
        turn_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        let safe_session = sanitize_audit_identifier(session_id);
        let safe_approval = sanitize_audit_identifier(approval_id);
        if session_id.is_empty()
            || approval_id.is_empty()
            || session_id.eq_ignore_ascii_case("current")
            || approval_id.eq_ignore_ascii_case("current")
            || safe_session == "[invalid]"
            || safe_approval == "[invalid]"
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because the session-scoped identifier is invalid"
            );
            return ApprovalResponse::NotFound;
        }
        let mut actor_denied = false;
        let entry = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let direct = scoped_approval_key(session_id, approval_id);
            let target = if inner.pending.contains_key(&direct) {
                Some(direct)
            } else if approval_id == session_id {
                let keys = inner.keys_for_session(session_id);
                if keys.len() == 1 {
                    keys.into_iter().next()
                } else {
                    None
                }
            } else {
                inner
                    .aliases
                    .get(&scoped_approval_key(session_id, approval_id))
                    .cloned()
            };
            target.and_then(|target| {
                let matches_session = inner
                    .pending
                    .get(&target)
                    .is_some_and(|entry| entry.session_id == session_id);
                if matches_session {
                    let allowed_actor = inner
                        .pending
                        .get(&target)
                        .is_some_and(|entry| entry.audience_policy.actor_allowed(actor_id));
                    let allowed_binding = inner
                        .pending
                        .get(&target)
                        .is_some_and(|entry| inner.binding_allows_entry(entry, principal, turn_id));
                    if !allowed_actor {
                        actor_denied = true;
                        None
                    } else if allowed_binding {
                        inner.remove_entry(&target)
                    } else {
                        None
                    }
                } else {
                    if !inner.pending.contains_key(&target) {
                        inner.aliases.retain(|_, key| key != &target);
                    }
                    None
                }
            })
        };
        if actor_denied {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision refused by the configured actor allowlist"
            );
            return ApprovalResponse::ActorDenied;
        }
        let settled = entry.and_then(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).ok().map(|()| settled)
        });
        if let Some(effective) = settled {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                effective = ?effective,
                "Approval decision accepted"
            );
            ApprovalResponse::Settled(effective)
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because the prompt is missing or belongs to another session"
            );
            ApprovalResponse::NotFound
        }
    }

    /// Deliver `choice` to the single pending approval whose session belongs to
    /// the caller-selected scope and whose identifier matches `approval_id`.
    ///
    /// The direct match is scoped by `matches` before ambiguity is considered.
    /// A session-scoped call-ID alias is consulted only when no direct match
    /// exists. Two or more candidates fail closed so one chat member can never
    /// settle an ambiguous prompt.
    pub fn respond_for_sessions_matching_settled<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        approval_id: &str,
        choice: ApprovalChoice,
    ) -> Option<ApprovalChoice> {
        self.respond_for_sessions_matching_settled_by_actor(matches, approval_id, choice, None)
            .into_settled()
    }

    pub(crate) fn respond_for_sessions_matching_settled_by_actor<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        self.respond_for_sessions_matching_settled_scoped(
            matches,
            approval_id,
            choice,
            actor_id,
            None,
            None,
        )
    }

    pub(crate) fn respond_for_sessions_matching_settled_bound_by_actor<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
        principal: &str,
        turn_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        self.respond_for_sessions_matching_settled_scoped(
            matches,
            approval_id,
            choice,
            actor_id,
            Some(principal),
            turn_id,
        )
    }

    fn respond_for_sessions_matching_settled_scoped<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
        principal: Option<&str>,
        turn_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        let safe_approval = sanitize_audit_identifier(approval_id);
        if approval_id.is_empty()
            || approval_id.eq_ignore_ascii_case("current")
            || safe_approval == "[invalid]"
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = "[unknown]",
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because the scoped-set identifier is invalid"
            );
            return ApprovalResponse::NotFound;
        }
        let mut actor_denied = false;
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut candidates: Vec<String> = inner
                .pending
                .iter()
                .filter(|(_, entry)| {
                    matches(&entry.session_id)
                        && entry.approval_id == approval_id
                        && inner.binding_allows_entry(entry, principal, turn_id)
                })
                .map(|(key, _)| key.clone())
                .collect();
            if candidates.is_empty() {
                for (alias, target) in &inner.aliases {
                    let (alias_session, alias_call) = split_scoped_approval_key(alias);
                    if alias_call == approval_id
                        && matches(alias_session)
                        && inner.pending.get(target).is_some_and(|entry| {
                            matches(&entry.session_id)
                                && inner.binding_allows_entry(entry, principal, turn_id)
                        })
                    {
                        candidates.push(target.clone());
                    }
                }
            }
            candidates.sort();
            candidates.dedup();
            let ambiguous = candidates.len() > 1;
            if candidates.len() == 1 {
                let key = candidates.remove(0);
                actor_denied = inner
                    .pending
                    .get(&key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id));
                if actor_denied {
                    let session_id = inner
                        .pending
                        .get(&key)
                        .map(|entry| entry.session_id.clone());
                    (None, session_id, false)
                } else if let Some(entry) = inner.remove_entry(&key) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        if actor_denied {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision refused by the configured actor allowlist"
            );
            return ApprovalResponse::ActorDenied;
        }
        let settled = entry.and_then(|entry| {
            let effective = entry.settled(choice);
            entry.sender.send(effective).ok().map(|()| effective)
        });
        if let Some(effective) = settled {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                effective = ?effective,
                "Approval decision accepted"
            );
            ApprovalResponse::Settled(effective)
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending in scope"
            );
            ApprovalResponse::NotFound
        }
    }

    /// Deliver `choice` only to an approval registered under a non-empty `call_id` alias.
    ///
    /// Unlike [`Self::respond`], this never accepts a direct approval key or the
    /// global `"current"` shorthand. It is intended for connector buttons that
    /// carry only the `call_id` exposed when the approval was requested. If two
    /// sessions recorded the same call ID the alias is ambiguous and the
    /// decision is rejected rather than answering a foreign prompt.
    pub fn respond_by_call_id(&self, call_id: &str, choice: ApprovalChoice) -> bool {
        self.respond_by_call_id_for_actor(call_id, choice, None)
            .into_settled()
            .is_some()
    }

    pub(crate) fn respond_by_call_id_for_actor(
        &self,
        call_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        let safe_call = sanitize_audit_identifier(call_id);
        if call_id.is_empty() || call_id.eq_ignore_ascii_case("current") || safe_call == "[invalid]"
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = "[unknown]",
                approval_id = safe_call,
                decision = ?choice,
                "Approval decision rejected because the call-ID-only identifier is invalid"
            );
            return ApprovalResponse::NotFound;
        }
        let mut actor_denied = false;
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut targets: Vec<String> = inner
                .alias_targets_for_call(call_id)
                .into_iter()
                .filter(|target| {
                    inner
                        .pending
                        .get(target)
                        .is_some_and(|entry| entry.binding_allows(None, None))
                })
                .collect();
            targets.dedup();
            let ambiguous = targets.len() > 1;
            if targets.len() == 1 {
                let target = targets.remove(0);
                actor_denied = inner
                    .pending
                    .get(&target)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id));
                if actor_denied {
                    let session_id = inner
                        .pending
                        .get(&target)
                        .map(|entry| entry.session_id.clone());
                    (None, session_id, false)
                } else if let Some(entry) = inner.remove_entry(&target) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        if actor_denied {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_call,
                decision = ?choice,
                "Approval decision refused by the configured actor allowlist"
            );
            return ApprovalResponse::ActorDenied;
        }
        let settled = entry.and_then(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).ok().map(|()| settled)
        });
        if let Some(effective) = settled {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_call,
                decision = ?choice,
                effective = ?effective,
                "Approval decision accepted through a call-ID alias"
            );
            ApprovalResponse::Settled(effective)
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_call,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending for the call-ID alias"
            );
            ApprovalResponse::NotFound
        }
    }

    /// Fail closed to deny every approval parked under `session_id`.
    pub fn deny_for_session(&self, session_id: &str) -> bool {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner
                .keys_for_session(session_id)
                .into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut denied_any = false;
        for entry in entries {
            denied_any |= entry.sender.send(ApprovalChoice::Deny).is_ok();
        }
        denied_any
    }

    /// Number of currently parked approval requests.
    pub fn pending_count(&self) -> usize {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.pending.len()
    }

    /// Number of currently parked approval requests belonging to `session_id`.
    pub fn pending_count_for_session(&self, session_id: &str) -> usize {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner
            .keys_for_session(session_id)
            .into_iter()
            .filter(|key| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !entry.sender.is_closed())
            })
            .count()
    }

    fn pending_summary(&self, mut allow_session: impl FnMut(&str) -> bool) -> Vec<Value> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut summaries = inner
            .pending
            .iter()
            .filter(|(_, entry)| !entry.sender.is_closed() && allow_session(&entry.session_id))
            .map(|(key, entry)| {
                let call_id = inner
                    .aliases
                    .iter()
                    .filter(|(alias, target)| {
                        *target == key
                            && split_scoped_approval_key(alias).0 == entry.session_id.as_str()
                    })
                    .map(|(alias, _)| split_scoped_approval_key(alias).1)
                    .filter(|call_id| !call_id.is_empty())
                    .min()
                    .unwrap_or(entry.approval_id.as_str());
                let mut restricted_approvers =
                    if entry.audience_policy.declares_approver_restriction() {
                        entry
                            .audience_policy
                            .approvers
                            .iter()
                            .map(|approver| approver.trim().to_owned())
                            .filter(|approver| !approver.is_empty())
                            .collect::<Vec<_>>()
                    } else {
                        Vec::new()
                    };
                restricted_approvers.sort();
                restricted_approvers.dedup();
                let mut summary = serde_json::Map::new();
                summary.insert("approval_id".to_owned(), json!(entry.approval_id));
                summary.insert("session_id".to_owned(), json!(entry.session_id));
                summary.insert("call_id".to_owned(), json!(call_id));
                if let Some(binding) = entry.binding.as_ref() {
                    summary.insert("turn_id".to_owned(), json!(binding.turn_id));
                }
                // A job suggestion is marked optional on the prompt itself,
                // so every surface reads that one flag instead of guessing
                // from the choice list (an offered job that can act beyond
                // the chat carries no standing choice at all).
                if entry.optional {
                    summary.insert("optional".to_owned(), json!(true));
                }
                summary.insert(
                    "restricted_approvers".to_owned(),
                    json!(restricted_approvers),
                );
                (entry.entry_id, Value::Object(summary))
            })
            .collect::<Vec<_>>();
        summaries.sort_by_key(|(entry_id, _)| *entry_id);
        summaries.into_iter().map(|(_, summary)| summary).collect()
    }

    /// Return the pinned choices and audience for a call ID in one session.
    pub fn approval_policy_for_call_in_session(
        &self,
        session_id: &str,
        call_id: &str,
    ) -> Option<(bool, bool, String)> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let direct = scoped_approval_key(session_id, call_id);
        let key = if inner.pending.contains_key(&direct) {
            direct
        } else {
            inner
                .aliases
                .get(&scoped_approval_key(session_id, call_id))?
                .clone()
        };
        let entry = inner.pending.get(&key)?;
        if entry.session_id != session_id {
            return None;
        }
        Some((
            entry.allow_always,
            entry.allow_session,
            entry.audience.clone(),
        ))
    }

    /// Settle every pending approval in `session_id`, each at its own offered tier.
    ///
    /// Returns the effective choices actually sent, in request order. A request
    /// that withheld `Always` is downgraded to session (or once) without changing
    /// the tier another request in the same batch receives.
    pub fn respond_all_for_session(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
    ) -> Vec<ApprovalChoice> {
        self.respond_all_for_session_by_actor(session_id, choice, None)
            .into_settled()
            .unwrap_or_default()
    }

    pub(crate) fn respond_all_for_session_by_actor(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        self.respond_all_for_session_scoped(session_id, choice, actor_id, None, None)
    }

    pub(crate) fn respond_all_for_session_bound(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
        principal: &str,
        turn_id: &str,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        self.respond_all_for_session_scoped(
            session_id,
            choice,
            None,
            Some(principal),
            Some(turn_id),
        )
    }

    fn respond_all_for_session_scoped(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
        principal: Option<&str>,
        turn_id: Option<&str>,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let keys = inner.keys_for_session(session_id);
            if keys.iter().any(|key| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id))
            }) {
                return ApprovalResponse::ActorDenied;
            }
            if keys.iter().any(|key| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !inner.binding_allows_entry(entry, principal, turn_id))
            }) {
                return ApprovalResponse::NotFound;
            }
            keys.into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut settled = Vec::with_capacity(entries.len());
        for entry in entries {
            let effective = entry.settled(choice);
            if entry.sender.send(effective).is_ok() {
                settled.push(effective);
            }
        }
        if settled.is_empty() {
            ApprovalResponse::NotFound
        } else {
            ApprovalResponse::Settled(settled)
        }
    }

    /// Settle every pending approval whose session belongs to the caller-selected
    /// scope, each at its own offered tier.
    ///
    /// The predicate is evaluated only against each entry's exact session key, so
    /// a caller can never reach a prompt outside its own scope.
    pub fn respond_all_for_sessions_matching<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        choice: ApprovalChoice,
    ) -> Vec<ApprovalChoice> {
        self.respond_all_for_sessions_matching_by_actor(matches, choice, None)
            .into_settled()
            .unwrap_or_default()
    }

    pub(crate) fn respond_all_for_sessions_matching_by_actor<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        self.respond_all_for_sessions_matching_scoped(matches, choice, actor_id, None)
    }

    pub(crate) fn respond_all_for_sessions_matching_bound_by_actor<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
        principal: &str,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        self.respond_all_for_sessions_matching_scoped(matches, choice, actor_id, Some(principal))
    }

    fn respond_all_for_sessions_matching_scoped<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
        principal: Option<&str>,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut keys: Vec<_> = inner
                .pending
                .iter()
                .filter(|(_, entry)| matches(&entry.session_id))
                .map(|(key, entry)| (entry.entry_id, key.clone()))
                .collect();
            keys.sort_by_key(|(entry_id, _)| *entry_id);
            if keys.iter().any(|(_, key)| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id))
            }) {
                return ApprovalResponse::ActorDenied;
            }
            if keys.iter().any(|(_, key)| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !inner.binding_allows_entry(entry, principal, None))
            }) {
                return ApprovalResponse::NotFound;
            }
            keys.into_iter()
                .filter_map(|(_, key)| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut settled = Vec::with_capacity(entries.len());
        for entry in entries {
            let effective = entry.settled(choice);
            if entry.sender.send(effective).is_ok() {
                settled.push(effective);
            }
        }
        if settled.is_empty() {
            ApprovalResponse::NotFound
        } else {
            ApprovalResponse::Settled(settled)
        }
    }

    async fn park(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        let session_id = request.session_id.to_string();
        let approval_id = request
            .request_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .map_or_else(|| session_id.clone(), str::to_owned);
        let key = scoped_approval_key(&session_id, &approval_id);
        let allow_always = request.allow_always;
        let allow_session = request.allow_session;
        let audience = request.audience_line();
        let audience_policy = request.audience.clone();
        let optional = request.optional;
        let entry_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = oneshot::channel();
        {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            if !inner.pending.contains_key(&key) && inner.pending.len() >= MAX_PENDING_APPROVALS {
                tracing::warn!(
                    max = MAX_PENDING_APPROVALS,
                    "gateway approval broker pending map saturated; denying request"
                );
                return Ok(ApprovalChoice::Deny);
            }
            let binding = inner.turn_bindings.get(&session_id).cloned();
            inner.pending.insert(
                key.clone(),
                BrokerEntry {
                    entry_id,
                    session_id: session_id.clone(),
                    approval_id,
                    allow_always,
                    allow_session,
                    optional,
                    audience,
                    audience_policy,
                    binding,
                    sender,
                },
            );
        }
        let _guard = PendingApprovalGuard {
            inner: Arc::clone(&self.inner),
            key,
            entry_id,
        };
        if optional && self.waiting_input_for(&session_id) {
            let _ = self.withdraw_optional_for_session(&session_id, INPUT_CAME_FIRST);
        }
        match tokio::time::timeout(self.timeout, receiver).await {
            Ok(Ok(choice)) => Ok(choice),
            Ok(Err(_)) | Err(_) => Ok(ApprovalChoice::Deny),
        }
    }
}

#[async_trait]
impl ApprovalHandler for GatewayApprovalBroker {
    async fn request_approval(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        self.park(request).await
    }

    async fn approve(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        self.park(request).await
    }
}

/// Maximum completed turn snapshots retained for reconnect replay.
const MAX_COMPLETED_SESSION_TURNS: usize = 256;
/// Maximum live subscriptions attached to one session-owned active turn.
const MAX_LIVE_TURN_SUBSCRIBERS_PER_SESSION: usize = 8;
/// Maximum bytes of one completed turn answer retained for reconnect replay.
const MAX_SESSION_TURN_RESULT_BYTES: usize = 256 * 1024;

/// Why a session-owned turn stopped, kept apart from message content.
///
/// Stop metadata explains an outcome; it is never conversation input and must
/// never be replayed as the next user message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TurnStopReason {
    /// The turn returned a normal answer.
    Completed,
    /// The turn was cancelled before it returned an answer.
    Interrupted,
    /// The turn failed; the text is a sanitized diagnostic, not user input.
    Failed {
        /// Sanitized failure text shown as status, never used as a prompt.
        message: String,
    },
}

impl TurnStopReason {
    /// Return the wire status for this outcome.
    pub(crate) fn status(&self) -> &'static str {
        match self {
            Self::Completed => "complete",
            Self::Interrupted => "interrupted",
            Self::Failed { .. } => "error",
        }
    }

    /// Return the subscription status for this outcome.
    ///
    /// This preserves the existing completed/error vocabulary while naming an
    /// interruption explicitly instead of reporting it as a failure.
    pub(crate) fn subscribe_status(&self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Interrupted => "interrupted",
            Self::Failed { .. } => "error",
        }
    }

    /// Return whether the turn was cancelled.
    #[cfg(test)]
    pub(crate) const fn is_interrupted(&self) -> bool {
        matches!(self, Self::Interrupted)
    }

    /// Return the sanitized failure text, if the turn failed.
    pub(crate) fn error_message(&self) -> Option<&str> {
        match self {
            Self::Failed { message } => Some(message),
            Self::Completed | Self::Interrupted => None,
        }
    }

    /// Stop metadata is never user input.
    pub(crate) const fn is_user_input() -> bool {
        false
    }

    /// Return the answer text a client may replay as its next prompt.
    ///
    /// Only a completed turn's non-empty answer qualifies; an interrupted turn
    /// has no answer and a failed turn's diagnostic must not become a prompt.
    pub(crate) fn replay_prompt<'a>(&self, content: &'a str) -> Option<&'a str> {
        (matches!(self, Self::Completed) && !content.trim().is_empty()).then_some(content)
    }
}

/// Final outcome retained for one session-owned turn.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct SessionTurnCompleted {
    pub(crate) turn_id: String,
    pub(crate) content: String,
    pub(crate) usage: TokenUsage,
    /// Typed reason this turn stopped; never injected or replayed as a prompt.
    pub(crate) stop: TurnStopReason,
    /// Per-admission delivery evidence of queued corrections the turn held.
    /// Absent when the turn held none, so existing clients are unchanged.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) steer_evidence: BTreeMap<u64, SteerEvidence>,
}

impl SessionTurnCompleted {
    /// Return the only text this turn may offer as the next user prompt.
    ///
    /// The gateway records why it stopped, not what the user typed; only the
    /// local input queue holds follow-up text.
    pub(crate) fn next_user_prompt(&self) -> Option<&str> {
        if TurnStopReason::is_user_input() {
            return None;
        }
        self.stop.replay_prompt(&self.content)
    }
}

/// One event observed by every live subscriber of a session-owned turn.
#[derive(Debug, Clone)]
pub(crate) enum SessionTurnEvent {
    Agent(AgentEvent),
    Upstream { event: &'static str, payload: Value },
    Completed(SessionTurnCompleted),
}

struct ActiveSessionTurn {
    turn_id: String,
    mode: WsTurnMode,
    start_payload: Value,
    events: broadcast::Sender<SessionTurnEvent>,
}

/// A reconnectable view of the active or most recently completed turn.
pub(crate) struct SessionTurnSubscription {
    pub(crate) turn_id: String,
    pub(crate) mode: WsTurnMode,
    pub(crate) start_payload: Value,
    pub(crate) events: broadcast::Receiver<SessionTurnEvent>,
    pub(crate) completed: Option<SessionTurnCompleted>,
}

#[derive(Default)]
struct SessionTurnHubInner {
    active: HashMap<String, ActiveSessionTurn>,
    completed: HashMap<String, SessionTurnCompleted>,
    completed_order: VecDeque<String>,
    /// Active subscriber identity keyed by `(conn_id, session_id)`.
    ///
    /// A connection gets at most one live subscriber task per session turn, so
    /// a repeated `turn.subscribe` cannot duplicate every delta and completion.
    subscribers: HashMap<(u64, String), String>,
}

/// Outcome of attaching one WebSocket connection to a session turn.
enum SessionTurnSubscribeOutcome {
    Active {
        subscription: SessionTurnSubscription,
        registration: SessionTurnSubscriberRegistration,
    },
    Completed(SessionTurnSubscription),
    AlreadySubscribed {
        turn_id: String,
    },
    Idle,
}

/// Removes a connection's subscriber registration when its task exits.
struct SessionTurnSubscriberRegistration {
    hub: Arc<SessionTurnHub>,
    conn_id: u64,
    session_id: String,
    turn_id: String,
}

impl Drop for SessionTurnSubscriberRegistration {
    fn drop(&mut self) {
        let mut inner = match self.hub.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let key = (self.conn_id, self.session_id.clone());
        if inner
            .subscribers
            .get(&key)
            .is_some_and(|turn_id| turn_id == &self.turn_id)
        {
            inner.subscribers.remove(&key);
        }
    }
}

/// Session-owned turns survive the WebSocket connection that started them.
#[derive(Default)]
pub(crate) struct SessionTurnHub {
    inner: Mutex<SessionTurnHubInner>,
}

impl SessionTurnHub {
    fn begin(
        &self,
        session_id: &str,
        turn_id: &str,
        mode: WsTurnMode,
        start_payload: Value,
    ) -> broadcast::Sender<SessionTurnEvent> {
        let (events, _receiver) = broadcast::channel(TURN_EVENT_CHANNEL_CAPACITY);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.active.insert(
            session_id.to_owned(),
            ActiveSessionTurn {
                turn_id: turn_id.to_owned(),
                mode,
                start_payload,
                events: events.clone(),
            },
        );
        events
    }

    fn publish(&self, session_id: &str, turn_id: &str, event: SessionTurnEvent) {
        let sender = {
            let inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner
                .active
                .get(session_id)
                .filter(|active| active.turn_id == turn_id)
                .map(|active| active.events.clone())
        };
        if let Some(sender) = sender {
            let _ = sender.send(event);
        }
    }

    fn complete(&self, session_id: &str, completed: SessionTurnCompleted) {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(sender) = inner
            .active
            .get(session_id)
            .filter(|active| active.turn_id == completed.turn_id)
            .map(|active| active.events.clone())
        else {
            // The session was deleted while the turn was still finishing;
            // never resurrect its completed snapshot.
            return;
        };
        let _ = sender.send(SessionTurnEvent::Completed(completed.clone()));
        inner.active.remove(session_id);
        inner.completed_order.retain(|key| key != session_id);
        inner.completed.insert(session_id.to_owned(), completed);
        inner.completed_order.push_back(session_id.to_owned());
        while inner.completed_order.len() > MAX_COMPLETED_SESSION_TURNS {
            if let Some(evicted) = inner.completed_order.pop_front() {
                inner.completed.remove(&evicted);
            }
        }
    }

    #[cfg(test)]
    fn subscribe(
        &self,
        session_id: &str,
    ) -> Result<Option<SessionTurnSubscription>, (i64, String)> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(active) = inner.active.get(session_id) {
            if active.events.receiver_count() >= MAX_LIVE_TURN_SUBSCRIBERS_PER_SESSION {
                return Err((
                    -32029,
                    "Too many live turn subscribers for this session".to_owned(),
                ));
            }
            return Ok(Some(SessionTurnSubscription {
                turn_id: active.turn_id.clone(),
                mode: active.mode,
                start_payload: active.start_payload.clone(),
                events: active.events.subscribe(),
                completed: None,
            }));
        }
        let Some(completed) = inner.completed.get(session_id).cloned() else {
            return Ok(None);
        };
        let (sender, receiver) = broadcast::channel(1);
        drop(sender);
        Ok(Some(SessionTurnSubscription {
            turn_id: completed.turn_id.clone(),
            mode: WsTurnMode::Native,
            start_payload: json!({}),
            events: receiver,
            completed: Some(completed),
        }))
    }

    /// Attach one connection at most once to a session's active turn.
    ///
    /// The initiator's subscriber and a later `turn.subscribe` share the same
    /// registration. A repeated request returns `AlreadySubscribed` instead of
    /// creating a second receiver, while a completed snapshot is replayed
    /// without spawning a subscriber. The returned registration clears itself
    /// on drop, including task cancellation or connection teardown.
    fn subscribe_for_connection(
        self: &Arc<Self>,
        conn_id: u64,
        session_id: &str,
    ) -> Result<SessionTurnSubscribeOutcome, (i64, String)> {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let active = inner.active.get(session_id).map(|active| {
            (
                active.turn_id.clone(),
                active.mode,
                active.start_payload.clone(),
                active.events.clone(),
            )
        });
        if let Some((turn_id, mode, start_payload, events)) = active {
            let key = (conn_id, session_id.to_owned());
            if inner
                .subscribers
                .get(&key)
                .is_some_and(|registered| registered == &turn_id)
            {
                return Ok(SessionTurnSubscribeOutcome::AlreadySubscribed { turn_id });
            }
            if events.receiver_count() >= MAX_LIVE_TURN_SUBSCRIBERS_PER_SESSION {
                return Err((
                    -32029,
                    "Too many live turn subscribers for this session".to_owned(),
                ));
            }
            let receiver = events.subscribe();
            inner.subscribers.insert(key, turn_id.clone());
            let registration = SessionTurnSubscriberRegistration {
                hub: Arc::clone(self),
                conn_id,
                session_id: session_id.to_owned(),
                turn_id: turn_id.clone(),
            };
            return Ok(SessionTurnSubscribeOutcome::Active {
                subscription: SessionTurnSubscription {
                    turn_id,
                    mode,
                    start_payload,
                    events: receiver,
                    completed: None,
                },
                registration,
            });
        }
        let Some(completed) = inner.completed.get(session_id).cloned() else {
            return Ok(SessionTurnSubscribeOutcome::Idle);
        };
        let (sender, receiver) = broadcast::channel(1);
        drop(sender);
        Ok(SessionTurnSubscribeOutcome::Completed(
            SessionTurnSubscription {
                turn_id: completed.turn_id.clone(),
                mode: WsTurnMode::Native,
                start_payload: json!({}),
                events: receiver,
                completed: Some(completed),
            },
        ))
    }

    fn active_turn_id(&self, session_id: &str) -> Option<String> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner
            .active
            .get(session_id)
            .map(|active| active.turn_id.clone())
    }

    fn completed(&self, session_id: &str) -> Option<SessionTurnCompleted> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.completed.get(session_id).cloned()
    }

    fn remove_session(&self, session_id: &str) {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.active.remove(session_id);
        inner.completed.remove(session_id);
        inner.completed_order.retain(|key| key != session_id);
    }
}

fn bounded_turn_result(content: &str) -> String {
    if content.len() <= MAX_SESSION_TURN_RESULT_BYTES {
        return content.to_owned();
    }
    let mut end = MAX_SESSION_TURN_RESULT_BYTES;
    while end > 0 && !content.is_char_boundary(end) {
        end -= 1;
    }
    let mut bounded = content[..end].to_owned();
    bounded.push_str("\n…[truncated]");
    bounded
}

/// Shared state required by every gateway surface.
pub struct GatewayState {
    /// Agent which executes conversation turns.
    pub agent: Arc<AIAgent>,
    /// Persistent session and transcript store.
    pub store: Arc<StateStore>,
    /// Persistent cron scheduler.
    pub cron: Arc<CronScheduler>,
    /// Cross-surface turn coordinator.
    pub coordinator: Arc<crate::guard::SessionTurnCoordinator>,
    /// Shared per-session active-turn cancellation registry across HTTP, WS, and connectors.
    pub controls: Arc<TurnControls>,
    /// Pairing registry for messaging-platform senders.
    pub pairing: Arc<Mutex<PairingGate>>,
    /// Optional bearer credential for HTTP and WebSocket clients.
    pub bearer_token: Option<Zeroizing<String>>,
    /// Optional shared secret for `x-hermes-signature` webhook verification.
    pub webhook_secret: Option<Zeroizing<String>>,
    /// Optional Meta WhatsApp Cloud API app secret for `X-Hub-Signature-256`.
    pub whatsapp_app_secret: Option<Zeroizing<String>>,
    /// Optional Meta WhatsApp webhook subscription `hub.verify_token`.
    pub whatsapp_verify_token: Option<Zeroizing<String>>,
    /// Optional Microsoft Graph notification `clientState` secret.
    pub msgraph_client_state: Option<Zeroizing<String>>,
    /// Optional Matrix webhook bearer/signature token for `/webhooks/matrix`.
    pub matrix_webhook_token: Option<Zeroizing<String>>,
    /// Optional Mattermost outgoing-webhook token for `/webhooks/mattermost`.
    pub mattermost_webhook_token: Option<Zeroizing<String>>,
    /// Optional Signal webhook token for `/webhooks/signal`.
    pub signal_webhook_token: Option<Zeroizing<String>>,
    /// Optional Google Chat bearer/signature token for `/webhooks/google_chat`.
    pub google_chat_webhook_token: Option<Zeroizing<String>>,
    /// Optional LINE channel secret for `/webhooks/line`.
    pub line_channel_secret: Option<Zeroizing<String>>,
    /// Optional BlueBubbles callback token for `/webhooks/bluebubbles`.
    pub bluebubbles_webhook_token: Option<Zeroizing<String>>,
    /// Optional ntfy callback token for `/webhooks/ntfy`.
    pub ntfy_webhook_token: Option<Zeroizing<String>>,
    /// Optional DingTalk callback token for `/webhooks/dingtalk`.
    pub dingtalk_webhook_token: Option<Zeroizing<String>>,
    /// Optional Feishu callback token for `/webhooks/feishu`.
    pub feishu_webhook_token: Option<Zeroizing<String>>,
    /// Optional WeCom callback token for `/webhooks/wecom`.
    pub wecom_webhook_token: Option<Zeroizing<String>>,
    /// Optional Weixin callback token for `/webhooks/weixin`.
    pub weixin_webhook_token: Option<Zeroizing<String>>,
    /// Optional QQ callback token for `/webhooks/qq`.
    pub qq_webhook_token: Option<Zeroizing<String>>,
    /// Optional SMS callback token for `/webhooks/sms`.
    pub sms_webhook_token: Option<Zeroizing<String>>,
    /// Optional email callback token for `/webhooks/email`.
    pub email_webhook_token: Option<Zeroizing<String>>,
    /// Optional IRC callback token for `/webhooks/irc`.
    pub irc_webhook_token: Option<Zeroizing<String>>,
    /// Optional SimpleX callback token for `/webhooks/simplex`.
    pub simplex_webhook_token: Option<Zeroizing<String>>,
    /// Optional Home Assistant callback token for `/webhooks/home_assistant`.
    pub home_assistant_webhook_token: Option<Zeroizing<String>>,
    /// Optional interactive approval broker shared with the gateway's [`AIAgent`].
    pub approval_broker: Option<Arc<GatewayApprovalBroker>>,
    /// Health of the outbound Telegram poller when that connector is enabled.
    pub telegram_health: Option<Arc<TelegramPollerHealth>>,
    /// Optional directory containing the built React 19 dashboard (`index.html` + static assets).
    pub web_dist_dir: Option<PathBuf>,
    /// Optional live outbound platform outbox shared by the HTTP API and cron delivery.
    pub platform_outbox: Option<Arc<crate::transports::PlatformOutbox>>,
    /// Listener and platform configuration.
    pub config: GatewayConfig,
}

impl GatewayState {
    /// Clone the shared per-session active-turn cancellation registry.
    pub fn turn_controls(&self) -> Arc<TurnControls> {
        Arc::clone(&self.controls)
    }
}

const DELIVERY_LEDGER_FILENAME: &str = "delivery-ledger.json";

struct DurableDeliveryLedger {
    path: PathBuf,
    ledger: hermes_platforms::delivery::DeliveryLedger,
}

impl DurableDeliveryLedger {
    fn for_home(home: Option<PathBuf>) -> Option<Arc<Mutex<Self>>> {
        let path = home?.join(DELIVERY_LEDGER_FILENAME);
        let ledger = match read_delivery_ledger_snapshot(&path) {
            Ok(Some(snapshot)) => match hermes_platforms::DeliveryLedger::from_json(&snapshot) {
                Ok(ledger) => ledger,
                Err(error) => {
                    warn_delivery_ledger_load(&error);
                    hermes_platforms::DeliveryLedger::new()
                }
            },
            Ok(None) => hermes_platforms::DeliveryLedger::new(),
            Err(error) => {
                warn_delivery_ledger_load(&error);
                hermes_platforms::DeliveryLedger::new()
            }
        };
        Some(Arc::new(Mutex::new(Self { path, ledger })))
    }

    fn persist(&self) -> HermesResult<()> {
        let snapshot = self.ledger.to_json()?;
        write_delivery_ledger_atomic(&self.path, snapshot.as_bytes())
    }
}

fn warn_delivery_ledger_load(error: &HermesError) {
    let sanitized = sanitize_hermes_error_message(error);
    tracing::warn!(
        error = %Redactor::redact_text(&sanitized, None),
        "failed to load persisted delivery ledger; using an empty ledger"
    );
}

pub(crate) fn read_delivery_ledger_snapshot(path: &StdPath) -> HermesResult<Option<String>> {
    let Some((file, _metadata)) =
        hermes_core::open_regular_nofollow(path, "delivery ledger", false)?
    else {
        return Ok(None);
    };
    let mut snapshot = String::new();
    let limit = hermes_platforms::delivery::MAX_LEDGER_SNAPSHOT_BYTES;
    let read = file.take(limit as u64 + 1).read_to_string(&mut snapshot)?;
    if read > limit {
        return Err(HermesError::Validation(
            "delivery ledger snapshot exceeds its size limit".to_owned(),
        ));
    }
    Ok(Some(snapshot))
}

pub(crate) fn write_delivery_ledger_atomic(path: &StdPath, bytes: &[u8]) -> HermesResult<()> {
    let Some(parent) = path.parent() else {
        return Err(HermesError::Validation(
            "delivery ledger path has no parent directory".to_owned(),
        ));
    };
    hermes_core::ensure_private_dir(parent)?;
    let temporary = path.with_extension(format!("json.{}.tmp", Uuid::new_v4()));
    let result = write_delivery_ledger_contents(&temporary, path, parent, bytes);
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

fn write_delivery_ledger_contents(
    temporary: &StdPath,
    path: &StdPath,
    parent: &StdPath,
    bytes: &[u8],
) -> HermesResult<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(temporary)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(temporary, path)?;
    #[cfg(unix)]
    std::fs::File::open(parent)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = parent;
    Ok(())
}

pub(crate) struct RuntimeState {
    pub(crate) agent: Arc<dyn GatewayAgent>,
    delivery_ledger: Option<Arc<Mutex<DurableDeliveryLedger>>>,
    pub(crate) store: Arc<StateStore>,
    /// Session notification ownership service shared by every gateway surface.
    pub(crate) notifications: Arc<GatewayNotificationService>,
    pub(crate) cron: Arc<CronScheduler>,
    _coordinator: Option<Arc<crate::guard::SessionTurnCoordinator>>,
    pub(crate) pairing: Arc<Mutex<PairingGate>>,
    bearer_token: Option<Zeroizing<String>>,
    webhook_secret: Option<Zeroizing<String>>,
    whatsapp_app_secret: Option<Zeroizing<String>>,
    whatsapp_verify_token: Option<Zeroizing<String>>,
    msgraph_client_state: Option<Zeroizing<String>>,
    matrix_webhook_token: Option<Zeroizing<String>>,
    mattermost_webhook_token: Option<Zeroizing<String>>,
    signal_webhook_token: Option<Zeroizing<String>>,
    google_chat_webhook_token: Option<Zeroizing<String>>,
    line_channel_secret: Option<Zeroizing<String>>,
    bluebubbles_webhook_token: Option<Zeroizing<String>>,
    ntfy_webhook_token: Option<Zeroizing<String>>,
    dingtalk_webhook_token: Option<Zeroizing<String>>,
    feishu_webhook_token: Option<Zeroizing<String>>,
    wecom_webhook_token: Option<Zeroizing<String>>,
    weixin_webhook_token: Option<Zeroizing<String>>,
    qq_webhook_token: Option<Zeroizing<String>>,
    sms_webhook_token: Option<Zeroizing<String>>,
    email_webhook_token: Option<Zeroizing<String>>,
    irc_webhook_token: Option<Zeroizing<String>>,
    simplex_webhook_token: Option<Zeroizing<String>>,
    home_assistant_webhook_token: Option<Zeroizing<String>>,
    pub(crate) redaction_secrets: Arc<SecretScope>,
    pub(crate) approval_broker: Option<Arc<GatewayApprovalBroker>>,
    pub(crate) telegram_health: Option<Arc<TelegramPollerHealth>>,
    /// Raw runtime platform entries keyed by platform name or `<profile>:<platform>`.
    pub(crate) gateway_platforms: Map<String, Value>,
    /// Configured platform names; `None` passes plain platform keys through.
    pub(crate) configured_platforms: Option<HashSet<String>>,
    /// Whether the gateway process is currently running for status projection.
    pub(crate) gateway_running: bool,
    /// Current gateway lifecycle state used for status projection.
    pub(crate) gateway_state: Option<String>,
    web_dist_dir: Option<PathBuf>,
    /// Optional live outbound platform outbox shared by the HTTP API and cron delivery.
    pub(crate) platform_outbox: Option<Arc<crate::transports::PlatformOutbox>>,
    pub(crate) hermes_home: Option<PathBuf>,
    /// Local workspace rooms of this home, loaded on first use.
    pub(crate) local_rooms: crate::rooms::LocalRooms,
    /// Explicit workspace root override used by the dashboard files API.
    ///
    /// When absent, the files API falls back to [`GatewayAgent::workspace_root`].
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) workspace_root: Option<PathBuf>,
    pub(crate) config: GatewayConfig,
    pub(crate) controls: Arc<TurnControls>,
    /// Admitted `/v1/runs` submissions and their busy-policy delivery.
    pub(crate) runs: Arc<crate::api_server::RunRegistry>,
    pub(crate) turn_permits: Arc<tokio::sync::Semaphore>,
    read_permits: Arc<tokio::sync::Semaphore>,
    pub(crate) storage_permits: Arc<tokio::sync::Semaphore>,
    ws_control_permits: Arc<tokio::sync::Semaphore>,
    readyz_probes: Arc<tokio::sync::Semaphore>,
    ws_conn_permits: Arc<tokio::sync::Semaphore>,
    ws_preauth_permits: Arc<tokio::sync::Semaphore>,
    pub(crate) shutdown: Option<watch::Receiver<bool>>,
    ws_auth_timeout: Duration,
    max_concurrent_turns_per_conn: usize,
    max_concurrent_ws_controls_per_conn: usize,
    ws_outgoing_capacity: usize,
    sse_output_capacity: usize,
    stream_send_timeout: Duration,
    pub(crate) strict_session_create: bool,
    /// Exact extra hostnames (without port) accepted in the HTTP `Host` header.
    pub(crate) allowed_hosts: Vec<String>,
    /// Session-owned turn tasks and reconnectable event snapshots.
    pub(crate) session_turns: Arc<SessionTurnHub>,
    /// WebSocket-transport session ownership, bounded per connection by [`MAX_OWNED_SESSIONS_PER_CONN`].
    /// Single-bearer HTTP/dashboard routes do not carry a WebSocket connection ID.
    active_ws_session_owners: Arc<Mutex<HashMap<String, u64>>>,
    /// Live change-notice watcher state, refreshed by the gateway watch task.
    session_watch: Arc<Mutex<crate::change_notice::SessionWatchSet>>,
    /// Live session-change notices broadcast to every authenticated gateway
    /// subscriber, including WebSocket sessions.
    session_changes: broadcast::Sender<crate::change_notice::ProfileSessionsChange>,
    #[cfg(test)]
    ws_read_hook: Option<Arc<WsReadHook>>,
}

pub(crate) fn ensure_ws_session_access(
    state: &RuntimeState,
    conn_id: u64,
    session_id: &str,
) -> Result<(), (i64, String)> {
    ws_session_owned_by_connection(state, conn_id, session_id).map(|_| ())
}

fn ws_session_owned_by_connection(
    state: &RuntimeState,
    conn_id: u64,
    session_id: &str,
) -> Result<bool, (i64, String)> {
    let owners = match state.active_ws_session_owners.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    match owners.get(session_id).copied() {
        Some(owner) if owner != conn_id => Err((-32001, WS_SESSION_OWNERSHIP_ERROR.to_owned())),
        Some(_) => Ok(true),
        None => Ok(false),
    }
}

pub(crate) struct WsConnectionState {
    pub(crate) conn_id: u64,
    owned_sessions: HashSet<String>,
    owners: Arc<Mutex<HashMap<String, u64>>>,
    controls: Arc<TurnControls>,
}

impl WsConnectionState {
    pub(crate) fn new(state: &RuntimeState) -> Self {
        Self {
            conn_id: NEXT_WS_CONNECTION_ID.fetch_add(1, Ordering::Relaxed),
            owned_sessions: HashSet::new(),
            owners: Arc::clone(&state.active_ws_session_owners),
            controls: Arc::clone(&state.controls),
        }
    }

    pub(crate) fn claim(&mut self, session_id: &SessionId) -> Result<bool, (i64, String)> {
        let key = session_id.as_str();
        let already_owned = self.owned_sessions.contains(key);
        let mut owners = match self.owners.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if owners.get(key).is_some_and(|owner| *owner != self.conn_id) {
            return Err((-32001, WS_SESSION_OWNERSHIP_ERROR.to_owned()));
        }
        if !already_owned && self.owned_sessions.len() >= MAX_OWNED_SESSIONS_PER_CONN {
            return Err((
                -32001,
                "per-connection session ownership limit reached".to_owned(),
            ));
        }
        self.owned_sessions.insert(key.to_owned());
        owners.insert(key.to_owned(), self.conn_id);
        Ok(!already_owned)
    }

    fn release_claim(&mut self, session_id: &SessionId) {
        let key = session_id.as_str();
        let mut owners = match self.owners.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if owners.get(key) == Some(&self.conn_id) {
            owners.remove(key);
        }
        self.owned_sessions.remove(key);
    }
}

impl Drop for WsConnectionState {
    fn drop(&mut self) {
        {
            let mut owners = match self.owners.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            owners.retain(|_, owner| *owner != self.conn_id);
        }
        // The WebSocket principal is the connection ID; a disconnect must release
        // its pre-admission tombstone slot so closed connections cannot exhaust
        // the principal capacity.
        self.controls.clear_principal_tombstones(self.conn_id);
    }
}

/// Deterministic refusal for a gateway write or drain check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GatewayWriteRefusal {
    ManagedInstall,
    ManagedStateUnknown,
    Draining,
    ShuttingDown,
}

impl GatewayWriteRefusal {
    pub(crate) const fn status_code(self) -> StatusCode {
        match self {
            Self::ManagedInstall | Self::ManagedStateUnknown => StatusCode::CONFLICT,
            Self::Draining | Self::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    pub(crate) const fn message(self) -> &'static str {
        match self {
            Self::ManagedInstall => "installation is managed; write refused",
            Self::ManagedStateUnknown => "unable to verify managed lock state",
            Self::Draining => "runtime_draining",
            Self::ShuttingDown => "Gateway is shutting down",
        }
    }

    pub(crate) const fn ws_code(self) -> i64 {
        match self {
            Self::ManagedInstall | Self::ManagedStateUnknown => 4002,
            Self::Draining => 4001,
            Self::ShuttingDown => 4003,
        }
    }

    pub(crate) const fn ws_reason(self) -> &'static str {
        match self {
            Self::ManagedInstall | Self::ManagedStateUnknown => "managed_installation",
            Self::Draining => "runtime_draining",
            Self::ShuttingDown => "gateway_shutting_down",
        }
    }

    pub(crate) fn http_response(self) -> Response {
        error_response(self.status_code(), self.message())
    }
}

impl RuntimeState {
    /// The shared session notification ownership service.
    pub fn notifications(&self) -> &Arc<GatewayNotificationService> {
        &self.notifications
    }

    /// Resolve the profile home used by managed-installation checks.
    pub(crate) fn write_guard_home(&self) -> Option<PathBuf> {
        self.hermes_home.clone().or_else(|| {
            self.agent
                .hermes_home()
                .map(|home| home.root().to_path_buf())
        })
    }

    /// Refuse every write while the installation is managed, draining, or
    /// shutting down. One helper keeps HTTP and WebSocket refusal semantics
    /// identical.
    pub(crate) fn check_write_allowed(&self) -> Result<(), GatewayWriteRefusal> {
        if shutdown_requested(self.shutdown.as_ref()) {
            return Err(GatewayWriteRefusal::ShuttingDown);
        }
        if let Some(home) = self.write_guard_home() {
            match std::fs::symlink_metadata(home.join(".managed")) {
                Ok(_) => return Err(GatewayWriteRefusal::ManagedInstall),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => return Err(GatewayWriteRefusal::ManagedStateUnknown),
            }
        }
        if self.drain_requested() {
            return Err(GatewayWriteRefusal::Draining);
        }
        Ok(())
    }

    /// Apply the shared write guard to one WebSocket method. Drain mode keeps
    /// only `ping` available so probes cannot keep a stopping gateway busy;
    /// managed-install and shutdown locks apply to mutating methods.
    pub(crate) fn check_ws_write_allowed(&self, method: &str) -> Result<(), GatewayWriteRefusal> {
        if method != "ping" && self.drain_requested() {
            return Err(GatewayWriteRefusal::Draining);
        }
        if is_ws_mutating_method(method) {
            self.check_write_allowed()?;
        }
        Ok(())
    }

    fn whatsapp_app_secret(&self) -> Option<Zeroizing<String>> {
        self.whatsapp_app_secret.clone()
    }

    fn whatsapp_verify_token(&self) -> Option<Zeroizing<String>> {
        self.whatsapp_verify_token.clone()
    }

    fn msgraph_client_state(&self) -> Option<Zeroizing<String>> {
        self.msgraph_client_state.clone()
    }

    fn matrix_webhook_token(&self) -> Option<Zeroizing<String>> {
        self.matrix_webhook_token.clone()
    }

    fn mattermost_webhook_token(&self) -> Option<Zeroizing<String>> {
        self.mattermost_webhook_token.clone()
    }

    fn signal_webhook_token(&self) -> Option<Zeroizing<String>> {
        self.signal_webhook_token.clone()
    }

    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn secrets(&self) -> Option<&SecretScope> {
        Some(self.redaction_secrets.as_ref())
    }

    /// Whether a platform has live configuration in this runtime.
    ///
    /// This is the union of inbound webhook configuration and an active
    /// outbound transport, so an outbound-only setup still reports the
    /// platform as configured. Use [`Self::platform_inbound_configured`] when
    /// the question is specifically whether inbound events can be accepted.
    ///
    /// Only boolean presence is derived; no credential value leaves its
    /// owning field.
    pub(crate) fn platform_configured(
        &self,
        descriptor: &hermes_platforms::PlatformDescriptor,
    ) -> bool {
        self.platform_inbound_configured(descriptor)
            || descriptor.is_configured_by(|key| self.redaction_secrets.get(key).is_some())
            || self
                .platform_outbox
                .as_ref()
                .is_some_and(|outbox| outbox.has_transport(descriptor.slug))
    }

    /// Whether a supervised native platform loop is mounted for `slug`.
    pub(crate) fn native_loop_mounted(&self, slug: &str) -> bool {
        self.gateway_platforms
            .get(slug)
            .and_then(|entry| entry.get("transport"))
            .and_then(Value::as_str)
            == Some(crate::native_loops::NATIVE_LOOP_TRANSPORT)
    }

    /// Whether a platform can accept inbound webhook events in this runtime.
    ///
    /// An outbound transport alone (for example LINE with only
    /// `LINE_CHANNEL_ACCESS_TOKEN` and a placeholder channel secret) must not
    /// report inbound readiness.
    ///
    /// Only boolean presence is derived; no credential value leaves its
    /// owning field.
    pub(crate) fn platform_inbound_configured(
        &self,
        descriptor: &hermes_platforms::PlatformDescriptor,
    ) -> bool {
        let matches_key = |key: &str| {
            key == descriptor.slug
                || key
                    .rsplit_once(':')
                    .is_some_and(|(_, platform)| platform == descriptor.slug)
        };
        if self
            .configured_platforms
            .as_ref()
            .is_some_and(|configured| configured.iter().any(|key| matches_key(key)))
        {
            return true;
        }
        if self.gateway_platforms.iter().any(|(key, value)| {
            matches_key(key) && !value.is_null() && value.as_bool() != Some(false)
        }) {
            return true;
        }
        match descriptor.slug {
            "telegram" => self.telegram_health.is_some(),
            "discord" | "slack" | "webhook" => self.webhook_secret.is_some(),
            "whatsapp" => {
                self.whatsapp_app_secret.is_some() && self.whatsapp_verify_token.is_some()
            }
            "msgraph" => self.msgraph_client_state.is_some(),
            "matrix" => self.matrix_webhook_token.is_some(),
            "mattermost" => self.mattermost_webhook_token.is_some(),
            "signal" => self.signal_webhook_token.is_some(),
            "google_chat" => self.google_chat_webhook_token.is_some(),
            "line" => self.line_channel_secret.is_some(),
            "bluebubbles" => self.bluebubbles_webhook_token.is_some(),
            "ntfy" => self.ntfy_webhook_token.is_some(),
            "dingtalk" => self.dingtalk_webhook_token.is_some(),
            "feishu" => self.feishu_webhook_token.is_some(),
            "wecom" => self.wecom_webhook_token.is_some(),
            "weixin" => self.weixin_webhook_token.is_some(),
            "qq" => self.qq_webhook_token.is_some(),
            "sms" => self.sms_webhook_token.is_some(),
            "email" => self.email_webhook_token.is_some(),
            "irc" => self.irc_webhook_token.is_some(),
            "simplex" => self.simplex_webhook_token.is_some(),
            "home_assistant" => self.home_assistant_webhook_token.is_some(),
            _ => false,
        }
    }

    /// True when the profile home carries an active external drain marker.
    pub(crate) fn drain_requested(&self) -> bool {
        let home = self.hermes_home.clone().or_else(|| {
            self.agent
                .hermes_home()
                .map(|home| home.root().to_path_buf())
        });
        match home {
            Some(home) => crate::drain_control::drain_requested(&home),
            None => false,
        }
    }

    /// Refresh the live session watcher for one profile and return any change
    /// notice it produced.
    pub(crate) fn refresh_session_watch(
        &self,
        profile: &str,
    ) -> Option<crate::change_notice::ProfileSessionsChange> {
        let mut watch = self
            .session_watch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        watch.refresh_profile(profile, &self.store, crate::change_notice::MAX_TRACKED_ROWS)
    }

    /// Subscribe to live session-change notices.
    pub(crate) fn subscribe_session_changes(
        &self,
    ) -> broadcast::Receiver<crate::change_notice::ProfileSessionsChange> {
        self.session_changes.subscribe()
    }

    /// Broadcast one live session-change notice to every subscriber.
    ///
    /// A send with no live subscribers is a normal no-op.
    fn publish_session_change(&self, change: crate::change_notice::ProfileSessionsChange) {
        let _ = self.session_changes.send(change);
    }

    /// Build a dispatcher sharing this runtime's storage, semaphores, leases,
    /// and redaction scope.
    pub fn detached_dispatcher(&self) -> DetachedResultDispatcher {
        let agent = Arc::clone(&self.agent);
        DetachedResultDispatcher::new(
            Arc::clone(&self.store),
            Arc::clone(&self.storage_permits),
            Arc::clone(&self.controls),
            Arc::clone(&self.redaction_secrets),
        )
        .with_completion_consumption(move |session_id, process_id| {
            agent.is_completion_consumed(&SessionId(session_id.to_owned()), process_id)
        })
    }
}

fn normalize_secret(secret: Option<Zeroizing<String>>) -> Option<Zeroizing<String>> {
    secret.filter(|value| !value.trim().is_empty())
}

fn build_gateway_secret_scope(secrets: &[(&str, Option<&Zeroizing<String>>)]) -> SecretScope {
    let mut scope = SecretScope::in_memory();
    for (name, value) in secrets {
        if let Some(secret) = value {
            let _ = scope.set(name, secret.as_str());
        }
    }
    scope
}

/// Result of an agent turn, normalized for all gateway wire formats.
#[derive(Debug, Clone)]
pub(crate) struct TurnOutput {
    pub(crate) content: String,
    pub(crate) usage: TokenUsage,
}

/// Summary returned by `GatewayAgent::compact_session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactSummary {
    /// Whether the transcript was actually compacted.
    pub compressed: bool,
    /// Message count before compaction.
    pub before_messages: usize,
    /// Message count after compaction.
    pub after_messages: usize,
}

/// One re-run exchange returned by `GatewayAgent::retry_last_turn`.
#[derive(Debug, Clone)]
pub(crate) struct RetryTurn {
    /// Prompt text of the taken-back exchange, which ran again.
    #[allow(dead_code)]
    pub(crate) prompt: String,
    /// Transcript rows the takeback removed before the re-run.
    pub(crate) removed_rows: usize,
    /// The fresh turn's answer.
    pub(crate) output: TurnOutput,
}

#[async_trait]
pub(crate) trait GatewayAgent: Send + Sync {
    async fn execute_turn(
        &self,
        session_id: &SessionId,
        prompt: &str,
        events: Option<EventSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutput>;

    /// Execute one turn with gateway-supplied presentation and durable identity.
    ///
    /// Backends that do not carry a turn context keep the ordinary turn
    /// behavior.
    async fn execute_turn_with_context(
        &self,
        session_id: &SessionId,
        prompt: &str,
        events: Option<EventSender>,
        cancel: watch::Receiver<bool>,
        _execution_context: hermes_agent::TurnExecutionContext,
    ) -> HermesResult<TurnOutput> {
        self.execute_turn(session_id, prompt, events, cancel).await
    }

    fn fork_session(
        &self,
        store: &StateStore,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        let forked = store.fork_session(source_id, title)?;
        self.transfer_preapproved(source_id, &forked.id);
        Ok(forked)
    }

    /// Delete a session's projection archives and evict backend-owned state.
    /// Backends without a home only use the shared store.
    fn delete_session(&self, store: &StateStore, session_id: &SessionId) -> HermesResult<bool> {
        if let Some(home) = self.hermes_home() {
            hermes_storage::saved_results::delete_session_projection_archives(home, session_id)?;
        }
        store.delete_session(session_id)
    }

    /// Carry preapproved-only state to a forked session when supported.
    fn transfer_preapproved(&self, _from: &SessionId, _to: &SessionId) {}

    /// Ensure a transport-generated session exists with its real system prompt.
    async fn create_session(&self, _session_id: &SessionId, _platform: &str) -> HermesResult<()> {
        Ok(())
    }

    /// Whether [`Self::create_session_sync`] performs blocking storage work and
    /// should be dispatched onto Tokio's blocking pool by the gateway server.
    fn uses_blocking_create_session(&self) -> bool {
        false
    }

    /// Synchronous counterpart to [`Self::create_session`] for blocking backends.
    fn create_session_sync(&self, _session_id: &SessionId, _platform: &str) -> HermesResult<()> {
        Ok(())
    }

    /// Delete a persisted session from synchronous cleanup paths.
    fn delete_session_sync(&self, _session_id: &SessionId) -> HermesResult<bool> {
        Ok(false)
    }

    /// Stop delegation admission and interrupt children for one parent session.
    fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
        Ok(0)
    }

    /// Queue a mid-turn steering instruction for an active session.
    fn steer(&self, _session_id: &SessionId, _text: &str) -> HermesResult<()> {
        Ok(())
    }

    /// Queue a mid-turn steering instruction with the client send identity the
    /// gateway acknowledged.
    ///
    /// Backends without send-aware steering keep the ordinary behavior.
    fn steer_with_send_id(
        &self,
        session_id: &SessionId,
        text: &str,
        _send_id: &str,
    ) -> HermesResult<()> {
        self.steer(session_id, text)
    }

    /// Resolve a parked approval prompt handled directly by the agent backend.
    fn respond_approval(&self, _approval_id: &str, _choice: ApprovalChoice) -> bool {
        false
    }

    /// Pin the audience for approvals raised by this session's next turn.
    fn set_approval_audience(&self, _session_id: &SessionId, _audience: ApprovalAudience) {}

    /// Drop any pinned audience so a later surface cannot inherit it.
    fn clear_approval_audience(&self, _session_id: &SessionId) {}

    /// Whether the active profile currently bypasses interactive approvals.
    fn approval_bypass_live(&self) -> bool {
        false
    }

    /// Enable preapproved-only behavior when supported by this backend.
    fn enable_preapproved(
        &self,
        _session_id: &SessionId,
        _bypass_live: bool,
    ) -> Option<PreapprovedEnableOutcome> {
        None
    }

    /// Disable preapproved-only behavior and return its report when supported.
    fn disable_preapproved(&self, _session_id: &SessionId) -> Option<SkippedReport> {
        None
    }

    /// Whether preapproved-only behavior is active for this session.
    fn is_preapproved_active(&self, _session_id: &SessionId) -> bool {
        false
    }

    /// Whether [`GatewayAgent::execute_turn`] forwards live agent events itself.
    fn streams_events(&self) -> bool {
        false
    }

    /// Return the active model identifier advertised by `GET /v1/models`.
    fn current_model(&self) -> String {
        "hermes".to_owned()
    }

    /// Switch the active model identifier used for subsequent turns on this backend.
    fn set_model(&self, _model: &str) -> HermesResult<()> {
        Err(HermesError::Validation(
            "model switching is not supported by this backend".to_owned(),
        ))
    }

    /// Return whether read-only plan mode is configured on this backend.
    fn plan_mode_configured(&self) -> bool {
        false
    }

    /// Return whether read-only plan mode is currently enabled on this backend.
    fn plan_mode_enabled(&self) -> bool {
        false
    }

    /// Enable or disable read-only plan mode for subsequent turns on this backend.
    ///
    /// Because plan mode is shared across sessions on the backend, callers must
    /// ensure no turn is active if mid-turn toggles are disallowed.
    fn set_plan_mode_enabled(&self, _enabled: bool) -> HermesResult<()> {
        Err(HermesError::Validation(
            "mode switching is not supported by this backend".to_owned(),
        ))
    }

    /// Return sorted `(toolset, sorted tool names)` entries exposed by `GET /v1/toolsets`.
    fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
        Vec::new()
    }

    /// Access the live registry for backends that support management views.
    fn skill_manager(&self) -> Option<Arc<hermes_skills::SkillManager>> {
        None
    }

    /// Return sorted `(name, description, category)` skill entries exposed by `GET /v1/skills`.
    ///
    /// Implementations must omit filesystem paths and skill bodies.
    fn skills_catalog(&self) -> HermesResult<Vec<(String, String, Option<String>)>> {
        Ok(Vec::new())
    }

    /// Borrow the active typed configuration when this backend exposes one.
    fn hermes_config(&self) -> Option<&HermesConfig> {
        None
    }

    /// Return enabled tool definitions without executing any tool.
    fn tool_definitions(&self) -> Vec<(String, String, Value)> {
        Vec::new()
    }

    /// Invalidate cached skills and return the rediscovered catalog size.
    fn reload_skills(&self) -> HermesResult<usize> {
        Err(HermesError::Validation(
            "skill reload is not supported by this backend".to_owned(),
        ))
    }

    /// Return non-sensitive managed-process lifecycle snapshots.
    fn process_status_snapshots(&self) -> Vec<Value> {
        Vec::new()
    }

    /// Return the live delegation registry snapshot when supported.
    fn delegation_status_snapshot(&self) -> Option<Value> {
        None
    }

    /// Compact one session's transcript on demand.
    async fn compact_session(
        &self,
        _session_id: &SessionId,
        _cancel: watch::Receiver<bool>,
    ) -> HermesResult<CompactSummary> {
        Err(HermesError::Validation(
            "session compaction is not supported by this backend".to_owned(),
        ))
    }

    /// Take back the session's last user exchange and run its prompt again.
    ///
    /// The takeback and the fresh turn run in one call, so a caller holding
    /// the session's action guards observes a single serialized exchange.
    /// `cancel` cooperatively cancels the replacement turn; a re-run that
    /// fails, is cancelled, or is dropped restores the taken-back exchange.
    /// `None` means the session has no retryable user exchange.
    async fn retry_last_turn(
        &self,
        _session_id: &SessionId,
        _cancel: watch::Receiver<bool>,
    ) -> HermesResult<Option<RetryTurn>> {
        Err(HermesError::Validation(
            "session retry is not supported by this backend".to_owned(),
        ))
    }

    /// Roll back the workspace to the latest checkpoint for `session_id`, returning its turn number.
    async fn rollback_latest_checkpoint(
        &self,
        _session_id: &SessionId,
    ) -> HermesResult<Option<u64>> {
        Err(HermesError::Validation(
            "checkpoint rollback is not supported by this backend".to_owned(),
        ))
    }

    /// List session checkpoints, or `None` when the backend does not checkpoint.
    async fn list_checkpoints(
        &self,
        _session_id: &SessionId,
    ) -> HermesResult<Option<Vec<CheckpointInfo>>> {
        Ok(None)
    }

    /// Return a bounded checkpoint diff without mutating the workspace.
    async fn checkpoint_diff(
        &self,
        _session_id: &SessionId,
        _checkpoint_id: &str,
    ) -> HermesResult<CheckpointDiff> {
        Err(HermesError::Validation(
            "checkpoint diffs are not supported by this backend".to_owned(),
        ))
    }

    /// Return cumulative changes since the session's earliest checkpoint.
    async fn checkpoint_session_diff(
        &self,
        _session_id: &SessionId,
    ) -> HermesResult<Option<CheckpointDiff>> {
        Err(HermesError::Validation(
            "checkpoint diffs are not supported by this backend".to_owned(),
        ))
    }

    /// Restore one checkpoint through the backend's rollback guard.
    async fn rollback_checkpoint_by_id(
        &self,
        _session_id: &SessionId,
        _checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        Err(HermesError::Validation(
            "checkpoint rollback is not supported by this backend".to_owned(),
        ))
    }

    /// Kill one process only if the session owns it.
    fn kill_session_process(
        &self,
        _session_id: &SessionId,
        _process_id: &str,
    ) -> HermesResult<bool> {
        Ok(false)
    }

    /// Kill all processes owned by one session.
    fn stop_session_processes(&self, _session_id: &SessionId) -> HermesResult<usize> {
        Ok(0)
    }

    /// Return whether a session-scoped process completion has been consumed.
    fn is_completion_consumed(&self, _session_id: &SessionId, _process_id: &str) -> bool {
        false
    }

    /// Cancel one child after verifying its direct-parent lineage.
    fn cancel_delegated_child(
        &self,
        _parent_session_id: &SessionId,
        _child_session_id: &str,
    ) -> HermesResult<bool> {
        Ok(false)
    }

    /// Return the authoritative workspace root this backend executes tools in.
    ///
    /// The dashboard files API confines every read and write under this root.
    /// Backends that cannot name one keep the default `None`, which makes the
    /// files API fail closed.
    fn workspace_root(&self) -> Option<&std::path::Path> {
        None
    }

    /// Return the authoritative profile-scoped [`HermesHome`] for this backend.
    ///
    /// The dashboard files API and the outbound media guard derive credential
    /// exclusions from this home and its sibling profiles.
    fn hermes_home(&self) -> Option<&HermesHome> {
        None
    }

    /// Return the profile-scoped [`SecretScope`] this backend redacts with.
    ///
    /// Gateways scan outbound file reads against both this scope and their own
    /// platform credential scope. Backends that do not own a profile store keep
    /// the default `None`, so the gateway scope remains authoritative.
    fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
        None
    }
}

struct PromptSubmitChunkedBackend {
    chunks: Vec<String>,
}

#[async_trait]
impl GatewayAgent for PromptSubmitChunkedBackend {
    async fn execute_turn(
        &self,
        _session_id: &SessionId,
        _prompt: &str,
        events: Option<EventSender>,
        _cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutput> {
        if let Some(events) = events {
            for delta in &self.chunks {
                events
                    .send(AgentEvent::TextDelta {
                        delta: delta.clone(),
                    })
                    .await
                    .map_err(|_| {
                        HermesError::Cancelled("scripted stream receiver closed".to_owned())
                    })?;
            }
        }
        Ok(TurnOutput {
            content: self.chunks.concat(),
            usage: TokenUsage::default(),
        })
    }

    fn streams_events(&self) -> bool {
        true
    }
}

#[async_trait]
impl GatewayAgent for AIAgent {
    fn workspace_root(&self) -> Option<&std::path::Path> {
        Some(self.agent_config().workspace_root.as_path())
    }

    fn hermes_home(&self) -> Option<&HermesHome> {
        Some(&self.agent_config().home)
    }

    fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
        Some(self.secrets())
    }

    fn set_approval_audience(&self, session_id: &SessionId, audience: ApprovalAudience) {
        AIAgent::set_approval_audience(self, session_id.clone(), audience);
    }

    fn clear_approval_audience(&self, session_id: &SessionId) {
        AIAgent::clear_approval_audience(self, session_id);
    }

    fn approval_bypass_live(&self) -> bool {
        self.config().approval.mode == ApprovalMode::Yolo
    }

    fn enable_preapproved(
        &self,
        session_id: &SessionId,
        bypass_live: bool,
    ) -> Option<PreapprovedEnableOutcome> {
        Some(AIAgent::enable_preapproved(self, session_id, bypass_live))
    }

    fn disable_preapproved(&self, session_id: &SessionId) -> Option<SkippedReport> {
        AIAgent::disable_preapproved(self, session_id)
    }

    fn is_preapproved_active(&self, session_id: &SessionId) -> bool {
        AIAgent::is_preapproved_active(self, session_id)
    }

    fn fork_session(
        &self,
        _store: &StateStore,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        let forked = AIAgent::fork_session(self, source_id, title)?;
        AIAgent::transfer_preapproved(self, source_id, &forked.id);
        Ok(forked)
    }

    fn delete_session(&self, _store: &StateStore, session_id: &SessionId) -> HermesResult<bool> {
        AIAgent::delete_session(self, session_id)
    }

    async fn execute_turn(
        &self,
        session_id: &SessionId,
        prompt: &str,
        events: Option<EventSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutput> {
        self.execute_turn_with_context(
            session_id,
            prompt,
            events,
            cancel,
            hermes_agent::TurnExecutionContext::default(),
        )
        .await
    }

    async fn execute_turn_with_context(
        &self,
        session_id: &SessionId,
        prompt: &str,
        events: Option<EventSender>,
        cancel: watch::Receiver<bool>,
        execution_context: hermes_agent::TurnExecutionContext,
    ) -> HermesResult<TurnOutput> {
        let output = if let Some(events) = events {
            let mut receiver = self.subscribe_session(session_id.clone());
            let (done_tx, mut done_rx) = watch::channel(false);
            let mut forward_cancel = cancel.clone();
            let forwarder = tokio::spawn(async move {
                loop {
                    if shutdown_requested(Some(&forward_cancel)) {
                        break;
                    }
                    tokio::select! {
                        () = wait_for_shutdown(&mut forward_cancel) => break,
                        () = wait_for_shutdown(&mut done_rx) => {
                            while let Ok(event) = receiver.try_recv() {
                                if !forward_agent_event(
                                    &events,
                                    event,
                                    &mut forward_cancel,
                                    &mut done_rx,
                                )
                                .await
                                {
                                    break;
                                }
                            }
                            break;
                        }
                        event = receiver.recv() => {
                            match event {
                                Some(event) => {
                                    if !forward_agent_event(
                                        &events,
                                        event,
                                        &mut forward_cancel,
                                        &mut done_rx,
                                    )
                                    .await
                                    {
                                        break;
                                    }
                                }
                                None => break,
                            }
                        }
                    }
                }
            });
            let result = self
                .run_turn_with_execution_context(session_id, prompt, cancel, execution_context)
                .await;
            let _ = done_tx.send(true);
            if let Err(error) = forwarder.await {
                tracing::warn!(%error, "gateway event forwarder task failed");
            }
            result
        } else {
            self.run_turn_with_execution_context(session_id, prompt, cancel, execution_context)
                .await
        };
        // The audience pin is per turn: never let it leak into a later turn
        // that did not re-pin one, including on failure.
        AIAgent::clear_approval_audience(self, session_id);
        let output = output?;
        Ok(TurnOutput {
            content: output.final_response,
            usage: output.usage,
        })
    }

    async fn create_session(&self, session_id: &SessionId, platform: &str) -> HermesResult<()> {
        let agent = self.clone();
        let session_id = session_id.clone();
        let platform = platform.to_owned();
        tokio::task::spawn_blocking(move || {
            AIAgent::ensure_session(&agent, &session_id, &platform).map(|_| ())
        })
        .await
        .map_err(|error| {
            HermesError::Io(std::io::Error::other(format!(
                "agent session creation task failed: {error}"
            )))
        })?
    }

    fn uses_blocking_create_session(&self) -> bool {
        true
    }

    fn create_session_sync(&self, session_id: &SessionId, platform: &str) -> HermesResult<()> {
        AIAgent::ensure_session(self, session_id, platform).map(|_| ())
    }

    fn delete_session_sync(&self, session_id: &SessionId) -> HermesResult<bool> {
        AIAgent::delete_session(self, session_id)
    }

    fn stop_session(&self, session_id: &SessionId, reason: &str) -> HermesResult<usize> {
        AIAgent::stop_session(self, session_id, reason).map(|report| report.interrupted_children)
    }

    fn steer(&self, session_id: &SessionId, text: &str) -> HermesResult<()> {
        self.try_steer_session(session_id, text)
    }

    fn is_completion_consumed(&self, session_id: &SessionId, process_id: &str) -> bool {
        AIAgent::is_completion_consumed(self, session_id, process_id)
    }

    fn steer_with_send_id(
        &self,
        session_id: &SessionId,
        text: &str,
        send_id: &str,
    ) -> HermesResult<()> {
        self.try_steer_session_with_send_id(session_id, text, Some(send_id.to_owned()))
    }

    fn streams_events(&self) -> bool {
        true
    }

    fn current_model(&self) -> String {
        AIAgent::current_model(self)
    }

    fn set_model(&self, model: &str) -> HermesResult<()> {
        AIAgent::set_model(self, model)
    }

    fn plan_mode_configured(&self) -> bool {
        self.plan_mode().is_some()
    }

    fn plan_mode_enabled(&self) -> bool {
        AIAgent::plan_mode_enabled(self)
    }

    fn set_plan_mode_enabled(&self, enabled: bool) -> HermesResult<()> {
        AIAgent::set_plan_mode_enabled(self, enabled)
    }

    fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
        AIAgent::toolset_catalog(self)
    }

    fn skill_manager(&self) -> Option<Arc<hermes_skills::SkillManager>> {
        Some(AIAgent::skill_manager(self))
    }

    fn skills_catalog(&self) -> HermesResult<Vec<(String, String, Option<String>)>> {
        AIAgent::skills_catalog(self)
    }

    fn hermes_config(&self) -> Option<&HermesConfig> {
        Some(AIAgent::config(self))
    }

    fn tool_definitions(&self) -> Vec<(String, String, Value)> {
        AIAgent::tool_definition_summaries(self)
    }

    fn reload_skills(&self) -> HermesResult<usize> {
        AIAgent::reload_skills(self)
    }

    fn process_status_snapshots(&self) -> Vec<Value> {
        AIAgent::process_status_snapshots(self)
    }

    fn delegation_status_snapshot(&self) -> Option<Value> {
        Some(AIAgent::delegation_status_snapshot(self))
    }

    async fn compact_session(
        &self,
        session_id: &SessionId,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<CompactSummary> {
        let outcome = AIAgent::compact_session(self, session_id, cancel).await?;
        Ok(CompactSummary {
            compressed: outcome.compressed,
            before_messages: outcome.before_messages,
            after_messages: outcome.after_messages,
        })
    }

    async fn retry_last_turn(
        &self,
        session_id: &SessionId,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<Option<RetryTurn>> {
        let Some(takeback) = AIAgent::take_back_last_user_turn(self, session_id)? else {
            return Ok(None);
        };
        // The removed exchange may hold the result an "unchanged" stub points at.
        crate::read_tracking::reset_read_tracking(self.state_store(), session_id.as_str());
        // The re-run is failure-, cancellation-, and abort-atomic: from the
        // takeback until the fresh turn succeeds, this guard restores the
        // exact removed exchange and rolls the retry's tombstones back, so a
        // re-run that errors, is cancelled through `cancel`, or is dropped
        // mid-turn never destroys the prior exchange.
        let mut retry_guard = RetryTakebackGuard::arm(self, session_id, takeback);
        // The takeback and the re-run share this call, so the session's
        // action guards serialize the whole exchange.
        let output = self
            .execute_turn(session_id, retry_guard.prompt(), None, cancel)
            .await?;
        retry_guard.disarm();
        Ok(Some(RetryTurn {
            prompt: retry_guard.prompt().to_owned(),
            removed_rows: retry_guard.removed_rows(),
            output,
        }))
    }

    async fn list_checkpoints(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<Vec<CheckpointInfo>>> {
        AIAgent::list_checkpoints(self, session_id).await
    }

    async fn checkpoint_diff(
        &self,
        session_id: &SessionId,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointDiff> {
        AIAgent::checkpoint_diff(self, session_id, checkpoint_id).await
    }

    async fn checkpoint_session_diff(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<CheckpointDiff>> {
        AIAgent::checkpoint_session_diff(self, session_id).await
    }

    async fn rollback_checkpoint_by_id(
        &self,
        session_id: &SessionId,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        AIAgent::rollback_checkpoint_by_id(self, session_id, checkpoint_id).await
    }

    fn kill_session_process(&self, session_id: &SessionId, process_id: &str) -> HermesResult<bool> {
        AIAgent::kill_session_process(self, session_id, process_id)
    }

    fn stop_session_processes(&self, session_id: &SessionId) -> HermesResult<usize> {
        AIAgent::stop_session_processes(self, session_id)
    }

    fn cancel_delegated_child(
        &self,
        parent_session_id: &SessionId,
        child_session_id: &str,
    ) -> HermesResult<bool> {
        AIAgent::cancel_delegated_child(self, parent_session_id, child_session_id)
    }

    async fn rollback_latest_checkpoint(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<u64>> {
        let Some(checkpoints) = self.checkpoints() else {
            return Err(HermesError::Validation(
                "checkpoints are not configured for this workspace".to_owned(),
            ));
        };
        let latest = checkpoints
            .list(&self.agent_config().workspace_root, session_id.as_str())
            .await?
            .into_iter()
            .max_by(|left, right| {
                left.turn
                    .cmp(&right.turn)
                    .then_with(|| left.created_at_epoch_secs.cmp(&right.created_at_epoch_secs))
                    .then_with(|| left.id.cmp(&right.id))
            });
        let Some(latest) = latest else {
            return Ok(None);
        };
        let restored = self.rollback_checkpoint(session_id, &latest.id).await?;
        Ok(Some(restored.turn))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ControlAction {
    Stop,
    Discard,
    Approve(ApprovalChoice),
    ApproveAll(ApprovalChoice),
    Approvals(String),
    Pair(String),
    None,
}

fn control_approval_choice(raw: Option<&str>) -> Option<ApprovalChoice> {
    match raw {
        None | Some("once" | "1") => Some(ApprovalChoice::ApproveOnce),
        Some("deny" | "no" | "reject") => Some(ApprovalChoice::Deny),
        Some("session") => Some(ApprovalChoice::ApproveSession),
        Some("always") => Some(ApprovalChoice::ApproveAlways),
        Some(_) => None,
    }
}

/// Short, user-facing label for the tier a decision actually settled at.
pub(crate) fn approval_choice_label(choice: ApprovalChoice) -> &'static str {
    match choice {
        ApprovalChoice::ApproveOnce => "approved once",
        ApprovalChoice::ApproveSession => "approved for this session",
        ApprovalChoice::ApproveAlways => "approved permanently",
        ApprovalChoice::Deny => "denied",
    }
}

/// Summarize the effective tiers of a batch settlement.
///
/// A `/approve all always` batch can downgrade individual prompts that withheld
/// `Always`; this names what each one actually received instead of implying
/// every request was approved permanently.
pub(crate) fn summarize_approval_choices(choices: &[ApprovalChoice]) -> String {
    let mut once = 0_usize;
    let mut session = 0_usize;
    let mut always = 0_usize;
    let mut denied = 0_usize;
    for choice in choices {
        match choice {
            ApprovalChoice::ApproveOnce => once += 1,
            ApprovalChoice::ApproveSession => session += 1,
            ApprovalChoice::ApproveAlways => always += 1,
            ApprovalChoice::Deny => denied += 1,
        }
    }
    let mut parts = Vec::new();
    if always > 0 {
        parts.push(format!("{always} permanently"));
    }
    if session > 0 {
        parts.push(format!("{session} for this session"));
    }
    if once > 0 {
        parts.push(format!("{once} once"));
    }
    if denied > 0 {
        parts.push(format!("{denied} denied"));
    }
    if parts.is_empty() {
        "no decisions".to_owned()
    } else {
        parts.join(", ")
    }
}

pub(crate) fn control_action(input: &str) -> ControlAction {
    let trimmed = input.trim();
    let mut words = trimmed.split_whitespace();
    let Some(command) = words.next() else {
        return ControlAction::None;
    };
    match command.to_ascii_lowercase().as_str() {
        "/stop" | "/cancel" => ControlAction::Stop,
        "/approve" => {
            let first = words.next().map(str::to_ascii_lowercase);
            let second = words.next().map(str::to_ascii_lowercase);
            let third = words.next();
            if first.as_deref() == Some("all") && third.is_none() {
                return control_approval_choice(second.as_deref())
                    .map_or(ControlAction::None, ControlAction::ApproveAll);
            }
            if second.is_some() || third.is_some() {
                return ControlAction::None;
            }
            control_approval_choice(first.as_deref())
                .map_or(ControlAction::None, ControlAction::Approve)
        }
        "/deny" | "/reject" => ControlAction::Approve(ApprovalChoice::Deny),
        "/discard" if words.next().is_none() => ControlAction::Discard,
        "/approvals" => ControlAction::Approvals(words.collect::<Vec<_>>().join(" ")),
        "/pair" => words.next().map_or(ControlAction::None, |code| {
            ControlAction::Pair(code.to_owned())
        }),
        _ => ControlAction::None,
    }
}

const APPROVALS_USAGE: &str =
    "Usage: /approvals preapproved | off | disable | ask | safe | smart | yolo";

fn approvals_actor_allowed(
    config_path: Option<&std::path::Path>,
    platform: &str,
    sender_id: &str,
    statically_allowed: bool,
    chat_type: Option<&str>,
    chat_id: Option<&str>,
) -> bool {
    crate::slash_access::is_private_chat(platform, chat_type, chat_id, false)
        && crate::slash_access::is_private_owner_sender(
            config_path,
            platform,
            sender_id,
            statically_allowed,
        )
}

pub(crate) fn approvals_command_reply(
    agent: &dyn GatewayAgent,
    session_id: &SessionId,
    argument: &str,
) -> (bool, String) {
    let normalized = argument.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "preapproved" => {
            let Some(outcome) = agent.enable_preapproved(session_id, agent.approval_bypass_live())
            else {
                return (
                    false,
                    "This chat cannot enable preapproved-only actions. No settings were changed."
                        .to_owned(),
                );
            };
            if outcome.refused {
                return (
                    false,
                    "Preapproved-only was not enabled because the current profile uses YOLO approvals. Choose a non-bypass profile first; no configuration was changed."
                        .to_owned(),
                );
            }
            if outcome.changed {
                (
                    true,
                    "Preapproved-only enabled for this chat. Existing explicit approvals remain allowed; new approval requests will be skipped. No configuration was changed."
                        .to_owned(),
                )
            } else if agent.is_preapproved_active(session_id) {
                (
                    true,
                    "Preapproved-only is already active for this chat. No configuration was changed."
                        .to_owned(),
                )
            } else {
                (
                    false,
                    "Preapproved-only could not be enabled for this chat. No settings were changed."
                        .to_owned(),
                )
            }
        }
        "off" | "disable" | "ask" | "safe" | "smart" | "yolo" => {
            let was_active = agent.is_preapproved_active(session_id);
            let report = agent.disable_preapproved(session_id);
            let mut message = if was_active {
                "Preapproved-only disabled for this chat.".to_owned()
            } else {
                "Preapproved-only was not active for this chat.".to_owned()
            };
            if matches!(normalized.as_str(), "ask" | "safe" | "smart" | "yolo") {
                message.push_str(" The requested profile mode was not applied.");
            }
            message.push_str(" The profile approval mode and config.yaml were not changed.");
            if let Some(report) = report.filter(|report| report.total > 0) {
                message.push_str("\n\n");
                message.push_str(&PreapprovedRegistry::format_human_report(&report));
            }
            (true, message)
        }
        _ => (false, APPROVALS_USAGE.to_owned()),
    }
}

/// Bounded FIFO of one principal's pre-admission cancellation tombstones.
#[derive(Default)]
struct PrincipalTombstones {
    order: VecDeque<String>,
    entries: HashSet<String>,
}

/// Per-principal bounded FIFO registry of pre-admission cancellations.
///
/// Every principal owns an isolated queue capped at
/// [`MAX_CANCEL_TOMBSTONES_PER_PRINCIPAL`] tombstones that evicts only that
/// principal's oldest entry, so flooding one queue can never evict another
/// principal's pending tombstones. The outer map is capped at
/// [`MAX_CANCEL_TOMBSTONE_PRINCIPALS`] distinct principals and fails closed
/// instead of evicting any existing principal.
#[derive(Default)]
struct CancelTombstones {
    principals: HashMap<u64, PrincipalTombstones>,
}

impl CancelTombstones {
    fn record(&mut self, principal_id: u64, input_id: &str) -> HermesResult<()> {
        if !self.principals.contains_key(&principal_id)
            && self.principals.len() >= MAX_CANCEL_TOMBSTONE_PRINCIPALS
        {
            return Err(HermesError::Security(
                "cancel tombstone capacity reached".to_owned(),
            ));
        }
        let queue = self.principals.entry(principal_id).or_default();
        if !queue.entries.insert(input_id.to_owned()) {
            return Ok(());
        }
        queue.order.push_back(input_id.to_owned());
        while queue.entries.len() > MAX_CANCEL_TOMBSTONES_PER_PRINCIPAL {
            let Some(oldest) = queue.order.pop_front() else {
                break;
            };
            queue.entries.remove(&oldest);
        }
        Ok(())
    }

    fn consume(&mut self, principal_id: u64, input_id: &str) -> bool {
        let Some(queue) = self.principals.get_mut(&principal_id) else {
            return false;
        };
        if !queue.entries.remove(input_id) {
            return false;
        }
        if let Some(index) = queue.order.iter().position(|entry| entry == input_id) {
            queue.order.remove(index);
        }
        if queue.entries.is_empty() {
            self.principals.remove(&principal_id);
        }
        true
    }

    fn clear_principal(&mut self, principal_id: u64) {
        self.principals.remove(&principal_id);
    }

    #[cfg(test)]
    fn principal_count(&self) -> usize {
        self.principals.len()
    }

    #[cfg(test)]
    fn len(&self, principal_id: u64) -> usize {
        self.principals
            .get(&principal_id)
            .map_or(0, |queue| queue.entries.len())
    }

    #[cfg(test)]
    fn contains(&self, principal_id: u64, input_id: &str) -> bool {
        self.principals
            .get(&principal_id)
            .is_some_and(|queue| queue.entries.contains(input_id))
    }
}

/// Result of attempting to admit an upstream turn carrying an `input_id`.
pub(crate) enum InputAdmission {
    Admitted((watch::Receiver<bool>, ActiveTurn)),
    PreCancelled,
}

/// Result of cancelling an upstream turn by `input_id`.
#[derive(Debug)]
pub(crate) enum InputCancelOutcome {
    InFlight(u64),
    Returned(u64),
    PreAdmission,
}

/// Forget a session's lost-turn book once nothing can still use it.
///
/// A book stays while any admission is still unknown (the queue pauses behind
/// it until a `/discard` or a recovery pass settles it) or a drain still owns
/// the running admission (a worker that is lost later must find its book).
/// Only a fully settled, drained, and idle book is removed.
fn prune_finished_lost_turn_book(
    lost: &mut HashMap<SessionId, LostTurnRecovery>,
    session_id: &SessionId,
) {
    if lost.get(session_id).is_some_and(|recovery| {
        !recovery.unknown_admission_current()
            && !recovery.running_admission_current()
            && recovery.queued_texts().is_empty()
    }) {
        lost.remove(session_id);
    }
}

/// Shared per-session active-turn cancellation and steering registry.
#[derive(Default)]
pub struct TurnControls {
    active: Mutex<HashMap<SessionId, ActiveTurnSlot>>,
    shutting_down: AtomicBool,
    next_generation: AtomicU64,
    steering: Mutex<SteeringBook>,
    /// Per-session lost-turn recovery book. A worker that exits without
    /// settling its turn leaves the session's admission unknown, and the
    /// messages that arrive behind it queue there until a `/discard` or a
    /// recovery pass settles it.
    lost_turns: Mutex<HashMap<SessionId, LostTurnRecovery>>,
    /// Durable store behind the lost-turn admission queue, when one is
    /// attached. Admissions queued behind a lost turn are persisted here
    /// before their webhook is acknowledged, and a boot recovery pass
    /// rehydrates them, so a restart never loses the queue while webhook
    /// dedupe blocks redelivery.
    lost_turn_store: Option<Arc<StateStore>>,
    cancel_tombstones: Mutex<CancelTombstones>,
    /// Optional compression hold gate: when present, every admitted fresh
    /// turn waits behind the session's in-flight context compression before
    /// it loads its transcript. Unset by default so turn admission is
    /// unchanged for callers that do not arm it.
    compression_hold: Option<Arc<crate::compression_lock::CompressionHoldGate>>,
}

/// Maximum sessions the lost-turn book may track at once.
const MAX_LOST_TURN_SESSIONS: usize = 256;

/// Maximum messages one session may hold queued behind a lost turn.
const MAX_LOST_TURN_QUEUED: usize = 64;

/// One admitted steering instruction waiting for a turn to take it.
#[derive(Debug, Clone)]
struct QueuedSteer {
    ticket: u64,
    /// Opaque client send identity acknowledged for this instruction.
    send_id: String,
    text: String,
    /// Generation of the turn that may drain this instruction, when the
    /// admission was bound to the turn its caller observed. A turn of any
    /// other generation discards the instruction instead of draining it, so
    /// a replacement turn can never inject a steer decided against the turn
    /// it rotated away from. `None` admits the instruction to whatever turn
    /// drains the session's queue next.
    expected_generation: Option<u64>,
}

/// Per-session steering queues plus the admission evidence of every ticket.
#[derive(Default)]
struct SteeringBook {
    queues: HashMap<SessionId, VecDeque<QueuedSteer>>,
    ledgers: HashMap<SessionId, SteerEvidenceLedger>,
    /// Reconciled state of the most recently finished turn, kept for the
    /// interrupted-turn settlement so a lost acknowledgement can be matched.
    last_evidence: HashMap<SessionId, BTreeMap<u64, SteerEvidence>>,
    /// Tickets already settled by a withdrawal, keyed with the session that
    /// owned them. A repeated withdrawal of the same suggestion card is
    /// accepted instead of reported as unknown, while the same ticket number
    /// in another session stays unknown.
    withdrawn: BTreeSet<(String, u64)>,
    next_ticket: u64,
}

impl SteeringBook {
    fn next_ticket(&mut self) -> HermesResult<u64> {
        self.next_ticket = self.next_ticket.checked_add(1).ok_or_else(|| {
            HermesError::Storage("steering admission counter exhausted".to_owned())
        })?;
        Ok(self.next_ticket)
    }

    fn ledger(&mut self, session_id: &SessionId) -> &mut SteerEvidenceLedger {
        self.ledgers.entry(session_id.clone()).or_default()
    }

    /// Validate one steering instruction and append it to the session's
    /// queue, bound to the generation that may drain it.
    ///
    /// Validation and the per-session/registry caps are enforced before a
    /// ticket exists, so a refused instruction can never be settled later.
    /// `expected_generation` binds the instruction to one turn: a drain by
    /// any other generation discards it instead of running it.
    fn admit_instruction(
        &mut self,
        session_id: &SessionId,
        text: &str,
        expected_generation: Option<u64>,
        send_id: Option<String>,
    ) -> HermesResult<(u64, String)> {
        if text.trim().is_empty() {
            return Err(HermesError::Validation(
                "steering instruction must not be empty".to_owned(),
            ));
        }
        if text.len() > MAX_STEERING_BYTES {
            return Err(HermesError::Validation(format!(
                "steering instruction exceeds maximum length of {MAX_STEERING_BYTES} bytes"
            )));
        }
        self.prune();
        if !self.queues.contains_key(session_id) && self.queues.len() >= MAX_STEERING_SESSIONS {
            return Err(HermesError::Validation(
                "too many sessions with queued steering instructions".to_owned(),
            ));
        }
        let ticket = self.next_ticket()?;
        if !self.ledger(session_id).admit(ticket) {
            return Err(HermesError::Validation(
                "turn has too many tracked steering instructions".to_owned(),
            ));
        }
        let queued = self.queues.get(session_id).map_or(0, VecDeque::len);
        if queued >= MAX_STEERING_PER_SESSION {
            let _ = self.ledger(session_id).withdraw(ticket);
            return Err(HermesError::Validation(format!(
                "session already has {MAX_STEERING_PER_SESSION} queued steering instructions"
            )));
        }
        let send_id = send_id.unwrap_or_else(|| Uuid::new_v4().simple().to_string());
        self.queues
            .entry(session_id.clone())
            .or_default()
            .push_back(QueuedSteer {
                ticket,
                send_id: send_id.clone(),
                text: text.to_owned(),
                expected_generation,
            });
        Ok((ticket, send_id))
    }

    /// Remove one still-buffered admission, returning whether it was present.
    ///
    /// A `false` result means a turn already drained the admission, so a live
    /// handoff must not send the same text a second time.
    fn take_buffered(&mut self, session_id: &SessionId, ticket: u64) -> bool {
        let Some(queue) = self.queues.get_mut(session_id) else {
            return false;
        };
        let Some(index) = queue.iter().position(|entry| entry.ticket == ticket) else {
            return false;
        };
        queue.remove(index);
        true
    }

    fn prune(&mut self) {
        self.queues.retain(|_, queue| !queue.is_empty());
        self.ledgers.retain(|_, ledger| !ledger.is_empty());
    }

    /// Remember a withdrawal so the same card can be withdrawn again.
    ///
    /// The entry is keyed by the withdrawing session: ticket numbers are
    /// registry-wide but withdrawal idempotency is per session, so the same
    /// number in another session still reports an unknown admission. The set
    /// is bounded by evicting the smallest recorded key once the cap is
    /// exceeded, which keeps the memory finite while idempotency for recent
    /// sessions is retained.
    fn remember_withdrawal(&mut self, session_id: &SessionId, ticket: u64) {
        self.withdrawn
            .insert((session_id.as_str().to_owned(), ticket));
        while self.withdrawn.len() > MAX_WITHDRAWN_STEERS {
            let Some(smallest) = self.withdrawn.first().cloned() else {
                break;
            };
            self.withdrawn.remove(&smallest);
        }
    }

    fn was_withdrawn(&self, session_id: &SessionId, ticket: u64) -> bool {
        self.withdrawn
            .contains(&(session_id.as_str().to_owned(), ticket))
    }
}

/// One steering instruction drained into a turn, with its admission identity.
pub(crate) struct TakenSteer {
    #[cfg(test)]
    pub(crate) ticket: u64,
    /// Opaque client send identity acknowledged for this instruction.
    pub(crate) send_id: String,
    pub(crate) text: String,
}

/// Build the opening-row metadata naming each queued steer in `steers`.
fn steering_submission_metadata(
    steers: &[TakenSteer],
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let send_ids: Vec<String> = steers.iter().map(|steer| steer.send_id.clone()).collect();
    hermes_core::submission_metadata(&send_ids)
}

struct ActiveTurnSlot {
    generation: u64,
    cancel: watch::Sender<bool>,
    principal_id: Option<u64>,
    input_id: Option<String>,
    phase: ActiveTurnPhase,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTurnPhase {
    Running,
    Returned,
}

/// What the active-turn slot decided about one steering handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SteerHandoff {
    /// The running turn consumed the text.
    Delivered,
    /// No turn is running for the session.
    NotRunning,
    /// A turn is running, but it is not the generation the caller observed.
    Rotated,
}

impl TurnControls {
    pub(crate) fn begin(
        self: &Arc<Self>,
        session_id: SessionId,
    ) -> HermesResult<(watch::Receiver<bool>, ActiveTurn)> {
        self.begin_slot(session_id, None)
    }

    /// Reserve the session's turn slot, reporting an already-running turn as
    /// `Ok(None)` instead of an error.
    ///
    /// A queued run legitimately contends with every other surface for the
    /// same session and must wait for it, not fail. Only the refusal that means
    /// "this session is busy" becomes `None`; shutdown and registry limits are
    /// still propagated as errors.
    pub(crate) fn try_begin_turn(
        self: &Arc<Self>,
        session_id: SessionId,
    ) -> HermesResult<Option<(watch::Receiver<bool>, ActiveTurn)>> {
        match self.begin(session_id) {
            Ok(pair) => Ok(Some(pair)),
            Err(HermesError::Validation(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn begin_slot(
        self: &Arc<Self>,
        session_id: SessionId,
        attribution: Option<(u64, String)>,
    ) -> HermesResult<(watch::Receiver<bool>, ActiveTurn)> {
        let mut active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(HermesError::Cancelled(
                "gateway is shutting down".to_owned(),
            ));
        }
        if active.contains_key(&session_id) {
            return Err(HermesError::Validation(format!(
                "session '{session_id}' already has a running turn"
            )));
        }
        if active.len() >= MAX_ACTIVE_TURNS_TRACKED {
            return Err(HermesError::Conflict(
                "too many concurrent turns".to_owned(),
            ));
        }
        let previous = self
            .next_generation
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |generation| {
                generation.checked_add(1)
            })
            .map_err(|_| HermesError::Storage("turn generation exhausted".to_owned()))?;
        let generation = previous.saturating_add(1);
        let (sender, receiver) = watch::channel(false);
        let (principal_id, input_id) = attribution.map_or((None, None), |(principal, input)| {
            (Some(principal), Some(input))
        });
        active.insert(
            session_id.clone(),
            ActiveTurnSlot {
                generation,
                cancel: sender,
                principal_id,
                input_id,
                phase: ActiveTurnPhase::Running,
            },
        );
        drop(active);
        Ok((
            receiver,
            ActiveTurn {
                controls: Arc::clone(self),
                session_id,
                generation,
            },
        ))
    }

    /// Admit a turn carrying an upstream `input_id`, consuming a matching pre-admission
    /// tombstone atomically so a cancel racing a submit can never be lost.
    pub(crate) fn begin_input(
        self: &Arc<Self>,
        session_id: SessionId,
        principal_id: u64,
        input_id: String,
    ) -> HermesResult<InputAdmission> {
        let mut tombstones = self.cancel_tombstones.lock().map_err(|_| {
            HermesError::Storage("cancel tombstone registry is poisoned".to_owned())
        })?;
        if tombstones.consume(principal_id, &input_id) {
            return Ok(InputAdmission::PreCancelled);
        }
        let pair = self.begin_slot(session_id, Some((principal_id, input_id)))?;
        drop(tombstones);
        Ok(InputAdmission::Admitted(pair))
    }

    /// Cancel the caller's active turn for `input_id`, report a matching returned turn without
    /// changing it, or record a pre-admission tombstone when no matching turn was admitted. The
    /// tombstone key includes the principal so one caller can never cancel or pre-cancel another
    /// caller's `input_id`; each principal's queue is bounded independently, and recording fails
    /// closed once the registry already tracks tombstones for the maximum number of distinct
    /// principals.
    pub(crate) fn cancel_input_or_tombstone(
        &self,
        session_id: &SessionId,
        principal_id: u64,
        input_id: &str,
    ) -> HermesResult<InputCancelOutcome> {
        let mut tombstones = self.cancel_tombstones.lock().map_err(|_| {
            HermesError::Storage("cancel tombstone registry is poisoned".to_owned())
        })?;
        let active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        if let Some(slot) = active.get(session_id)
            && slot.principal_id == Some(principal_id)
            && slot.input_id.as_deref() == Some(input_id)
        {
            if slot.phase == ActiveTurnPhase::Running {
                let _ = slot.cancel.send(true);
                return Ok(InputCancelOutcome::InFlight(slot.generation));
            }
            return Ok(InputCancelOutcome::Returned(slot.generation));
        }
        drop(active);
        tombstones.record(principal_id, input_id)?;
        Ok(InputCancelOutcome::PreAdmission)
    }

    /// Drop every tombstone recorded by `principal_id`, releasing its registry slot.
    /// Called on connection teardown so closed connections never leak principal slots.
    pub(crate) fn clear_principal_tombstones(&self, principal_id: u64) {
        let mut tombstones = self
            .cancel_tombstones
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tombstones.clear_principal(principal_id);
    }

    pub(crate) fn cancel(&self, session_id: &SessionId) -> bool {
        let Ok(active) = self.active.lock() else {
            return false;
        };
        let Some(slot) = active.get(session_id) else {
            return false;
        };
        slot.phase == ActiveTurnPhase::Running && slot.cancel.send(true).is_ok()
    }

    pub(crate) fn begin_shutdown(&self) {
        let active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.shutting_down.store(true, Ordering::Release);
        for slot in active.values() {
            let _ = slot.cancel.send(true);
        }
    }

    pub(crate) fn cancel_generation(&self, session_id: &SessionId, generation: u64) -> bool {
        let Ok(active) = self.active.lock() else {
            return false;
        };
        let Some(slot) = active.get(session_id) else {
            return false;
        };
        slot.generation == generation
            && slot.phase == ActiveTurnPhase::Running
            && slot.cancel.send(true).is_ok()
    }

    /// Return whether any session currently holds an active turn lease.
    ///
    /// Fails closed (returns `true`) if the internal registry mutex is poisoned.
    pub fn has_any_active_turn(&self) -> bool {
        let Ok(active) = self.active.lock() else {
            return true;
        };
        !active.is_empty()
    }

    /// Return whether `session_id` currently holds an active turn lease.
    ///
    /// Fails closed (returns `true`) if the internal registry mutex is poisoned.
    pub fn has_active_turn(&self, session_id: &SessionId) -> bool {
        self.active
            .lock()
            .map_or(true, |active| active.contains_key(session_id))
    }

    /// The compression hold gate armed on this registry, when one is.
    pub fn compression_hold_gate(
        &self,
    ) -> Option<Arc<crate::compression_lock::CompressionHoldGate>> {
        self.compression_hold.clone()
    }

    /// Arm the compression hold gate every admitted fresh turn waits through.
    pub fn with_compression_hold(
        mut self,
        gate: Arc<crate::compression_lock::CompressionHoldGate>,
    ) -> Self {
        self.compression_hold = Some(gate);
        self
    }

    /// A production registry armed with the compression hold: every admitted
    /// fresh turn waits behind the session's durable compression lease in
    /// `store`, within [`crate::compression_lock::DEFAULT_TURN_HOLD_BUDGET`],
    /// on the process-wide hold coordinator.
    pub fn with_store_compression_hold(store: Arc<StateStore>) -> Self {
        Self::default()
            .with_compression_hold(Arc::new(crate::compression_lock::CompressionHoldGate::new(
                Arc::clone(&store),
                crate::compression_lock::DEFAULT_TURN_HOLD_BUDGET,
            )))
            .with_store(store)
    }

    /// Attach the durable store behind the lost-turn admission queue.
    ///
    /// Admissions queued behind a lost turn persist there before their
    /// webhook is acknowledged, and a boot recovery pass rehydrates them, so
    /// a restart never loses the queue while webhook dedupe blocks
    /// redelivery.
    pub fn with_store(mut self, store: Arc<StateStore>) -> Self {
        self.lost_turn_store = Some(store);
        self
    }

    pub(crate) fn ws_control_status(&self, session_id: &SessionId) -> (bool, bool, bool) {
        let shutting_down = self.shutting_down.load(Ordering::Acquire);
        match self.active.lock() {
            Ok(active) => active
                .get(session_id)
                .map_or((false, false, shutting_down), |slot| {
                    (
                        slot.phase == ActiveTurnPhase::Running,
                        *slot.cancel.borrow(),
                        shutting_down,
                    )
                }),
            Err(_) => (true, true, shutting_down),
        }
    }

    /// Reserve an active-turn slot for a detached delivery.
    ///
    /// Returns `Ok(None)` when the session already holds a turn so the caller
    /// can defer without treating contention as an error. Shutdown and the
    /// tracked-turn cap fail closed. The returned guard holds the slot until it
    /// is dropped.
    pub(crate) fn try_begin_detached(
        self: &Arc<Self>,
        session_id: SessionId,
    ) -> HermesResult<Option<ActiveTurn>> {
        let mut active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(HermesError::Cancelled(
                "gateway is shutting down".to_owned(),
            ));
        }
        if active.contains_key(&session_id) {
            return Ok(None);
        }
        if active.len() >= MAX_ACTIVE_TURNS_TRACKED {
            return Err(HermesError::Conflict(
                "too many concurrent turns".to_owned(),
            ));
        }
        let previous = self
            .next_generation
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |generation| {
                generation.checked_add(1)
            })
            .map_err(|_| HermesError::Storage("turn generation exhausted".to_owned()))?;
        let generation = previous.saturating_add(1);
        let (sender, _receiver) = watch::channel(false);
        active.insert(
            session_id.clone(),
            ActiveTurnSlot {
                generation,
                cancel: sender,
                principal_id: None,
                input_id: None,
                phase: ActiveTurnPhase::Running,
            },
        );
        drop(active);
        Ok(Some(ActiveTurn {
            controls: Arc::clone(self),
            session_id,
            generation,
        }))
    }

    /// Admit one steering instruction and return its admission ticket.
    ///
    /// Validation and the per-session/registry caps are enforced before a
    /// ticket exists, so a refused instruction can never be settled later.
    /// The instruction is not bound to a generation: whatever turn drains
    /// the session's queue next takes it.
    #[cfg(test)]
    pub(crate) fn admit_steer(&self, session_id: &SessionId, text: &str) -> HermesResult<u64> {
        self.admit_steer_with_send_id(session_id, text, None)
            .map(|(ticket, _)| ticket)
    }

    /// Admit one steering instruction with a caller-supplied send identity, or
    /// a freshly generated one, and return both the admission ticket and the
    /// identity the client should use to match the row it becomes.
    pub(crate) fn admit_steer_with_send_id(
        &self,
        session_id: &SessionId,
        text: &str,
        send_id: Option<String>,
    ) -> HermesResult<(u64, String)> {
        let mut steering = self
            .steering
            .lock()
            .map_err(|_| HermesError::Storage("turn steering registry is poisoned".to_owned()))?;
        steering.admit_instruction(session_id, text, None, send_id)
    }

    /// Admit one steering instruction bound to the generation that may
    /// drain it, and return its admission ticket.
    ///
    /// The stamp lets [`Self::take_steering`] discard the instruction for
    /// any turn of a different generation, so a replacement turn can never
    /// drain a steer that was decided against the turn it rotated away
    /// from.
    #[cfg(test)]
    fn admit_steer_for_generation(
        &self,
        session_id: &SessionId,
        text: &str,
        expected_generation: u64,
    ) -> HermesResult<u64> {
        self.admit_steer_for_generation_with_send_id(session_id, text, expected_generation, None)
            .map(|(ticket, _)| ticket)
    }

    fn admit_steer_for_generation_with_send_id(
        &self,
        session_id: &SessionId,
        text: &str,
        expected_generation: u64,
        send_id: Option<String>,
    ) -> HermesResult<(u64, String)> {
        let mut steering = self
            .steering
            .lock()
            .map_err(|_| HermesError::Storage("turn steering registry is poisoned".to_owned()))?;
        steering.admit_instruction(session_id, text, Some(expected_generation), send_id)
    }

    /// Settle one ticketed steer by admission identity.
    ///
    /// Returns `Ok(true)` when the instruction was still buffered and is now
    /// withdrawn (it never runs), and `Ok(false)` when a turn already took it
    /// (it never re-runs). An unknown ticket is an error.
    pub(crate) fn withdraw_steer(&self, session_id: &SessionId, ticket: u64) -> HermesResult<bool> {
        let mut steering = self
            .steering
            .lock()
            .map_err(|_| HermesError::Storage("turn steering registry is poisoned".to_owned()))?;
        let mut buffered = false;
        if let Some(queue) = steering.queues.get_mut(session_id)
            && let Some(index) = queue.iter().position(|entry| entry.ticket == ticket)
        {
            queue.remove(index);
            buffered = true;
        }
        let evidence = steering.ledger(session_id).withdraw(ticket);
        let Some(evidence) = evidence else {
            // The card's queue check and the message's arrival can both see the
            // message, so the owner may send the same withdrawal twice. The
            // second one has nothing left to withdraw but must not fail.
            if steering.was_withdrawn(session_id, ticket) {
                steering.prune();
                return Ok(false);
            }
            steering.prune();
            return Err(HermesError::NotFound(
                "steering admission not found".to_owned(),
            ));
        };
        steering.remember_withdrawal(session_id, ticket);
        steering.prune();
        Ok(buffered && evidence.is_resendable())
    }

    /// Return the delivery evidence of one ticketed steer, if still tracked.
    #[cfg(test)]
    pub(crate) fn steer_evidence(
        &self,
        session_id: &SessionId,
        ticket: u64,
    ) -> Option<SteerEvidence> {
        self.steering
            .lock()
            .ok()
            .and_then(|steering| steering.ledgers.get(session_id)?.evidence(ticket))
    }

    /// Lock the per-session lost-turn book, recovering from a poisoned lock.
    fn lock_lost_turns(&self) -> std::sync::MutexGuard<'_, HashMap<SessionId, LostTurnRecovery>> {
        match self.lost_turns.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Mark one durable admission's state, when a store is attached and the
    /// row still exists. Failures are logged and never abort the in-memory
    /// transition: the boot recovery pass re-hydrates from whatever rows are
    /// durable, and an unpersisted transition only costs a duplicate
    /// execution, never a lost one.
    fn persist_lost_admission_state(
        &self,
        session_id: &SessionId,
        admission_id: &str,
        state: LostTurnAdmissionState,
    ) {
        let Some(store) = self.lost_turn_store.as_ref() else {
            return;
        };
        if admission_id.starts_with("turn-") {
            // The turn pipeline's own head admission is never persisted: its
            // recovery action at boot is to settle or discard, not to re-run.
            return;
        }
        match store.mark_lost_turn_admission(session_id, admission_id, state) {
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(
                    session_id = %session_id,
                    %error,
                    "failed to persist lost-turn admission state"
                );
            }
        }
    }

    /// Delete one durable admission after it settled terminally.
    fn persist_lost_admission_settled(&self, session_id: &SessionId, admission_id: &str) {
        let Some(store) = self.lost_turn_store.as_ref() else {
            return;
        };
        if admission_id.starts_with("turn-") {
            return;
        }
        match store.delete_lost_turn_admission(session_id, admission_id) {
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(
                    session_id = %session_id,
                    %error,
                    "failed to settle the durable lost-turn admission"
                );
            }
        }
    }

    /// Record the admission a drain is about to run for one session.
    ///
    /// The admission is identified by the turn's registry generation, so a
    /// lost exit can be matched back to the turn that never settled. A
    /// session paused behind a lost turn keeps its queue untouched: a turn
    /// from a surface that does not queue does not settle the lost admission
    /// or drain its followers. A turn whose session already owns a claimed
    /// queued follower IS that follower's execution, so no duplicate
    /// admission is recorded for it.
    pub(crate) fn note_turn_admission(
        &self,
        session_id: &SessionId,
        admission_id: u64,
        text: &str,
    ) {
        let mut lost = self.lock_lost_turns();
        if lost.len() >= MAX_LOST_TURN_SESSIONS && !lost.contains_key(session_id) {
            return;
        }
        let recovery = lost.entry(session_id.clone()).or_default();
        if recovery.unknown_admission_current() || recovery.running_admission_current() {
            return;
        }
        recovery.submit(format!("turn-{admission_id}"), text);
        recovery.begin_next();
    }

    /// Settle the session's running admission after its worker returned.
    ///
    /// A claimed queued follower settles only after a successful turn; on
    /// error or cancellation it is requeued so its message stays recoverable
    /// for a later drain. A head admission settles on any return, because
    /// its outcome was already reported to the chat.
    pub(crate) fn note_turn_returned(&self, session_id: &SessionId, succeeded: bool) {
        let mut lost = self.lock_lost_turns();
        let mut settled_id: Option<String> = None;
        let mut requeued_id: Option<String> = None;
        if let Some(recovery) = lost.get_mut(session_id) {
            let running = recovery.running_admission().map(str::to_owned);
            let was_follower = recovery.running_from_queue();
            recovery.settle_running_after_turn(succeeded);
            match (running.as_deref(), was_follower, succeeded) {
                (Some(id), true, true) => settled_id = Some(id.to_owned()),
                (Some(id), true, false) => requeued_id = Some(id.to_owned()),
                _ => {}
            }
        }
        prune_finished_lost_turn_book(&mut lost, session_id);
        drop(lost);
        if let Some(id) = settled_id {
            self.persist_lost_admission_settled(session_id, &id);
        }
        if let Some(id) = requeued_id {
            self.persist_lost_admission_state(session_id, &id, LostTurnAdmissionState::Queued);
        }
    }

    /// Record that the session's running worker exited without settling.
    ///
    /// A head admission stays `unknown`, so the session's queue pauses behind
    /// it until a `/discard` or a recovery pass settles it. A claimed queued
    /// follower requeues instead: its text is fully known, so the message
    /// stays recoverable for the next drain.
    pub(crate) fn note_worker_exit(&self, session_id: &SessionId) {
        let mut lost = self.lock_lost_turns();
        let mut requeued_id: Option<String> = None;
        if let Some(recovery) = lost.get_mut(session_id) {
            let was_follower = recovery.running_from_queue();
            let id = recovery.lose_running();
            if was_follower {
                requeued_id = id;
            }
        }
        drop(lost);
        if let Some(id) = requeued_id {
            self.persist_lost_admission_state(session_id, &id, LostTurnAdmissionState::Queued);
        }
    }

    /// Whether the session's lost-turn queue would admit `text` right now.
    ///
    /// The check alone queues nothing; the durable queue path persists the
    /// payload first and then submits through [`Self::submit_lost_admission`].
    /// Whether a person's message is already waiting in this session's queue
    /// (a lost-turn follower or a parked steering instruction).
    pub(crate) fn has_queued_user_input(&self, session_id: &SessionId) -> bool {
        let lost_queued = {
            let lost = self.lock_lost_turns();
            lost.get(session_id)
                .is_some_and(|recovery| !recovery.queued_texts().is_empty())
        };
        if lost_queued {
            return true;
        }
        let steering = self
            .steering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        steering
            .queues
            .get(session_id)
            .is_some_and(|queue| !queue.is_empty())
    }

    pub(crate) fn would_queue_behind_lost_turn(&self, session_id: &SessionId) -> bool {
        let lost = self.lock_lost_turns();
        lost.get(session_id).is_some_and(|recovery| {
            recovery.unknown_admission_current()
                && recovery.queued_texts().len() < MAX_LOST_TURN_QUEUED
        })
    }

    /// Queue one durably persisted admission into the in-memory queue.
    ///
    /// Returns `false` when the queue no longer admits it - the lost turn
    /// settled or the per-session queue cap was reached while the payload
    /// persisted - in which case the caller removes the durable row and falls
    /// through to ordinary admission.
    pub(crate) fn submit_lost_admission(
        &self,
        session_id: &SessionId,
        admission_id: &str,
        text: &str,
    ) -> bool {
        let mut lost = self.lock_lost_turns();
        let Some(recovery) = lost.get_mut(session_id) else {
            return false;
        };
        if !recovery.unknown_admission_current()
            || recovery.queued_texts().len() >= MAX_LOST_TURN_QUEUED
        {
            return false;
        }
        let queued = recovery.submit_follower(admission_id, text);
        recovery.wake();
        queued
    }

    /// Settle the session's lost turns the way a `/discard` does and report
    /// whether the chat's queue may now run.
    ///
    /// The discard lands after the lost exit paused the queue, so the drain
    /// settles the row; the queue is then drained one follower at a time
    /// through [`Self::claim_next_lost_turn_follower`].
    pub(crate) fn discard_lost_turn_followers(&self, session_id: &SessionId) -> bool {
        let mut lost = self.lock_lost_turns();
        let Some(recovery) = lost.get_mut(session_id) else {
            return false;
        };
        let outcome = recovery.exit_lost_worker(DiscardTiming::AfterPause, 0);
        prune_finished_lost_turn_book(&mut lost, session_id);
        matches!(outcome, LostTurnOutcome::Runnable)
    }

    /// Claim the next queued follower for one drain to execute.
    ///
    /// Only one admission at a time is claimed, and the caller settles it
    /// through [`Self::note_turn_returned`] (or
    /// [`Self::settle_claimed_lost_admission`] when the drain runs the turn
    /// directly) only after the turn returned successfully; a failed or
    /// interrupted follower is requeued so its message stays recoverable.
    pub(crate) fn claim_next_lost_turn_follower(&self, session_id: &SessionId) -> Option<String> {
        let mut lost = self.lock_lost_turns();
        if lost
            .get(session_id)
            .is_some_and(super::lost_turn::LostTurnRecovery::running_admission_current)
        {
            return None;
        }
        let recovery = lost.get_mut(session_id)?;
        let text = recovery.claim_next_follower()?;
        let claimed_id = recovery.running_admission().map(str::to_owned);
        drop(lost);
        if let Some(id) = claimed_id {
            self.persist_lost_admission_state(session_id, &id, LostTurnAdmissionState::Running);
        }
        Some(text)
    }

    /// Settle or requeue the session's claimed follower after its turn.
    ///
    /// Drains that run a follower's turn directly - the boot recovery pass,
    /// which bypasses the turn pipeline - settle their own claim here, so the
    /// admission only settles after a successful execution.
    pub(crate) fn settle_claimed_lost_admission(&self, session_id: &SessionId, succeeded: bool) {
        self.note_turn_returned(session_id, succeeded);
    }

    /// Whether the session still holds an admission a lost worker left
    /// unknown.
    pub(crate) fn lost_turn_paused(&self, session_id: &SessionId) -> bool {
        let lost = self.lock_lost_turns();
        lost.get(session_id)
            .is_some_and(LostTurnRecovery::unknown_admission_current)
    }

    /// Sessions currently paused behind an unknown admission.
    pub(crate) fn lost_turn_sessions(&self) -> Vec<SessionId> {
        let lost = self.lock_lost_turns();
        lost.iter()
            .filter(|(_, recovery)| recovery.unknown_admission_current())
            .map(|(session_id, _)| session_id.clone())
            .collect()
    }

    /// Sessions whose lost-turn queue holds a claimable follower and nothing
    /// unknown, so a drain may run their queue now.
    pub(crate) fn queued_lost_turn_sessions(&self) -> Vec<SessionId> {
        let lost = self.lock_lost_turns();
        lost.iter()
            .filter(|(_, recovery)| recovery.has_claimable_follower())
            .map(|(session_id, _)| session_id.clone())
            .collect()
    }

    /// Rehydrate the durable lost-turn admission queue from the store.
    ///
    /// Every unsettled persisted admission returns as a queued follower of its
    /// session, oldest first; a row persisted as `running` was claimed by a
    /// drain the previous process was executing when it died, so it requeues
    /// as an interrupted execution whose message must stay recoverable.
    /// Submission is idempotent by identifier, so a pass that runs twice
    /// re-submits nothing new. Returns how many admissions were rehydrated.
    pub(crate) fn hydrate_lost_turns_from_store(&self) -> HermesResult<usize> {
        let Some(store) = self.lost_turn_store.as_ref() else {
            return Ok(0);
        };
        let records = store.list_unsettled_lost_turn_admissions()?;
        let mut rehydrated = 0_usize;
        let mut lost = self.lock_lost_turns();
        for record in records {
            if lost.len() >= MAX_LOST_TURN_SESSIONS && !lost.contains_key(&record.session_id) {
                tracing::warn!(
                    session_id = %record.session_id,
                    "lost-turn book is at its session cap; a durable admission stays on disk"
                );
                continue;
            }
            let recovery = lost.entry(record.session_id.clone()).or_default();
            if recovery.state(&record.admission_id).is_some() {
                continue;
            }
            recovery.submit_follower(record.admission_id.clone(), record.text.clone());
            if record.state == LostTurnAdmissionState::Running {
                // A claimed admission the previous process was executing is
                // an interrupted execution: its outcome is unknown, so the
                // message requeues for the next drain instead of being lost.
                if store
                    .mark_lost_turn_admission(
                        &record.session_id,
                        &record.admission_id,
                        LostTurnAdmissionState::Queued,
                    )
                    .is_err()
                {
                    tracing::warn!(
                        session_id = %record.session_id,
                        "failed to requeue a durable lost-turn admission claimed before a restart"
                    );
                }
            }
            rehydrated = rehydrated.saturating_add(1);
        }
        Ok(rehydrated)
    }

    /// One boot recovery pass over a session.
    ///
    /// A pass that finds the row already settled - by a concurrent
    /// `/discard` or a racing recovery pass - reports the chat's queue
    /// runnable; a row that is still unknown right now keeps the queue
    /// paused.
    pub(crate) fn recover_lost_turn_at_boot(
        &self,
        session_id: &SessionId,
        recovery: BootRecovery,
    ) -> LostTurnOutcome {
        let mut lost = self.lock_lost_turns();
        let Some(book) = lost.get_mut(session_id) else {
            return LostTurnOutcome::Runnable;
        };
        let outcome = book.recover_at_boot(recovery);
        prune_finished_lost_turn_book(&mut lost, session_id);
        outcome
    }

    /// Close the steering ledger of a finished turn and return its
    /// reconciliation, which is retained for the turn's settlement.
    ///
    /// A normal answer records the response boundary first; a stopped or
    /// failed turn leaves every delivered ticket `needs_confirmation`. Only
    /// still-buffered tickets are ever left pending, and only they are ever
    /// offered for a resend.
    fn complete_steering(
        &self,
        session_id: &SessionId,
        answered: bool,
    ) -> BTreeMap<u64, SteerEvidence> {
        let Ok(mut steering) = self.steering.lock() else {
            return BTreeMap::new();
        };
        if answered {
            steering.ledger(session_id).note_model_response();
        }
        let buffered: BTreeSet<u64> = steering
            .queues
            .get(session_id)
            .map_or_default(|queue| queue.iter().map(|entry| entry.ticket).collect());
        let states = steering.ledger(session_id).reconcile(&buffered);
        steering
            .last_evidence
            .insert(session_id.clone(), states.clone());
        while steering.last_evidence.len() > MAX_STEERING_SESSIONS {
            let Some(oldest) = steering.last_evidence.keys().next().cloned() else {
                break;
            };
            steering.last_evidence.remove(&oldest);
        }
        // Settled tickets are no longer tracked by a running turn; keep only
        // what is still buffered (bounded by the per-session cap).
        steering.ledger(session_id).retain(&buffered);
        steering.prune();
        states
    }

    /// Return the steering reconciliation of the session's most recently
    /// finished turn, keyed by admission id.
    pub(crate) fn last_steer_evidence(
        &self,
        session_id: &SessionId,
    ) -> BTreeMap<u64, SteerEvidence> {
        self.steering
            .lock()
            .ok()
            .and_then(|steering| steering.last_evidence.get(session_id).cloned())
            .unwrap_or_default()
    }

    /// Run one steering delivery only to the turn the caller observed by
    /// generation.
    ///
    /// Binding the handoff to `expected_generation` closes the gap between
    /// observing a running turn and steering it: a replacement turn that began
    /// in between may belong to another caller, so the handoff reports
    /// [`SteerHandoff::Rotated`] without delivering anything instead of
    /// injecting the text into it.
    ///
    /// Unlike [`Self::steer_running`], the admission happens here, under the
    /// same active-turn lock the delivery runs under, and only once the
    /// observed generation is confirmed to still hold the session: the
    /// instruction is admitted stamped with that generation, so it can never
    /// sit in the next-turn buffer for a turn it was not admitted for - a
    /// replacement turn that begins later discards it in
    /// [`Self::take_steering`] instead of draining it. When the observed turn
    /// rotated or is gone, nothing is admitted at all.
    fn steer_running_for_generation(
        &self,
        session_id: &SessionId,
        text: &str,
        expected_generation: u64,
        live: bool,
        deliver: impl FnOnce(&str) -> HermesResult<()>,
    ) -> HermesResult<SteerHandoff> {
        let active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        let Some(slot) = active.get(session_id) else {
            return Ok(SteerHandoff::NotRunning);
        };
        if slot.phase != ActiveTurnPhase::Running {
            return Ok(SteerHandoff::NotRunning);
        }
        if slot.generation != expected_generation {
            return Ok(SteerHandoff::Rotated);
        }
        // The observed turn still holds the session and cannot rotate away
        // while the lock is held: the admission is stamped with its
        // generation, so only that turn may ever drain the instruction.
        let (ticket, send_id) = self.admit_steer_for_generation_with_send_id(
            session_id,
            text,
            expected_generation,
            None,
        )?;
        let outcome = if live {
            self.deliver_live_steer(session_id, ticket, || deliver(&send_id))
        } else {
            // A backend that cannot consume live input leaves the admission
            // buffered for the turn it was bound to.
            deliver(&send_id)?;
            Ok(SteerHandoff::Delivered)
        };
        match outcome {
            Ok(handoff) => Ok(handoff),
            Err(error) => {
                // The handoff failed: take the admission back so it cannot
                // run a second time when the session's next turn starts.
                let _ = self.withdraw_steer(session_id, ticket);
                Err(error)
            }
        }
    }

    /// Run one steering delivery while any turn is still executing, returning
    /// whether a turn took the text.
    fn steer_running(
        &self,
        session_id: &SessionId,
        retire: Option<u64>,
        deliver: impl FnOnce() -> HermesResult<()>,
    ) -> HermesResult<bool> {
        Ok(matches!(
            self.steer_running_checked(session_id, retire, deliver)?,
            SteerHandoff::Delivered
        ))
    }

    /// Run one steering delivery while any turn is still executing.
    ///
    /// The active-turn mutex is also the interrupt mutex. Holding it across `deliver` makes the
    /// decision atomic with [`ActiveTurn::mark_returned`] and [`ActiveTurn::drop`]: a turn that
    /// stored its return value, failed, or was cancelled can never accept a queued steer.
    ///
    /// `retire` names the admission whose text this handoff consumes. A consumed
    /// admission leaves the next-turn buffer before the callback runs and is
    /// recorded as delivered once the callback succeeds, so the following turn
    /// can never inject the same instruction again. When the running turn
    /// already drained the admission, the callback is skipped for the same
    /// reason. `None` keeps the admission buffered for the next turn because
    /// the backend cannot consume live input.
    fn steer_running_checked(
        &self,
        session_id: &SessionId,
        retire: Option<u64>,
        deliver: impl FnOnce() -> HermesResult<()>,
    ) -> HermesResult<SteerHandoff> {
        let active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        let Some(slot) = active.get(session_id) else {
            return Ok(SteerHandoff::NotRunning);
        };
        if slot.phase != ActiveTurnPhase::Running {
            return Ok(SteerHandoff::NotRunning);
        }
        let Some(ticket) = retire else {
            deliver()?;
            return Ok(SteerHandoff::Delivered);
        };
        self.deliver_live_steer(session_id, ticket, deliver)
    }

    /// Retire one buffered admission around a live delivery, while the
    /// active-turn lock is still held.
    ///
    /// A consumed admission leaves the next-turn buffer before the callback
    /// runs and is recorded as delivered once the callback succeeds, so the
    /// following turn can never inject the same instruction again. When the
    /// running turn already drained the admission, the callback is skipped
    /// for the same reason.
    fn deliver_live_steer(
        &self,
        session_id: &SessionId,
        ticket: u64,
        deliver: impl FnOnce() -> HermesResult<()>,
    ) -> HermesResult<SteerHandoff> {
        let mut steering = self
            .steering
            .lock()
            .map_err(|_| HermesError::Storage("turn steering registry is poisoned".to_owned()))?;
        if !steering.take_buffered(session_id, ticket) {
            // The running turn already drained this admission: it runs exactly
            // once, so the live handoff must not repeat the same text.
            return Ok(SteerHandoff::Delivered);
        }
        drop(steering);
        deliver()?;
        let mut steering = self
            .steering
            .lock()
            .map_err(|_| HermesError::Storage("turn steering registry is poisoned".to_owned()))?;
        steering.ledger(session_id).deliver(ticket);
        steering.prune();
        Ok(SteerHandoff::Delivered)
    }

    /// Drain the steering instructions a turn starting now may take, marking
    /// each one as delivered so a later response boundary can settle it.
    ///
    /// An instruction bound to `turn_generation`'s exact generation is taken
    /// like an unbound one. An instruction bound to any other generation can
    /// never run in this turn, so it is discarded - removed from the buffer
    /// and settled out of the ledger - instead of being drained: a
    /// replacement turn must never inject a steer decided against the turn it
    /// rotated away from.
    fn take_steering(&self, session_id: &SessionId, turn_generation: u64) -> Vec<TakenSteer> {
        let Ok(mut steering) = self.steering.lock() else {
            return Vec::new();
        };
        let Some(queue) = steering.queues.remove(session_id) else {
            return Vec::new();
        };
        let mut taken = Vec::with_capacity(queue.len());
        for entry in queue {
            if entry
                .expected_generation
                .is_some_and(|expected| expected != turn_generation)
            {
                let _ = steering.ledger(session_id).withdraw(entry.ticket);
                continue;
            }
            steering.ledger(session_id).deliver(entry.ticket);
            taken.push(TakenSteer {
                #[cfg(test)]
                ticket: entry.ticket,
                send_id: entry.send_id,
                text: entry.text,
            });
        }
        steering.prune();
        taken
    }

    /// Return the running-turn generation for `session_id`, when a turn still
    /// accepts control input.
    pub(crate) fn running_generation(&self, session_id: &SessionId) -> Option<u64> {
        self.active.lock().ok().and_then(|active| {
            active
                .get(session_id)
                .filter(|slot| slot.phase == ActiveTurnPhase::Running)
                .map(|slot| slot.generation)
        })
    }
}

/// Signal the live root turn before committing lineage cancellation.
///
/// A stalled backend `stop_session` must never delay interrupting the turn that
/// is already running. Returning the original lineage error still tells RPC
/// callers that durability was not proven, even though live cancellation was
/// attempted first. Child subagents are always reached, but they never make a
/// late Stop report that an already-returned parent was interrupted.
pub(crate) fn cancel_session(
    agent: &Arc<dyn GatewayAgent>,
    controls: &TurnControls,
    session_id: &SessionId,
) -> HermesResult<bool> {
    let active = controls.cancel(session_id);
    let lineage = agent.stop_session(session_id, "session stop requested");
    match lineage {
        Ok(_) | Err(HermesError::NotFound(_)) => Ok(active),
        Err(error) => Err(error),
    }
}

pub(crate) async fn run_blocking_storage<T, F>(
    permits: &Arc<tokio::sync::Semaphore>,
    operation: F,
) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let permit = Arc::clone(permits)
        .acquire_owned()
        .await
        .map_err(|_| HermesError::Storage("storage worker pool closed".to_owned()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        operation()
    })
    .await
    .map_err(|error| HermesError::Storage(format!("storage task failed: {error}")))?
}

/// Delete one session through the backend so per-session approval grants and
/// cached audience state are evicted, and fail closed every parked approval.
pub(crate) async fn delete_session_with_cleanup(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
) -> HermesResult<bool> {
    if let Some(broker) = state.approval_broker.as_ref() {
        let _ = broker.clear_session(session_id.as_str());
    }
    state.session_turns.remove_session(session_id.as_str());
    let _ = state.controls.cancel(session_id);
    let agent = Arc::clone(&state.agent);
    let store = Arc::clone(&state.store);
    let session = session_id.clone();
    let result = run_blocking_storage(&state.storage_permits, move || {
        agent.delete_session(store.as_ref(), &session)
    })
    .await;
    if result.is_ok() {
        let mut owners = match state.active_ws_session_owners.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        owners.remove(session_id.as_str());
    }
    result
}

async fn cancel_session_blocking(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    permits: &Arc<tokio::sync::Semaphore>,
) -> HermesResult<bool> {
    run_blocking_storage(permits, move || {
        cancel_session(&agent, &controls, &session_id)
    })
    .await
}

pub(crate) struct ActiveTurn {
    controls: Arc<TurnControls>,
    session_id: SessionId,
    generation: u64,
}

impl ActiveTurn {
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }

    /// Atomically mark that this turn stored its return result.
    ///
    /// The slot remains reserved until drop so a following turn cannot overlap final event
    /// publication, but Stop and steer decisions immediately treat the parent as finished.
    fn mark_returned(&self) -> bool {
        let mut active = self
            .controls
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot) = active.get_mut(&self.session_id) else {
            return false;
        };
        if slot.generation != self.generation {
            return false;
        }
        slot.phase = ActiveTurnPhase::Returned;
        true
    }
}

impl Drop for ActiveTurn {
    fn drop(&mut self) {
        let mut active = self
            .controls
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lost = active.get(&self.session_id).is_some_and(|slot| {
            slot.generation == self.generation && slot.phase == ActiveTurnPhase::Running
        });
        if active
            .get(&self.session_id)
            .is_some_and(|slot| slot.generation == self.generation)
        {
            active.remove(&self.session_id);
        }
        drop(active);
        if lost {
            // A slot still in the Running phase means the worker exited
            // without storing its result - the turn task was aborted or
            // dropped mid-flight. The session's admission stays unknown, so
            // the chat's queue pauses behind it until a `/discard` or a
            // recovery pass settles it.
            self.controls.note_worker_exit(&self.session_id);
        }
    }
}

/// Authenticated principal and opaque turn capability for one turn's approvals.
#[derive(Debug, Clone)]
pub(crate) struct TurnApprovalContext {
    pub(crate) principal: String,
    /// Explicit turn capability for control requests; empty means "resolve the
    /// caller's current bound turn" (WebSocket and Telegram control surfaces).
    pub(crate) turn_id: String,
    /// Presentation carried into the agent for a producer notice turn.
    pub(crate) display_kind: Option<String>,
}

impl TurnApprovalContext {
    fn execution_context(&self) -> hermes_agent::TurnExecutionContext {
        let producer_notice =
            hermes_core::is_producer_notice_display_kind(self.display_kind.as_deref());
        hermes_agent::TurnExecutionContext {
            wire_turn_id: (producer_notice && !self.turn_id.is_empty())
                .then(|| self.turn_id.clone()),
            display_kind: self.display_kind.clone(),
            display_metadata: None,
            ..hermes_agent::TurnExecutionContext::default()
        }
    }
}

struct ApprovalTurnBindingGuard {
    broker: Arc<GatewayApprovalBroker>,
    session_id: String,
    turn_id: String,
}

impl Drop for ApprovalTurnBindingGuard {
    fn drop(&mut self) {
        self.broker
            .clear_turn_binding(&self.session_id, &self.turn_id);
    }
}

fn bind_turn_approvals(
    broker: Option<&Arc<GatewayApprovalBroker>>,
    session_id: &SessionId,
    context: Option<&TurnApprovalContext>,
) -> Option<ApprovalTurnBindingGuard> {
    let (broker, context) = (broker?, context?);
    if context.turn_id.is_empty() {
        return None;
    }
    broker.bind_turn(
        session_id.as_str(),
        context.principal.clone(),
        context.turn_id.clone(),
    );
    Some(ApprovalTurnBindingGuard {
        broker: Arc::clone(broker),
        session_id: session_id.as_str().to_owned(),
        turn_id: context.turn_id.clone(),
    })
}

fn current_bound_turn_id(
    broker: &GatewayApprovalBroker,
    session_id: &SessionId,
    context: &TurnApprovalContext,
) -> Option<String> {
    if !context.turn_id.is_empty() {
        return Some(context.turn_id.clone());
    }
    broker.turn_id_for_principal(session_id.as_str(), &context.principal)
}

/// Execute a turn with both ingress and execution-layer control interception.
#[cfg(test)]
pub(crate) async fn run_controlled_turn(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent, controls, None, session_id, prompt, events, None, None,
    )
    .await
}

/// Execute a turn with an authenticated principal/turn bound to its approvals.
pub(crate) async fn run_controlled_turn_with_broker_and_context(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    approval_context: TurnApprovalContext,
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        approval_broker,
        session_id,
        prompt,
        events,
        None,
        Some(approval_context),
    )
    .await
}

/// Execute a turn using a pre-registered [`ActiveTurn`] handle so cancellation
/// sent on the caller's loop before task scheduling cannot race `begin`.
pub(crate) async fn run_controlled_turn_prebooked(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: (watch::Receiver<bool>, ActiveTurn),
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        None,
        session_id,
        prompt,
        events,
        Some(prebooked),
        None,
    )
    .await
}

pub(crate) async fn run_controlled_turn_prebooked_with_broker(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: (watch::Receiver<bool>, ActiveTurn),
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        approval_broker,
        session_id,
        prompt,
        events,
        Some(prebooked),
        None,
    )
    .await
}

pub(crate) async fn run_controlled_turn_prebooked_with_broker_and_context(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: (watch::Receiver<bool>, ActiveTurn),
    approval_context: TurnApprovalContext,
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        approval_broker,
        session_id,
        prompt,
        events,
        Some(prebooked),
        Some(approval_context),
    )
    .await
}

/// Displacement verdict for a compression hold: the turn's own cancellation
/// watch, flipped by `/stop` or gateway shutdown while the hold waits.
struct CancelWatchDisplacement {
    cancel: watch::Receiver<bool>,
}

impl crate::compression_lock::HoldDisplacement for CancelWatchDisplacement {
    fn is_current(&self) -> bool {
        !*self.cancel.borrow()
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_controlled_turn_inner(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: Option<(watch::Receiver<bool>, ActiveTurn)>,
    approval_context: Option<TurnApprovalContext>,
) -> HermesResult<TurnOutput> {
    let guard = TurnTraceGuard::new(session_id.to_string());
    let trace = guard.trace();
    trace.inbound();
    scope_turn_trace(
        trace,
        run_controlled_turn_traced(
            agent,
            controls,
            approval_broker,
            session_id,
            prompt,
            events,
            prebooked,
            approval_context,
        ),
    )
    .await
}

fn approvals_transport_required_output() -> TurnOutput {
    TurnOutput {
        content: format!(
            "{APPROVALS_USAGE}\nThis command requires an authorized private-chat transport; no approval state was changed."
        ),
        usage: TokenUsage::default(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_control_command(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    approval_broker: Option<&Arc<GatewayApprovalBroker>>,
    session_id: &SessionId,
    prompt: &str,
    events: Option<EventSender>,
    approval_context: Option<&TurnApprovalContext>,
    prebooked: &mut Option<(watch::Receiver<bool>, ActiveTurn)>,
) -> HermesResult<Option<TurnOutput>> {
    match control_action(prompt) {
        ControlAction::Stop => {
            if let Err(error) = cancel_session_blocking(
                Arc::clone(agent),
                Arc::clone(controls),
                session_id.clone(),
                &CONTROL_DB_SEMAPHORE,
            )
            .await
            {
                tracing::warn!(%error, "session stop could not be made durable");
            }
            Err(HermesError::Cancelled(
                "turn stopped by control command".to_owned(),
            ))
        }
        ControlAction::Discard => {
            // The person's discard settles the lost turn; the followers
            // already queued behind it run in this same drain, one at a time:
            // each follower is claimed as its own turn and settles only after
            // that turn succeeded, so a drain lost or failed mid-follower
            // leaves every remaining message recoverable.
            controls.discard_lost_turn_followers(session_id);
            // The `/discard` message's own reservation is released first so
            // each follower can claim the session itself.
            *prebooked = None;
            let mut content = String::new();
            let mut usage = TokenUsage::default();
            let mut claimed_any = false;
            while let Some(text) = controls.claim_next_lost_turn_follower(session_id) {
                claimed_any = true;
                // The recursion is boxed: the drain re-enters the turn
                // pipeline for each follower, and a boxed future keeps the
                // mutually recursive pair finite.
                let output = Box::pin(run_controlled_turn_traced(
                    Arc::clone(agent),
                    Arc::clone(controls),
                    approval_broker.cloned(),
                    session_id.clone(),
                    text,
                    events.clone(),
                    None,
                    approval_context.cloned(),
                ))
                .await;
                match output {
                    Ok(output) => {
                        if !content.is_empty() {
                            content.push_str("\n\n");
                        }
                        content.push_str(&output.content);
                        usage.add_assign(output.usage);
                    }
                    Err(error) => {
                        // The failed follower requeued inside the turn
                        // pipeline's settlement, and the later followers
                        // keep their queued positions: stop the drain and
                        // surface the error so nothing is lost.
                        return Err(error);
                    }
                }
            }
            if !claimed_any {
                return Ok(Some(TurnOutput {
                    content: "No lost turn to discard.".to_owned(),
                    usage: TokenUsage::default(),
                }));
            }
            Ok(Some(TurnOutput { content, usage }))
        }
        ControlAction::Approve(choice) => {
            let settled = approval_broker.and_then(|broker| match approval_context {
                Some(context) => {
                    current_bound_turn_id(broker, session_id, context).and_then(|turn_id| {
                        broker
                            .respond_for_session_settled_bound(
                                session_id.as_str(),
                                session_id.as_str(),
                                choice,
                                &context.principal,
                                &turn_id,
                            )
                            .into_settled()
                    })
                }
                None => broker
                    .respond_for_session_settled_by_actor(
                        session_id.as_str(),
                        session_id.as_str(),
                        choice,
                        None,
                    )
                    .into_settled(),
            });
            let resolved = settled.is_some() || agent.respond_approval(session_id.as_str(), choice);
            let content = if let Some(effective) = settled {
                format!(
                    "Approval decision recorded: {}.",
                    approval_choice_label(effective)
                )
            } else if resolved {
                "Approval decision recorded.".to_owned()
            } else {
                "No approval prompt is pending.".to_owned()
            };
            Ok(Some(TurnOutput {
                content,
                usage: TokenUsage::default(),
            }))
        }
        ControlAction::ApproveAll(choice) => {
            let settled =
                approval_broker.map_or_else(Vec::new, |broker| match approval_context {
                    Some(context) => current_bound_turn_id(broker, session_id, context)
                        .map_or_else(Vec::new, |turn_id| {
                            broker
                                .respond_all_for_session_bound(
                                    session_id.as_str(),
                                    choice,
                                    &context.principal,
                                    &turn_id,
                                )
                                .into_settled()
                                .unwrap_or_default()
                        }),
                    None => broker.respond_all_for_session(session_id.as_str(), choice),
                });
            let resolved =
                !settled.is_empty() || agent.respond_approval(session_id.as_str(), choice);
            let content = if settled.is_empty() {
                if resolved {
                    "Approval decision recorded.".to_owned()
                } else {
                    "No approval prompt is pending.".to_owned()
                }
            } else {
                format!(
                    "Approval decisions recorded ({}): {}.",
                    settled.len(),
                    summarize_approval_choices(&settled)
                )
            };
            Ok(Some(TurnOutput {
                content,
                usage: TokenUsage::default(),
            }))
        }
        ControlAction::Approvals(_) => Ok(Some(approvals_transport_required_output())),
        ControlAction::Pair(_) | ControlAction::None => Ok(None),
    }
}

async fn admit_compression_hold(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    session_id: &SessionId,
    cancel: &watch::Receiver<bool>,
) -> HermesResult<(
    Option<hermes_agent::DeferredCompression>,
    Option<crate::compression_lock::DetachedHygiene>,
)> {
    let Some(gate) = controls.compression_hold_gate() else {
        return Ok((None, None));
    };
    let (provider, base_url) = agent.hermes_config().map_or_else(
        || (String::new(), None),
        |config| {
            (
                hermes_providers::canonical_provider_name(&config.provider),
                config.base_url.clone(),
            )
        },
    );
    let route = hermes_agent::DeferredRoute::new(provider, base_url, agent.current_model());
    let detached_hygiene = gate
        .publish_detached_hygiene_for(session_id.as_str(), &route)
        .await;
    let deferred_compression = gate.defer_in_place_turn(session_id.as_str(), &route).await;
    if deferred_compression.is_none() {
        let displacement = CancelWatchDisplacement {
            cancel: cancel.clone(),
        };
        if !gate.hold(session_id.as_str(), &displacement).await.admits() || *cancel.borrow() {
            return Err(HermesError::Cancelled(
                "turn stopped during compression hold".to_owned(),
            ));
        }
    }
    Ok((deferred_compression, detached_hygiene))
}

async fn run_controlled_turn_traced(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: Option<(watch::Receiver<bool>, ActiveTurn)>,
    approval_context: Option<TurnApprovalContext>,
) -> HermesResult<TurnOutput> {
    let mut prebooked = prebooked;
    if let Some(output) = run_control_command(
        &agent,
        &controls,
        approval_broker.as_ref(),
        &session_id,
        &prompt,
        events.clone(),
        approval_context.as_ref(),
        &mut prebooked,
    )
    .await?
    {
        return Ok(output);
    }

    let (mut cancel, active) = match prebooked {
        Some(pair) => pair,
        None => controls.begin(session_id.clone())?,
    };
    if controls.has_queued_user_input(&session_id)
        && let Some(broker) = approval_broker.as_ref()
    {
        let _ = broker.withdraw_optional_for_session(session_id.as_str(), INPUT_CAME_FIRST);
    }
    if *cancel.borrow() {
        return Err(HermesError::Cancelled(
            "turn cancelled before execution".to_owned(),
        ));
    }
    // A fitting turn may proceed beside a confirmed live fenced attempt. Every
    // other fresh turn waits, then loads the history that attempt commits.
    let (deferred_compression, detached_hygiene) =
        admit_compression_hold(&agent, &controls, &session_id, &cancel).await?;
    // Only a turn that owns the session may drain its steering queue: a refused
    // begin must leave every queued instruction untouched, and a drain must
    // never be stamped as delivered when nothing ran. Instructions bound to
    // another generation are the turn's to discard, never to inject.
    // The session authority records the admission this drain is running, so a
    // worker that exits without settling leaves an unknown row the chat's
    // queue pauses behind.
    controls.note_turn_admission(&session_id, active.generation(), &prompt);
    let queued = controls.take_steering(&session_id, active.generation());
    let steering_metadata = steering_submission_metadata(&queued);
    let prompt = if queued.is_empty() {
        prompt
    } else {
        format!(
            "{prompt}\n\nAdditional user steering:\n{}",
            queued
                .iter()
                .map(|steer| steer.text.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        )
    };
    // Park every approval raised by this turn under the authenticated caller and
    // opaque turn capability. The guard clears the binding when the turn ends.
    let _approval_binding = bind_turn_approvals(
        approval_broker.as_ref(),
        &session_id,
        approval_context.as_ref(),
    );
    if let Some(trace) = current_turn_trace() {
        trace.admitted();
    }
    if !agent.streams_events() {
        let _ = emit(
            events.as_ref(),
            &mut cancel,
            AgentEvent::TurnStarted {
                session_id: session_id.clone(),
                turn: 1,
            },
        )
        .await;
    }

    let turn_session_id = session_id.clone();
    let execution_context = approval_context.as_ref().map_or_else(
        hermes_agent::TurnExecutionContext::default,
        TurnApprovalContext::execution_context,
    );
    // Queued corrections drained into this prompt keep their client send
    // identities on the opening row, whatever presentation the approval
    // context supplied.
    let execution_context = hermes_agent::TurnExecutionContext {
        display_metadata: steering_metadata,
        ..execution_context
    };
    // A cancelled or abandoned turn is released quietly: the transport's
    // completion event already reports the interruption, and a synthetic
    // warning would surface in the chat as a spurious failure notice.
    let output = hermes_agent::scope_deferred_compression(
        deferred_compression,
        agent.execute_turn_with_context(
            &turn_session_id,
            &prompt,
            events.clone(),
            cancel.clone(),
            execution_context,
        ),
    )
    .await;
    // The turn has returned, so the hygiene registration published for its
    // admission is no longer needed: its marker gated the final send, and the
    // next fitting turn re-publishes while the attempt stays live.
    drop(detached_hygiene);
    // The backend has returned (success, failure, or cancellation). Keep the slot reserved while
    // final events are emitted, but atomically close it to Stop and steer before doing any of that
    // work. This is the Rust equivalent of storing a claim's return result before settlement.
    let _ = active.mark_returned();
    // A claimed queued follower settles only on a successful turn; a failed
    // or cancelled one requeues so its message stays recoverable.
    controls.note_turn_returned(&session_id, output.is_ok());
    let deferred = output
        .as_ref()
        .err()
        .is_some_and(hermes_agent::is_request_deferred_error);
    // Settle every ticketed steer from this turn. Only a returned answer is a
    // model-response boundary; a cancelled, failed, or unsent turn leaves each
    // delivered correction unconfirmed instead of inviting a duplicate resend.
    drop(controls.complete_steering(&session_id, output.is_ok() && !deferred));
    if deferred {
        return Ok(TurnOutput {
            content: String::new(),
            usage: TokenUsage::default(),
        });
    }
    let output = output?;

    if !agent.streams_events() {
        for chunk in stable_chunks(&output.content) {
            if !emit(
                events.as_ref(),
                &mut cancel,
                AgentEvent::TextDelta { delta: chunk },
            )
            .await
            {
                break;
            }
        }
        let _ = emit(
            events.as_ref(),
            &mut cancel,
            AgentEvent::TurnCompleted {
                session_id,
                final_response: output.content.clone(),
                usage: output.usage,
            },
        )
        .await;
    }
    Ok(output)
}

pub(crate) fn stable_chunks(text: &str) -> Vec<String> {
    const MAX_CHUNK_CHARS: usize = 96;
    let mut chunks = Vec::new();
    let mut remaining = text;
    while remaining.chars().count() > MAX_CHUNK_CHARS {
        let boundary = remaining
            .char_indices()
            .nth(MAX_CHUNK_CHARS)
            .map_or(remaining.len(), |(index, _)| index);
        let split = remaining[..boundary]
            .rfind(|character: char| character.is_ascii_whitespace())
            .map_or(boundary, |index| index + 1);
        chunks.push(remaining[..split].to_owned());
        remaining = &remaining[split..];
    }
    if !remaining.is_empty() {
        chunks.push(remaining.to_owned());
    }
    chunks
}

async fn forward_agent_event(
    events: &EventSender,
    event: AgentEvent,
    cancel: &mut watch::Receiver<bool>,
    done: &mut watch::Receiver<bool>,
) -> bool {
    if shutdown_requested(Some(cancel)) {
        return false;
    }
    match events.try_send(event) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Closed(_)) => false,
        Err(mpsc::error::TrySendError::Full(event)) => {
            if shutdown_requested(Some(done)) {
                return tokio::select! {
                    () = wait_for_shutdown(cancel) => false,
                    result = tokio::time::timeout(STREAM_SEND_TIMEOUT, events.send(event)) => {
                        matches!(result, Ok(Ok(())))
                    }
                };
            }
            let send = events.send(event);
            tokio::pin!(send);
            tokio::select! {
                () = wait_for_shutdown(cancel) => return false,
                result = &mut send => return result.is_ok(),
                () = wait_for_shutdown(done) => {}
            }
            tokio::select! {
                () = wait_for_shutdown(cancel) => false,
                result = tokio::time::timeout(STREAM_SEND_TIMEOUT, &mut send) => {
                    matches!(result, Ok(Ok(())))
                }
            }
        }
    }
}

async fn emit(
    events: Option<&EventSender>,
    cancel: &mut watch::Receiver<bool>,
    event: AgentEvent,
) -> bool {
    let Some(events) = events else {
        return true;
    };
    if *cancel.borrow() {
        return false;
    }
    tokio::select! {
        result = events.send(event) => result.is_ok(),
        () = wait_for_shutdown(cancel) => false,
    }
}

/// Construct all gateway routes around shared state without an explicit
/// `HERMES_HOME` directory.
///
/// Dashboard mutating endpoints fail closed with `409 Conflict` unless a
/// managed-lock home directory is supplied via [`build_router_with_home`].
pub fn build_router(state: Arc<GatewayState>) -> Router {
    build_router_with_home(state, None)
}

/// Build a router whose scripted prompt-submit turns emit the supplied chunks.
#[doc(hidden)]
pub fn build_router_with_prompt_submit_chunks_for_test(
    state: &Arc<GatewayState>,
    chunks: Vec<String>,
) -> Router {
    let mut runtime = runtime_from_gateway(state, None, None, false);
    if let Some(runtime) = Arc::get_mut(&mut runtime) {
        runtime.agent = Arc::new(PromptSubmitChunkedBackend { chunks });
    }
    router_from_runtime(runtime)
}

/// Construct the gateway routes and mount the opt-in A2A adapter.
///
/// The A2A router is merged after the gateway router is fully constructed so
/// gateway response-header layers cannot replace A2A's own
/// `Cache-Control`, `WWW-Authenticate`, and `X-Content-Type-Options` headers.
/// A2A authentication and request-body limits remain independent of the
/// gateway bearer token; see [`crate::a2a::build_a2a_router`].
pub fn build_router_with_a2a(
    state: Arc<GatewayState>,
    card: crate::a2a::A2AAgentCard,
    auth: crate::a2a::A2AAuthConfig,
    backend: Arc<dyn crate::a2a::A2AExecutionBackend>,
) -> Router {
    merge_a2a_router(build_router(state), card, auth, backend)
}

fn merge_a2a_router(
    router: Router,
    card: crate::a2a::A2AAgentCard,
    auth: crate::a2a::A2AAuthConfig,
    backend: Arc<dyn crate::a2a::A2AExecutionBackend>,
) -> Router {
    router.merge(crate::a2a::build_a2a_router(card, auth, backend))
}

/// Construct all gateway routes around shared state with an optional explicit
/// `HERMES_HOME` root used by the dashboard `.managed` write guard.
#[allow(clippy::needless_pass_by_value)]
pub fn build_router_with_home(state: Arc<GatewayState>, hermes_home: Option<PathBuf>) -> Router {
    router_from_runtime(runtime_from_gateway(&state, hermes_home, None, false))
}

/// Construct all gateway routes around shared state with strict
/// `session.create` parameter validation.
///
/// Strict mode rejects unexpected params, non-object params, invalid or
/// conflicting `session_id`/`sessionId`, and invalid `cols`/`gui`/`source`
/// values with JSON-RPC `-32602` instead of silently regenerating the
/// session or ignoring them. `model` is not part of that strict-only
/// contract: a non-null, non-string, oversized, or control-character `model` is
/// rejected with `-32602` in both modes. The `cols` and `gui` aliases are
/// accepted in both modes: `gui: true` maps the session source to `"gui"`
/// unless an explicit `source` is provided, and an explicit `source` is
/// preserved instead of being forced to `"ws"`.
#[allow(clippy::needless_pass_by_value)]
pub fn build_router_strict_session_create(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
) -> Router {
    router_from_runtime(runtime_from_gateway(&state, hermes_home, None, true))
}

fn resolve_state_home(
    state: &GatewayState,
    hermes_home: Option<&std::path::Path>,
) -> Option<PathBuf> {
    hermes_home.map(std::path::Path::to_path_buf).or_else(|| {
        state
            .agent
            .hermes_home()
            .map(|home| home.root().to_path_buf())
    })
}

fn permit_pool(permits: usize) -> Arc<tokio::sync::Semaphore> {
    Arc::new(tokio::sync::Semaphore::new(permits))
}

fn runtime_from_gateway(
    state: &Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: Option<watch::Receiver<bool>>,
    strict_session_create: bool,
) -> Arc<RuntimeState> {
    let bearer_token = normalize_secret(state.bearer_token.clone());
    let webhook_secret = normalize_secret(state.webhook_secret.clone());
    let whatsapp_app_secret = normalize_secret(state.whatsapp_app_secret.clone());
    let whatsapp_verify_token = normalize_secret(state.whatsapp_verify_token.clone());
    let msgraph_client_state = normalize_secret(state.msgraph_client_state.clone());
    let matrix_webhook_token = normalize_secret(state.matrix_webhook_token.clone());
    let mattermost_webhook_token = normalize_secret(state.mattermost_webhook_token.clone());
    let signal_webhook_token = normalize_secret(state.signal_webhook_token.clone());
    let google_chat_webhook_token = normalize_secret(state.google_chat_webhook_token.clone());
    let line_channel_secret = normalize_secret(state.line_channel_secret.clone());
    let bluebubbles_webhook_token = normalize_secret(state.bluebubbles_webhook_token.clone());
    let ntfy_webhook_token = normalize_secret(state.ntfy_webhook_token.clone());
    let dingtalk_webhook_token = normalize_secret(state.dingtalk_webhook_token.clone());
    let feishu_webhook_token = normalize_secret(state.feishu_webhook_token.clone());
    let wecom_webhook_token = normalize_secret(state.wecom_webhook_token.clone());
    let weixin_webhook_token = normalize_secret(state.weixin_webhook_token.clone());
    let qq_webhook_token = normalize_secret(state.qq_webhook_token.clone());
    let sms_webhook_token = normalize_secret(state.sms_webhook_token.clone());
    let email_webhook_token = normalize_secret(state.email_webhook_token.clone());
    let irc_webhook_token = normalize_secret(state.irc_webhook_token.clone());
    let simplex_webhook_token = normalize_secret(state.simplex_webhook_token.clone());
    let home_assistant_webhook_token = normalize_secret(state.home_assistant_webhook_token.clone());
    let redaction_secrets = Arc::new(build_gateway_secret_scope(&[
        ("HERMES_GATEWAY_BEARER_TOKEN", bearer_token.as_ref()),
        ("HERMES_GATEWAY_WEBHOOK_SECRET", webhook_secret.as_ref()),
        ("HERMES_WHATSAPP_APP_SECRET", whatsapp_app_secret.as_ref()),
        (
            "HERMES_WHATSAPP_VERIFY_TOKEN",
            whatsapp_verify_token.as_ref(),
        ),
        ("HERMES_MSGRAPH_CLIENT_STATE", msgraph_client_state.as_ref()),
        ("MATRIX_WEBHOOK_TOKEN", matrix_webhook_token.as_ref()),
        (
            "MATTERMOST_WEBHOOK_TOKEN",
            mattermost_webhook_token.as_ref(),
        ),
        ("SIGNAL_WEBHOOK_TOKEN", signal_webhook_token.as_ref()),
        (
            "GOOGLE_CHAT_WEBHOOK_TOKEN",
            google_chat_webhook_token.as_ref(),
        ),
        ("LINE_CHANNEL_SECRET", line_channel_secret.as_ref()),
        (
            "BLUEBUBBLES_WEBHOOK_TOKEN",
            bluebubbles_webhook_token.as_ref(),
        ),
        ("NTFY_WEBHOOK_TOKEN", ntfy_webhook_token.as_ref()),
        ("DINGTALK_WEBHOOK_TOKEN", dingtalk_webhook_token.as_ref()),
        ("FEISHU_WEBHOOK_TOKEN", feishu_webhook_token.as_ref()),
        ("WECOM_WEBHOOK_TOKEN", wecom_webhook_token.as_ref()),
        ("WEIXIN_WEBHOOK_TOKEN", weixin_webhook_token.as_ref()),
        ("QQ_WEBHOOK_TOKEN", qq_webhook_token.as_ref()),
        ("SMS_WEBHOOK_TOKEN", sms_webhook_token.as_ref()),
        ("EMAIL_WEBHOOK_TOKEN", email_webhook_token.as_ref()),
        ("IRC_WEBHOOK_TOKEN", irc_webhook_token.as_ref()),
        ("SIMPLEX_WEBHOOK_TOKEN", simplex_webhook_token.as_ref()),
        (
            "HOME_ASSISTANT_WEBHOOK_TOKEN",
            home_assistant_webhook_token.as_ref(),
        ),
    ]));
    let state_home = resolve_state_home(state, hermes_home.as_deref());
    let delivery_ledger = DurableDeliveryLedger::for_home(state_home.clone());
    let local_rooms = crate::rooms::LocalRooms::for_home(state_home);
    if let Some(broker) = state.approval_broker.as_ref() {
        broker.attach_turn_controls(Arc::clone(&state.controls));
    }
    Arc::new(RuntimeState {
        agent: state.agent.clone(),
        delivery_ledger,
        store: state.store.clone(),
        notifications: Arc::new(GatewayNotificationService::for_store(Arc::clone(
            &state.store,
        ))),
        cron: state.cron.clone(),
        _coordinator: Some(state.coordinator.clone()),
        pairing: state.pairing.clone(),
        bearer_token,
        webhook_secret,
        whatsapp_app_secret,
        whatsapp_verify_token,
        msgraph_client_state,
        matrix_webhook_token,
        mattermost_webhook_token,
        signal_webhook_token,
        google_chat_webhook_token,
        line_channel_secret,
        bluebubbles_webhook_token,
        ntfy_webhook_token,
        dingtalk_webhook_token,
        feishu_webhook_token,
        wecom_webhook_token,
        weixin_webhook_token,
        qq_webhook_token,
        sms_webhook_token,
        email_webhook_token,
        irc_webhook_token,
        simplex_webhook_token,
        home_assistant_webhook_token,
        redaction_secrets,
        approval_broker: state.approval_broker.clone(),
        telegram_health: state.telegram_health.clone(),
        gateway_platforms: Map::new(),
        configured_platforms: None,
        gateway_running: true,
        gateway_state: Some("running".to_owned()),
        web_dist_dir: state.web_dist_dir.clone(),
        platform_outbox: state.platform_outbox.clone(),
        hermes_home,
        local_rooms,
        workspace_root: None,
        config: state.config.clone(),
        controls: Arc::clone(&state.controls),
        runs: Arc::new(crate::api_server::RunRegistry::default()),
        turn_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_TURNS_GLOBAL)),
        read_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_READS_GLOBAL)),
        storage_permits: permit_pool(MAX_CONCURRENT_STORAGE_OPS_GLOBAL),
        ws_control_permits: permit_pool(MAX_CONCURRENT_WS_CONTROLS_GLOBAL),
        readyz_probes: permit_pool(READYZ_MAX_CONCURRENT_PROBES),
        ws_conn_permits: permit_pool(MAX_WS_CONNECTIONS_TOTAL),
        ws_preauth_permits: permit_pool(MAX_WS_CONNECTIONS_PREAUTH),
        shutdown,
        ws_auth_timeout: WS_AUTH_TIMEOUT,
        max_concurrent_turns_per_conn: MAX_CONCURRENT_TURNS_PER_CONN,
        max_concurrent_ws_controls_per_conn: MAX_CONCURRENT_WS_CONTROLS_PER_CONN,
        ws_outgoing_capacity: WS_OUTGOING_CHANNEL_CAPACITY,
        sse_output_capacity: SSE_OUTPUT_CHANNEL_CAPACITY,
        stream_send_timeout: STREAM_SEND_TIMEOUT,
        strict_session_create,
        allowed_hosts: configured_gateway_allowed_hosts(),
        session_turns: Arc::new(SessionTurnHub::default()),
        active_ws_session_owners: Arc::new(Mutex::new(HashMap::new())),
        session_watch: Arc::new(Mutex::new(crate::change_notice::SessionWatchSet::new())),
        session_changes: session_change_sender(),
        #[cfg(test)]
        ws_read_hook: None,
    })
}

#[cfg(test)]
pub(crate) fn runtime_controls_for_gateway(state: &Arc<GatewayState>) -> Arc<TurnControls> {
    Arc::clone(&runtime_from_gateway(state, None, None, false).controls)
}

struct GatewayA2ABackend {
    runtime: Arc<RuntimeState>,
}

impl GatewayA2ABackend {
    fn new(runtime: Arc<RuntimeState>) -> Self {
        Self { runtime }
    }
}

fn sanitize_a2a_backend_error(error: HermesError) -> HermesError {
    let sanitized = sanitize_hermes_error_message(&error);
    match error {
        HermesError::Storage(_) => HermesError::Storage(sanitized),
        HermesError::Config(_) => HermesError::Config(sanitized),
        HermesError::Io(io) => HermesError::Io(std::io::Error::new(io.kind(), sanitized)),
        HermesError::Serialization(_) => HermesError::Serialization(sanitized),
        other => other,
    }
}

#[async_trait]
impl crate::a2a::A2AExecutionBackend for GatewayA2ABackend {
    async fn execute_task(&self, task_id: &str, prompt: &str) -> HermesResult<String> {
        let _turn_permit = Arc::clone(&self.runtime.turn_permits)
            .try_acquire_owned()
            .map_err(|_| HermesError::Conflict("too many concurrent turns".to_owned()))?;
        let session_id = a2a_session_id(task_id);
        let model = self.runtime.agent.current_model();
        ensure_session_for_agent(&self.runtime, &session_id, "a2a", &model)
            .await
            .map_err(sanitize_a2a_backend_error)?;
        let (cancel, _active) = self
            .runtime
            .controls
            .begin(session_id.clone())
            .map_err(sanitize_a2a_backend_error)?;
        let output = self
            .runtime
            .agent
            .execute_turn(&session_id, prompt, None, cancel)
            .await
            .map_err(sanitize_a2a_backend_error)?;
        Ok(output.content)
    }
}

fn a2a_session_id(task_id: &str) -> SessionId {
    let digest = Sha256::digest(task_id.as_bytes());
    SessionId(format!("a2a-{}", &hex::encode(digest)[..32]))
}

/// Serve the dashboard's installable web app manifest with its registered
/// media type.
///
/// `ServeDir` answers with whatever its extension table maps `.webmanifest`
/// to and falls back to the SPA shell, which is HTML. A browser only offers
/// installation when the manifest arrives as [`WEB_APP_MANIFEST_MEDIA_TYPE`],
/// so the file is read here without following a symbolic link. A manifest
/// that is missing, linked, or oversized is reported as absent rather than
/// served as something else.
///
/// The file is read on the blocking storage pool, so the worker that answers
/// the request never waits on the disk.
async fn web_app_manifest(State(state): State<Arc<RuntimeState>>) -> Response {
    let Some(directory) = state.web_dist_dir.as_deref() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let path = directory.join(WEB_APP_MANIFEST_FILENAME);
    let manifest = run_blocking_storage(&state.storage_permits, move || {
        Ok(read_web_app_manifest(&path))
    })
    .await
    .ok()
    .flatten();
    match manifest {
        Some(body) => (
            [(
                CONTENT_TYPE,
                HeaderValue::from_static(WEB_APP_MANIFEST_MEDIA_TYPE),
            )],
            body,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Read the manifest as a regular, non-symlinked file of bounded size.
fn read_web_app_manifest(path: &StdPath) -> Option<Vec<u8>> {
    let Ok(Some((file, metadata))) =
        hermes_core::open_regular_nofollow(path, "web app manifest", false)
    else {
        return None;
    };
    let limit = u64::try_from(MAX_WEB_APP_MANIFEST_BYTES).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return None;
    }
    let mut body = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut body)
        .ok()?;
    (body.len() <= MAX_WEB_APP_MANIFEST_BYTES).then_some(body)
}

fn router_from_runtime_with_a2a(
    runtime: Arc<RuntimeState>,
    a2a: crate::a2a::A2ARuntimeConfig,
) -> Router {
    let backend: Arc<dyn crate::a2a::A2AExecutionBackend> =
        Arc::new(GatewayA2ABackend::new(Arc::clone(&runtime)));
    merge_a2a_router(router_from_runtime(runtime), a2a.card, a2a.auth, backend)
}

fn router_from_runtime(state: Arc<RuntimeState>) -> Router {
    let web_dist_dir = state.web_dist_dir.clone();
    let guard_state = Arc::clone(&state);
    let v1_routes = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            v1_request_guard,
        ));
    let mut router = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .merge(v1_routes)
        .merge(crate::responses_api::routes(Arc::clone(&state)))
        .merge(crate::api_server::routes(Arc::clone(&state)))
        .merge(crate::dashboard_api::routes(Arc::clone(&state)))
        .route("/ws", get(websocket_upgrade))
        .route("/api/ws", get(websocket_upgrade))
        .route(
            "/webhooks/whatsapp",
            get(whatsapp_webhook_verify).post(whatsapp_webhook_post),
        )
        .route("/webhooks/msgraph", post(msgraph_webhook))
        .route("/webhooks/matrix", post(matrix_webhook))
        .route("/webhooks/mattermost", post(mattermost_webhook))
        .route("/webhooks/signal", post(signal_webhook))
        .route("/webhooks/google_chat", post(google_chat_webhook))
        .route("/webhooks/line", post(line_webhook))
        .route("/webhooks/bluebubbles", post(bluebubbles_webhook))
        .route("/webhooks/ntfy", post(ntfy_webhook))
        .route("/webhooks/dingtalk", post(dingtalk_webhook))
        .route("/webhooks/feishu", post(feishu_webhook))
        .route("/webhooks/wecom", post(wecom_webhook))
        .route("/webhooks/weixin", post(weixin_webhook))
        .route("/webhooks/qq", post(qq_webhook))
        .route("/webhooks/sms", post(sms_webhook))
        .route("/webhooks/email", post(email_webhook))
        .route("/webhooks/irc", post(irc_webhook))
        .route("/webhooks/simplex", post(simplex_webhook))
        .route("/webhooks/home_assistant", post(home_assistant_webhook))
        .route("/webhooks/{platform}", post(webhook))
        .with_state(state);

    if let Some(dir) = web_dist_dir {
        let index_file = dir.join("index.html");
        // The dashboard mount re-checks the bundle with `symlink_metadata`
        // so a symlinked `index.html` can never slip in between the
        // startup validation and the mount; `ServeDir`/`ServeFile` never
        // follow symlinks when serving entries below `dir`.
        let index_is_regular = std::fs::symlink_metadata(&index_file)
            .is_ok_and(|metadata| !metadata.file_type().is_symlink() && metadata.is_file());
        if index_is_regular {
            let spa_service = ServeDir::new(dir).fallback(ServeFile::new(index_file));
            let dashboard = Router::new()
                .route(
                    "/manifest.webmanifest",
                    get(web_app_manifest).with_state(Arc::clone(&guard_state)),
                )
                .fallback_service(spa_service)
                .layer(SetResponseHeaderLayer::overriding(
                    HeaderName::from_static("content-security-policy"),
                    HeaderValue::from_static(DASHBOARD_CSP),
                ));
            router = router.fallback_service(dashboard);
        }
    }

    router
        .layer(SetResponseHeaderLayer::overriding(
            HeaderName::from_static("x-content-type-options"),
            HeaderValue::from_static("nosniff"),
        ))
        .layer(SetResponseHeaderLayer::overriding(
            HeaderName::from_static("x-frame-options"),
            HeaderValue::from_static("DENY"),
        ))
        .layer(SetResponseHeaderLayer::overriding(
            HeaderName::from_static("referrer-policy"),
            HeaderValue::from_static("no-referrer"),
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&guard_state),
            gateway_mutation_guard,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&guard_state),
            gateway_auth_guard,
        ))
        .layer(middleware::from_fn_with_state(
            guard_state,
            gateway_host_guard,
        ))
}

async fn healthz() -> impl IntoResponse {
    axum::Json(json!({
        "status": "ok",
        "protocol": PROTOCOL_VERSION,
        "version": crate::CRATE_VERSION
    }))
}

/// Maximum time `/readyz` waits for the blocking SQLite readiness query.
const READYZ_DB_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum number of concurrent `/readyz` blocking SQLite probes permitted so
/// an unauthenticated probe flood during a DB stall cannot exhaust Tokio's
/// shared blocking thread pool.
const READYZ_MAX_CONCURRENT_PROBES: usize = 2;

async fn probe_ready_blocking<F>(
    permits: &Arc<tokio::sync::Semaphore>,
    timeout: Duration,
    check: F,
) -> bool
where
    F: FnOnce() -> HermesResult<()> + Send + 'static,
{
    let Ok(permit) = Arc::clone(permits).try_acquire_owned() else {
        tracing::warn!("gateway readiness probe saturated");
        return false;
    };
    let mut task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        check()
    });
    match tokio::time::timeout(timeout, &mut task).await {
        Ok(Ok(Ok(()))) => true,
        Ok(Ok(Err(error))) => {
            tracing::warn!(%error, "gateway readiness probe failed");
            false
        }
        Ok(Err(error)) => {
            tracing::warn!(%error, "gateway readiness probe task failed");
            false
        }
        Err(_) => {
            task.abort();
            tracing::warn!(
                timeout_ms = timeout.as_millis(),
                "gateway readiness probe timed out"
            );
            false
        }
    }
}

async fn readyz(State(state): State<Arc<RuntimeState>>) -> Response {
    let store = Arc::clone(&state.store);
    let sqlite_ok = probe_ready_blocking(&state.readyz_probes, READYZ_DB_TIMEOUT, move || {
        store.check_ready()
    })
    .await;
    let Some(health) = state.telegram_health.as_ref() else {
        return if sqlite_ok {
            (
                StatusCode::OK,
                axum::Json(json!({
                    "status": "ok",
                    "sqlite": "ready"
                })),
            )
                .into_response()
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(json!({
                    "status": "unavailable",
                    "sqlite": "unavailable"
                })),
            )
                .into_response()
        };
    };
    let tg = health.status();
    let ready = sqlite_ok && tg.is_ready();
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        axum::Json(json!({
            "status": if ready { "ok" } else { "unavailable" },
            "sqlite": if sqlite_ok { "ready" } else { "unavailable" },
            "telegram": tg.as_str()
        })),
    )
        .into_response()
}

/// Check bearer credentials with constant-time equality.
pub fn bearer_authorized(headers: &HeaderMap, expected: Option<&Zeroizing<String>>) -> bool {
    let Some(expected) = expected else {
        return true;
    };
    let Some(header) = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let mut fields = header.split_whitespace();
    let (Some(scheme), Some(token), None) = (fields.next(), fields.next(), fields.next()) else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer")
        && Redactor::constant_time_eq(token.as_bytes(), expected.as_bytes())
}

pub(crate) fn require_auth(state: &RuntimeState, headers: &HeaderMap) -> Result<(), Response> {
    if bearer_authorized(headers, state.bearer_token.as_ref()) {
        Ok(())
    } else {
        Err(error_response(StatusCode::UNAUTHORIZED, "Unauthorized"))
    }
}

/// Stable principal name for one authenticated transport. Each transport gets
/// its own namespace; the bearer digest keeps the secret out of audit fields.
pub(crate) fn authenticated_principal(state: &RuntimeState, transport: &str) -> String {
    match state.bearer_token.as_ref() {
        Some(token) => {
            let digest = Sha256::digest(token.as_bytes());
            format!("{transport}:{}", &hex::encode(digest)[..32])
        }
        None => format!("{transport}:anonymous"),
    }
}

pub(crate) fn has_json_content_type(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(CONTENT_TYPE).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return false;
    };
    let Ok(raw) = value.to_str() else {
        return false;
    };
    let mut parts = raw.split(';');
    let Some(essence) = parts.next() else {
        return false;
    };
    if !essence.trim().eq_ignore_ascii_case("application/json") {
        return false;
    }
    parts.all(|param| {
        let param = param.trim();
        if param.is_empty() {
            return true;
        }
        match param.split_once('=') {
            Some((name, value)) if name.trim().eq_ignore_ascii_case("charset") => {
                value.trim().trim_matches('"').eq_ignore_ascii_case("utf-8")
            }
            _ => true,
        }
    })
}

pub(crate) async fn v1_request_guard(
    State(state): State<Arc<RuntimeState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(response) = require_auth(&state, request.headers()) {
        return response;
    }
    if !request_origin_allowed(request.headers(), &state) {
        return error_response(StatusCode::FORBIDDEN, "Forbidden origin");
    }
    if request.method() == Method::POST && !has_json_content_type(request.headers()) {
        return error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    next.run(request).await
}

async fn models(State(state): State<Arc<RuntimeState>>) -> Response {
    let model = Redactor::redact_text(&state.agent.current_model(), state.secrets());
    (
        StatusCode::OK,
        axum::Json(json!({
            "object": "list",
            "data": [{
                "id": model,
                "object": "model",
                "created": 0,
                "owned_by": "hermes"
            }]
        })),
    )
        .into_response()
}

fn parse_openai_chat_request(
    payload: &Bytes,
    state: &RuntimeState,
) -> Result<(Value, String, String), Response> {
    let Ok(request) = serde_json::from_slice::<Value>(payload) else {
        return Err(error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON request body",
            state.secrets(),
        ));
    };
    let validating: Result<crate::protocol::OpenAiChatRequest, _> =
        serde_json::from_value(request.clone());
    if validating.is_err() {
        return Err(error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid chat completion request",
            state.secrets(),
        ));
    }
    let raw_model = request.get("model").and_then(Value::as_str);
    if let Some(model) = raw_model
        && let Err(message) = validate_model_name(model)
    {
        return Err(error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            message,
            state.secrets(),
        ));
    }
    let model = raw_model
        .filter(|model| !model.trim().is_empty())
        .unwrap_or("hermes")
        .to_owned();
    let prompt = openai_prompt(&request).map_err(|message| {
        error_response_with_secrets(StatusCode::BAD_REQUEST, message, state.secrets())
    })?;
    Ok((request, model, prompt))
}

fn openai_chat_response(
    response_id: &str,
    model: &str,
    output: &TurnOutput,
    secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    let mut redacted_output = output.clone();
    redacted_output.content = redact_with_secret_scopes(
        output.content.clone(),
        secrets,
        profile_secrets,
        |text, secrets| Redactor::redact_text(&text, secrets),
    );
    let value = openai_response_value(response_id, model, &redacted_output);
    match serde_json::from_value::<OpenAiChatResponse>(value) {
        Ok(response) => (StatusCode::OK, axum::Json(response)).into_response(),
        Err(_) => error_response_with_secrets(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Internal serialization error",
            secrets,
        ),
    }
}

/// Derive the authenticated principal and opaque turn capability for one HTTP
/// turn. Control requests must present the same `x-hermes-turn-id` capability
/// as the turn that parked the approval; missing or mismatched capabilities
/// resolve to a non-matching turn and therefore fail closed.
pub(crate) fn http_turn_approval_context(
    state: &RuntimeState,
    headers: &HeaderMap,
    immediate_control: bool,
) -> TurnApprovalContext {
    let requested_turn_id = headers
        .get("x-hermes-turn-id")
        .and_then(|value| value.to_str().ok())
        .filter(|value| {
            !value.is_empty() && value.len() <= 128 && !value.chars().any(char::is_control)
        })
        .map(str::to_owned);
    TurnApprovalContext {
        principal: authenticated_principal(state, "http"),
        turn_id: if immediate_control {
            requested_turn_id.unwrap_or_else(|| "missing-control-turn".to_owned())
        } else {
            requested_turn_id.unwrap_or_else(|| Uuid::new_v4().simple().to_string())
        },
        display_kind: None,
    }
}

async fn chat_completions(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    payload: Bytes,
) -> Response {
    if let Err(refusal) = state.check_write_allowed() {
        return refusal.http_response();
    }
    if shutdown_requested(state.shutdown.as_ref()) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "Gateway is shutting down");
    }
    if !state.config.enable_openai_api {
        return error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    let (request, model, prompt) = match parse_openai_chat_request(&payload, &state) {
        Ok(parsed) => parsed,
        Err(response) => return response,
    };
    let immediate_control = matches!(
        control_action(&prompt),
        ControlAction::Stop
            | ControlAction::Approve(_)
            | ControlAction::ApproveAll(_)
            | ControlAction::Approvals(_)
    );
    let turn_permit = if immediate_control {
        None
    } else {
        match Arc::clone(&state.turn_permits).try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return error_response_with_secrets(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Too many concurrent turns",
                    state.secrets(),
                );
            }
        }
    };
    let session_id = headers
        .get("x-hermes-session-id")
        .and_then(|value| value.to_str().ok())
        .filter(|value| valid_session_id(value))
        .map_or_else(SessionId::generate, |value| SessionId(value.to_owned()));
    if !immediate_control
        && let Err(error) = ensure_session_for_agent(&state, &session_id, "openai", &model).await
    {
        return hermes_error(&error, state.secrets());
    }
    let approval_context = http_turn_approval_context(&state, &headers, immediate_control);
    let response_id = format!("chatcmpl-{}", Uuid::new_v4());
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        stream_chat(
            state,
            session_id,
            prompt,
            &model,
            &response_id,
            turn_permit,
            approval_context,
        )
    } else {
        let _turn_permit = turn_permit;
        match run_controlled_turn_with_broker_and_context(
            state.agent.clone(),
            state.controls.clone(),
            state.approval_broker.clone(),
            session_id,
            prompt,
            None,
            approval_context,
        )
        .await
        {
            Ok(output) => {
                let profile_secrets = state.agent.profile_secrets();
                openai_chat_response(
                    &response_id,
                    &model,
                    &output,
                    state.secrets(),
                    profile_secrets.as_deref(),
                )
            }
            Err(error) => {
                let profile_secrets = state.agent.profile_secrets();
                hermes_error_with_secret_scopes(&error, state.secrets(), profile_secrets.as_deref())
            }
        }
    }
}

/// Build a prompt containing prior conversation context and a clear final user
/// request, or return a validation message for an empty transcript.
pub(crate) fn openai_prompt(request: &Value) -> Result<String, String> {
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "messages must be an array".to_owned())?;
    let contents: Vec<(&str, String)> = messages
        .iter()
        .filter_map(|message| {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let content = message_content(message.get("content"));
            (!content.is_empty()).then_some((role, content))
        })
        .collect();
    let final_index = contents
        .iter()
        .rposition(|(role, _)| *role == "user")
        .or_else(|| contents.len().checked_sub(1))
        .ok_or_else(|| "at least one message with textual content is required".to_owned())?;
    let (_, final_request) = &contents[final_index];
    let context = contents[..final_index]
        .iter()
        .map(|(role, content)| format!("{role}: {content}"))
        .collect::<Vec<_>>()
        .join("\n");
    if context.is_empty() {
        Ok(final_request.clone())
    } else {
        Ok(format!(
            "Conversation context:\n{context}\n\nCurrent user request:\n{final_request}"
        ))
    }
}

fn message_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn stream_chat(
    state: Arc<RuntimeState>,
    session_id: SessionId,
    prompt: String,
    model: &str,
    response_id: &str,
    turn_permit: Option<tokio::sync::OwnedSemaphorePermit>,
    approval_context: TurnApprovalContext,
) -> Response {
    let immediate_control = matches!(
        control_action(&prompt),
        ControlAction::Stop
            | ControlAction::Approve(_)
            | ControlAction::ApproveAll(_)
            | ControlAction::Approvals(_)
    );
    let prebooked = if immediate_control {
        None
    } else {
        match state.controls.begin(session_id.clone()) {
            Ok(prebooked) => Some(prebooked),
            Err(error) => return hermes_error(&error, state.secrets()),
        }
    };
    let generation = prebooked.as_ref().map(|(_, active)| active.generation);
    let (events_tx, events_rx) = mpsc::channel::<AgentEvent>(TURN_EVENT_CHANNEL_CAPACITY);
    let (result_tx, result_rx) = oneshot::channel::<HermesResult<TurnOutput>>();
    let turn_completed = Arc::new(AtomicBool::new(false));
    let controls = Arc::clone(&state.controls);
    let redaction_secrets = Arc::clone(&state.redaction_secrets);
    let profile_secrets = state.agent.profile_secrets();
    let shutdown = state.shutdown.clone();
    let sse_capacity = state.sse_output_capacity;
    let send_timeout = state.stream_send_timeout;
    let turn_task = {
        let turn_session_id = session_id.clone();
        let turn_completed = Arc::clone(&turn_completed);
        tokio::spawn(async move {
            let _turn_permit = turn_permit;
            let result = if let Some(prebooked) = prebooked {
                run_controlled_turn_prebooked_with_broker_and_context(
                    state.agent.clone(),
                    state.controls.clone(),
                    state.approval_broker.clone(),
                    turn_session_id,
                    prompt,
                    Some(events_tx),
                    prebooked,
                    approval_context,
                )
                .await
            } else {
                run_controlled_turn_with_broker_and_context(
                    state.agent.clone(),
                    state.controls.clone(),
                    state.approval_broker.clone(),
                    turn_session_id,
                    prompt,
                    Some(events_tx),
                    approval_context,
                )
                .await
            };
            turn_completed.store(true, Ordering::Release);
            let _ = result_tx.send(result);
        })
    };
    let (done_tx, done_rx) = mpsc::channel::<String>(sse_capacity);
    let cancel_target =
        generation.map(|gen_id| (Arc::clone(&controls), session_id.clone(), gen_id));
    let forward_task = tokio::spawn(forward_openai_events(
        events_rx,
        result_rx,
        done_tx,
        response_id.to_owned(),
        model.to_owned(),
        shutdown,
        send_timeout,
        cancel_target,
        redaction_secrets,
        profile_secrets,
    ));
    let guard = SseStreamGuard {
        controls,
        session_id,
        generation,
        turn: turn_task.abort_handle(),
        forward: forward_task.abort_handle(),
        turn_completed,
        completed: false,
    };
    let initial = Some(openai_chunk(
        response_id,
        model,
        Some("assistant"),
        None,
        None,
    ));
    let body = stream::unfold(
        (initial, done_rx, false, guard),
        |(initial, mut receiver, finished, mut guard)| async move {
            if finished {
                return None;
            }
            if let Some(initial) = initial {
                return Some((
                    Ok::<Event, Infallible>(sse(initial)),
                    (None, receiver, false, guard),
                ));
            }
            receiver.recv().await.map(|data| {
                let finished = data == "[DONE]";
                guard.completed = finished;
                (
                    Ok::<Event, Infallible>(sse(data)),
                    (None, receiver, finished, guard),
                )
            })
        },
    );
    Sse::new(body).into_response()
}

struct SseStreamGuard {
    controls: Arc<TurnControls>,
    session_id: SessionId,
    generation: Option<u64>,
    turn: tokio::task::AbortHandle,
    forward: tokio::task::AbortHandle,
    turn_completed: Arc<AtomicBool>,
    completed: bool,
}

impl Drop for SseStreamGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        if !self.turn_completed.load(Ordering::Acquire) {
            if let Some(generation) = self.generation {
                let _ = self
                    .controls
                    .cancel_generation(&self.session_id, generation);
            }
            self.turn.abort();
        }
        self.forward.abort();
    }
}

async fn send_bounded<T>(
    sender: &mpsc::Sender<T>,
    item: T,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) -> bool {
    if shutdown_requested(shutdown.as_ref()) {
        return false;
    }
    tokio::select! {
        () = wait_for_optional_shutdown(shutdown), if shutdown.is_some() => false,
        result = tokio::time::timeout(send_timeout, sender.send(item)) => {
            matches!(result, Ok(Ok(())))
        }
    }
}

type TurnCancelTarget = (Arc<TurnControls>, SessionId, u64);

fn cancel_turn_target(target: Option<&TurnCancelTarget>) {
    if let Some((controls, session_id, generation)) = target {
        let _ = controls.cancel_generation(session_id, *generation);
    }
}

#[allow(clippy::too_many_arguments)]
async fn forward_openai_events(
    mut events: mpsc::Receiver<AgentEvent>,
    result: oneshot::Receiver<HermesResult<TurnOutput>>,
    output: mpsc::Sender<String>,
    id: String,
    model: String,
    mut shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    cancel_target: Option<TurnCancelTarget>,
    redaction_secrets: Arc<SecretScope>,
    profile_secrets: Option<Arc<SecretScope>>,
) {
    let mut reply_id = id;
    let mut reply_stream = crate::stream::ReplySegmentTracker::default();
    let mut redactor =
        StreamingDeltaRedactor::new(Some(redaction_secrets.as_ref()), profile_secrets.as_deref());
    while let Some(event) = tokio::select! {
        () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
        event = events.recv() => event,
    } {
        match event {
            AgentEvent::TextDelta { delta } => {
                let Some(delta) = redactor.push(&delta) else {
                    continue;
                };
                let _ = reply_stream.record_delta(&delta);
                let chunk = openai_chunk(&reply_id, &model, None, Some(&delta), None);
                if !send_bounded(&output, chunk, &mut shutdown, send_timeout).await {
                    cancel_turn_target(cancel_target.as_ref());
                    return;
                }
            }
            AgentEvent::ReplySegmentSealed { next_segment, .. } => {
                if let Some(delta) = redactor.finish() {
                    let _ = reply_stream.record_delta(&delta);
                    let chunk = openai_chunk(&reply_id, &model, None, Some(&delta), None);
                    if !send_bounded(&output, chunk, &mut shutdown, send_timeout).await {
                        cancel_turn_target(cancel_target.as_ref());
                        return;
                    }
                }
                if let Some(sealed) = reply_stream.seal_before_follow_up(next_segment) {
                    let stop_chunk = openai_chunk(&reply_id, &model, None, None, Some("stop"));
                    if !send_bounded(&output, stop_chunk, &mut shutdown, send_timeout).await {
                        cancel_turn_target(cancel_target.as_ref());
                        return;
                    }
                    reply_id = format!("{reply_id}-reply-{}", sealed.next_segment);
                    let start_chunk =
                        openai_chunk(&reply_id, &model, Some("assistant"), None, None);
                    if !send_bounded(&output, start_chunk, &mut shutdown, send_timeout).await {
                        cancel_turn_target(cancel_target.as_ref());
                        return;
                    }
                }
            }
            _ => {}
        }
    }
    if shutdown_requested(shutdown.as_ref()) {
        cancel_turn_target(cancel_target.as_ref());
        return;
    }
    if let Some(delta) = redactor.finish() {
        let chunk = openai_chunk(&reply_id, &model, None, Some(&delta), None);
        if !send_bounded(&output, chunk, &mut shutdown, send_timeout).await {
            cancel_turn_target(cancel_target.as_ref());
            return;
        }
    }
    let terminal = match tokio::select! {
        () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
        outcome = result => outcome.ok(),
    } {
        Some(Ok(_)) => openai_chunk(&reply_id, &model, None, None, Some("stop")),
        Some(Err(error)) => {
            let message = redact_with_secret_scopes(
                sanitize_hermes_error_message(&error),
                Some(redaction_secrets.as_ref()),
                profile_secrets.as_deref(),
                |text, secrets| Redactor::redact_text(&text, secrets),
            );
            json!({ "error": { "message": message, "type": "agent_error" } }).to_string()
        }
        None if shutdown_requested(shutdown.as_ref()) => {
            cancel_turn_target(cancel_target.as_ref());
            return;
        }
        None => json!({ "error": { "message": "agent turn ended without a result", "type": "agent_error" } }).to_string(),
    };
    if send_bounded(&output, terminal, &mut shutdown, send_timeout).await {
        let _ = send_bounded(&output, "[DONE]".to_owned(), &mut shutdown, send_timeout).await;
    } else {
        cancel_turn_target(cancel_target.as_ref());
    }
}

fn sse(data: String) -> Event {
    Event::default().data(data)
}

fn openai_chunk(
    id: &str,
    model: &str,
    role: Option<&str>,
    content: Option<&str>,
    finish: Option<&str>,
) -> String {
    let mut delta = json!({});
    if let Some(role) = role {
        delta["role"] = json!(role);
    }
    if let Some(content) = content {
        delta["content"] = json!(content);
    }
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": OffsetDateTime::now_utc().unix_timestamp(),
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
    })
    .to_string()
}

fn openai_response_value(id: &str, model: &str, output: &TurnOutput) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": OffsetDateTime::now_utc().unix_timestamp(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": output.content },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": output.usage.input_tokens,
            "completion_tokens": output.usage.output_tokens,
            "total_tokens": output.usage.total()
        }
    })
}

fn is_loopback_host(host: &str) -> bool {
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    host.eq_ignore_ascii_case("localhost")
        || unbracketed
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

pub(crate) fn request_origin_allowed(headers: &HeaderMap, state: &RuntimeState) -> bool {
    let mut origins = headers.get_all(axum::http::header::ORIGIN).iter();
    let Some(origin) = origins.next() else {
        return true;
    };
    if origins.next().is_some() {
        return false;
    }
    let mut hosts = headers.get_all(axum::http::header::HOST).iter();
    let (Some(host), None) = (hosts.next(), hosts.next()) else {
        return false;
    };
    let (Ok(origin_str), Ok(host_str)) = (origin.to_str(), host.to_str()) else {
        return false;
    };
    let Some((scheme, rest)) = origin_str.split_once("://") else {
        return false;
    };
    let Some(default_port) = (match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }) else {
        return false;
    };
    if rest.is_empty() || rest.contains(['/', '?', '#', '@']) || host_str.contains('@') {
        return false;
    }
    let (Ok(authority), Ok(host)) = (
        rest.parse::<axum::http::uri::Authority>(),
        host_str.parse::<axum::http::uri::Authority>(),
    ) else {
        return false;
    };
    if !authority.host().eq_ignore_ascii_case(host.host())
        || authority.port_u16().unwrap_or(default_port) != host.port_u16().unwrap_or(default_port)
    {
        return false;
    }
    if state.bearer_token.is_none() {
        if is_loopback_host(&state.config.bind) {
            return is_loopback_host(authority.host());
        }
        if is_loopback_host(authority.host()) {
            return true;
        }
        return state
            .config
            .bind
            .parse::<IpAddr>()
            .ok()
            .filter(|ip| !ip.is_unspecified())
            .is_some_and(|bound_ip| {
                let unbracketed = authority
                    .host()
                    .strip_prefix('[')
                    .and_then(|inner| inner.strip_suffix(']'))
                    .unwrap_or_else(|| authority.host());
                unbracketed.parse::<IpAddr>().ok() == Some(bound_ip)
            });
    }
    true
}

/// Normalize one `Host` value or configured hostname into a bare lowercase
/// hostname (IPv6 brackets and optional port removed).
fn normalize_gateway_host(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|character| matches!(character, '@' | '/' | '?' | '#'))
    {
        return None;
    }
    let authority = trimmed.parse::<axum::http::uri::Authority>().ok()?;
    let host = authority.host();
    if host.is_empty() {
        return None;
    }
    let host = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host)
        .trim_end_matches('.')
        .to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

fn configured_gateway_allowed_hosts() -> Vec<String> {
    std::env::var("HERMES_GATEWAY_ALLOWED_HOSTS")
        .ok()
        .map_or_default(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|host| !host.is_empty())
                .map(str::to_owned)
                .collect()
        })
}

fn gateway_allowed_hosts(bind: &str, extra: &[String]) -> HashSet<String> {
    let mut allowed = HashSet::from([
        "localhost".to_owned(),
        "127.0.0.1".to_owned(),
        "::1".to_owned(),
    ]);
    if let Some(bind) = normalize_gateway_host(bind) {
        allowed.insert(bind);
    }
    for host in extra {
        if let Some(host) = normalize_gateway_host(host) {
            allowed.insert(host);
        }
    }
    allowed
}

/// True only for one syntactically valid `Host` whose bare hostname is
/// explicitly allowed. Missing, duplicate, userinfo-bearing, or foreign hosts
/// fail closed.
pub(crate) fn host_header_allowed(
    headers: &HeaderMap,
    bind: &str,
    extra_allowed_hosts: &[String],
) -> bool {
    let mut hosts = headers.get_all(axum::http::header::HOST).iter();
    let (Some(host), None) = (hosts.next(), hosts.next()) else {
        return false;
    };
    let Ok(host) = host.to_str() else {
        return false;
    };
    let Some(host) = normalize_gateway_host(host) else {
        return false;
    };
    gateway_allowed_hosts(bind, extra_allowed_hosts).contains(&host)
}

async fn gateway_host_guard(
    State(state): State<Arc<RuntimeState>>,
    request: Request,
    next: Next,
) -> Response {
    if host_header_allowed(request.headers(), &state.config.bind, &state.allowed_hosts) {
        next.run(request).await
    } else {
        error_response(StatusCode::FORBIDDEN, "Forbidden host")
    }
}

fn gateway_route_requires_bearer_auth(method: &Method, path: &str) -> bool {
    if path == "/api/ws" || path == "/ws" {
        // Browser WebSockets authenticate with the first JSON-RPC frame.
        return false;
    }
    if path.starts_with(crate::peer_files::PEER_PREFIX) {
        // Peer routes verify the signed peer pass and its scopes themselves;
        // the gateway bearer is deliberately not accepted there.
        return false;
    }
    if *method == Method::GET && path == "/api/status" {
        // The status handler emits only its signed-out liveness/peer-pass
        // projection unless it verifies the gateway bearer itself.
        return false;
    }
    path == "/v1" || path.starts_with("/v1/") || path == "/api" || path.starts_with("/api/")
}

async fn gateway_auth_guard(
    State(state): State<Arc<RuntimeState>>,
    request: Request,
    next: Next,
) -> Response {
    if !gateway_route_requires_bearer_auth(request.method(), request.uri().path()) {
        return next.run(request).await;
    }
    if let Err(response) = require_auth(&state, request.headers()) {
        return response;
    }
    next.run(request).await
}

/// Reject every HTTP mutation while the shared write guard refuses writes.
async fn gateway_mutation_guard(
    State(state): State<Arc<RuntimeState>>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    let mutation = matches!(
        *request.method(),
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    if mutation
        && (path.starts_with("/api/") || path.starts_with("/v1/"))
        && let Err(refusal) = state.check_write_allowed()
    {
        return refusal.http_response();
    }
    next.run(request).await
}

fn is_valid_json_rpc_id(id: &Value) -> bool {
    match id {
        Value::Null => true,
        Value::Number(number) => {
            number.is_i64() || number.is_u64() || number.as_f64().is_some_and(f64::is_finite)
        }
        Value::String(text) => text.len() <= MAX_JSON_RPC_ID_BYTES,
        Value::Bool(_) | Value::Array(_) | Value::Object(_) => false,
    }
}

async fn websocket_upgrade(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    if shutdown_requested(state.shutdown.as_ref()) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "Gateway is shutting down");
    }
    if !request_origin_allowed(&headers, &state) {
        return error_response(StatusCode::FORBIDDEN, "Forbidden WebSocket origin");
    }
    let authenticated = if let Some(expected) = state.bearer_token.as_ref() {
        if headers.contains_key(AUTHORIZATION) {
            if bearer_authorized(&headers, Some(expected)) {
                true
            } else {
                return error_response(StatusCode::UNAUTHORIZED, "Unauthorized");
            }
        } else {
            // Browser WebSocket clients cannot attach custom Authorization headers;
            // allow upgrade into an unauthenticated state gated by a first-frame `auth` RPC.
            false
        }
    } else {
        true
    };
    let Ok(conn_permit) = Arc::clone(&state.ws_conn_permits).try_acquire_owned() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Too many WebSocket connections",
        );
    };
    let preauth_permit = if authenticated {
        None
    } else {
        match Arc::clone(&state.ws_preauth_permits).try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Too many unauthenticated WebSocket connections",
                );
            }
        }
    };
    upgrade
        .max_message_size(WS_MAX_MESSAGE_BYTES)
        .max_frame_size(WS_MAX_FRAME_BYTES)
        .on_upgrade(move |socket| {
            serve_websocket(state, socket, authenticated, conn_permit, preauth_permit)
        })
        .into_response()
}

fn verify_ws_auth_token(params: &Value, state: &RuntimeState) -> bool {
    let Some(expected) = state.bearer_token.as_ref() else {
        return true;
    };
    params
        .get("token")
        .and_then(Value::as_str)
        .is_some_and(|provided| {
            Redactor::constant_time_eq(provided.as_bytes(), expected.as_bytes())
        })
}

fn handle_ws_auth_frame(value: &Value, state: &RuntimeState) -> (bool, Value) {
    let response_id = value.get("id").cloned().unwrap_or(Value::Null);
    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return (
            false,
            ws_rpc_error(response_id, -32001, "Unauthorized", None, state.secrets()),
        );
    }
    if value.get("method").and_then(Value::as_str) != Some("auth") {
        return (
            false,
            ws_rpc_error(response_id, -32001, "Unauthorized", None, state.secrets()),
        );
    }
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    if verify_ws_auth_token(&params, state) {
        (
            true,
            ws_rpc_result(response_id, json!({ "authenticated": true })),
        )
    } else {
        (
            false,
            ws_rpc_error(response_id, -32001, "Unauthorized", None, state.secrets()),
        )
    }
}

struct WsCompressState {
    lanes: CompressLanes,
    queued: HashMap<String, VecDeque<Value>>,
    completions_tx: mpsc::UnboundedSender<String>,
}

impl WsCompressState {
    fn new() -> (Self, mpsc::UnboundedReceiver<String>) {
        let (completions_tx, completions_rx) = mpsc::unbounded_channel();
        (
            Self {
                lanes: CompressLanes::new(),
                queued: HashMap::new(),
                completions_tx,
            },
            completions_rx,
        )
    }
}

fn lane_frame_for_value(value: &Value) -> Option<LaneFrame> {
    let method = value.get("method")?.as_str()?;
    let params = value.get("params");
    let session_id = params
        .and_then(|params| params.get("session_id").or_else(|| params.get("sessionId")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|session_id| !session_id.is_empty())
        .map(str::to_owned);
    let operation = params
        .and_then(|params| params.get("operation"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let request_id = match value.get("id") {
        Some(Value::String(id)) => id.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => String::new(),
    };
    Some(LaneFrame {
        method: method.to_owned(),
        session_id,
        operation,
        request_id,
    })
}

fn prepare_ws_compress_session(
    value: &Value,
    state: &RuntimeState,
    connection: &mut WsConnectionState,
) -> Result<SessionId, Value> {
    let response_id = value.get("id").cloned().unwrap_or(Value::Null);
    if let Err(refusal) = state.check_ws_write_allowed("session.mutate") {
        return Err(ws_rpc_error(
            response_id,
            refusal.ws_code(),
            refusal.ws_reason(),
            Some(json!({ "reason": refusal.ws_reason() })),
            state.secrets(),
        ));
    }
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    let session_id = match required_ws_session(&params) {
        Ok(session_id) => session_id,
        Err((code, message)) => {
            return Err(ws_rpc_error(
                response_id,
                code,
                &message,
                None,
                state.secrets(),
            ));
        }
    };
    if params.get("operation").and_then(Value::as_str) != Some("compress") {
        return Err(ws_rpc_error(
            response_id,
            -32602,
            "session.mutate supports operation compress",
            None,
            state.secrets(),
        ));
    }
    if let Err((code, message)) =
        ensure_ws_request_ownership("session.mutate", &params, state, connection.conn_id)
    {
        return Err(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    if let Err((code, message)) = connection.claim(&session_id) {
        return Err(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    Ok(session_id)
}

fn spawn_ws_compress_task(
    state: Arc<RuntimeState>,
    outgoing: SharedSender,
    session_id: SessionId,
    response_id: Value,
    completions_tx: mpsc::UnboundedSender<String>,
) {
    tokio::spawn(async move {
        let (cancel_guard, cancel_rx) = if let Some(shutdown) = state.shutdown.as_ref() {
            (None, shutdown.clone())
        } else {
            let (sender, receiver) = watch::channel(false);
            (Some(sender), receiver)
        };
        let result = state.agent.compact_session(&session_id, cancel_rx).await;
        drop(cancel_guard);
        let response = match result {
            Ok(summary) => ws_rpc_result(
                response_id,
                json!({
                    "session_id": session_id,
                    "compressed": summary.compressed,
                    "before_messages": summary.before_messages,
                    "after_messages": summary.after_messages,
                }),
            ),
            Err(HermesError::Conflict(_)) => ws_rpc_error(
                response_id,
                -32009,
                "Session is busy or changed concurrently",
                None,
                state.secrets(),
            ),
            Err(HermesError::NotFound(_)) => ws_rpc_error(
                response_id,
                -32004,
                "Session not found",
                None,
                state.secrets(),
            ),
            Err(HermesError::Validation(_)) => ws_rpc_error(
                response_id,
                -32602,
                "Session compaction is unavailable",
                None,
                state.secrets(),
            ),
            Err(error) => ws_rpc_error(
                response_id,
                -32603,
                &sanitize_hermes_error_message(&error),
                None,
                state.secrets(),
            ),
        };
        let mut shutdown = state.shutdown.clone();
        let _ = send_bounded(
            &outgoing,
            ws_text(&response),
            &mut shutdown,
            state.stream_send_timeout,
        )
        .await;
        let _ = completions_tx.send(session_id.as_str().to_owned());
    });
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_ws_authenticated_frame(
    value: &Value,
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    conn_turn_permits: &Arc<tokio::sync::Semaphore>,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    read_admission: &Arc<tokio::sync::Semaphore>,
    read_running: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    connection: &mut WsConnectionState,
    compress: &mut WsCompressState,
) -> bool {
    // Live dispatch executes turns immediately rather than queueing them for a
    // successor owner, so `prompt.submit` is refused during a drain even
    // though upstream's restart-wait allowlist keeps it open.
    if let Some(method) = value.get("method").and_then(Value::as_str)
        && value.get("jsonrpc").and_then(Value::as_str) == Some("2.0")
        && crate::drain_control::ws_method_refused_in_live_drain(
            state.drain_requested(),
            method,
            false,
        )
    {
        let response_id = value.get("id").cloned().unwrap_or(Value::Null);
        let response = ws_rpc_error(
            response_id,
            4001,
            "runtime_draining",
            Some(json!({ "reason": "runtime_draining" })),
            state.secrets(),
        );
        return outgoing.try_send(ws_text(&response)).is_ok();
    }
    if let Some(frame) = lane_frame_for_value(value) {
        let session_key = frame.session_id.clone();
        let starts = starts_compress(frame.method.as_str(), frame.operation.as_deref());
        let lane_active = session_key
            .as_deref()
            .is_some_and(|session_id| compress.lanes.is_active(session_id));
        if (starts || lane_active) && !compress.lanes.overtakes(&frame) {
            if starts && !lane_active {
                match prepare_ws_compress_session(value, state, connection) {
                    Ok(session_id) => {
                        compress.lanes.hold(frame);
                        let response_id = value.get("id").cloned().unwrap_or(Value::Null);
                        spawn_ws_compress_task(
                            Arc::clone(state),
                            outgoing.clone(),
                            session_id,
                            response_id,
                            compress.completions_tx.clone(),
                        );
                    }
                    Err(response) => {
                        let _ = outgoing.try_send(ws_text(&response));
                    }
                }
                return true;
            }
            if compress.lanes.hold(frame)
                && let Some(session_id) = session_key
            {
                compress
                    .queued
                    .entry(session_id)
                    .or_default()
                    .push_back(value.clone());
            }
            return true;
        }
    }
    if dispatch_ws_read(
        value,
        state,
        outgoing,
        read_admission,
        read_running,
        tasks,
        connection.conn_id,
    ) {
        return true;
    }
    if let Some(response) = handle_ws_request(
        value,
        state,
        outgoing,
        conn_turn_permits,
        conn_control_permits,
        tasks,
        connection,
    )
    .await
    {
        return outgoing.try_send(ws_text(&response)).is_ok();
    }
    true
}

#[allow(clippy::too_many_lines)]
async fn serve_websocket(
    state: Arc<RuntimeState>,
    socket: WebSocket,
    mut authenticated: bool,
    _conn_permit: tokio::sync::OwnedSemaphorePermit,
    mut preauth_permit: Option<tokio::sync::OwnedSemaphorePermit>,
) {
    let mut connection = WsConnectionState::new(&state);
    let (mut compress, mut compress_completed_rx) = WsCompressState::new();
    let (mut writer, mut reader) = socket.split();
    let (outgoing_tx, mut outgoing_rx) = mpsc::channel::<WsMessage>(state.ws_outgoing_capacity);
    let (writer_closed_tx, mut writer_closed_rx) = oneshot::channel::<()>();
    let mut writer_shutdown = state.shutdown.clone();
    let writer_send_timeout = state.stream_send_timeout;
    let mut writer_task = tokio::spawn(async move {
        loop {
            if shutdown_requested(writer_shutdown.as_ref()) {
                break;
            }
            let next = tokio::select! {
                () = wait_for_optional_shutdown(&mut writer_shutdown), if writer_shutdown.is_some() => None,
                message = outgoing_rx.recv() => message,
            };
            let Some(message) = next else {
                break;
            };
            let sent = tokio::select! {
                () = wait_for_optional_shutdown(&mut writer_shutdown), if writer_shutdown.is_some() => false,
                result = tokio::time::timeout(writer_send_timeout, writer.send(message)) => {
                    matches!(result, Ok(Ok(())))
                }
            };
            if !sent {
                break;
            }
        }
        drop(outgoing_rx);
        let _ = writer_closed_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), writer.close()).await;
    });

    let mut tasks = JoinSet::new();
    let mut shutdown = state.shutdown.clone();
    let conn_turn_permits = Arc::new(tokio::sync::Semaphore::new(
        state.max_concurrent_turns_per_conn,
    ));
    let conn_control_permits = Arc::new(tokio::sync::Semaphore::new(
        state.max_concurrent_ws_controls_per_conn,
    ));
    let read_admission = Arc::new(tokio::sync::Semaphore::new(
        WS_CONCURRENT_READ_LIMIT.saturating_add(WS_WAITING_READ_LIMIT),
    ));
    let read_running = Arc::new(tokio::sync::Semaphore::new(WS_CONCURRENT_READ_LIMIT));
    let auth_deadline = tokio::time::Instant::now() + state.ws_auth_timeout;
    let mut session_changes = state.subscribe_session_changes();
    loop {
        if shutdown_requested(shutdown.as_ref()) {
            break;
        }
        tokio::select! {
            () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => {
                break;
            }
            _ = &mut writer_closed_rx => {
                break;
            }
            () = tokio::time::sleep_until(auth_deadline), if !authenticated => {
                let response = ws_rpc_error(
                    Value::Null,
                    -32001,
                    "Unauthorized: authentication timeout",
                    None,
                    state.secrets(),
                );
                let _ = outgoing_tx.try_send(ws_text(&response));
                break;
            }
            change = session_changes.recv() => {
                match change {
                    Ok(change) if authenticated => {
                        if outgoing_tx
                            .try_send(ws_text(&session_change_notification(&change)))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = reader.next() => {
                match incoming {
                    Some(Ok(WsMessage::Text(text))) => {
                        if !authenticated && text.len() > WS_PREAUTH_MAX_FRAME_BYTES {
                            let response = ws_rpc_error(
                                Value::Null,
                                -32600,
                                "Invalid Request: pre-auth frame exceeds size limit",
                                None,
                                state.secrets(),
                            );
                            let _ = outgoing_tx.try_send(ws_text(&response));
                            break;
                        }
                        let Ok(value) = serde_json::from_str::<Value>(text.as_str()) else {
                            let response = ws_rpc_error(
                                Value::Null,
                                -32700,
                                "Parse error",
                                None,
                                state.secrets(),
                            );
                            if outgoing_tx.try_send(ws_text(&response)).is_err() || !authenticated {
                                break;
                            }
                            continue;
                        };
                        if value.get("id").is_some_and(|id| !is_valid_json_rpc_id(id)) {
                            let response = ws_rpc_error(
                                Value::Null,
                                -32600,
                                "Invalid Request: id must be null, a finite number, or a string of at most 256 bytes",
                                None,
                                state.secrets(),
                            );
                            if outgoing_tx.try_send(ws_text(&response)).is_err() || !authenticated {
                                break;
                            }
                            continue;
                        }
                        if !authenticated {
                            let (ok, response) = handle_ws_auth_frame(&value, &state);
                            if outgoing_tx.try_send(ws_text(&response)).is_err() || !ok {
                                break;
                            }
                            authenticated = true;
                            drop(preauth_permit.take());
                            continue;
                        }
                        if !dispatch_ws_authenticated_frame(
                            &value,
                            &state,
                            &outgoing_tx,
                            &conn_turn_permits,
                            &conn_control_permits,
                            &read_admission,
                            &read_running,
                            &mut tasks,
                            &mut connection,
                            &mut compress,
                        )
                        .await
                        {
                            break;
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        if outgoing_tx.try_send(WsMessage::Pong(payload)).is_err() {
                            break;
                        }
                    }
                    Some(Ok(WsMessage::Close(_)) | Err(_)) | None => break,
                    Some(Ok(_)) => {
                        let response = if authenticated {
                            ws_rpc_error(
                                Value::Null,
                                -32600,
                                "Binary frames are not JSON-RPC",
                                None,
                                state.secrets(),
                            )
                        } else {
                            ws_rpc_error(Value::Null, -32001, "Unauthorized", None, state.secrets())
                        };
                        if outgoing_tx.try_send(ws_text(&response)).is_err() || !authenticated {
                            break;
                        }
                    }
                }
            }
            Some(session_id) = compress_completed_rx.recv() => {
                let _ = compress.lanes.release(&session_id);
                let queued = compress.queued.remove(&session_id).unwrap_or_default();
                let mut alive = true;
                for frame in queued {
                    if !dispatch_ws_authenticated_frame(
                        &frame,
                        &state,
                        &outgoing_tx,
                        &conn_turn_permits,
                        &conn_control_permits,
                        &read_admission,
                        &read_running,
                        &mut tasks,
                        &mut connection,
                        &mut compress,
                    )
                    .await
                    {
                        alive = false;
                        break;
                    }
                }
                if !alive {
                    break;
                }
            }
            completed = tasks.join_next(), if !tasks.is_empty() => {
                if let Some(Err(error)) = completed
                    && !error.is_cancelled()
                {
                    tracing::warn!(%error, "WebSocket request task failed");
                }
            }
        }
    }
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    // The connection is dead once its read loop has ended and its scoped tasks
    // are aborted; release session ownership and principal tombstones before
    // the writer drain timeout, which detached turns can hold open for seconds.
    drop(connection);
    drop(outgoing_tx);
    let _ = tokio::time::timeout(Duration::from_secs(3), &mut writer_task).await;
    writer_task.abort();
}

/// Every WebSocket method that mutates durable state, a live turn, a process,
/// or an approval. `auth` is deliberately excluded: it changes only the
/// connection's authentication state.
pub(crate) const WS_MUTATING_METHODS: &[&str] = &[
    "approval.respond",
    "cron.manage",
    "detached.deliver",
    "mcp.servers.add",
    "mcp.servers.remove",
    "mcp.servers.set_api_key",
    "mcp.servers.test",
    "process.kill",
    "process.stop",
    "prompt.cancel",
    "prompt.submit",
    "rollback.restore",
    "room.create",
    "room.delete",
    "room.join",
    "room.leave",
    "session.close",
    "session.create",
    "session.delete",
    "session.interrupt",
    "session.mutate",
    "session.resume",
    "session.steer",
    "session.title",
    "skills.manage",
    "skills.reload",
    "subagent.interrupt",
    "subagent.steer",
    "turn.cancel",
    "turn.send",
    "turn.steer",
];

pub(crate) fn is_ws_mutating_method(method: &str) -> bool {
    WS_MUTATING_METHODS.contains(&method)
}

fn is_concurrent_ws_read(value: &Value) -> bool {
    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return false;
    }
    value
        .get("method")
        .and_then(Value::as_str)
        .is_some_and(|method| {
            matches!(
                method,
                "health"
                    | "session.list"
                    | "session.history"
                    | "session.status"
                    | "session.most_recent"
                    | "session.active_list"
                    | "approval.pending"
                    | "cron.list"
            ) || crate::ws_rpc::is_ws_rpc_read_method(method)
        })
}

fn dispatch_ws_read(
    value: &Value,
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    admission: &Arc<tokio::sync::Semaphore>,
    running: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    conn_id: u64,
) -> bool {
    if !is_concurrent_ws_read(value) {
        return false;
    }
    let Ok(admission_permit) = Arc::clone(admission).try_acquire_owned() else {
        if let Some(id) = value.get("id").cloned() {
            let response = ws_rpc_error(
                id,
                -32029,
                "Too many concurrent read requests",
                None,
                state.secrets(),
            );
            let _ = outgoing.try_send(ws_text(&response));
        }
        return true;
    };
    let asynchronous = value
        .get("method")
        .and_then(Value::as_str)
        .is_some_and(crate::ws_rpc::is_async_ws_rpc_read_method);
    let value = value.clone();
    let state = Arc::clone(state);
    let outgoing = outgoing.clone();
    let running = Arc::clone(running);
    tasks.spawn(async move {
        let _admission_permit = admission_permit;
        let Ok(running_permit) = running.acquire_owned().await else {
            return;
        };
        let Ok(global_read_permit) = Arc::clone(&state.read_permits).acquire_owned().await else {
            return;
        };
        let mut shutdown = state.shutdown.clone();
        let send_timeout = state.stream_send_timeout;
        if asynchronous {
            let _running_permit = running_permit;
            let _global_read_permit = global_read_permit;
            if let Some(response) =
                crate::ws_rpc::handle_ws_rpc_read_async(&value, &state, conn_id).await
            {
                let _ =
                    send_bounded(&outgoing, ws_text(&response), &mut shutdown, send_timeout).await;
            }
            return;
        }
        match tokio::task::spawn_blocking(move || {
            let _running_permit = running_permit;
            let _global_read_permit = global_read_permit;
            handle_ws_read_request(&value, &state, conn_id)
        })
        .await
        {
            Ok(Some(response)) => {
                let _ =
                    send_bounded(&outgoing, ws_text(&response), &mut shutdown, send_timeout).await;
            }
            Ok(None) => {}
            Err(error) => tracing::warn!(%error, "WebSocket read task failed"),
        }
    });
    true
}

/// Check and resolve a stored-read selector to its logical owner.
///
/// Access to the requested id is checked before storage resolution. A physical
/// local segment id then names the conversation's logical owner (the mapping
/// `session.resume` applies), whose access is checked separately when it
/// differs. The returned ownership bit is captured under the same lock as the
/// applicable access check.
pub(crate) fn ws_read_resolved_session(
    state: &RuntimeState,
    conn_id: u64,
    requested: &SessionId,
) -> Result<(SessionId, bool), (i64, String)> {
    let requested_owned = ws_session_owned_by_connection(state, conn_id, requested.as_str())?;
    let owner = crate::ws_rpc::resolved_session_owner(state, requested)?;
    let owned_by_connection = if owner.as_str() == requested.as_str() {
        requested_owned
    } else {
        ws_session_owned_by_connection(state, conn_id, owner.as_str())?
    };
    Ok((owner, owned_by_connection))
}

fn handle_ws_read_request(value: &Value, state: &Arc<RuntimeState>, conn_id: u64) -> Option<Value> {
    if !is_concurrent_ws_read(value) {
        return None;
    }
    let method = value.get("method")?.as_str()?;
    let response_id = value.get("id").cloned().unwrap_or(Value::Null);
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    #[cfg(test)]
    if let Some(hook) = state.ws_read_hook.as_ref() {
        hook(method);
    }
    if crate::ws_rpc::is_ws_rpc_read_method(method) {
        return crate::ws_rpc::handle_ws_rpc_read(value, state, conn_id);
    }
    if let Some(result) = handle_ws_session_read_request(method, &params, state, conn_id) {
        return Some(match result {
            Ok(result) => ws_rpc_result(response_id, result),
            Err((code, message)) => {
                ws_rpc_error(response_id, code, &message, None, state.secrets())
            }
        });
    }
    let result = match method {
        "health" => Ok(json!({
            "status": "ok",
            "protocol": PROTOCOL_VERSION,
            "version": crate::CRATE_VERSION
        })),
        "session.list" => {
            let limit = params
                .get("limit")
                .and_then(Value::as_u64)
                .map_or(50, |limit| limit.min(100) as usize);
            match parse_ws_offset(&params) {
                // The picker reply answers a waiting client: read the last
                // committed rows instead of queueing behind token accounting.
                Ok(offset) => match state.store.list_sessions_snapshot(limit, offset) {
                    Ok(sessions) => {
                        let owners = match state.active_ws_session_owners.lock() {
                            Ok(guard) => guard,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        let visible = sessions
                            .into_iter()
                            .filter(|session| {
                                owners
                                    .get(session.id.as_str())
                                    .is_none_or(|owner| *owner == conn_id)
                            })
                            .collect::<Vec<_>>();
                        to_value(&visible)
                    }
                    Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                },
                Err(error) => Err(error),
            }
        }
        "session.history" => match required_ws_session(&params) {
            Ok(requested) => {
                // A physical local segment id is a stored-read selector: the
                // read resolves the conversation's logical owner first, the
                // mapping `session.resume` applies.
                match ws_read_resolved_session(state, conn_id, &requested) {
                    Err(error) => Err(error),
                    Ok((session_id, _)) => match parse_ws_offset(&params) {
                        Ok(offset) => {
                            let limit = params.get("limit").and_then(Value::as_u64).map_or(
                                SESSION_HISTORY_DEFAULT_LIMIT,
                                |value| {
                                    usize::try_from(value)
                                        .unwrap_or(SESSION_HISTORY_MAX_LIMIT)
                                        .min(SESSION_HISTORY_MAX_LIMIT)
                                },
                            );
                            let after_seq = params.get("after_seq").and_then(Value::as_i64);
                            let paginated = params.get("paginated").and_then(Value::as_bool)
                                == Some(true)
                                || params.get("limit").is_some()
                                || params.get("after_seq").is_some()
                                || params.get("offset").is_some();
                            match state.store.load_messages_page_bounded_snapshot(
                                &session_id,
                                after_seq,
                                offset,
                                limit,
                                SESSION_HISTORY_MAX_BYTES,
                            ) {
                                Ok(page) if paginated => to_value(&GatewayMessagePage::from(&page)),
                                Ok(page) => to_value(
                                    &page
                                        .messages
                                        .iter()
                                        .map(GatewayMessage::from)
                                        .collect::<Vec<_>>(),
                                ),
                                Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                            }
                        }
                        Err(error) => Err(error),
                    },
                }
            }
            Err(error) => Err(error),
        },
        // Legacy `cron.list` shares the `cron.manage` session-access filter.
        "cron.list" => match state.cron.list_jobs() {
            Ok(jobs) => to_value(&crate::ws_rpc::filter_cron_jobs_for_connection(
                state, conn_id, jobs,
            )),
            Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
        },
        _ => return None,
    };
    Some(match result {
        Ok(result) => ws_rpc_result(response_id, result),
        Err((code, message)) => ws_rpc_error(response_id, code, &message, None, state.secrets()),
    })
}

fn handle_ws_session_read_request(
    method: &str,
    params: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Result<Value, (i64, String)>> {
    let result = match method {
        "session.status" => match required_ws_session(params) {
            Ok(requested) => {
                // A physical local segment id is a stored-read selector: the
                // status read resolves the conversation's logical owner
                // first, the mapping `session.resume` applies.
                match ws_read_resolved_session(state, conn_id, &requested) {
                    Err(error) => Err(error),
                    Ok((session_id, owned_by_connection)) => {
                        match state.store.get_session_snapshot(&session_id) {
                            Ok(metadata) => {
                                let active = state.controls.has_active_turn(&session_id);
                                let active_turn_id =
                                    state.session_turns.active_turn_id(session_id.as_str());
                                let last_turn = state.session_turns.completed(session_id.as_str());
                                Ok(json!({
                                    "session_id": session_id,
                                    "exists": metadata.is_some(),
                                    "active": active,
                                    "active_turn_id": active_turn_id,
                                    "last_turn": last_turn,
                                    "owned_by_connection": owned_by_connection,
                                    "metadata": metadata,
                                }))
                            }
                            Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                        }
                    }
                }
            }
            Err(error) => Err(error),
        },
        "session.most_recent" => match state.store.list_sessions_snapshot(256, 0) {
            Ok(sessions) => {
                let owners = match state.active_ws_session_owners.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let most_recent = sessions.into_iter().find(|session| {
                    owners
                        .get(session.id.as_str())
                        .is_none_or(|owner| *owner == conn_id)
                });
                to_value(&most_recent)
            }
            Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
        },
        "session.active_list" => {
            let mut session_ids = {
                let active = match state.controls.active.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                active
                    .keys()
                    .map(|session_id| session_id.as_str().to_owned())
                    .collect::<Vec<_>>()
            };
            session_ids.sort();
            let owners = match state.active_ws_session_owners.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            session_ids
                .retain(|session_id| owners.get(session_id).is_none_or(|owner| *owner == conn_id));
            session_ids.truncate(MAX_ACTIVE_TURNS_TRACKED);
            to_value(&session_ids)
        }
        "approval.pending" => Ok(Value::Array(state.approval_broker.as_ref().map_or_else(
            Vec::new,
            |broker| {
                broker.pending_summary(|session_id| {
                    ensure_ws_session_access(state, conn_id, session_id).is_ok()
                })
            },
        ))),
        _ => return None,
    };
    Some(result)
}

const PROMPT_SUBMIT_PARAM_KEYS: &[&str] = &[
    "session_id",
    "profile",
    "text",
    "input_id",
    "goal_resume",
    "display_kind",
    "interrupted",
    "queued",
    "surface",
    "voice_context",
    "voice_turn",
    "voice_aside",
    "title_preview",
    "reply_to",
    "truncate_before_user_ordinal",
    "truncate_before_row_id",
    "truncate_before_message_id",
    "confirm_truncate",
    "confirm_empty_truncate",
    "confirm_deep_truncate",
    "rebind_survivor_row_ids",
];
const SESSION_INTERRUPT_PARAM_KEYS: &[&str] =
    &["session_id", "profile", "expected_hosted_task_id", "resume"];
const SESSION_STEER_PARAM_KEYS: &[&str] = &[
    "session_id",
    "profile",
    "text",
    "voice_aside",
    "attachments",
];
const SESSION_TEXT_PARAM_KEYS: &[&str] = &["session_id", "text"];
const SESSION_ONLY_PARAM_KEYS: &[&str] = &["session_id"];

fn validate_upstream_params(
    params: &Value,
    method: &str,
    contract_keys: &[&str],
    implemented_keys: &[&str],
) -> Result<(), (i64, String)> {
    let Some(object) = params.as_object() else {
        return Err((-32602, format!("{method} params must be an object")));
    };
    for (key, value) in object {
        if implemented_keys.contains(&key.as_str())
            || (value.is_null() && contract_keys.contains(&key.as_str()))
        {
            continue;
        }
        return Err((
            -32602,
            format!("{method} rejects unsupported parameter '{key}'"),
        ));
    }
    Ok(())
}

fn parse_upstream_text_params(
    params: &Value,
    method: &str,
    contract_keys: &[&str],
) -> Result<(SessionId, String), (i64, String)> {
    validate_upstream_params(params, method, contract_keys, SESSION_TEXT_PARAM_KEYS)?;
    let session_id = required_ws_session(params)?;
    match params.get("text").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => Ok((session_id, text.to_owned())),
        _ => Err((-32602, format!("{method} requires non-empty string text"))),
    }
}

fn parse_upstream_session_params(
    params: &Value,
    method: &str,
    contract_keys: &[&str],
) -> Result<SessionId, (i64, String)> {
    validate_upstream_params(params, method, contract_keys, SESSION_ONLY_PARAM_KEYS)?;
    required_ws_session(params)
}

fn validate_ws_input_id(input_id: &str) -> Result<String, (i64, String)> {
    if input_id.is_empty()
        || input_id.chars().count() > MAX_INPUT_ID_CHARS
        || !input_id.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(byte, b'-' | b'_' | b'.' | b':' | b'/' | b'+' | b'=' | b'@')
        })
    {
        return Err((
            -32602,
            format!("input_id must be 1..={MAX_INPUT_ID_CHARS} characters from a safe ASCII set"),
        ));
    }
    Ok(input_id.to_owned())
}

fn optional_ws_input_id(params: &Value, method: &str) -> Result<Option<String>, (i64, String)> {
    match params.get("input_id") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(input_id)) => validate_ws_input_id(input_id).map(Some),
        Some(_) => Err((-32602, format!("{method} input_id must be a string"))),
    }
}

#[derive(Debug, Clone)]
struct ParsedPromptSubmit {
    session_id: SessionId,
    text: String,
    input_id: Option<String>,
    display_kind: Option<String>,
    truncation: Option<TruncationRequest>,
    confirm_empty_truncate: bool,
    confirm_deep_truncate: bool,
}

fn optional_bool_param(params: &Value, key: &str) -> Result<bool, (i64, String)> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err((-32602, format!("prompt.submit {key} must be a boolean"))),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_submit_truncation(params: &Value) -> Result<Option<TruncationRequest>, (i64, String)> {
    let mut anchors = 0_usize;
    let mut before = None;
    match params.get("truncate_before_user_ordinal") {
        None | Some(Value::Null) => {}
        Some(Value::Number(number)) => {
            let ordinal = number
                .as_u64()
                .filter(|ordinal| *ordinal >= 1)
                .ok_or_else(|| {
                    (
                        -32602,
                        "prompt.submit truncate_before_user_ordinal must be a positive integer"
                            .to_owned(),
                    )
                })?;
            let ordinal = usize::try_from(ordinal).map_err(|_| {
                (
                    -32602,
                    "prompt.submit truncate_before_user_ordinal is out of range".to_owned(),
                )
            })?;
            anchors = anchors.saturating_add(1);
            before = Some(TruncateBefore::UserOrdinal(ordinal));
        }
        Some(_) => {
            return Err((
                -32602,
                "prompt.submit truncate_before_user_ordinal must be an integer".to_owned(),
            ));
        }
    }
    match params.get("truncate_before_row_id") {
        None | Some(Value::Null) => {}
        Some(Value::Number(number)) => {
            let row_id = number
                .as_i64()
                .filter(|row_id| *row_id >= 1)
                .ok_or_else(|| {
                    (
                        -32602,
                        "prompt.submit truncate_before_row_id must be a positive integer"
                            .to_owned(),
                    )
                })?;
            anchors = anchors.saturating_add(1);
            before = Some(TruncateBefore::RowId(row_id));
        }
        Some(_) => {
            return Err((
                -32602,
                "prompt.submit truncate_before_row_id must be an integer".to_owned(),
            ));
        }
    }
    match params.get("truncate_before_message_id") {
        None | Some(Value::Null) => {}
        Some(Value::String(message_id)) if !message_id.trim().is_empty() => {
            if message_id.len() > 256 {
                return Err((
                    -32602,
                    "prompt.submit truncate_before_message_id is too long".to_owned(),
                ));
            }
            anchors = anchors.saturating_add(1);
            before = Some(TruncateBefore::MessageId(message_id.clone()));
        }
        Some(Value::String(_)) => {
            return Err((
                -32602,
                "prompt.submit truncate_before_message_id must not be empty".to_owned(),
            ));
        }
        Some(_) => {
            return Err((
                -32602,
                "prompt.submit truncate_before_message_id must be a string".to_owned(),
            ));
        }
    }
    if anchors > 1 {
        return Err((
            -32602,
            "prompt.submit accepts at most one truncate_before_* anchor".to_owned(),
        ));
    }
    let confirmed = optional_bool_param(params, "confirm_truncate")?;
    Ok(before.map(|before| TruncationRequest { before, confirmed }))
}

fn parse_prompt_submit_params(params: &Value) -> Result<ParsedPromptSubmit, (i64, String)> {
    validate_upstream_params(
        params,
        "prompt.submit",
        PROMPT_SUBMIT_PARAM_KEYS,
        &[
            "session_id",
            "text",
            "input_id",
            "display_kind",
            "truncate_before_user_ordinal",
            "truncate_before_row_id",
            "truncate_before_message_id",
            "confirm_truncate",
            "confirm_empty_truncate",
            "confirm_deep_truncate",
        ],
    )?;
    let session_id = required_ws_session(params)?;
    let text = match params.get("text").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => text.to_owned(),
        _ => {
            return Err((
                -32602,
                "prompt.submit requires non-empty string text".to_owned(),
            ));
        }
    };
    let input_id = optional_ws_input_id(params, "prompt.submit")?;
    let display_kind = match params.get("display_kind") {
        None | Some(Value::Null) => None,
        Some(Value::String(kind))
            if hermes_core::is_producer_notice_display_kind(Some(kind.as_str())) =>
        {
            Some(kind.clone())
        }
        _ => {
            return Err((
                -32602,
                "prompt.submit display_kind must identify a producer notice".to_owned(),
            ));
        }
    };
    let truncation = parse_submit_truncation(params)?;
    let confirm_empty_truncate = optional_bool_param(params, "confirm_empty_truncate")?;
    let confirm_deep_truncate = optional_bool_param(params, "confirm_deep_truncate")?;
    Ok(ParsedPromptSubmit {
        session_id,
        text,
        input_id,
        display_kind,
        truncation,
        confirm_empty_truncate,
        confirm_deep_truncate,
    })
}

fn apply_submit_truncation(
    state: &RuntimeState,
    parsed: &ParsedPromptSubmit,
) -> Result<Option<SubmitTruncation>, (i64, String)> {
    let Some(request) = parsed.truncation.as_ref() else {
        return Ok(None);
    };
    if !request.confirmed {
        return Err((
            -32602,
            "prompt.submit truncation requires confirm_truncate=true".to_owned(),
        ));
    }
    let headers = state
        .store
        .transcript_row_headers(&parsed.session_id)
        .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))?;
    let total = headers.len();
    let row_ids: Vec<i64> = headers.iter().map(|(row_id, _, _)| *row_id).collect();
    let mut user_ordinal = 0_usize;
    let mut rows: Vec<TranscriptRow> = headers
        .iter()
        .map(|(row_id, role, message_uid)| {
            if role == "user" {
                user_ordinal = user_ordinal.saturating_add(1);
            }
            TranscriptRow {
                row_id: *row_id,
                user_ordinal,
                message_id: if message_uid.is_empty() {
                    format!("row-{row_id}")
                } else {
                    message_uid.clone()
                },
            }
        })
        .collect();
    let keep = match &request.before {
        TruncateBefore::UserOrdinal(ordinal) => {
            rows.partition_point(|row| row.user_ordinal < *ordinal)
        }
        TruncateBefore::RowId(row_id) => rows.partition_point(|row| row.row_id < *row_id),
        TruncateBefore::MessageId(message_id) => rows
            .iter()
            .position(|row| row.message_id == *message_id)
            .unwrap_or(rows.len()),
    };
    let removed = total.saturating_sub(keep);
    if keep == 0 && !parsed.confirm_empty_truncate {
        return Err((
            -32602,
            "prompt.submit truncation would empty the transcript; pass confirm_empty_truncate=true"
                .to_owned(),
        ));
    }
    if total > 0 && removed.saturating_mul(2) > total && !parsed.confirm_deep_truncate {
        return Err((
            -32602,
            "prompt.submit truncation removes more than half the transcript; pass confirm_deep_truncate=true"
                .to_owned(),
        ));
    }
    let cut = truncate_history_for_submit(&mut rows, Some(request), parsed.session_id.as_str());
    match cut {
        SubmitTruncation::None => Ok(None),
        SubmitTruncation::NeedsConfirmation => Err((
            -32602,
            "prompt.submit truncation requires confirm_truncate=true".to_owned(),
        )),
        SubmitTruncation::Cut { removed_rows } => {
            if removed_rows > 0
                && let Some(row_id) = row_ids.get(keep).copied()
            {
                state
                    .store
                    .delete_messages_from_row_id(&parsed.session_id, row_id)
                    .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))?;
            }
            crate::read_tracking::reset_read_tracking(&state.store, parsed.session_id.as_str());
            Ok(Some(cut))
        }
    }
}

fn cancelled_input_receipt(
    session_id: &SessionId,
    input_id: &str,
    outcome: &InputCancelOutcome,
) -> Value {
    let (pre_admission, execution_generation, cancelled) = match outcome {
        InputCancelOutcome::InFlight(generation) => (false, Some(*generation), true),
        InputCancelOutcome::Returned(generation) => (false, Some(*generation), false),
        InputCancelOutcome::PreAdmission => (true, None, true),
    };
    let outcome_label = if cancelled { "cancelled" } else { "finished" };
    let cancelled_input_ids = if cancelled {
        vec![input_id]
    } else {
        Vec::new()
    };
    json!({
        "session_id": session_id,
        "input_id": input_id,
        "admission_id": "",
        "sequence": 0,
        "status": "terminal",
        "outcome": outcome_label,
        "cancelled": cancelled,
        "pre_admission": pre_admission,
        "cancelled_input_ids": cancelled_input_ids,
        "terminal_input_ids": [input_id],
        "execution_generation": execution_generation,
    })
}

fn handle_prompt_cancel(
    state: &Arc<RuntimeState>,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    conn_id: u64,
    params: &Value,
) -> Result<Value, (i64, String)> {
    if params.get("admission_id").is_some() || params.get("admission_ids").is_some() {
        return Err((
            -32602,
            "prompt.cancel supports input_id cancellation only".to_owned(),
        ));
    }
    let session_id = required_ws_session(params)?;
    let Some(input_id) = optional_ws_input_id(params, "prompt.cancel")? else {
        return Err((-32602, "prompt.cancel requires input_id".to_owned()));
    };
    let Ok(_conn_permit) = Arc::clone(conn_control_permits).try_acquire_owned() else {
        return Err((
            -32029,
            "Too many concurrent control commands on this connection".to_owned(),
        ));
    };
    let outcome = state
        .controls
        .cancel_input_or_tombstone(&session_id, conn_id, &input_id)
        .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))?;
    Ok(cancelled_input_receipt(&session_id, &input_id, &outcome))
}

#[cfg(test)]
pub(crate) fn queue_ws_steering(
    state: &RuntimeState,
    session_id: &SessionId,
    text: &str,
) -> HermesResult<bool> {
    queue_ws_steering_named(state, session_id, text).map(|send_id| send_id.is_some())
}

/// Admit one steering instruction and return the send identity its ACK names.
///
/// Every accepted instruction gets both an admission ticket and an opaque send
/// identity before any live handoff, so its delivery can be reconciled and the
/// row it becomes can name the client's own send.
pub(crate) fn queue_ws_steering_named(
    state: &RuntimeState,
    session_id: &SessionId,
    text: &str,
) -> HermesResult<Option<String>> {
    let (ticket, send_id) = state
        .controls
        .admit_steer_with_send_id(session_id, text, None)?;
    // A streaming backend consumes the text now, so the admission must leave
    // the next-turn buffer as part of the same handoff. A non-streaming backend
    // cannot consume live input, so the text stays queued for the next turn.
    let retire = state.agent.streams_events().then_some(ticket);
    let accepted = match state.controls.steer_running(session_id, retire, || {
        state.agent.steer_with_send_id(session_id, text, &send_id)?;
        Ok(())
    }) {
        Ok(accepted) => accepted,
        Err(error) => {
            // The handoff failed: take the admission back so it cannot run a
            // second time when the session's next turn starts.
            let _ = state.controls.withdraw_steer(session_id, ticket);
            return Err(error);
        }
    };
    if accepted {
        return Ok(Some(send_id));
    }
    // No running turn took it: withdraw the admission instead of letting a
    // later turn deliver it a second time.
    let _ = state.controls.withdraw_steer(session_id, ticket);
    Ok(None)
}

/// Hand one steering instruction to the exact turn the caller observed.
///
/// Unlike [`queue_ws_steering`], the handoff is bound to `expected_generation`:
/// when the session's running turn rotated between the caller observing it and
/// this handoff, the text is never delivered to the replacement turn - which
/// may belong to another caller - and nothing is admitted at all. The
/// admission is stamped with the observed generation, so even an instruction
/// left buffered can only ever be drained by that exact turn: a replacement
/// turn discards it instead.
pub(crate) fn queue_ws_steering_for_generation(
    state: &RuntimeState,
    session_id: &SessionId,
    text: &str,
    expected_generation: u64,
) -> HermesResult<SteerHandoff> {
    // A streaming backend consumes the text now, so the admission leaves the
    // next-turn buffer as part of the same handoff. A non-streaming backend
    // cannot consume live input, so the admission stays buffered for the turn
    // it is bound to.
    let live = state.agent.streams_events();
    state.controls.steer_running_for_generation(
        session_id,
        text,
        expected_generation,
        live,
        |send_id| {
            state.agent.steer_with_send_id(session_id, text, send_id)?;
            Ok(())
        },
    )
}

async fn ws_session_is_stored(state: &RuntimeState, session_id: &SessionId) -> HermesResult<bool> {
    let store = Arc::clone(&state.store);
    let session_id = session_id.clone();
    run_blocking_storage(&state.storage_permits, move || {
        store
            .get_session(&session_id)
            .map(|session| session.is_some())
    })
    .await
}

async fn handle_session_steer(
    state: &RuntimeState,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    session_id: &SessionId,
    text: &str,
) -> Result<Value, (i64, String)> {
    let Ok(_conn_permit) = Arc::clone(conn_control_permits).try_acquire_owned() else {
        return Err((
            -32029,
            "Too many concurrent control commands on this connection".to_owned(),
        ));
    };
    let active = state.controls.has_active_turn(session_id);
    if !active {
        let stored = ws_session_is_stored(state, session_id)
            .await
            .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))?;
        if !stored {
            return Err((-32004, "Session not found".to_owned()));
        }
    }
    let oversized = text.len() > MAX_STEERING_BYTES;
    let rejected_text = if oversized { "" } else { text };
    let shutdown = shutdown_requested(state.shutdown.as_ref());
    if shutdown || !active || oversized {
        return Ok(json!({ "status": "rejected", "text": rejected_text }));
    }
    match queue_ws_steering_named(state, session_id, text) {
        Ok(Some(send_id)) => Ok(json!({
            "status": "queued",
            "text": text,
            "submission_id": send_id
        })),
        Ok(None) => Ok(json!({ "status": "rejected", "text": text })),
        Err(HermesError::Validation(_)) => {
            Ok(json!({ "status": "rejected", "text": rejected_text }))
        }
        Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
    }
}

async fn cancel_ws_turn(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
) -> Result<bool, (i64, String)> {
    cancel_session_blocking(
        Arc::clone(&state.agent),
        Arc::clone(&state.controls),
        session_id.clone(),
        &CONTROL_DB_SEMAPHORE,
    )
    .await
    .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))
}

pub(crate) fn ensure_ws_request_ownership(
    method: &str,
    params: &Value,
    state: &RuntimeState,
    conn_id: u64,
) -> Result<(), (i64, String)> {
    if matches!(
        method,
        "session.interrupt"
            | "session.steer"
            | "session.title"
            | "session.close"
            | "session.delete"
            | "session.mutate"
            | "session.resume"
            | "session.usage"
            | "session.context_breakdown"
            | "session.events.since"
            | "session.events.stats"
            | "session.control.read"
            | "process.list"
            | "process.kill"
            | "process.stop"
            | "delegation.status"
            | "subagent.list"
            | "subagent.roster"
            | "subagent.tail"
            | "subagent.interrupt"
            | "subagent.steer"
            | "rollback.list"
            | "rollback.diff"
            | "rollback.session_diff"
            | "rollback.restore"
            | "room.join"
            | "room.leave"
            | "turn.send"
            | "turn.steer"
            | "turn.cancel"
            | "turn.subscribe"
            | "session.turn.subscribe"
            | "prompt.submit"
            | "prompt.cancel"
            | "approval.respond"
            | "detached.deliver"
    ) && let Some(session_id) = optional_session(params)
    {
        ensure_ws_session_access(state, conn_id, session_id.as_str())?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn handle_ws_request(
    value: &Value,
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    conn_turn_permits: &Arc<tokio::sync::Semaphore>,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    connection: &mut WsConnectionState,
) -> Option<Value> {
    let id = value.get("id").cloned();
    let response_id = id.clone().unwrap_or(Value::Null);
    let has_id = id.is_some();
    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return has_id.then(|| {
            ws_rpc_error(
                response_id,
                -32600,
                "jsonrpc must be '2.0'",
                None,
                state.secrets(),
            )
        });
    }
    let Some(method) = value.get("method").and_then(Value::as_str) else {
        return has_id.then(|| {
            ws_rpc_error(
                response_id,
                -32600,
                "method is required",
                None,
                state.secrets(),
            )
        });
    };
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    if let Err(refusal) = state.check_ws_write_allowed(method) {
        return Some(ws_rpc_error(
            response_id,
            refusal.ws_code(),
            refusal.ws_reason(),
            Some(json!({ "reason": refusal.ws_reason() })),
            state.secrets(),
        ));
    }
    if let Err((code, message)) =
        ensure_ws_request_ownership(method, &params, state, connection.conn_id)
    {
        return Some(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    if matches!(
        method,
        "session.interrupt"
            | "session.steer"
            | "turn.send"
            | "turn.steer"
            | "turn.cancel"
            | "prompt.submit"
            | "prompt.cancel"
            | "detached.deliver"
            | "session.mutate"
            | "process.kill"
            | "process.stop"
            | "rollback.restore"
            | "subagent.steer"
            | "subagent.interrupt"
    ) && let Some(session_id) = optional_session(&params)
        && let Err((code, message)) = connection.claim(&session_id)
    {
        return Some(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    if matches!(method, "turn.subscribe" | "session.turn.subscribe") {
        return Some(match required_ws_session(&params) {
            Ok(session_id) => match connection.claim(&session_id) {
                Ok(_) => match state
                    .session_turns
                    .subscribe_for_connection(connection.conn_id, session_id.as_str())
                {
                    Ok(SessionTurnSubscribeOutcome::Active {
                        subscription,
                        registration,
                    }) => {
                        let turn_id = subscription.turn_id.clone();
                        spawn_session_turn_subscriber(
                            state,
                            outgoing.clone(),
                            session_id.clone(),
                            subscription,
                            registration,
                            true,
                            tasks,
                        );
                        ws_rpc_result(
                            response_id,
                            json!({
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "status": "running",
                                "subscribed": true,
                            }),
                        )
                    }
                    Ok(SessionTurnSubscribeOutcome::AlreadySubscribed { turn_id }) => {
                        ws_rpc_result(
                            response_id,
                            json!({
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "status": "running",
                                "subscribed": true,
                            }),
                        )
                    }
                    Ok(SessionTurnSubscribeOutcome::Completed(subscription)) => {
                        let turn_id = subscription.turn_id.clone();
                        let completed = subscription.completed.as_ref();
                        ws_rpc_result(
                            response_id,
                            json!({
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "status": completed.map_or("completed", |completed| {
                                    completed.stop.subscribe_status()
                                }),
                                "subscribed": false,
                                "response": completed.map(|completed| completed.content.as_str()),
                                "usage": completed.map(|completed| completed.usage),
                                "error": completed.and_then(|completed| completed.stop.error_message()),
                                "steer_evidence": completed.map(|completed| &completed.steer_evidence),
                            }),
                        )
                    }
                    Ok(SessionTurnSubscribeOutcome::Idle) => ws_rpc_result(
                        response_id,
                        json!({
                            "session_id": session_id,
                            "status": "idle",
                            "subscribed": false,
                        }),
                    ),
                    Err((code, message)) => {
                        ws_rpc_error(response_id, code, &message, None, state.secrets())
                    }
                },
                Err((code, message)) => {
                    ws_rpc_error(response_id, code, &message, None, state.secrets())
                }
            },
            Err((code, message)) => {
                ws_rpc_error(response_id, code, &message, None, state.secrets())
            }
        });
    }
    if crate::ws_rpc::is_ws_rpc_write_method(method) {
        return crate::ws_rpc::handle_ws_rpc_write(value, state, connection).await;
    }
    let result = match method {
        "auth" => {
            if verify_ws_auth_token(&params, state) {
                Ok(json!({ "authenticated": true }))
            } else {
                Err((-32001, "Unauthorized".to_owned()))
            }
        }
        "session.create" => {
            let request = match parse_session_create_params(&params, state.strict_session_create) {
                Ok(request) => request,
                Err((code, message)) => {
                    return Some(ws_rpc_error(
                        response_id.clone(),
                        code,
                        &message,
                        None,
                        state.secrets(),
                    ));
                }
            };
            let model_param = params.get("model");
            if let Some(model) = model_param.and_then(Value::as_str)
                && let Err(message) = validate_model_name(model)
            {
                Err((-32602, message.to_owned()))
            } else if model_param.is_some_and(|value| !value.is_null() && !value.is_string()) {
                Err((-32602, "model must be a string".to_owned()))
            } else {
                let model = model_param
                    .and_then(Value::as_str)
                    .filter(|model| !model.trim().is_empty())
                    .unwrap_or("hermes");
                let session_id = request.session_id.unwrap_or_else(SessionId::generate);
                let newly_claimed = match connection.claim(&session_id) {
                    Ok(claimed) => claimed,
                    Err((code, message)) => {
                        return Some(ws_rpc_error(
                            response_id.clone(),
                            code,
                            &message,
                            None,
                            state.secrets(),
                        ));
                    }
                };
                match ensure_session_for_agent(state, &session_id, &request.source, model).await {
                    Ok(metadata) => {
                        // The new tab is live for notification ownership.
                        state.notifications.open_session(LiveSession::new(
                            session_id.as_str(),
                            GATEWAY_STORE_PROFILE,
                            session_id.as_str(),
                        ));
                        to_value(&metadata)
                    }
                    Err(error) => {
                        if newly_claimed {
                            connection.release_claim(&session_id);
                        }
                        Err((-32603, sanitize_hermes_error_message(&error)))
                    }
                }
            }
        }
        "session.title" => match parse_ws_session_title_params(&params) {
            Ok((session_id, title)) => match connection.claim(&session_id) {
                Ok(newly_claimed) => {
                    let store = Arc::clone(&state.store);
                    let stored_session_id = session_id.clone();
                    match run_blocking_storage(&state.storage_permits, move || {
                        store.rename_session(&stored_session_id, &title)
                    })
                    .await
                    {
                        Ok(updated) => Ok(json!({
                            "session_id": session_id,
                            "updated": updated,
                        })),
                        Err(error) => {
                            if newly_claimed {
                                connection.release_claim(&session_id);
                            }
                            Err((-32603, sanitize_hermes_error_message(&error)))
                        }
                    }
                }
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "session.close" => match required_ws_session(&params) {
            Ok(session_id) => match connection.claim(&session_id) {
                Ok(newly_claimed) => match cancel_ws_turn(state, &session_id).await {
                    Ok(_) => {
                        connection.release_claim(&session_id);
                        state.notifications.close_session(session_id.as_str());
                        Ok(json!({ "session_id": session_id, "closed": true }))
                    }
                    Err(error) => {
                        if newly_claimed {
                            connection.release_claim(&session_id);
                        }
                        Err(error)
                    }
                },
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "session.delete" => match required_ws_session(&params) {
            Ok(session_id) => match connection.claim(&session_id) {
                Ok(newly_claimed) => match cancel_ws_turn(state, &session_id).await {
                    Ok(_) => match delete_session_with_cleanup(state, &session_id).await {
                        Ok(deleted) => {
                            connection.release_claim(&session_id);
                            Ok(json!({
                                "session_id": session_id,
                                "deleted": deleted,
                            }))
                        }
                        Err(error) => {
                            if newly_claimed {
                                connection.release_claim(&session_id);
                            }
                            Err((-32603, sanitize_hermes_error_message(&error)))
                        }
                    },
                    Err(error) => {
                        if newly_claimed {
                            connection.release_claim(&session_id);
                        }
                        Err(error)
                    }
                },
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "turn.send" => match required_ws_session(&params) {
            Ok(session_id) => match params
                .get("prompt")
                .or_else(|| params.get("text"))
                .and_then(Value::as_str)
            {
                Some(prompt) if !prompt.trim().is_empty() => {
                    return spawn_ws_turn(
                        state,
                        outgoing,
                        conn_turn_permits,
                        conn_control_permits,
                        tasks,
                        session_id.clone(),
                        prompt.to_owned(),
                        response_id.clone(),
                        WsTurnMode::Native,
                        connection.conn_id,
                        None,
                        None,
                        None,
                    )
                    .await;
                }
                _ => Err((
                    -32602,
                    "turn.send requires non-empty prompt text".to_owned(),
                )),
            },
            Err(error) => Err(error),
        },
        "prompt.submit" => match parse_prompt_submit_params(&params) {
            Ok(parsed) => {
                let session_id = parsed.session_id.clone();
                let text = parsed.text.clone();
                let input_id = parsed.input_id.clone();
                let display_kind = parsed.display_kind.clone();
                return spawn_ws_turn(
                    state,
                    outgoing,
                    conn_turn_permits,
                    conn_control_permits,
                    tasks,
                    session_id,
                    text,
                    response_id.clone(),
                    WsTurnMode::PromptSubmit,
                    connection.conn_id,
                    input_id,
                    display_kind,
                    Some(parsed),
                )
                .await;
            }
            Err(error) => Err(error),
        },
        "prompt.cancel" => {
            handle_prompt_cancel(state, conn_control_permits, connection.conn_id, &params)
        }
        "turn.steer" => match required_ws_session(&params) {
            Ok(session_id) => match params
                .get("prompt")
                .or_else(|| params.get("text"))
                .and_then(Value::as_str)
            {
                Some(text) if !text.trim().is_empty() => {
                    match queue_ws_steering_named(state, &session_id, text) {
                        Ok(Some(send_id)) => Ok(json!({
                            "session_id": session_id,
                            "queued": true,
                            "submission_id": send_id
                        })),
                        Ok(None) => Err((-32009, "turn is not accepting steering".to_owned())),
                        Err(error @ HermesError::Validation(_)) => {
                            Err((-32602, sanitize_hermes_error_message(&error)))
                        }
                        Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                    }
                }
                _ => Err((
                    -32602,
                    "turn.steer requires non-empty prompt text".to_owned(),
                )),
            },
            Err(error) => Err(error),
        },
        "session.steer" => {
            match parse_upstream_text_params(&params, "session.steer", SESSION_STEER_PARAM_KEYS) {
                Ok((session_id, text)) => {
                    handle_session_steer(state, conn_control_permits, &session_id, &text).await
                }
                Err(error) => Err(error),
            }
        }
        "turn.cancel" => match required_ws_session(&params) {
            Ok(session_id) => match optional_ws_input_id(&params, "turn.cancel") {
                Ok(Some(_)) => {
                    handle_prompt_cancel(state, conn_control_permits, connection.conn_id, &params)
                }
                Ok(None) => match cancel_ws_turn(state, &session_id).await {
                    Ok(cancelled) => {
                        Ok(json!({ "session_id": session_id, "cancelled": cancelled }))
                    }
                    Err(error) => Err(error),
                },
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "session.interrupt" => match parse_upstream_session_params(
            &params,
            "session.interrupt",
            SESSION_INTERRUPT_PARAM_KEYS,
        ) {
            Ok(session_id) => match Arc::clone(conn_control_permits).try_acquire_owned() {
                Ok(_conn_permit) => match cancel_ws_turn(state, &session_id).await {
                    Ok(true) => Ok(json!({ "status": "interrupted" })),
                    Ok(false) => Ok(json!({ "status": "not_interrupted" })),
                    Err(error) => Err(error),
                },
                Err(_) => Err((
                    -32029,
                    "Too many concurrent control commands on this connection".to_owned(),
                )),
            },
            Err(error) => Err(error),
        },
        "detached.deliver" => match parse_detached_delivery_params(&params) {
            Ok(request) => match state.detached_dispatcher().deliver(request).await {
                Ok(DetachedDeliveryOutcome::Recorded {
                    message_id,
                    payload_sha256,
                    truncated,
                }) => Ok(json!({
                    "status": "recorded",
                    "message_id": message_id,
                    "payload_sha256": payload_sha256,
                    "truncated": truncated
                })),
                Ok(DetachedDeliveryOutcome::WithdrawnAlreadyRead { payload_sha256 }) => Ok(json!({
                    "status": "withdrawn",
                    "payload_sha256": payload_sha256
                })),
                Ok(DetachedDeliveryOutcome::Duplicate { payload_sha256 }) => Ok(json!({
                    "status": "duplicate",
                    "payload_sha256": payload_sha256
                })),
                Ok(DetachedDeliveryOutcome::DigestConflict { .. }) => Err((
                    -32009,
                    "Detached result key already recorded with different session or payload"
                        .to_owned(),
                )),
                Ok(DetachedDeliveryOutcome::DeferredActiveTurn) => Err((
                    -32009,
                    "Session has an active turn; retry detached delivery later".to_owned(),
                )),
                Err(HermesError::NotFound(_)) => Err((-32004, "Session not found".to_owned())),
                Err(HermesError::Validation(message)) => Err((-32602, message)),
                Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
            },
            Err(error) => Err(error),
        },
        "session.mutate" => Err((
            -32602,
            "session.mutate supports operation compress on the connection dispatch lane".to_owned(),
        )),
        "approval.respond" => handle_ws_approval_respond(&params, state, connection.conn_id),
        _ => Err((-32601, "Method not found".to_owned())),
    };
    let response = match result {
        Ok(result) => ws_rpc_result(response_id, result),
        Err((code, message)) => ws_rpc_error(response_id, code, &message, None, state.secrets()),
    };
    Some(response)
}

fn parse_detached_delivery_params(
    params: &Value,
) -> Result<DetachedDeliveryRequest, (i64, String)> {
    const ALLOWED_KEYS: [&str; 6] = [
        "result_key",
        "session_id",
        "sessionId",
        "display_kind",
        "content",
        "process_ids",
    ];
    let Some(object) = params.as_object() else {
        return Err((
            -32602,
            "detached.deliver params must be an object".to_owned(),
        ));
    };
    if object
        .keys()
        .any(|key| !ALLOWED_KEYS.contains(&key.as_str()))
    {
        return Err((
            -32602,
            "detached.deliver contains an unknown parameter".to_owned(),
        ));
    }
    if object.contains_key("session_id") && object.contains_key("sessionId") {
        return Err((
            -32602,
            "detached.deliver accepts only one of session_id or sessionId".to_owned(),
        ));
    }
    let required = |name: &str| {
        object
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, format!("detached.deliver requires string {name}")))
    };
    let result_key = required("result_key")?;
    let session_id = object
        .get("session_id")
        .or_else(|| object.get("sessionId"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            (
                -32602,
                "detached.deliver requires string session_id".to_owned(),
            )
        })?;
    let display_kind = required("display_kind")?;
    let content = required("content")?;
    Ok(DetachedDeliveryRequest {
        result_key: result_key.to_owned(),
        session_id: SessionId(session_id.to_owned()),
        display_kind: DetachedDisplayKind::parse(display_kind)
            .map_err(|_| (-32602, "detached display_kind is invalid".to_owned()))?,
        content: content.to_owned(),
        process_ids: parse_detached_process_ids(params)?,
        recorded_at: None,
    })
}

fn parse_detached_process_ids(params: &Value) -> Result<Vec<String>, (i64, String)> {
    let Some(value) = params.get("process_ids") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(process_ids) = value.as_array() else {
        return Err((
            -32602,
            "detached.deliver process_ids must be an array of strings".to_owned(),
        ));
    };
    process_ids
        .iter()
        .map(|process_id| {
            process_id.as_str().map(str::to_owned).ok_or_else(|| {
                (
                    -32602,
                    "detached.deliver process_ids must be an array of strings".to_owned(),
                )
            })
        })
        .collect()
}

fn settle_ws_bound_approval(
    state: &RuntimeState,
    session: &str,
    approval_id: &str,
    choice: ApprovalChoice,
    principal: &str,
    explicit_turn: Option<&str>,
) -> bool {
    state.approval_broker.as_ref().is_some_and(|broker| {
        let turn_id = explicit_turn
            .map(str::to_owned)
            .or_else(|| broker.turn_id_for_principal(session, principal));
        if let Some(turn_id) = turn_id {
            return matches!(
                broker.respond_for_session_settled_bound(
                    session,
                    approval_id,
                    choice,
                    principal,
                    &turn_id,
                ),
                ApprovalResponse::Settled(_)
            );
        }
        broker
            .respond_for_session_settled_by_actor(session, approval_id, choice, None)
            .into_settled()
            .is_some()
    })
}

fn handle_ws_approval_respond(
    params: &Value,
    state: &RuntimeState,
    conn_id: u64,
) -> Result<Value, (i64, String)> {
    let has_session_param = params
        .get("session_id")
        .or_else(|| params.get("sessionId"))
        .is_some();
    let session_id = optional_session(params);
    if has_session_param && session_id.is_none() {
        return Err((-32602, "session_id is invalid".to_owned()));
    }
    let approval_param = params
        .get("approval_id")
        .or_else(|| params.get("approvalId"));
    let raw_approval_id = match approval_param {
        None => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| (-32602, "approval_id must be a string".to_owned()))?,
        ),
    };
    let choice = params
        .get("choice")
        .or_else(|| params.get("decision"))
        .and_then(Value::as_str)
        .and_then(parse_approval_choice)
        .ok_or_else(|| {
            (
                -32602,
                "choice must be approve_once, approve_session, approve_always, or deny".to_owned(),
            )
        })?;
    if raw_approval_id == Some("") {
        return Err((-32602, "approval_id must not be empty".to_owned()));
    }
    let explicit_turn = params
        .get("turn_id")
        .or_else(|| params.get("turnId"))
        .map(|value| {
            value
                .as_str()
                .filter(|turn| {
                    !turn.is_empty() && turn.len() <= 128 && !turn.chars().any(char::is_control)
                })
                .map(str::to_owned)
                .ok_or_else(|| (-32602, "turn_id is invalid".to_owned()))
        })
        .transpose()?;
    let principal = format!("ws:{conn_id}");
    let settle_bound = |session: &str, approval_id: &str| -> bool {
        settle_ws_bound_approval(
            state,
            session,
            approval_id,
            choice,
            &principal,
            explicit_turn.as_deref(),
        )
    };
    let is_current = raw_approval_id.is_none_or(|id| id.eq_ignore_ascii_case("current"));
    if is_current {
        let Some(session) = session_id else {
            let message = if raw_approval_id.is_some() {
                "approval_id 'current' requires session_id"
            } else {
                "approval_id or session_id is required"
            };
            return Err((-32602, message.to_owned()));
        };
        let accepted = settle_bound(session.as_str(), session.as_str())
            || state.agent.respond_approval(session.as_str(), choice);
        return Ok(json!({ "approval_id": session.as_str(), "accepted": accepted }));
    }
    let Some(approval_id) = raw_approval_id else {
        return Err((-32602, "approval_id is required".to_owned()));
    };
    let accepted = if let Some(session) = session_id {
        settle_bound(session.as_str(), approval_id)
            || (approval_id == session.as_str()
                && state.agent.respond_approval(session.as_str(), choice))
    } else {
        let broker_outcome = if let Some(broker) = state.approval_broker.as_ref() {
            broker.respond_if_allowed_bound(
                approval_id,
                choice,
                Some(&principal),
                explicit_turn.as_deref(),
                |sid| ensure_ws_session_access(state, conn_id, sid).is_ok(),
            )
        } else {
            ApprovalBrokerOutcome::NotFound
        };
        match broker_outcome {
            ApprovalBrokerOutcome::Settled => true,
            ApprovalBrokerOutcome::RefusedForeign => false,
            ApprovalBrokerOutcome::NotFound => {
                ensure_ws_session_access(state, conn_id, approval_id)?;
                state.agent.respond_approval(approval_id, choice)
            }
        }
    };
    Ok(json!({ "approval_id": approval_id, "accepted": accepted }))
}

struct WsTurnGuard {
    controls: Arc<TurnControls>,
    session_id: SessionId,
    generation: Option<u64>,
    forwarder: Option<tokio::task::AbortHandle>,
    _permits: (
        Option<tokio::sync::OwnedSemaphorePermit>,
        Option<tokio::sync::OwnedSemaphorePermit>,
    ),
    completed: bool,
}

impl Drop for WsTurnGuard {
    fn drop(&mut self) {
        if !self.completed
            && let Some(generation) = self.generation
        {
            let _ = self
                .controls
                .cancel_generation(&self.session_id, generation);
        }
        if let Some(forwarder) = self.forwarder.as_ref() {
            forwarder.abort();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WsTurnMode {
    Native,
    PromptSubmit,
}

/// The `message.start` payload for one WebSocket turn.
///
/// Every start frame carries the turn identity so a re-sent frame is recognized
/// as the same turn. A producer notice keeps its async-result card; a visible
/// human prompt carries the public prompt fields a peer viewer needs to paint
/// the user's message and attachments live (`hermes_core::peer_prompt`). Both
/// the gateway's and the active profile's registered secrets are redacted
/// before the frame is broadcast, and the prompt itself never carries sender
/// ids, tokens, or attachment provenance.
fn ws_turn_start_payload(
    prompt: &str,
    input_id: Option<&str>,
    display_kind: Option<&str>,
    turn_id: &str,
    secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Value {
    if let Some(display_kind) = display_kind {
        let start_text = redact_with_secret_scopes(
            prompt.to_owned(),
            secrets,
            profile_secrets,
            |text, secrets| Redactor::redact_text(&text, secrets),
        );
        return json!({
            "turn_id": turn_id,
            "text": start_text,
            "display_kind": display_kind,
        });
    }
    let fields = start_user_prompt(&PeerUserPrompt {
        text: prompt,
        submission_id: input_id,
        ..PeerUserPrompt::default()
    });
    let mut payload = fields.to_json_object();
    payload.insert("turn_id".to_owned(), Value::String(turn_id.to_owned()));
    redact_with_secret_scopes(
        Value::Object(payload),
        secrets,
        profile_secrets,
        redact_json_value_with_secrets,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn spawn_ws_turn(
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    conn_turn_permits: &Arc<tokio::sync::Semaphore>,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    session_id: SessionId,
    prompt: String,
    response_id: Value,
    mode: WsTurnMode,
    principal_id: u64,
    input_id: Option<String>,
    display_kind: Option<String>,
    submit_truncation: Option<ParsedPromptSubmit>,
) -> Option<Value> {
    let immediate_control = mode == WsTurnMode::Native
        && matches!(
            control_action(&prompt),
            ControlAction::Stop
                | ControlAction::Approve(_)
                | ControlAction::ApproveAll(_)
                | ControlAction::Approvals(_)
        );
    let permits = if immediate_control {
        let Ok(conn_permit) = Arc::clone(conn_control_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent control commands on this connection",
                None,
                state.secrets(),
            ));
        };
        let Ok(global_permit) = Arc::clone(&state.ws_control_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent control commands",
                None,
                state.secrets(),
            ));
        };
        (Some(conn_permit), Some(global_permit))
    } else {
        let Ok(conn_permit) = Arc::clone(conn_turn_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent turns on this connection",
                None,
                state.secrets(),
            ));
        };
        let Ok(global_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent turns",
                None,
                state.secrets(),
            ));
        };
        (Some(conn_permit), Some(global_permit))
    };
    if !immediate_control
        && let Err(error) = ensure_session_for_agent(state, &session_id, "ws", "hermes").await
    {
        return Some(ws_rpc_error(
            response_id,
            -32603,
            &sanitize_hermes_error_message(&error),
            None,
            state.secrets(),
        ));
    }
    if !immediate_control && let Some(broker) = state.approval_broker.as_ref() {
        let cause = if state.controls.has_queued_user_input(&session_id) {
            INPUT_CAME_FIRST
        } else {
            hermes_security::DISMISSED_BY_INPUT
        };
        let _ = broker.withdraw_optional_for_session(session_id.as_str(), cause);
    }
    // Pre-book the active-turn slot synchronously so an immediately following
    // cancellation frame can never race the spawned `begin()` call.
    let prebooked = if immediate_control {
        None
    } else {
        let admission = match input_id.as_deref() {
            Some(input_id) if mode == WsTurnMode::PromptSubmit => {
                state
                    .controls
                    .begin_input(session_id.clone(), principal_id, input_id.to_owned())
            }
            _ => state
                .controls
                .begin(session_id.clone())
                .map(InputAdmission::Admitted),
        };
        match admission {
            Ok(InputAdmission::Admitted(pair)) => Some(pair),
            Ok(InputAdmission::PreCancelled) => {
                let input_id = input_id.as_deref().unwrap_or_default();
                return Some(ws_rpc_result(
                    response_id,
                    cancelled_input_receipt(
                        &session_id,
                        input_id,
                        &InputCancelOutcome::PreAdmission,
                    ),
                ));
            }
            Err(error) => {
                let code = if mode == WsTurnMode::PromptSubmit
                    && matches!(&error, HermesError::Validation(_))
                {
                    // `prompt.submit` intentionally refuses concurrent turns on
                    // one session instead of claiming `queued`; no turn queue exists.
                    -32029
                } else {
                    -32603
                };
                return Some(ws_rpc_error(
                    response_id,
                    code,
                    &sanitize_hermes_error_message(&error),
                    None,
                    state.secrets(),
                ));
            }
        }
    };
    if let Some(parsed) = submit_truncation.as_ref()
        && let Err((code, message)) = apply_submit_truncation(state, parsed)
    {
        if let Some((_, active)) = prebooked.as_ref() {
            let _ = active.mark_returned();
        }
        return Some(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    let approval_context = TurnApprovalContext {
        principal: format!("ws:{principal_id}"),
        turn_id: if immediate_control {
            String::new()
        } else {
            Uuid::new_v4().simple().to_string()
        },
        display_kind,
    };
    let profile_secrets = state.agent.profile_secrets();
    let start_payload = ws_turn_start_payload(
        &prompt,
        input_id.as_deref(),
        approval_context.display_kind.as_deref(),
        approval_context.turn_id.as_str(),
        state.secrets(),
        profile_secrets.as_deref(),
    );
    if !immediate_control {
        if mode == WsTurnMode::PromptSubmit {
            let mut shutdown = state.shutdown.clone();
            let acknowledgement =
                ws_rpc_result(response_id.clone(), json!({ "status": "streaming" }));
            if !send_bounded(
                outgoing,
                ws_text(&acknowledgement),
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await
            {
                return None;
            }
        }
        state.session_turns.begin(
            session_id.as_str(),
            &approval_context.turn_id,
            mode,
            start_payload.clone(),
        );
        if let Ok(SessionTurnSubscribeOutcome::Active {
            subscription,
            registration,
        }) = state
            .session_turns
            .subscribe_for_connection(principal_id, session_id.as_str())
        {
            spawn_session_turn_subscriber(
                state,
                outgoing.clone(),
                session_id.clone(),
                subscription,
                registration,
                false,
                tasks,
            );
        }
        spawn_detached_session_turn(
            Arc::clone(state),
            // Only `WsTurnMode::Native` delivers its completion over the
            // initiating connection; a `prompt.submit` detached turn must not
            // pin the disconnected connection's outgoing channel open.
            (mode == WsTurnMode::Native).then(|| outgoing.clone()),
            session_id,
            prompt,
            response_id,
            mode,
            start_payload.clone(),
            approval_context,
            prebooked,
            permits,
        );
        return None;
    }
    let generation = prebooked.as_ref().map(|(_, active)| active.generation);
    let state = Arc::clone(state);
    let outgoing = outgoing.clone();
    tasks.spawn(async move {
        let (events_tx, events_rx) = mpsc::channel::<AgentEvent>(TURN_EVENT_CHANNEL_CAPACITY);
        let cancel_target =
            generation.map(|gen_id| (Arc::clone(&state.controls), session_id.clone(), gen_id));
        let redaction_scopes = WsRedactionScopes {
            gateway: state.secrets().cloned(),
            profile: state.agent.profile_secrets(),
        };
        let forwarder = match mode {
            WsTurnMode::Native => spawn_ws_event_forwarder_inner(
                events_rx,
                &outgoing,
                session_id.clone(),
                state.approval_broker.clone(),
                state.shutdown.clone(),
                state.stream_send_timeout,
                cancel_target.clone(),
                redaction_scopes,
            ),
            WsTurnMode::PromptSubmit => spawn_upstream_ws_event_forwarder(
                events_rx,
                &outgoing,
                session_id.clone(),
                state.approval_broker.clone(),
                state.shutdown.clone(),
                state.stream_send_timeout,
                cancel_target.clone(),
                redaction_scopes,
            ),
        };
        let mut guard = WsTurnGuard {
            controls: Arc::clone(&state.controls),
            session_id: session_id.clone(),
            generation,
            forwarder: Some(forwarder.abort_handle()),
            _permits: permits,
            completed: false,
        };
        let mut shutdown = state.shutdown.clone();
        if mode == WsTurnMode::PromptSubmit {
            let acknowledgement =
                ws_rpc_result(response_id.clone(), json!({ "status": "streaming" }));
            if !send_bounded(
                &outgoing,
                ws_text(&acknowledgement),
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await
            {
                return;
            }
            if !send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.start",
                start_payload,
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await
            {
                cancel_turn_target(cancel_target.as_ref());
                return;
            }
        }
        let result = if let Some(prebooked) = prebooked {
            run_controlled_turn_prebooked_with_broker_and_context(
                state.agent.clone(),
                state.controls.clone(),
                state.approval_broker.clone(),
                session_id.clone(),
                prompt,
                Some(events_tx),
                prebooked,
                approval_context,
            )
            .await
        } else {
            run_controlled_turn_with_broker_and_context(
                state.agent.clone(),
                state.controls.clone(),
                state.approval_broker.clone(),
                session_id.clone(),
                prompt,
                Some(events_tx),
                approval_context,
            )
            .await
        };
        guard.completed = true;
        let _ = forwarder.await;
        let profile_secrets = state.agent.profile_secrets();
        if mode == WsTurnMode::PromptSubmit {
            let payload = match result {
                Ok(output) => json!({
                    "text": redact_with_secret_scopes(
                        output.content.clone(),
                        state.secrets(),
                        profile_secrets.as_deref(),
                        |text, secrets| Redactor::redact_text(&text, secrets),
                    ),
                    "usage": upstream_usage(output.usage),
                    "status": "complete"
                }),
                Err(HermesError::Cancelled(_)) => {
                    json!({ "text": "", "status": "interrupted" })
                }
                Err(error) => json!({
                    "text": "",
                    "status": "error",
                    "error": redact_with_secret_scopes(
                        sanitize_hermes_error_message(&error),
                        state.secrets(),
                        profile_secrets.as_deref(),
                        |text, secrets| Redactor::redact_text(&text, secrets),
                    )
                }),
            };
            let _ = send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.complete",
                payload,
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await;
            return;
        }
        let response = match result {
            Ok(output) => ws_rpc_result(
                response_id,
                json!({
                    "session_id": session_id,
                    "response": redact_with_secret_scopes(
                        output.content.clone(),
                        state.secrets(),
                        profile_secrets.as_deref(),
                        |text, secrets| Redactor::redact_text(&text, secrets),
                    ),
                    "usage": output.usage
                }),
            ),
            Err(error) => {
                let message = redact_with_secret_scopes(
                    sanitize_hermes_error_message(&error),
                    state.secrets(),
                    profile_secrets.as_deref(),
                    |text, secrets| Redactor::redact_text(&text, secrets),
                );
                ws_rpc_error(response_id, -32603, &message, None, None)
            }
        };
        let _ = send_bounded(
            &outgoing,
            ws_text(&response),
            &mut shutdown,
            state.stream_send_timeout,
        )
        .await;
    });
    None
}

struct SessionTurnUpstreamFormatter {
    redactor: StreamingDeltaRedactor,
}

impl SessionTurnUpstreamFormatter {
    fn new(gateway: Option<&SecretScope>, profile: Option<&SecretScope>) -> Self {
        Self {
            redactor: StreamingDeltaRedactor::new(gateway, profile),
        }
    }

    fn payload(&mut self, event: &AgentEvent) -> Option<(&'static str, Value)> {
        match event {
            AgentEvent::TextDelta { delta } => {
                let text = self.redactor.push(delta)?;
                Some(("message.delta", json!({ "text": text })))
            }
            AgentEvent::Status { message, .. } => {
                let text = self.redactor.redact_text(message);
                if text.trim().is_empty() {
                    return None;
                }
                Some(("message.delta", json!({ "text": text })))
            }
            AgentEvent::ReplySegmentSealed { .. } => {
                Some(("message.delta", json!({ "text": Value::Null })))
            }
            _ => None,
        }
    }

    fn finish(&mut self) -> Option<(&'static str, Value)> {
        self.redactor
            .finish()
            .map(|text| ("message.delta", json!({ "text": text })))
    }
}

fn upstream_completed_payload(completed: &SessionTurnCompleted) -> Value {
    match &completed.stop {
        TurnStopReason::Interrupted => {
            let mut payload = json!({
                "text": "",
                "status": "interrupted",
            });
            if !completed.steer_evidence.is_empty()
                && let Some(object) = payload.as_object_mut()
            {
                // A queued correction the aborted turn took never re-runs, so
                // its delivery evidence tells a client not to resend it.
                object.insert("steer_evidence".to_owned(), json!(completed.steer_evidence));
            }
            payload
        }
        TurnStopReason::Failed { message } => json!({
            "text": "",
            "status": "error",
            "error": message,
        }),
        TurnStopReason::Completed => json!({
            // Only a completed turn's answer text may be replayed as a
            // prompt; the stop reason itself never is.
            "text": completed.next_user_prompt().unwrap_or_default(),
            "usage": upstream_usage(completed.usage),
            "status": "complete",
        }),
    }
}

fn completed_turn_payload(completed: &SessionTurnCompleted) -> Value {
    json!({
        "type": "turn_completed",
        "turn_id": completed.turn_id,
        "response": completed.content,
        "usage": completed.usage,
        "status": completed.stop.status(),
        "error": completed.stop.error_message(),
        "steer_evidence": completed.steer_evidence,
    })
}

async fn send_completed_turn_event(
    outgoing: &SharedSender,
    session_id: &SessionId,
    completed: &SessionTurnCompleted,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) {
    let notification = json!({
        "jsonrpc": "2.0",
        "method": "event",
        "params": {
            "session_id": session_id,
            "event": completed_turn_payload(completed)
        }
    });
    let _ = send_bounded(outgoing, ws_text(&notification), shutdown, send_timeout).await;
}

async fn send_subscriber_completed(
    mode: WsTurnMode,
    emit_native_completed: bool,
    upstream: &mut SessionTurnUpstreamFormatter,
    outgoing: &SharedSender,
    session_id: &SessionId,
    completed: &SessionTurnCompleted,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) {
    if mode == WsTurnMode::Native {
        if emit_native_completed {
            send_completed_turn_event(outgoing, session_id, completed, shutdown, send_timeout)
                .await;
        }
        return;
    }
    if let Some((kind, payload)) = upstream.finish() {
        let _ = send_upstream_ws_event(outgoing, session_id, kind, payload, shutdown, send_timeout)
            .await;
    }
    let _ = send_upstream_ws_event(
        outgoing,
        session_id,
        "message.complete",
        upstream_completed_payload(completed),
        shutdown,
        send_timeout,
    )
    .await;
}

struct SessionTurnSubscriber {
    mode: WsTurnMode,
    session_id: SessionId,
    outgoing: SharedSender,
    shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    start_payload: Value,
    upstream: SessionTurnUpstreamFormatter,
    native: NativeAgentEventRedactor,
    reply_stream: crate::stream::ReplySegmentTracker,
    upstream_finished: bool,
    saw_message_start: bool,
}

impl SessionTurnSubscriber {
    async fn send_message_start(&mut self) -> bool {
        send_upstream_ws_event(
            &self.outgoing,
            &self.session_id,
            "message.start",
            self.start_payload.clone(),
            &mut self.shutdown,
            self.send_timeout,
        )
        .await
    }

    async fn handle_event(
        &mut self,
        event: SessionTurnEvent,
        turn_id: &str,
        emit_native_completed: bool,
    ) -> bool {
        match event {
            SessionTurnEvent::Agent(event) => {
                if self.mode == WsTurnMode::Native {
                    let payloads =
                        ws_agent_event_payload(&event, &mut self.reply_stream, &mut self.native);
                    if !send_native_ws_agent_payloads(
                        &self.outgoing,
                        &self.session_id,
                        Some(turn_id),
                        payloads,
                        &mut self.shutdown,
                        self.send_timeout,
                    )
                    .await
                    {
                        return false;
                    }
                } else if let Some((kind, payload)) = self.upstream.payload(&event)
                    && !send_upstream_ws_event(
                        &self.outgoing,
                        &self.session_id,
                        kind,
                        payload,
                        &mut self.shutdown,
                        self.send_timeout,
                    )
                    .await
                {
                    return false;
                }
            }
            SessionTurnEvent::Upstream { event, payload } => {
                if event == "message.start" {
                    if self.saw_message_start {
                        return true;
                    }
                    self.saw_message_start = true;
                }
                if !send_upstream_ws_event(
                    &self.outgoing,
                    &self.session_id,
                    event,
                    payload,
                    &mut self.shutdown,
                    self.send_timeout,
                )
                .await
                {
                    return false;
                }
            }
            SessionTurnEvent::Completed(completed) => {
                self.upstream_finished = true;
                if self.mode == WsTurnMode::Native
                    && !send_native_ws_agent_payloads(
                        &self.outgoing,
                        &self.session_id,
                        Some(turn_id),
                        self.native.finish(&mut self.reply_stream),
                        &mut self.shutdown,
                        self.send_timeout,
                    )
                    .await
                {
                    return false;
                }
                send_subscriber_completed(
                    self.mode,
                    emit_native_completed,
                    &mut self.upstream,
                    &self.outgoing,
                    &self.session_id,
                    &completed,
                    &mut self.shutdown,
                    self.send_timeout,
                )
                .await;
                return false;
            }
        }
        true
    }

    async fn finish(&mut self, turn_id: &str) {
        if self.mode == WsTurnMode::Native {
            let _ = send_native_ws_agent_payloads(
                &self.outgoing,
                &self.session_id,
                Some(turn_id),
                self.native.finish(&mut self.reply_stream),
                &mut self.shutdown,
                self.send_timeout,
            )
            .await;
        }
        if !self.upstream_finished
            && self.mode == WsTurnMode::PromptSubmit
            && let Some((kind, payload)) = self.upstream.finish()
        {
            let _ = send_upstream_ws_event(
                &self.outgoing,
                &self.session_id,
                kind,
                payload,
                &mut self.shutdown,
                self.send_timeout,
            )
            .await;
        }
    }
}

fn spawn_session_turn_subscriber(
    state: &RuntimeState,
    outgoing: SharedSender,
    session_id: SessionId,
    subscription: SessionTurnSubscription,
    registration: SessionTurnSubscriberRegistration,
    emit_native_completed: bool,
    tasks: &mut JoinSet<()>,
) {
    let mut shutdown = state.shutdown.clone();
    let send_timeout = state.stream_send_timeout;
    let gateway_secrets = state.secrets().cloned();
    let profile_secrets = state.agent.profile_secrets();
    tasks.spawn(async move {
        let _registration = registration;
        let SessionTurnSubscription {
            turn_id,
            mode,
            start_payload,
            mut events,
            completed,
        } = subscription;
        let mut upstream =
            SessionTurnUpstreamFormatter::new(gateway_secrets.as_ref(), profile_secrets.as_deref());
        let native =
            NativeAgentEventRedactor::new(gateway_secrets.as_ref(), profile_secrets.as_deref());
        if let Some(completed) = completed {
            send_subscriber_completed(
                mode,
                true,
                &mut upstream,
                &outgoing,
                &session_id,
                &completed,
                &mut shutdown,
                send_timeout,
            )
            .await;
            return;
        }
        let mut subscriber = SessionTurnSubscriber {
            mode,
            session_id,
            outgoing,
            shutdown,
            send_timeout,
            start_payload,
            upstream,
            native,
            reply_stream: crate::stream::ReplySegmentTracker::default(),
            upstream_finished: false,
            saw_message_start: false,
        };
        if emit_native_completed {
            // A viewer that subscribed to someone else's turn gets the start
            // frame first, whatever mode the turn runs in, so it paints the
            // peer's user message and attachments instead of only the reply.
            // The submitting connection subscribes with `emit_native_completed`
            // false and already received its own start.
            subscriber.saw_message_start = mode == WsTurnMode::PromptSubmit;
            if !subscriber.send_message_start().await {
                return;
            }
        }
        loop {
            let event = {
                let shutdown = &mut subscriber.shutdown;
                tokio::select! {
                    () = wait_for_optional_shutdown(shutdown), if shutdown.is_some() => break,
                    event = events.recv() => event,
                }
            };
            let Ok(event) = event else {
                break;
            };
            if !subscriber
                .handle_event(event, &turn_id, emit_native_completed)
                .await
            {
                break;
            }
        }
        subscriber.finish(&turn_id).await;
    });
}

#[allow(clippy::too_many_arguments)]
fn spawn_detached_session_turn(
    state: Arc<RuntimeState>,
    outgoing: Option<SharedSender>,
    session_id: SessionId,
    prompt: String,
    response_id: Value,
    mode: WsTurnMode,
    start_payload: Value,
    approval_context: TurnApprovalContext,
    prebooked: Option<(watch::Receiver<bool>, ActiveTurn)>,
    permits: (
        Option<tokio::sync::OwnedSemaphorePermit>,
        Option<tokio::sync::OwnedSemaphorePermit>,
    ),
) {
    let turn_id = approval_context.turn_id.clone();
    tokio::spawn(async move {
        let generation = prebooked.as_ref().map(|(_, active)| active.generation);
        let (events_tx, mut events_rx) = mpsc::channel::<AgentEvent>(TURN_EVENT_CHANNEL_CAPACITY);
        let publisher = {
            let hub = Arc::clone(&state.session_turns);
            let publisher_session = session_id.clone();
            let publisher_turn = turn_id.clone();
            let broker = state.approval_broker.clone();
            tokio::spawn(async move {
                while let Some(event) = events_rx.recv().await {
                    if let AgentEvent::ApprovalRequested { ref call_id, .. } = event
                        && let Some(broker) = broker.as_ref()
                    {
                        broker.associate_call_id(publisher_session.as_str(), call_id.clone());
                    }
                    hub.publish(
                        publisher_session.as_str(),
                        &publisher_turn,
                        SessionTurnEvent::Agent(event),
                    );
                }
            })
        };
        let mut guard = WsTurnGuard {
            controls: Arc::clone(&state.controls),
            session_id: session_id.clone(),
            generation,
            forwarder: None,
            _permits: permits,
            completed: false,
        };
        let mut shutdown = state.shutdown.clone();
        if mode == WsTurnMode::PromptSubmit {
            state.session_turns.publish(
                session_id.as_str(),
                &turn_id,
                SessionTurnEvent::Upstream {
                    event: "message.start",
                    payload: start_payload,
                },
            );
        }
        let result = if let Some(prebooked) = prebooked {
            run_controlled_turn_prebooked_with_broker_and_context(
                state.agent.clone(),
                state.controls.clone(),
                state.approval_broker.clone(),
                session_id.clone(),
                prompt,
                Some(events_tx),
                prebooked,
                approval_context,
            )
            .await
        } else {
            run_controlled_turn_with_broker_and_context(
                state.agent.clone(),
                state.controls.clone(),
                state.approval_broker.clone(),
                session_id.clone(),
                prompt,
                Some(events_tx),
                approval_context,
            )
            .await
        };
        guard.completed = true;
        drop(guard);
        let _ = publisher.await;
        let profile_secrets = state.agent.profile_secrets();
        let completed = match &result {
            Ok(output) => SessionTurnCompleted {
                turn_id: turn_id.clone(),
                content: bounded_turn_result(&redact_with_secret_scopes(
                    output.content.clone(),
                    state.secrets(),
                    profile_secrets.as_deref(),
                    |text, secrets| Redactor::redact_text(&text, secrets),
                )),
                usage: output.usage,
                stop: TurnStopReason::Completed,
                steer_evidence: BTreeMap::new(),
            },
            Err(HermesError::Cancelled(_)) => SessionTurnCompleted {
                turn_id: turn_id.clone(),
                content: String::new(),
                usage: TokenUsage::default(),
                stop: TurnStopReason::Interrupted,
                // Each queued correction this turn took is settled by
                // admission id, so a lost acknowledgement can be reconciled
                // instead of resending a correction the model already read.
                steer_evidence: state.controls.last_steer_evidence(&session_id),
            },
            Err(error) => SessionTurnCompleted {
                turn_id: turn_id.clone(),
                content: String::new(),
                usage: TokenUsage::default(),
                stop: TurnStopReason::Failed {
                    message: redact_with_secret_scopes(
                        sanitize_hermes_error_message(error),
                        state.secrets(),
                        profile_secrets.as_deref(),
                        |text, secrets| Redactor::redact_text(&text, secrets),
                    ),
                },
                steer_evidence: state.controls.last_steer_evidence(&session_id),
            },
        };
        if mode == WsTurnMode::Native
            && let Some(outgoing) = outgoing.as_ref()
        {
            deliver_detached_turn_completion(
                &state,
                outgoing,
                &session_id,
                &response_id,
                &result,
                &completed,
                &mut shutdown,
            )
            .await;
        }
        state.session_turns.complete(session_id.as_str(), completed);
    });
}

/// Delivers the final `turn.send`/`turn.steer` response for a detached
/// `WsTurnMode::Native` turn to the connection that started it. Upstream
/// (`prompt.submit`) completions are published through the session turn hub
/// instead, so they never take this path.
async fn deliver_detached_turn_completion(
    state: &RuntimeState,
    outgoing: &SharedSender,
    session_id: &SessionId,
    response_id: &Value,
    result: &HermesResult<TurnOutput>,
    completed: &SessionTurnCompleted,
    shutdown: &mut Option<watch::Receiver<bool>>,
) {
    let profile_secrets = state.agent.profile_secrets();
    let response = match result {
        Ok(output) => ws_rpc_result(
            response_id.clone(),
            json!({
                "session_id": session_id,
                "turn_id": completed.turn_id,
                "response": redact_with_secret_scopes(
                    output.content.clone(),
                    state.secrets(),
                    profile_secrets.as_deref(),
                    |text, secrets| Redactor::redact_text(&text, secrets),
                ),
                "usage": output.usage
            }),
        ),
        Err(error) => {
            let message = redact_with_secret_scopes(
                sanitize_hermes_error_message(error),
                state.secrets(),
                profile_secrets.as_deref(),
                |text, secrets| Redactor::redact_text(&text, secrets),
            );
            ws_rpc_error(response_id.clone(), -32603, &message, None, None)
        }
    };
    let _ = send_bounded(
        outgoing,
        ws_text(&response),
        shutdown,
        state.stream_send_timeout,
    )
    .await;
}

fn upstream_usage(usage: TokenUsage) -> Value {
    json!({
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "reasoning": usage.reasoning_tokens,
        "prompt": usage.input_tokens,
        "completion": usage.output_tokens,
        "total": usage.total(),
        "cache_read": usage.cache_read_tokens,
        "cache_write": usage.cache_write_tokens
    })
}

async fn send_upstream_ws_event(
    outgoing: &SharedSender,
    session_id: &SessionId,
    event: &str,
    payload: Value,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) -> bool {
    let notification = json!({
        "jsonrpc": "2.0",
        "method": "event",
        "params": {
            "type": event,
            "session_id": session_id,
            "payload": payload
        }
    });
    send_bounded(outgoing, ws_text(&notification), shutdown, send_timeout).await
}

async fn send_native_ws_agent_payloads(
    outgoing: &SharedSender,
    session_id: &SessionId,
    turn_id: Option<&str>,
    payloads: Vec<Value>,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) -> bool {
    for payload in payloads {
        let params = match turn_id {
            Some(turn_id) => json!({
                "session_id": session_id,
                "turn_id": turn_id,
                "event": payload
            }),
            None => json!({
                "session_id": session_id,
                "event": payload
            }),
        };
        let notification = json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": params
        });
        if !send_bounded(outgoing, ws_text(&notification), shutdown, send_timeout).await {
            return false;
        }
    }
    true
}

const STREAMING_REDACTION_MIN_CARRY_BYTES: usize = 128;
const STREAMING_REDACTION_MAX_BUFFER_BYTES: usize = 64 * 1024;

fn clamp_split_outside_pem_blocks(pending: &str, split: usize) -> usize {
    if pending.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES {
        return split;
    }
    let mut split = split;
    let mut search_from = 0_usize;
    while let Some(relative_begin) = pending[search_from..].find("-----BEGIN ") {
        let begin_idx = search_from + relative_begin;
        let block_end = if let Some(relative_end) = pending[begin_idx..].find("-----END ") {
            let end_idx = begin_idx + relative_end;
            pending
                .get(end_idx + 9..)
                .and_then(|after_end| after_end.find("-----"))
                .map_or(pending.len(), |relative_close| {
                    end_idx + 9 + relative_close + 5
                })
        } else {
            pending.len()
        };
        if split > begin_idx && split < block_end {
            split = split.min(begin_idx);
        }
        search_from = begin_idx + "-----BEGIN ".len();
    }
    split
}

const STREAMING_OVERFLOW_PARTIAL_CREDENTIAL_HOLD_BYTES: usize = 8192;

const STREAMING_CREDENTIAL_LITERAL_HEADS: &[&str] = &[
    "sk-",
    "AIzaSy",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "AKIA",
    "xox",
    "-----BEGIN",
    "sk_live_",
    "rk_live_",
    "glpat-",
    "npm_",
    "hf_",
    "eyJ",
    "bearer",
    "basic",
    "authorization",
];

const STREAMING_ASSIGNMENT_KEYWORDS: &[&str] = &[
    "aws_secret_access_key",
    "private_key",
    "private-key",
    "access_key",
    "access-key",
    "api_key",
    "api-key",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "cookie",
];

fn is_streaming_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn starts_at_streaming_word_boundary(text: &str, start: usize) -> bool {
    start == 0
        || text
            .as_bytes()
            .get(start - 1)
            .copied()
            .is_some_and(|byte| !is_streaming_word_byte(byte))
}

fn starts_with_ignore_ascii_case(text: &str, start: usize, needle: &str) -> bool {
    text.get(start..start.saturating_add(needle.len()))
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(needle))
}

fn skip_streaming_whitespace(text: &str, start: usize) -> usize {
    let mut index = start;
    while let Some(rest) = text.get(index..) {
        let Some(character) = rest.chars().next() else {
            break;
        };
        if !character.is_whitespace() {
            break;
        }
        index += character.len_utf8();
    }
    index
}

fn streaming_char_before(text: &str, end: usize) -> Option<char> {
    text.get(..end)?.chars().next_back()
}

fn skip_streaming_whitespace_backward(text: &str, end: usize) -> usize {
    let mut index = end;
    while let Some(character) = streaming_char_before(text, index) {
        if !character.is_whitespace() {
            break;
        }
        index -= character.len_utf8();
    }
    index
}

fn skip_streaming_non_whitespace_backward(text: &str, end: usize) -> usize {
    let mut index = end;
    while let Some(character) = streaming_char_before(text, index) {
        if character.is_whitespace() {
            break;
        }
        index -= character.len_utf8();
    }
    index
}

fn scan_streaming_token(text: &str, start: usize, allowed: impl Fn(u8) -> bool) -> usize {
    let bytes = text.as_bytes();
    let mut end = start;
    while let Some(byte) = bytes.get(end).copied() {
        if !allowed(byte) {
            break;
        }
        end += 1;
    }
    end
}

fn streaming_pem_block_end(text: &str, start: usize) -> usize {
    let Some(rest) = text.get(start..) else {
        return start;
    };
    let Some(relative_end) = rest.find("-----END ") else {
        return text.len();
    };
    let end_idx = start + relative_end;
    text.get(end_idx + 9..)
        .and_then(|after_end| after_end.find("-----"))
        .map_or(text.len(), |relative_close| {
            end_idx + 9 + relative_close + 5
        })
}

fn streaming_assignment_value_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    if let Some(quote @ (b'"' | b'\'')) = bytes.get(start).copied() {
        let mut index = start + 1;
        while let Some(byte) = bytes.get(index).copied() {
            if byte == b'\\' {
                index += 1;
                if bytes.get(index).is_some() {
                    index += 1;
                }
            } else if byte == quote || byte == b'\n' || byte == b'\r' {
                if byte == quote {
                    index += 1;
                }
                break;
            } else {
                index += 1;
            }
        }
        index
    } else {
        let mut index = start;
        while let Some(rest) = text.get(index..) {
            let Some(character) = rest.chars().next() else {
                break;
            };
            if character.is_whitespace()
                || matches!(character, '\'' | '"' | '&' | ',' | '}' | ']' | ';' | ')')
            {
                break;
            }
            index += character.len_utf8();
        }
        index
    }
}

fn streaming_telegram_span_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if !bytes
        .get(start)
        .copied()
        .is_some_and(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    if start > 0
        && bytes
            .get(start - 1)
            .copied()
            .is_some_and(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let mut digits_end = start;
    while bytes
        .get(digits_end)
        .copied()
        .is_some_and(|byte| byte.is_ascii_digit())
    {
        digits_end += 1;
    }
    let digit_count = digits_end - start;
    if !(8..=12).contains(&digit_count) {
        return None;
    }
    if !text
        .get(digits_end..)
        .is_some_and(|rest| rest.starts_with(":AA"))
    {
        return None;
    }
    Some(scan_streaming_token(text, digits_end + 3, |byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
    }))
}

fn builtin_credential_span_end(text: &str, start: usize) -> Option<usize> {
    let rest = text.get(start..)?;
    if rest.starts_with("eyJ") && starts_at_streaming_word_boundary(text, start) {
        return Some(scan_streaming_token(text, start, |byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
        }));
    }
    if rest.starts_with("sk-") {
        return Some(scan_streaming_token(text, start + 3, |byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
        }));
    }
    if rest.starts_with("AIzaSy") {
        return Some(scan_streaming_token(text, start + 6, |byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
        }));
    }
    for prefix in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"] {
        if rest.starts_with(prefix) {
            return Some(scan_streaming_token(text, start + prefix.len(), |byte| {
                byte.is_ascii_alphanumeric()
            }));
        }
    }
    if rest.starts_with("github_pat_") {
        return Some(scan_streaming_token(text, start + 11, |byte| {
            byte.is_ascii_alphanumeric() || byte == b'_'
        }));
    }
    if rest.starts_with("AKIA") {
        return Some(scan_streaming_token(text, start + 4, |byte| {
            byte.is_ascii_digit() || byte.is_ascii_uppercase()
        }));
    }
    if rest.starts_with("xox") {
        return Some(scan_streaming_token(text, start + 3, |byte| {
            byte.is_ascii_alphanumeric()
                || matches!(byte, b'%' | b'+' | b'/' | b'=' | b'_' | b'-' | b'.')
        }));
    }
    if rest.starts_with("-----BEGIN") {
        return Some(streaming_pem_block_end(text, start));
    }
    if rest.starts_with("sk_live_") || rest.starts_with("rk_live_") {
        return Some(scan_streaming_token(text, start + 8, |byte| {
            byte.is_ascii_alphanumeric()
        }));
    }
    if rest.starts_with("glpat-") {
        return Some(scan_streaming_token(text, start + 6, |byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
        }));
    }
    if rest.starts_with("npm_") {
        return Some(scan_streaming_token(text, start + 4, |byte| {
            byte.is_ascii_alphanumeric()
        }));
    }
    if rest.starts_with("hf_") {
        return Some(scan_streaming_token(text, start + 3, |byte| {
            byte.is_ascii_alphanumeric()
        }));
    }
    if let Some(end) = streaming_telegram_span_end(text, start) {
        return Some(end);
    }
    if starts_with_ignore_ascii_case(text, start, "bearer")
        && starts_at_streaming_word_boundary(text, start)
    {
        let token_start = skip_streaming_whitespace(text, start + 6);
        if token_start > start + 6 {
            return Some(scan_streaming_token(text, token_start, |byte| {
                byte.is_ascii_alphanumeric()
                    || matches!(byte, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
            }));
        }
    }
    if starts_with_ignore_ascii_case(text, start, "authorization")
        && starts_at_streaming_word_boundary(text, start)
    {
        let mut index = skip_streaming_whitespace(text, start + 13);
        if text.as_bytes().get(index).copied() == Some(b':') {
            index = skip_streaming_whitespace(text, index + 1);
            if starts_with_ignore_ascii_case(text, index, "basic") {
                let token_start = skip_streaming_whitespace(text, index + 5);
                if token_start > index + 5 {
                    return Some(scan_streaming_token(text, token_start, |byte| {
                        byte.is_ascii_alphanumeric()
                            || matches!(byte, b'+' | b'/' | b'=' | b'.' | b'_' | b'~' | b'-')
                    }));
                }
            }
        }
    }
    if starts_with_ignore_ascii_case(text, start, "basic")
        && starts_at_streaming_word_boundary(text, start)
    {
        let token_start = skip_streaming_whitespace(text, start + 5);
        if token_start > start + 5 {
            return Some(scan_streaming_token(text, token_start, |byte| {
                byte.is_ascii_alphanumeric()
                    || matches!(byte, b'+' | b'/' | b'=' | b'.' | b'_' | b'~' | b'-')
            }));
        }
    }
    for keyword in STREAMING_ASSIGNMENT_KEYWORDS {
        if !starts_with_ignore_ascii_case(text, start, keyword) {
            continue;
        }
        let mut index = skip_streaming_whitespace(text, start + keyword.len());
        if matches!(text.as_bytes().get(index).copied(), Some(b'\'' | b'"')) {
            index = skip_streaming_whitespace(text, index + 1);
        }
        if !matches!(text.as_bytes().get(index).copied(), Some(b':' | b'=')) {
            continue;
        }
        index = skip_streaming_whitespace(text, index + 1);
        return Some(streaming_assignment_value_end(text, index));
    }
    None
}

fn streaming_digits_start(bytes: &[u8], end: usize) -> usize {
    let mut start = end;
    while start > 0
        && bytes
            .get(start - 1)
            .copied()
            .is_some_and(|byte| byte.is_ascii_digit())
    {
        start -= 1;
    }
    start
}

fn partial_streaming_credential_head_start(pending: &str, split: usize) -> Option<usize> {
    let max_len = STREAMING_CREDENTIAL_LITERAL_HEADS
        .iter()
        .chain(STREAMING_ASSIGNMENT_KEYWORDS.iter())
        .map(|needle| needle.len())
        .max()
        .unwrap_or(0);
    let lower = split.saturating_sub(max_len);
    let mut best: Option<usize> = None;
    for start in (lower..split).rev() {
        if !pending.is_char_boundary(start) {
            continue;
        }
        let available_end =
            pending.floor_char_boundary(pending.len().min(start.saturating_add(max_len)));
        let Some(available) = pending.get(start..available_end) else {
            continue;
        };
        if available.is_empty() || !available.is_ascii() {
            continue;
        }
        let available_bytes = available.as_bytes();
        let matches = STREAMING_CREDENTIAL_LITERAL_HEADS
            .iter()
            .chain(STREAMING_ASSIGNMENT_KEYWORDS.iter())
            .any(|needle| {
                let needle_bytes = needle.as_bytes();
                let compare_len = available_bytes.len().min(needle_bytes.len());
                let Some(needle_prefix) = needle_bytes.get(..compare_len) else {
                    return false;
                };
                let Some(available_prefix) = available_bytes.get(..compare_len) else {
                    return false;
                };
                needle_prefix.eq_ignore_ascii_case(available_prefix)
                    && split <= start.saturating_add(compare_len)
            });
        if matches {
            best = Some(best.map_or(start, |current| current.min(start)));
        }
    }
    best
}

fn partial_streaming_telegram_split_start(pending: &str, split: usize) -> Option<usize> {
    let bytes = pending.as_bytes();
    let head = pending.get(..split)?;
    let separator = if head.ends_with(":A") {
        2
    } else {
        usize::from(head.ends_with(':'))
    };
    if separator > 0 {
        let digits_end = split - separator;
        let digits_start = streaming_digits_start(bytes, digits_end);
        if (8..=12).contains(&(digits_end - digits_start)) {
            return Some(digits_start);
        }
    }
    let starts_with_digit = bytes
        .get(split.wrapping_sub(1))
        .copied()
        .is_some_and(|byte| byte.is_ascii_digit())
        || bytes
            .get(split)
            .copied()
            .is_some_and(|byte| byte.is_ascii_digit());
    if !starts_with_digit {
        return None;
    }
    let digits_start = streaming_digits_start(bytes, split);
    if digits_start >= split {
        return None;
    }
    let mut digits_end = split;
    while bytes
        .get(digits_end)
        .copied()
        .is_some_and(|byte| byte.is_ascii_digit())
    {
        digits_end += 1;
    }
    let digit_count = digits_end - digits_start;
    if digit_count > 12 {
        return None;
    }
    let rest = pending.get(digits_end..)?;
    if rest.is_empty() {
        return Some(digits_start);
    }
    if rest.starts_with(':') && digit_count >= 8 {
        return Some(digits_start);
    }
    None
}

fn clamp_split_for_builtin_prefixes_once(pending: &str, split: usize) -> usize {
    if split == 0 || split >= pending.len() {
        return split;
    }
    let mut clamped = split;
    for (start, _) in pending.char_indices() {
        if start >= clamped {
            break;
        }
        if let Some(end) = builtin_credential_span_end(pending, start)
            && end >= clamped
        {
            clamped = start;
            if clamped == 0 {
                return 0;
            }
        }
    }
    if let Some(start) = partial_streaming_credential_head_start(pending, clamped) {
        clamped = clamped.min(start);
    }
    if clamped > 0
        && let Some(start) = partial_streaming_telegram_split_start(pending, clamped)
    {
        clamped = clamped.min(start);
    }
    clamped
}

fn clamp_split_for_builtin_prefixes(pending: &str, split: usize) -> usize {
    let mut clamped = split;
    for _ in 0..8 {
        let next = clamp_split_for_builtin_prefixes_once(pending, clamped);
        if next == clamped {
            return clamped;
        }
        clamped = next;
        if clamped == 0 {
            return 0;
        }
    }
    0
}

fn ordered_secret_scopes(
    gateway: Option<&SecretScope>,
    profile: Option<&SecretScope>,
) -> Vec<SecretScope> {
    let mut scopes = Vec::with_capacity(2);
    if let Some(scope) = gateway {
        scopes.push(scope.clone());
    }
    if let Some(scope) = profile {
        scopes.push(scope.clone());
    }
    scopes
}

fn redact_text_with_ordered_scopes(text: &str, scopes: &[SecretScope]) -> String {
    if scopes.is_empty() {
        return Redactor::redact_text(text, None);
    }
    scopes.iter().fold(text.to_owned(), |text, scope| {
        Redactor::redact_text(&text, Some(scope))
    })
}

/// [`redact_text_with_ordered_scopes`] on the streaming redaction surface.
///
/// Unclosed private-key PEM blocks are retained instead of being shrunk to a
/// placeholder, so an oversized streaming buffer that consists of a growing
/// key stays above the carry window and latches fail-closed rather than
/// quietly dropping below the overflow bound.
fn redact_streaming_text_with_ordered_scopes(text: &str, scopes: &[SecretScope]) -> String {
    if scopes.is_empty() {
        return Redactor::redact_streaming_text(text, None);
    }
    scopes.iter().fold(text.to_owned(), |text, scope| {
        Redactor::redact_streaming_text(&text, Some(scope))
    })
}

fn redact_json_with_ordered_scopes(value: Value, scopes: &[SecretScope]) -> Value {
    if scopes.is_empty() {
        return redact_json_value_with_secrets(value, None);
    }
    scopes.iter().fold(value, |value, scope| {
        redact_json_value_with_secrets(value, Some(scope))
    })
}

struct StreamingDeltaRedactor {
    pending: String,
    carry_bytes: usize,
    scopes: Vec<SecretScope>,
    failed_closed: bool,
}

impl StreamingDeltaRedactor {
    fn new(gateway: Option<&SecretScope>, profile: Option<&SecretScope>) -> Self {
        let scopes = ordered_secret_scopes(gateway, profile);
        let longest_secret = scopes
            .iter()
            .map(SecretScope::max_secret_len)
            .max()
            .unwrap_or(0);
        Self {
            pending: String::new(),
            carry_bytes: longest_secret.clamp(
                STREAMING_REDACTION_MIN_CARRY_BYTES,
                STREAMING_REDACTION_MAX_BUFFER_BYTES,
            ),
            scopes,
            failed_closed: false,
        }
    }

    fn push(&mut self, delta: &str) -> Option<String> {
        if self.failed_closed {
            return None;
        }
        self.pending.push_str(delta);
        if self.pending.len() <= self.carry_bytes {
            return None;
        }

        let mut split = self
            .pending
            .floor_char_boundary(self.pending.len() - self.carry_bytes);
        split = clamp_split_outside_pem_blocks(&self.pending, split);

        split = skip_streaming_non_whitespace_backward(&self.pending, split);

        let mut lookback_steps = 0_usize;
        while split > 0 && lookback_steps < 3 {
            let word_end = skip_streaming_whitespace_backward(&self.pending, split);
            let word_start = skip_streaming_non_whitespace_backward(&self.pending, word_end);
            if word_start == word_end {
                break;
            }

            let Some(preceding_word) = self.pending.get(word_start..word_end) else {
                break;
            };
            let separator = preceding_word == "=" || preceding_word == ":";
            let assignment_word = preceding_word.eq_ignore_ascii_case("bearer")
                || preceding_word.eq_ignore_ascii_case("authorization:")
                || preceding_word.ends_with(':')
                || preceding_word.ends_with('=');
            if !separator && !assignment_word {
                break;
            }

            let mut next_split = word_start;
            if separator {
                // Keep a spaced assignment key with its separator and value.
                let key_end = skip_streaming_whitespace_backward(&self.pending, word_start);
                let key_start = skip_streaming_non_whitespace_backward(&self.pending, key_end);
                if key_start < key_end {
                    next_split = key_start;
                }
            }

            if next_split >= split {
                break;
            }
            split = next_split;
            lookback_steps += 1;
        }

        split = clamp_split_outside_pem_blocks(&self.pending, split);
        for scope in &self.scopes {
            split = scope.clamp_split_for_secrets(&self.pending, split);
            split = clamp_split_outside_pem_blocks(&self.pending, split);
        }
        let mut forced_split = split;
        split = clamp_split_for_builtin_prefixes(&self.pending, split);
        split = clamp_split_outside_pem_blocks(&self.pending, split);

        if split == 0 && self.pending.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES {
            // Redact the full pending buffer before forced overflow slicing so
            // secrets crossing the forced split boundary are already replaced.
            // The streaming surface keeps an unclosed PEM block intact, so it
            // can never shrink the buffer below the carry window: the block
            // still pins the split at zero and latches fail-closed below.
            self.pending = redact_streaming_text_with_ordered_scopes(&self.pending, &self.scopes);
            if self.pending.len() <= self.carry_bytes {
                return None;
            }
            split = self
                .pending
                .floor_char_boundary(self.pending.len().saturating_sub(self.carry_bytes));
            split = clamp_split_outside_pem_blocks(&self.pending, split);
            for scope in &self.scopes {
                split = scope.clamp_split_for_secrets(&self.pending, split);
                split = clamp_split_outside_pem_blocks(&self.pending, split);
            }
            forced_split = split;
            split = clamp_split_for_builtin_prefixes(&self.pending, split);
            split = clamp_split_outside_pem_blocks(&self.pending, split);
        }
        if self.pending.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES
            && (split == 0
                || forced_split.saturating_sub(split)
                    > STREAMING_OVERFLOW_PARTIAL_CREDENTIAL_HOLD_BYTES
                || self.pending.len().saturating_sub(split) > STREAMING_REDACTION_MAX_BUFFER_BYTES)
        {
            self.failed_closed = true;
            self.pending.clear();
            return Some("[REDACTED]".to_owned());
        }
        if split == 0 {
            return None;
        }

        let tail = self.pending.split_off(split);
        let head = std::mem::replace(&mut self.pending, tail);
        let redacted = redact_text_with_ordered_scopes(&head, &self.scopes);
        (!redacted.is_empty()).then_some(redacted)
    }

    fn finish(&mut self) -> Option<String> {
        if self.failed_closed {
            self.pending.clear();
            return None;
        }
        let pending = std::mem::take(&mut self.pending);
        if pending.is_empty() {
            None
        } else {
            Some(redact_text_with_ordered_scopes(&pending, &self.scopes))
        }
    }

    fn redact_text(&self, text: &str) -> String {
        redact_text_with_ordered_scopes(text, &self.scopes)
    }

    fn redact_json(&self, value: Value) -> Value {
        redact_json_with_ordered_scopes(value, &self.scopes)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod streaming_delta_redactor_tests {
    use super::*;

    fn run_stream<'a>(
        chunks: impl IntoIterator<Item = &'a str>,
        secrets: Option<&SecretScope>,
    ) -> (Vec<String>, String) {
        let mut redactor = StreamingDeltaRedactor::new(secrets, None);
        let mut frames = Vec::new();
        for chunk in chunks {
            if let Some(frame) = redactor.push(chunk) {
                frames.push(frame);
            }
        }
        frames.extend(redactor.finish());
        let streamed = frames.concat();
        (frames, streamed)
    }

    fn character_chunks(text: &str, characters_per_chunk: usize) -> Vec<String> {
        text.chars()
            .collect::<Vec<_>>()
            .chunks(characters_per_chunk)
            .map(|chunk| chunk.iter().collect())
            .collect()
    }

    fn assert_fragments_absent(frames: &[String], streamed: &str, fragments: &[&str]) {
        for fragment in fragments {
            assert!(
                !streamed.contains(fragment),
                "streamed text contained a secret fragment"
            );
            assert!(
                frames.iter().all(|frame| !frame.contains(fragment)),
                "a streamed frame contained a secret fragment"
            );
        }
    }

    #[test]
    fn pattern_secret_is_not_redacted_until_its_token_is_complete() {
        let chunks = [
            "ordinary streaming text ".repeat(12),
            "sk-test-split-secret".to_owned(),
            "-value-99".to_owned(),
            " suffix with more ordinary streaming text.".to_owned(),
        ];
        assert!(chunks.concat().len() > 256);

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&chunks.concat(), None);

        assert!(frames.len() >= 2);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_eq!(streamed, expected);
        for fragment in ["sk-test-split-secret", "-value-99"] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn split_slack_cookie_and_rotating_token_never_leak() {
        let tokens = [
            (
                format!("xoxd-%2F{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
                6,
            ),
            (format!("xoxe.xoxp-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)), 5),
        ];

        for (token, split) in tokens {
            let trailing = " trailing words keep flowing onward".repeat(6);
            assert!(trailing.len() > 180);
            let chunks = [
                "ordinary streaming text ".repeat(12),
                token[..split].to_owned(),
                token[split..].to_owned(),
                trailing,
            ];
            let full = chunks.concat();

            let mut redactor = StreamingDeltaRedactor::new(None, None);
            let mut frames = Vec::new();
            for chunk in &chunks {
                frames.extend(redactor.push(chunk));
            }
            let streamed = frames.concat();

            assert!(frames.len() >= 2);
            assert!(streamed.contains("[REDACTED]"));
            assert!(!streamed.contains("xox"));
            for start in 0..=token.len().saturating_sub(8) {
                assert_fragments_absent(&frames, &streamed, &[&token[start..start + 8]]);
            }

            frames.extend(redactor.finish());
            let joined = frames.concat();

            assert!(joined.contains("[REDACTED]"));
            assert_eq!(joined.matches("[REDACTED]").count(), 1);
            assert_eq!(joined, Redactor::redact_text(&full, None));
            for start in 0..=token.len().saturating_sub(8) {
                assert_fragments_absent(&frames, &joined, &[&token[start..start + 8]]);
            }
        }
    }

    #[test]
    fn bearer_scheme_stays_with_a_split_token() {
        let token = "a1".repeat(20);
        let chunks = [
            "request metadata ".repeat(16),
            "Authorization: Bearer ".to_owned(),
            token[..20].to_owned(),
            token[20..].to_owned(),
            " response complete".to_owned(),
        ];

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&chunks.concat(), None);

        assert!(frames.len() >= 2);
        assert!(streamed.contains("Bearer [REDACTED]"));
        assert_eq!(streamed, expected);
        for fragment in [&token[..], &token[..20], &token[20..]] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn private_key_block_is_held_until_complete() {
        let body = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo".repeat(50);
        assert!(body.len() > 1500);
        let header = "-----BEGIN PRIVATE KEY-----\n";
        let footer = "\n-----END PRIVATE KEY-----";
        let prefix = "before key ".repeat(24);
        let suffix = " after key".repeat(24);
        let chunks = [
            prefix,
            header.to_owned(),
            body[..body.len() / 2].to_owned(),
            body[body.len() / 2..].to_owned(),
            format!("{footer}{suffix}"),
        ];

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&chunks.concat(), None);

        assert!(frames.len() >= 2);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_eq!(streamed, expected);
        for fragment in [
            header,
            &body[..32],
            &body[body.len() / 2..body.len() / 2 + 32],
            footer,
        ] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn registered_secret_sets_the_carry_length() {
        let secret = format!("registered-{}", "xy".repeat(650));
        assert!(secret.len() > 1200);
        let mut scope = SecretScope::in_memory();
        scope.set("STREAMING_TEST_SECRET", secret.clone()).unwrap();
        assert_eq!(
            StreamingDeltaRedactor::new(Some(&scope), None).carry_bytes,
            scope.max_secret_len()
        );
        assert_eq!(scope.max_secret_len(), secret.len().div_ceil(3) * 4);
        let chunks = [
            "registered value follows ".repeat(12),
            secret[..600].to_owned(),
            secret[600..1100].to_owned(),
            format!("{} ordinary suffix", &secret[1100..]),
        ];

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), Some(&scope));
        let expected = Redactor::redact_text(&chunks.concat(), Some(&scope));

        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_eq!(streamed, expected);
        for fragment in [&secret[..], &secret[..600], &secret[600..1100]] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn multibyte_boundaries_preserve_lossless_text() {
        let text = "préface € 漢字 and café\n".repeat(24);
        let chunks = character_chunks(&text, 19);
        assert!(chunks.len() > 4);

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);

        assert!(frames.len() > 1);
        assert_eq!(streamed, text);
        assert_eq!(streamed, Redactor::redact_text(&text, None));
    }

    #[test]
    fn unbroken_input_flushes_at_the_buffer_limit() {
        let input = "x".repeat(STREAMING_REDACTION_MAX_BUFFER_BYTES + 8192);
        let mut redactor = StreamingDeltaRedactor::new(None, None);
        let mut frames = Vec::new();
        let mut maximum_pending = 0;

        for bytes in input.as_bytes().chunks(4096) {
            let chunk = std::str::from_utf8(bytes).unwrap();
            if let Some(frame) = redactor.push(chunk) {
                frames.push(frame);
            }
            maximum_pending = maximum_pending.max(redactor.pending.len());
            assert!(redactor.pending.len() <= STREAMING_REDACTION_MAX_BUFFER_BYTES);
        }

        assert_ne!(frames.len(), 0);
        assert!(maximum_pending <= STREAMING_REDACTION_MAX_BUFFER_BYTES);
        frames.extend(redactor.finish());
        assert!(frames.len() >= 2);
        assert_eq!(frames.concat(), input);
    }

    #[test]
    fn overflow_flush_redacts_secrets_crossing_forced_split_boundary() {
        let mut scope = SecretScope::in_memory();
        let secret = "overflow-boundary-value-00001";
        scope.set("OVERFLOW_TEST_SECRET", secret).unwrap();
        let input = format!("{}{}{}", "x".repeat(65_400), secret, "x".repeat(120));
        assert!(input.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES);

        let mut redactor = StreamingDeltaRedactor::new(Some(&scope), None);
        let mut out = String::new();
        if let Some(frame) = redactor.push(&input) {
            out.push_str(&frame);
        }
        if let Some(tail) = redactor.finish() {
            out.push_str(&tail);
        }
        assert!(!out.contains(secret), "secret leaked across overflow split");
        assert!(out.contains("[REDACTED]"));

        // Built-in pattern secret crossing the forced split under empty scopes.
        let pattern_secret = "ghp_000000000000000000000000000000000001";
        let pattern_input = format!(
            "{}{}{}",
            "x".repeat(65_400),
            pattern_secret,
            "x".repeat(120)
        );
        let mut bare = StreamingDeltaRedactor::new(None, None);
        let mut bare_out = String::new();
        if let Some(frame) = bare.push(&pattern_input) {
            bare_out.push_str(&frame);
        }
        if let Some(tail) = bare.finish() {
            bare_out.push_str(&tail);
        }
        assert!(!bare_out.contains(pattern_secret));
        assert!(bare_out.contains("[REDACTED]"));
    }

    #[test]
    fn incomplete_jwt_across_overflow_split_is_never_emitted_raw() {
        let header = format!("eyJ{}", "A".repeat(180));
        let payload = format!("eyJ{}", "B".repeat(180));
        let signature = format!(".{}", "C".repeat(180));
        let full_jwt = format!("{header}.{payload}{signature}");
        let first = format!("{}!{header}.{payload}", "x".repeat(65_400));
        assert!(first.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES);

        let mut scope = SecretScope::in_memory();
        scope
            .set(
                "UNRELATED_STREAM_SECRET",
                "registered-scope-value-0123456789",
            )
            .unwrap();

        for secret in [None, Some(&scope)] {
            let (frames, streamed) = run_stream([first.as_str(), signature.as_str()], secret);
            let full = format!("{first}{signature}");
            let expected = Redactor::redact_text(&full, secret);

            assert!(streamed.contains("[REDACTED]"));
            assert_eq!(streamed, expected);
            assert_fragments_absent(
                &frames,
                &streamed,
                &[header.as_str(), payload.as_str(), full_jwt.as_str()],
            );
        }
    }

    #[test]
    fn oversized_incomplete_builtin_credential_fails_closed() {
        let oversized = "A".repeat(STREAMING_REDACTION_MAX_BUFFER_BYTES + 1024);
        let secrets = [
            format!("eyJ{oversized}"),
            format!("sk-{oversized}"),
            format!(
                "{}\n{oversized}",
                concat!("-----BEGIN ", "PRIVATE KEY-----")
            ),
        ];
        for secret in secrets {
            let (frames, streamed) = run_stream([secret.as_str()], None);
            assert!(streamed.contains("[REDACTED]"));
            assert!(!streamed.contains(&secret));
            assert!(!streamed.contains("eyJ"));
            assert!(!streamed.contains("sk-"));
            assert!(!streamed.contains("BEGIN PRIVATE KEY"));
            assert!(!streamed.contains(&oversized[..64]));
            assert_fragments_absent(&frames, &streamed, &[&secret[..64]]);
        }

        let prefixed = format!("safe prefix eyJ{oversized}");
        let (frames, streamed) = run_stream([prefixed.as_str()], None);
        assert!(streamed.contains("[REDACTED]"));
        assert!(!streamed.contains(&oversized[..64]));
        assert_fragments_absent(&frames, &streamed, &[&prefixed[12..76]]);
    }

    #[test]
    fn overflow_fail_closed_latches_and_discards_later_deltas() {
        let oversized = "A".repeat(65 * 1024);
        let cases = [
            (
                format!(
                    "{}\n{oversized}",
                    concat!("-----BEGIN ", "PRIVATE KEY-----")
                ),
                "\nMORE-KEY-BODY\n-----END PRIVATE KEY-----",
                ["MORE-KEY-BODY", "-----END PRIVATE KEY-----"],
            ),
            (
                format!("eyJ{oversized}"),
                ".raw-signature-continuation",
                ["raw-signature", ".raw-signature-continuation"],
            ),
        ];
        for (first, continuation, fragments) in cases {
            let mut redactor = StreamingDeltaRedactor::new(None, None);
            let first_frame = redactor.push(&first);
            assert_eq!(first_frame.as_deref(), Some("[REDACTED]"));
            assert!(redactor.failed_closed);
            assert_eq!(redactor.pending, "");

            assert!(redactor.push(continuation).is_none());
            assert_eq!(redactor.pending, "");
            assert!(redactor.finish().is_none());
            assert_eq!(redactor.pending, "");

            let streamed = first_frame.unwrap_or_default();
            assert_eq!(streamed, "[REDACTED]");
            for fragment in fragments {
                assert!(!streamed.contains(fragment));
            }
            assert!(!streamed.contains(&oversized[..64]));
        }
    }

    #[test]
    fn closed_private_key_with_short_suffix_is_never_split() {
        let line = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo";
        let body = format!("{line}\n").repeat(30);
        let header = "-----BEGIN PRIVATE KEY-----\n";
        let footer = "\n-----END PRIVATE KEY-----";
        let suffix = " hope this helps";
        assert!(body.len() > 512);
        assert!(suffix.len() < STREAMING_REDACTION_MIN_CARRY_BYTES);

        let prefix = "before key ".repeat(24);
        let chunks = [
            prefix,
            header.to_owned(),
            body[..body.len() / 2].to_owned(),
            body[body.len() / 2..].to_owned(),
            format!("{footer}{suffix}"),
        ];
        let full = chunks.concat();
        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&full, None);

        assert!(frames.len() >= 2);
        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_fragments_absent(
            &frames,
            &streamed,
            &[header, footer, line, &body[..32], &body[body.len() - 32..]],
        );
    }

    fn assert_assignment_value_stays_with_key(key_prefix: &str) {
        let value = "synthetic-value-1234567890-abcdefghijklmnop";
        let key_and_value = format!("{key_prefix}{value}");
        let chunk_len = STREAMING_REDACTION_MIN_CARRY_BYTES + 32;
        assert!(key_and_value.len() < chunk_len);
        let suffix = format!(" {}", "z".repeat(chunk_len - key_and_value.len() - 1));
        let chunk = format!("{key_and_value}{suffix}");
        assert_eq!(chunk.len(), chunk_len);

        let filler = "x".repeat(STREAMING_REDACTION_MIN_CARRY_BYTES);
        let full = format!("{filler}{chunk}");
        let split = full.len() - STREAMING_REDACTION_MIN_CARRY_BYTES;
        assert!(split > filler.len() + key_prefix.len());
        assert!(split < filler.len() + key_and_value.len());

        let (frames, streamed) = run_stream([filler.as_str(), chunk.as_str()], None);
        let expected = Redactor::redact_text(&full, None);
        let midpoint = value.len() / 2;

        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_fragments_absent(
            &frames,
            &streamed,
            &[value, &value[..midpoint], &value[midpoint..]],
        );
    }

    #[test]
    fn assignment_key_and_value_are_never_split() {
        assert_assignment_value_stays_with_key("password: ");
        assert_assignment_value_stays_with_key("\"api_key\": \"");
    }

    #[test]
    fn unicode_whitespace_separators_never_leak_split_credentials() {
        let assignment_value = "unicode-value-1234567890-abcdefghijklmnop";
        let bearer_token = "unicode-bearer-1234567890-abcdefghijklmnop";
        let credentials = [
            (
                format!("token\u{00A0}=\u{00A0}{assignment_value}"),
                assignment_value,
            ),
            (
                format!("token\u{00A0} =\u{00A0}{assignment_value}"),
                assignment_value,
            ),
            (format!("Bearer\u{00A0}{bearer_token}"), bearer_token),
            (format!("Bearer\u{00A0} {bearer_token}"), bearer_token),
        ];
        let filler = format!("{}.", "x".repeat(STREAMING_REDACTION_MIN_CARRY_BYTES - 1));
        assert_eq!(filler.len(), STREAMING_REDACTION_MIN_CARRY_BYTES);

        for (key_and_value, value) in credentials {
            let value_offset = key_and_value.find(value).unwrap();
            let offset_within_value = value.len() / 2;
            let suffix_len =
                STREAMING_REDACTION_MIN_CARRY_BYTES + offset_within_value - value.len();
            assert!(suffix_len > 0, "test credential must fit the carry window");
            let chunk = format!("{key_and_value}{}", "z".repeat(suffix_len));
            let full = format!("{filler}{chunk}");
            let split = full.len() - STREAMING_REDACTION_MIN_CARRY_BYTES;
            let value_start = filler.len() + value_offset;
            assert!(split > value_start);
            assert!(split < value_start + value.len());

            let (frames, streamed) = run_stream([filler.as_str(), chunk.as_str()], None);
            let expected = Redactor::redact_text(&full, None);

            assert!(streamed.contains("[REDACTED]"));
            assert_eq!(streamed, expected);
            assert_fragments_absent(&frames, &streamed, &[value, &value[..16], &value[16..]]);
        }
    }

    #[test]
    fn registered_secret_with_internal_whitespace_is_never_split() {
        let secret = format!("{}\n beta gamma\ndelta epsilon zeta", "a".repeat(31));
        assert!(secret.len() > 48);
        assert!(secret.contains('\n'));
        assert_eq!(secret.as_bytes().get(31).copied(), Some(b'\n'));
        assert!(
            secret
                .as_bytes()
                .get(32)
                .is_some_and(u8::is_ascii_whitespace)
        );

        let mut scope = SecretScope::in_memory();
        assert!(scope.set("MULTILINE_TEST_SECRET", secret.as_str()).is_ok());
        assert_eq!(scope.max_secret_len(), secret.len().div_ceil(3) * 4);

        let chunk_len = STREAMING_REDACTION_MIN_CARRY_BYTES + 32;
        assert!(secret.len() < chunk_len);
        let suffix = format!(" {}", "y".repeat(chunk_len - secret.len() - 1));
        let chunk = format!("{secret}{suffix}");
        assert_eq!(chunk.len(), chunk_len);

        let filler = "x".repeat(STREAMING_REDACTION_MIN_CARRY_BYTES);
        let full = format!("{filler}{chunk}");
        let split = full.len() - STREAMING_REDACTION_MIN_CARRY_BYTES;
        assert!(split > filler.len());
        assert!(split < filler.len() + secret.len());

        let (frames, streamed) = run_stream([filler.as_str(), chunk.as_str()], Some(&scope));
        let expected = Redactor::redact_text(&full, Some(&scope));

        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_fragments_absent(
            &frames,
            &streamed,
            &[
                secret.as_str(),
                &secret[..16],
                &secret[16..32],
                &secret[32..48],
                &secret[48..],
            ],
        );
    }

    #[test]
    fn ordered_gateway_and_profile_scopes_share_one_streaming_buffer() {
        let gateway_secret = format!("gateway-{}", "xy".repeat(90));
        let profile_secret = format!("profile-{}", "ab".repeat(110));
        let gateway = {
            let mut scope = SecretScope::in_memory();
            scope
                .set("GATEWAY_STREAM_SECRET", gateway_secret.as_str())
                .unwrap();
            scope
        };
        let profile = {
            let mut scope = SecretScope::in_memory();
            scope
                .set("PROFILE_STREAM_SECRET", profile_secret.as_str())
                .unwrap();
            scope
        };
        let first = "ordinary text ".repeat(16);
        let middle = " shared text ".repeat(16);
        let last = " trailing text ".repeat(16);
        let text = format!("{first}{gateway_secret}{middle}{profile_secret}{last}");
        let gateway_split = gateway_secret.len() / 2;
        let profile_split = profile_secret.len() / 2;
        let chunks = [
            first,
            gateway_secret[..gateway_split].to_owned(),
            format!("{}{}", &gateway_secret[gateway_split..], middle),
            profile_secret[..profile_split].to_owned(),
            format!("{}{}", &profile_secret[profile_split..], last),
        ];

        let mut redactor = StreamingDeltaRedactor::new(Some(&gateway), Some(&profile));
        let expected_carry = gateway
            .max_secret_len()
            .max(profile.max_secret_len())
            .clamp(
                STREAMING_REDACTION_MIN_CARRY_BYTES,
                STREAMING_REDACTION_MAX_BUFFER_BYTES,
            );
        assert_eq!(redactor.carry_bytes, expected_carry);

        let mut frames = Vec::new();
        for chunk in &chunks {
            if let Some(frame) = redactor.push(chunk) {
                frames.push(frame);
            }
        }
        frames.extend(redactor.finish());
        let streamed = frames.concat();
        let expected = redact_text_with_ordered_scopes(&text, &[gateway, profile]);

        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 2);
        assert!(!streamed.contains(&gateway_secret));
        assert!(!streamed.contains(&profile_secret));
    }
}

struct WsRedactionScopes {
    gateway: Option<SecretScope>,
    profile: Option<Arc<SecretScope>>,
}

fn spawn_upstream_ws_event_forwarder(
    mut events: mpsc::Receiver<AgentEvent>,
    outgoing: &SharedSender,
    session_id: SessionId,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    mut shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    cancel_target: Option<TurnCancelTarget>,
    redaction_scopes: WsRedactionScopes,
) -> tokio::task::JoinHandle<()> {
    let outgoing = outgoing.clone();
    tokio::spawn(async move {
        let mut redactor = StreamingDeltaRedactor::new(
            redaction_scopes.gateway.as_ref(),
            redaction_scopes.profile.as_deref(),
        );
        while let Some(event) = tokio::select! {
            () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
            event = events.recv() => event,
        } {
            if let AgentEvent::ApprovalRequested { ref call_id, .. } = event
                && let Some(broker) = approval_broker.as_ref()
            {
                broker.associate_call_id(session_id.as_str(), call_id.clone());
            }
            let payload = match event {
                AgentEvent::TextDelta { delta } => {
                    let Some(text) = redactor.push(&delta) else {
                        continue;
                    };
                    json!({ "text": text })
                }
                AgentEvent::Status { message, .. } => {
                    let text = redactor.redact_text(&message);
                    if text.trim().is_empty() {
                        continue;
                    }
                    json!({ "text": text })
                }
                AgentEvent::ReplySegmentSealed { .. } => json!({ "text": Value::Null }),
                _ => continue,
            };
            if !send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.delta",
                payload,
                &mut shutdown,
                send_timeout,
            )
            .await
            {
                cancel_turn_target(cancel_target.as_ref());
                return;
            }
        }
        if let Some(text) = redactor.finish() {
            let _ = send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.delta",
                json!({ "text": text }),
                &mut shutdown,
                send_timeout,
            )
            .await;
        }
    })
}

#[cfg(test)]
pub(crate) fn spawn_ws_event_forwarder(
    mut events: mpsc::Receiver<AgentEvent>,
    outgoing: &SharedSender,
    session_id: SessionId,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
) {
    // Production forwarding uses bounded streaming redactors. This test helper
    // keeps the original eager first-frame behavior for latency assertions.
    let outgoing = outgoing.clone();
    tokio::spawn(async move {
        let mut reply_stream = crate::stream::ReplySegmentTracker::default();
        while let Some(event) = events.recv().await {
            if let AgentEvent::ApprovalRequested { ref call_id, .. } = event
                && let Some(broker) = approval_broker.as_ref()
            {
                broker.associate_call_id(session_id.as_str(), call_id.clone());
            }
            let payload = match event {
                AgentEvent::TextDelta { delta } => {
                    let delta = Redactor::redact_text(&delta, None);
                    let streamed = reply_stream.record_delta(&delta);
                    json!({
                        "type": "text_delta",
                        "delta": delta,
                        "segment": streamed.segment,
                        "offset": streamed.offset
                    })
                }
                AgentEvent::ReplySegmentSealed { next_segment, .. } => reply_stream
                    .seal_before_follow_up(next_segment)
                    .map_or_else(
                        || json!({ "type": "reply_segment_sealed", "next_segment": next_segment }),
                        |sealed| {
                            json!({
                                "type": "reply_segment_sealed",
                                "sealed_segment": sealed.sealed_segment,
                                "next_segment": sealed.next_segment
                            })
                        },
                    ),
                other => redact_json_value_with_secrets(json!(other), None),
            };
            let notification = json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": { "session_id": session_id, "event": payload }
            });
            if outgoing.send(ws_text(&notification)).await.is_err() {
                return;
            }
        }
    });
}

struct NativeAgentEventRedactor {
    text: StreamingDeltaRedactor,
    reasoning: StreamingDeltaRedactor,
}

impl NativeAgentEventRedactor {
    fn new(gateway: Option<&SecretScope>, profile: Option<&SecretScope>) -> Self {
        Self {
            text: StreamingDeltaRedactor::new(gateway, profile),
            reasoning: StreamingDeltaRedactor::new(gateway, profile),
        }
    }

    fn text_delta_payload(
        reply_stream: &mut crate::stream::ReplySegmentTracker,
        delta: &str,
    ) -> Value {
        let streamed = reply_stream.record_delta(delta);
        json!({
            "type": "text_delta",
            "delta": delta,
            "segment": streamed.segment,
            "offset": streamed.offset
        })
    }

    fn reasoning_delta_payload(delta: &str) -> Value {
        json!({ "type": "reasoning_delta", "delta": delta })
    }

    fn payloads(
        &mut self,
        event: &AgentEvent,
        reply_stream: &mut crate::stream::ReplySegmentTracker,
    ) -> Vec<Value> {
        match event {
            AgentEvent::TextDelta { delta } => self
                .text
                .push(delta)
                .map_or_default(|text| vec![Self::text_delta_payload(reply_stream, &text)]),
            AgentEvent::ReasoningDelta { delta } => self
                .reasoning
                .push(delta)
                .map_or_default(|text| vec![Self::reasoning_delta_payload(&text)]),
            AgentEvent::ReplySegmentSealed { next_segment, .. } => {
                let mut payloads = Vec::with_capacity(3);
                if let Some(text) = self.text.finish() {
                    payloads.push(Self::text_delta_payload(reply_stream, &text));
                }
                if let Some(text) = self.reasoning.finish() {
                    payloads.push(Self::reasoning_delta_payload(&text));
                }
                payloads.push(
                    reply_stream
                        .seal_before_follow_up(*next_segment)
                        .map_or_else(
                            || self.text.redact_json(json!(event)),
                            |sealed| {
                                json!({
                                    "type": "reply_segment_sealed",
                                    "sealed_segment": sealed.sealed_segment,
                                    "next_segment": sealed.next_segment
                                })
                            },
                        ),
                );
                payloads
            }
            AgentEvent::TurnCompleted { .. } | AgentEvent::TurnFailed { .. } => {
                let mut payloads = self.finish(reply_stream);
                payloads.push(self.text.redact_json(json!(event)));
                payloads
            }
            _ => vec![self.text.redact_json(json!(event))],
        }
    }

    fn finish(&mut self, reply_stream: &mut crate::stream::ReplySegmentTracker) -> Vec<Value> {
        let mut payloads = Vec::with_capacity(2);
        if let Some(text) = self.reasoning.finish() {
            payloads.push(Self::reasoning_delta_payload(&text));
        }
        if let Some(text) = self.text.finish() {
            payloads.push(Self::text_delta_payload(reply_stream, &text));
        }
        payloads
    }
}

fn ws_agent_event_payload(
    event: &AgentEvent,
    reply_stream: &mut crate::stream::ReplySegmentTracker,
    redactor: &mut NativeAgentEventRedactor,
) -> Vec<Value> {
    redactor.payloads(event, reply_stream)
}

fn spawn_ws_event_forwarder_inner(
    mut events: mpsc::Receiver<AgentEvent>,
    outgoing: &SharedSender,
    session_id: SessionId,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    mut shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    cancel_target: Option<TurnCancelTarget>,
    redaction_scopes: WsRedactionScopes,
) -> tokio::task::JoinHandle<()> {
    let outgoing = outgoing.clone();
    tokio::spawn(async move {
        let mut reply_stream = crate::stream::ReplySegmentTracker::default();
        let mut redactor = NativeAgentEventRedactor::new(
            redaction_scopes.gateway.as_ref(),
            redaction_scopes.profile.as_deref(),
        );
        while let Some(event) = tokio::select! {
            () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
            event = events.recv() => event,
        } {
            if let AgentEvent::ApprovalRequested { ref call_id, .. } = event
                && let Some(broker) = approval_broker.as_ref()
            {
                broker.associate_call_id(session_id.as_str(), call_id.clone());
            }
            let payloads = ws_agent_event_payload(&event, &mut reply_stream, &mut redactor);
            if !send_native_ws_agent_payloads(
                &outgoing,
                &session_id,
                None,
                payloads,
                &mut shutdown,
                send_timeout,
            )
            .await
            {
                cancel_turn_target(cancel_target.as_ref());
                return;
            }
        }
        let _ = send_native_ws_agent_payloads(
            &outgoing,
            &session_id,
            None,
            redactor.finish(&mut reply_stream),
            &mut shutdown,
            send_timeout,
        )
        .await;
    })
}

fn ws_text(value: &Value) -> WsMessage {
    WsMessage::Text(value.to_string().into())
}

/// Render one live session-change notice as a JSON-RPC notification frame.
fn session_change_notification(change: &crate::change_notice::ProfileSessionsChange) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "sessions.changed",
        "params": {
            "profile": change.profile,
            "seq": change.seq,
            "full_refresh": change.full_refresh,
            "tree_changed": change.tree_changed,
            "session_ids": change.session_ids,
            "deleted_ids": change.deleted_ids,
        }
    })
}

pub(crate) fn ws_rpc_result(id: Value, result: Value) -> Value {
    let id = if is_valid_json_rpc_id(&id) {
        id
    } else {
        Value::Null
    };
    let mut map = serde_json::Map::with_capacity(4);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert(
        "protocol".to_owned(),
        Value::String(PROTOCOL_VERSION.to_owned()),
    );
    map.insert("result".to_owned(), result);
    Value::Object(map)
}

/// Recursively redact every string in a JSON error payload.
pub(crate) fn redact_json_value(value: Value) -> Value {
    redact_json_value_with_secrets(value, None)
}

pub(crate) fn redact_json_value_with_secrets(value: Value, secrets: Option<&SecretScope>) -> Value {
    match value {
        Value::String(text) => Value::String(Redactor::redact_text(&text, secrets)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_json_value_with_secrets(item, secrets))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    (
                        Redactor::redact_text(&key, secrets),
                        redact_json_value_with_secrets(value, secrets),
                    )
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value,
    }
}

pub(crate) fn ws_rpc_error(
    id: Value,
    code: i64,
    message: &str,
    data: Option<Value>,
    secrets: Option<&SecretScope>,
) -> Value {
    let id = if is_valid_json_rpc_id(&id) {
        id
    } else {
        Value::Null
    };
    let message = Redactor::redact_text(message, secrets);
    let mut error = json!({ "code": code, "message": message });
    if let Some(data) = data {
        error["data"] = redact_json_value_with_secrets(data, secrets);
    }
    let mut map = serde_json::Map::with_capacity(4);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert(
        "protocol".to_owned(),
        Value::String(PROTOCOL_VERSION.to_owned()),
    );
    map.insert("error".to_owned(), error);
    Value::Object(map)
}

fn validate_model_name(model: &str) -> Result<(), &'static str> {
    if model.chars().count() > MAX_MODEL_NAME_CHARS {
        return Err("model must be at most 256 characters");
    }
    if model.chars().any(char::is_control) {
        return Err("model must not contain control characters");
    }
    Ok(())
}

/// Parameter keys accepted by `session.create`.
///
/// Beyond the gateway-native `session_id`/`sessionId`, `model`, `cols`, `gui`,
/// and `source` keys, the upstream `SessionCreateParams` contract keys are
/// tolerated so strict mode does not reject callers following the upstream
/// schema even where the gateway has no consumer for them yet.
const SESSION_CREATE_PARAM_KEYS: &[&str] = &[
    "session_id",
    "sessionId",
    "model",
    "cols",
    "gui",
    "source",
    "cwd",
    "cwd_explicit",
    "messages",
    "parent_session_id",
    "title",
    "provider",
    "reasoning_effort",
    "fast",
    "service_tier",
    "close_on_disconnect",
    "hidden",
    "room_plumbing",
    "follow_profile_config",
    "idempotency_key",
];

/// Upper bound for a `session.create` `source` value.
const MAX_SOURCE_NAME_CHARS: usize = 64;

/// Validate a `session.create` `source` value.
fn validate_source_name(source: &str) -> Result<(), &'static str> {
    if source.trim().is_empty() {
        return Err("source must not be empty");
    }
    if source.chars().count() > MAX_SOURCE_NAME_CHARS {
        return Err("source must be at most 64 characters");
    }
    if source.chars().any(char::is_control) {
        return Err("source must not contain control characters");
    }
    Ok(())
}

/// Upper bound for an echoed unknown `session.create` parameter name.
const MAX_UNKNOWN_PARAM_KEY_CHARS: usize = 64;

/// Sanitize an unknown `session.create` parameter name for a `-32602` echo.
///
/// Control characters are stripped and the name is truncated to at most
/// [`MAX_UNKNOWN_PARAM_KEY_CHARS`] Unicode scalar values (with a trailing
/// `...` marker when truncated), so the error message stays bounded and
/// control-character free while still naming ordinary keys verbatim.
fn sanitize_unknown_param_key(key: &str) -> String {
    let mut name = String::new();
    for (kept, ch) in key.chars().filter(|ch| !ch.is_control()).enumerate() {
        if kept == MAX_UNKNOWN_PARAM_KEY_CHARS {
            name.push_str("...");
            break;
        }
        name.push(ch);
    }
    name
}

/// Validated `session.create` parameters resolved from a WebSocket RPC request.
struct SessionCreateRequest {
    session_id: Option<SessionId>,
    source: String,
}

/// Parse `session.create` params into a validated request.
///
/// Lenient mode (the default) ignores every unexpected or invalid value,
/// matching the historical behavior; strict mode rejects each of them with
/// `-32602` instead of silently regenerating the session or ignoring it.
fn parse_session_create_params(
    params: &Value,
    strict_session_create: bool,
) -> Result<SessionCreateRequest, (i64, String)> {
    if strict_session_create && !params.is_null() && !params.is_object() {
        return Err((-32602, "session.create params must be an object".to_owned()));
    }
    if strict_session_create
        && let Some(map) = params.as_object()
        && let Some(key) = map
            .keys()
            .find(|key| !SESSION_CREATE_PARAM_KEYS.contains(&key.as_str()))
    {
        return Err((
            -32602,
            format!(
                "unknown session.create parameter '{}'",
                sanitize_unknown_param_key(key)
            ),
        ));
    }
    let session_id = parse_session_create_session_id(params, strict_session_create)?;
    parse_session_create_cols(params, strict_session_create)?;
    let source = parse_session_create_source(params, strict_session_create)?;
    Ok(SessionCreateRequest { session_id, source })
}

/// Resolve the `session_id`/`sessionId` pair for `session.create`.
///
/// Lenient mode regenerates a fresh id when neither key yields a valid one;
/// strict mode rejects non-string, invalid, or conflicting values instead of
/// silently regenerating.
fn parse_session_create_session_id(
    params: &Value,
    strict_session_create: bool,
) -> Result<Option<SessionId>, (i64, String)> {
    let snake = params.get("session_id").filter(|value| !value.is_null());
    let camel = params.get("sessionId").filter(|value| !value.is_null());
    if strict_session_create {
        for (key, raw) in [("session_id", snake), ("sessionId", camel)] {
            if let Some(raw) = raw {
                let id = raw
                    .as_str()
                    .ok_or_else(|| (-32602, format!("{key} must be a string")))?;
                if !valid_session_id(id) {
                    return Err((-32602, format!("{key} is invalid")));
                }
            }
        }
        if let (Some(snake), Some(camel)) = (snake, camel)
            && snake != camel
        {
            return Err((
                -32602,
                "session_id and sessionId must match when both are provided".to_owned(),
            ));
        }
    }
    Ok(optional_session(params))
}

/// Validate the `cols` alias for `session.create`.
///
/// `cols` is accepted for upstream compatibility but has no gateway-side
/// consumer yet; strict mode still enforces the integer `>= 1` shape.
fn parse_session_create_cols(
    params: &Value,
    strict_session_create: bool,
) -> Result<(), (i64, String)> {
    let Some(raw) = params.get("cols").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    if raw.as_i64().is_some_and(|cols| cols >= 1) {
        return Ok(());
    }
    if strict_session_create {
        return Err((-32602, "cols must be an integer >= 1".to_owned()));
    }
    Ok(())
}

/// Resolve the `source` for `session.create` honoring the `gui` alias.
///
/// An explicit valid `source` always wins; otherwise `gui: true` maps the
/// source to `"gui"`; the default stays `"ws"` when neither is supplied.
/// Lenient mode falls back to those same defaults for invalid values instead
/// of rejecting them.
fn parse_session_create_source(
    params: &Value,
    strict_session_create: bool,
) -> Result<String, (i64, String)> {
    let explicit = params.get("source").filter(|value| !value.is_null());
    if let Some(raw) = explicit {
        match raw.as_str() {
            Some(source) => match validate_source_name(source) {
                Ok(()) => return Ok(source.to_owned()),
                Err(message) if strict_session_create => {
                    return Err((-32602, message.to_owned()));
                }
                Err(_) => {}
            },
            None if strict_session_create => {
                return Err((-32602, "source must be a string".to_owned()));
            }
            None => {}
        }
    }
    if let Some(raw) = params.get("gui").filter(|value| !value.is_null()) {
        match raw.as_bool() {
            Some(true) if explicit.is_none() => return Ok("gui".to_owned()),
            None if strict_session_create => {
                return Err((-32602, "gui must be a boolean".to_owned()));
            }
            // The merged catch-all stays last so the strict arm above keeps
            // rejecting non-boolean `gui` values.
            Some(_) | None => {}
        }
    }
    Ok("ws".to_owned())
}

fn parse_ws_offset(params: &Value) -> Result<usize, (i64, String)> {
    let Some(raw) = params.get("offset") else {
        return Ok(0);
    };
    if raw.is_null() {
        return Ok(0);
    }
    let Some(value) = raw.as_u64() else {
        return Err((-32602, "offset must be a non-negative integer".to_owned()));
    };
    let offset = usize::try_from(value).map_err(|_| {
        (
            -32602,
            format!("offset must be at most {MAX_WS_PAGINATION_OFFSET}"),
        )
    })?;
    if offset > MAX_WS_PAGINATION_OFFSET {
        return Err((
            -32602,
            format!("offset must be at most {MAX_WS_PAGINATION_OFFSET}"),
        ));
    }
    Ok(offset)
}

fn required_ws_session(params: &Value) -> Result<SessionId, (i64, String)> {
    optional_session(params).ok_or_else(|| (-32602, "session_id is required".to_owned()))
}

fn parse_ws_session_title_params(params: &Value) -> Result<(SessionId, String), (i64, String)> {
    let session_id = required_ws_session(params)?;
    let raw_title = params
        .get("title")
        .and_then(Value::as_str)
        .ok_or_else(|| (-32602, "session.title requires string title".to_owned()))?;
    if raw_title.len() > MAX_SESSION_TITLE_BYTES {
        return Err((
            -32602,
            format!("session.title title must be at most {MAX_SESSION_TITLE_BYTES} bytes"),
        ));
    }
    if raw_title.chars().any(is_forbidden_session_title_char) {
        return Err((
            -32602,
            "session.title title must not contain control or bidi formatting characters".to_owned(),
        ));
    }
    let title = raw_title.trim();
    if title.is_empty() {
        return Err((-32602, "session.title title must not be empty".to_owned()));
    }
    if title.chars().count() > MAX_SESSION_TITLE_CHARS {
        return Err((
            -32602,
            format!("session.title title must be at most {MAX_SESSION_TITLE_CHARS} characters"),
        ));
    }
    Ok((session_id, title.to_owned()))
}

const fn is_forbidden_session_title_char(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn optional_session(params: &Value) -> Option<SessionId> {
    params
        .get("session_id")
        .or_else(|| params.get("sessionId"))
        .and_then(Value::as_str)
        .filter(|id| valid_session_id(id))
        .map(|id| SessionId(id.to_owned()))
}

fn parse_approval_choice(raw: &str) -> Option<ApprovalChoice> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "approve" | "approve_once" | "once" | "yes" => Some(ApprovalChoice::ApproveOnce),
        "approve_session" | "session" => Some(ApprovalChoice::ApproveSession),
        "approve_always" | "always" => Some(ApprovalChoice::ApproveAlways),
        "deny" | "reject" | "no" => Some(ApprovalChoice::Deny),
        _ => None,
    }
}

fn to_value<T: Serialize>(value: &T) -> Result<Value, (i64, String)> {
    serde_json::to_value(value).map_err(|_| (-32603, "Internal serialization error".to_owned()))
}

fn validate_plain_echo_token(raw: &str, label: &str) -> Result<String, Response> {
    hermes_platforms::webhook::validate_echo_token(raw).map_err(|error| {
        error_response(
            StatusCode::BAD_REQUEST,
            format!("{label} {}", error.message()),
        )
    })
}

fn plain_text_ok(body: String) -> Response {
    (
        StatusCode::OK,
        [
            (
                CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            ),
            (
                HeaderName::from_static("x-content-type-options"),
                HeaderValue::from_static("nosniff"),
            ),
        ],
        body,
    )
        .into_response()
}

async fn whatsapp_webhook_verify(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let Some(secret) = state.whatsapp_verify_token() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let mode = query.get("hub.mode").map_or("", String::as_str);
    let verify_token = query.get("hub.verify_token").map_or("", String::as_str);
    let raw_challenge = query.get("hub.challenge").map_or("", String::as_str);
    match hermes_platforms::whatsapp::verify_webhook_challenge(
        secret.as_bytes(),
        mode,
        verify_token,
        raw_challenge,
    ) {
        Ok(challenge) => plain_text_ok(challenge),
        Err(hermes_platforms::whatsapp::ChallengeError::Mode(_)) => {
            error_response(StatusCode::FORBIDDEN, "Invalid hub.mode")
        }
        Err(hermes_platforms::whatsapp::ChallengeError::Token) => {
            error_response(StatusCode::FORBIDDEN, "Invalid hub.verify_token")
        }
        Err(hermes_platforms::whatsapp::ChallengeError::Challenge(_))
            if !query.contains_key("hub.challenge") =>
        {
            error_response(StatusCode::BAD_REQUEST, "hub.challenge is required")
        }
        Err(hermes_platforms::whatsapp::ChallengeError::Challenge(error)) => error_response(
            StatusCode::BAD_REQUEST,
            format!("hub.challenge {}", error.message()),
        ),
    }
}

async fn whatsapp_webhook_post(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(secret) = state.whatsapp_app_secret() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let hub_sig = match optional_single_header(&headers, "x-hub-signature-256") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let valid_hermes_sig = if let Some(hub_sig) = hub_sig {
        if !hermes_platforms::whatsapp::verify_hub_signature(secret.as_bytes(), &body, hub_sig) {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
        }
        false
    } else if let Some(hermes_sig) = hermes_sig {
        if let Err(response) = verify_hermes_webhook_headers(
            "whatsapp",
            timestamp,
            header_event_id,
            hermes_sig,
            &body,
            &[secret.as_bytes()],
        ) {
            return response;
        }
        true
    } else {
        return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
    };
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let expected_phone = state
        .config
        .whatsapp_phone_number_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    if let Some(messages) =
        hermes_platforms::whatsapp::parse_cloud_webhook(&payload, expected_phone)
    {
        if messages.is_empty() {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
        let messages = messages.into_iter().map(platform_webhook_message).collect();
        return process_webhook_messages(&state, "whatsapp", messages).await;
    }
    if let Some(expected_phone) = expected_phone {
        let reporting_phone = payload
            .pointer("/entry/0/changes/0/value/metadata/phone_number_id")
            .or_else(|| payload.get("phone_number_id"))
            .and_then(Value::as_str)
            .map(str::trim);
        if reporting_phone != Some(expected_phone) {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
    }
    let payload_event_id = webhook_payload_event_id("whatsapp", &payload);
    let event_id = if valid_hermes_sig {
        match resolve_webhook_event_id(header_event_id, payload_event_id) {
            Ok(event_id) => event_id,
            Err(response) => return response,
        }
    } else {
        payload_event_id
    };
    process_webhook_message(
        &state,
        "whatsapp",
        WebhookMessage {
            origin: webhook_origin("whatsapp", &payload),
            event_id,
            text: webhook_text(&payload).unwrap_or_default(),
            chat_type: webhook_chat_type("whatsapp", &payload),
        },
    )
    .await
}

async fn msgraph_webhook(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<HashMap<String, String>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(raw_token) = query.get("validationToken") {
        return match validate_plain_echo_token(raw_token, "validationToken") {
            Ok(token) => plain_text_ok(token),
            Err(response) => response,
        };
    }
    let Some(client_state_secret) = state.msgraph_client_state() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let valid_hermes_sig = if let Some(sig) = hermes_sig {
        let mut secrets = Vec::with_capacity(2);
        secrets.push(client_state_secret.as_bytes());
        if let Some(secret) = state.webhook_secret.as_ref() {
            secrets.push(secret.as_bytes());
        }
        if let Err(response) = verify_hermes_webhook_headers(
            "msgraph",
            timestamp,
            header_event_id,
            sig,
            &body,
            &secrets,
        ) {
            return response;
        }
        true
    } else {
        false
    };
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let expected_tenant = state
        .config
        .msgraph_tenant_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    if let Some(items) = payload.get("value").and_then(Value::as_array) {
        if items.is_empty() {
            if !valid_hermes_sig {
                return error_response(
                    StatusCode::UNAUTHORIZED,
                    "Missing Microsoft Graph clientState",
                );
            }
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
        let any_client_state = items.iter().any(|item| item.get("clientState").is_some());
        let all_client_states_match = items.iter().all(|item| {
            item.get("clientState")
                .and_then(Value::as_str)
                .is_some_and(|provided| {
                    hermes_platforms::msgraph::verify_client_state(
                        client_state_secret.as_bytes(),
                        provided,
                    )
                })
        });
        if !all_client_states_match && (any_client_state || !valid_hermes_sig) {
            return error_response(
                StatusCode::UNAUTHORIZED,
                "Invalid Microsoft Graph clientState",
            );
        }
        let messages = hermes_platforms::msgraph::parse_notifications(&payload, expected_tenant);
        if messages.is_empty() {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
        let messages = messages.into_iter().map(platform_webhook_message).collect();
        return process_webhook_messages(&state, "msgraph", messages).await;
    }
    if !valid_hermes_sig {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "Missing Microsoft Graph clientState",
        );
    }
    if let Some(expected_tenant) = expected_tenant {
        let reporting_tenant = payload
            .get("tenantId")
            .and_then(Value::as_str)
            .map(str::trim);
        if !reporting_tenant.is_some_and(|tenant| tenant.eq_ignore_ascii_case(expected_tenant)) {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
    }
    let event_id = match resolve_webhook_event_id(
        header_event_id,
        webhook_payload_event_id("msgraph", &payload),
    ) {
        Ok(event_id) => event_id,
        Err(response) => return response,
    };
    process_webhook_message(
        &state,
        "msgraph",
        WebhookMessage {
            origin: webhook_origin("msgraph", &payload),
            event_id,
            text: webhook_text(&payload).unwrap_or_default(),
            chat_type: webhook_chat_type("msgraph", &payload),
        },
    )
    .await
}

async fn matrix_webhook(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(secret) = state.matrix_webhook_token() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let authorization = match optional_single_header(&headers, "authorization") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    // Matrix v1.11 deprecated query-string `access_token` authentication
    // because proxies and request logs expose the full URI, so the shared
    // secret is accepted only through the bearer header or the request
    // signature. Both are verified before the body is parsed.
    let mut signed_hermes = false;
    let mut authenticated = false;
    if let Some(header) = authorization {
        if !hermes_platforms::matrix::verify_webhook_bearer(secret.as_bytes(), header) {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
        }
        authenticated = true;
    }
    if let Some(signature) = hermes_sig {
        if let Err(response) = verify_hermes_webhook_headers(
            "matrix",
            timestamp,
            header_event_id,
            signature,
            &body,
            &[secret.as_bytes()],
        ) {
            return response;
        }
        signed_hermes = true;
        authenticated = true;
    }
    if !authenticated {
        return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
    }
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let messages = match hermes_platforms::matrix::parse_webhook_events(&payload) {
        Ok(messages) => messages,
        Err(error) => {
            return error_response(StatusCode::BAD_REQUEST, error.message());
        }
    };
    if messages.is_empty() {
        return (
            StatusCode::ACCEPTED,
            axum::Json(json!({ "accepted": true, "processed": 0 })),
        )
            .into_response();
    }
    let mut messages: Vec<WebhookMessage> =
        messages.into_iter().map(platform_webhook_message).collect();
    // A signed `x-event-id` header is bound to the parsed event on a
    // single-event delivery; a mismatched header is rejected instead of
    // silently repointing the replay identity. Multi-event batches keep the
    // per-event payload ids, so a signed header value can never collide with
    // or steal another event's deduplication claim. Unsigned deliveries
    // (bearer-authenticated) deduplicate on the payload event id alone,
    // because only the signature covers the header value.
    if signed_hermes
        && messages.len() == 1
        && let Some(message) = messages.first_mut()
    {
        match resolve_webhook_event_id(header_event_id, message.event_id.clone()) {
            Ok(event_id) => message.event_id = event_id,
            Err(response) => return response,
        }
    }
    process_webhook_messages(&state, "matrix", messages).await
}

async fn mattermost_webhook(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Fail closed before any parsing when no shared secret is configured.
    let Some(secret) = state.mattermost_webhook_token() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let authorization = match optional_single_header(&headers, "authorization") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let mut signed_hermes = false;
    let mut authenticated = false;
    if let Some(signature) = hermes_sig {
        if let Err(response) = verify_hermes_webhook_headers(
            "mattermost",
            timestamp,
            header_event_id,
            signature,
            &body,
            &[secret.as_bytes()],
        ) {
            return response;
        }
        signed_hermes = true;
        authenticated = true;
    }
    if !authenticated && let Some(header) = authorization {
        if !hermes_platforms::mattermost::verify_webhook_bearer(secret.as_bytes(), header) {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook token");
        }
        authenticated = true;
    }
    let payload = if authenticated {
        // Header-authenticated requests may report structural JSON problems
        // as client errors.
        match serde_json::from_slice::<Value>(&body) {
            Ok(payload) => payload,
            Err(_) => {
                return error_response_with_secrets(
                    StatusCode::BAD_REQUEST,
                    "Invalid JSON payload",
                    state.secrets(),
                );
            }
        }
    } else {
        // Unauthenticated requests are authenticated through a bounded
        // inspection of the raw body for the native Mattermost
        // outgoing-webhook `token` field. Malformed JSON, a missing token,
        // and a wrong token all fail closed as `401 Unauthorized` - never a
        // `400 Bad Request` - so an unauthenticated caller cannot probe
        // payload structure through parse diagnostics.
        match serde_json::from_slice::<Value>(&body) {
            Ok(payload)
                if payload
                    .get("token")
                    .and_then(Value::as_str)
                    .is_some_and(|token| {
                        hermes_platforms::mattermost::verify_webhook_token(secret.as_bytes(), token)
                    }) =>
            {
                payload
            }
            _ => {
                return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook token");
            }
        }
    };
    let mut message = match hermes_platforms::mattermost::parse_outgoing_webhook(&payload) {
        Some(message) => platform_webhook_message(message),
        None => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "Invalid Mattermost webhook payload",
            );
        }
    };
    // A signed `x-event-id` header is bound to the parsed post id on this
    // single-event delivery; a mismatched header is rejected instead of
    // silently repointing the replay identity.
    if signed_hermes {
        match resolve_webhook_event_id(header_event_id, message.event_id.clone()) {
            Ok(event_id) => message.event_id = event_id,
            Err(response) => return response,
        }
    }
    process_webhook_message(&state, "mattermost", message).await
}

async fn signal_webhook(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(secret) = state.signal_webhook_token() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let authorization = match optional_single_header(&headers, "authorization") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let mut signed_hermes = false;
    let mut authenticated = false;
    if let Some(header) = authorization {
        if !hermes_platforms::signal::verify_webhook_bearer(secret.as_bytes(), header) {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
        }
        authenticated = true;
    }
    if let Some(signature) = hermes_sig {
        if let Err(response) = verify_hermes_webhook_headers(
            "signal",
            timestamp,
            header_event_id,
            signature,
            &body,
            &[secret.as_bytes()],
        ) {
            return response;
        }
        signed_hermes = true;
        authenticated = true;
    }
    if !authenticated {
        return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
    }
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let messages = hermes_platforms::signal::parse_webhook_events(&payload);
    if messages.is_empty() {
        return (
            StatusCode::ACCEPTED,
            axum::Json(json!({ "accepted": true, "processed": 0 })),
        )
            .into_response();
    }
    let mut messages: Vec<WebhookMessage> =
        messages.into_iter().map(platform_webhook_message).collect();
    // A signed `x-event-id` header is bound to the derived event id on a
    // single-envelope delivery; a mismatched header is rejected instead of
    // silently repointing the replay identity. Multi-envelope batches keep
    // their per-event derived ids, so a signed header value can never
    // collide with or steal another event's deduplication claim. Unsigned
    // deliveries (bearer-authenticated) deduplicate on the derived payload
    // id alone, because only the signature covers the header value.
    if signed_hermes
        && messages.len() == 1
        && let Some(message) = messages.first_mut()
    {
        match resolve_webhook_event_id(header_event_id, message.event_id.clone()) {
            Ok(event_id) => message.event_id = event_id,
            Err(response) => return response,
        }
    }
    process_webhook_messages(&state, "signal", messages).await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeWebhookAuth {
    Bearer,
    BlueBubblesPassword,
    LineSignature,
}

type NativeWebhookParser = fn(&Value) -> hermes_platforms::webhook::WebhookParseResult;

macro_rules! native_webhook_routes {
    ($(($handler:ident, $platform:literal, $secret:ident, $auth:expr, $parse:path)),+ $(,)?) => {$(
        async fn $handler(
            State(state): State<Arc<RuntimeState>>,
            headers: HeaderMap,
            body: Bytes,
        ) -> Response {
            let secret = state.$secret.clone();
            native_platform_webhook(state, $platform, secret, $auth, $parse, headers, body).await
        }
    )+};
}

native_webhook_routes!(
    (
        google_chat_webhook,
        "google_chat",
        google_chat_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::google_chat::parse_gateway_webhook
    ),
    (
        line_webhook,
        "line",
        line_channel_secret,
        NativeWebhookAuth::LineSignature,
        hermes_platforms::line::parse_gateway_webhook
    ),
    (
        bluebubbles_webhook,
        "bluebubbles",
        bluebubbles_webhook_token,
        NativeWebhookAuth::BlueBubblesPassword,
        hermes_platforms::bluebubbles::parse_gateway_webhook
    ),
    (
        ntfy_webhook,
        "ntfy",
        ntfy_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::ntfy::parse_gateway_webhook
    ),
    (
        dingtalk_webhook,
        "dingtalk",
        dingtalk_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::dingtalk::parse_gateway_webhook
    ),
    (
        feishu_webhook,
        "feishu",
        feishu_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::feishu::parse_gateway_webhook
    ),
    (
        wecom_webhook,
        "wecom",
        wecom_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::wecom::parse_gateway_webhook
    ),
    (
        weixin_webhook,
        "weixin",
        weixin_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::weixin::parse_gateway_webhook
    ),
    (
        qq_webhook,
        "qq",
        qq_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::qq::parse_gateway_webhook
    ),
    (
        sms_webhook,
        "sms",
        sms_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::sms::parse_gateway_webhook
    ),
    (
        email_webhook,
        "email",
        email_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::email::parse_gateway_webhook
    ),
    (
        irc_webhook,
        "irc",
        irc_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::irc::parse_gateway_webhook
    ),
    (
        simplex_webhook,
        "simplex",
        simplex_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::simplex::parse_gateway_webhook
    ),
    (
        home_assistant_webhook,
        "home_assistant",
        home_assistant_webhook_token,
        NativeWebhookAuth::Bearer,
        hermes_platforms::home_assistant::parse_gateway_webhook
    ),
);

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn native_platform_webhook(
    state: Arc<RuntimeState>,
    platform: &'static str,
    secret: Option<Zeroizing<String>>,
    native_auth: NativeWebhookAuth,
    parse: NativeWebhookParser,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(secret) = secret else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let authorization = match optional_single_header(&headers, "authorization") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let native_header = match native_auth {
        NativeWebhookAuth::Bearer => None,
        NativeWebhookAuth::BlueBubblesPassword => Some("x-bluebubbles-password"),
        NativeWebhookAuth::LineSignature => Some("x-line-signature"),
    };
    let native_credential = if let Some(name) = native_header {
        match optional_single_header(&headers, name) {
            Ok(value) => value,
            Err(response) => return response,
        }
    } else {
        None
    };

    let mut authenticated = false;
    let mut signed_hermes = false;
    if let Some(header) = authorization {
        if native_auth == NativeWebhookAuth::LineSignature
            || !hermes_platforms::webhook::verify_webhook_bearer(secret.as_bytes(), header)
        {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
        }
        authenticated = true;
    }
    if let Some(credential) = native_credential {
        let valid = match native_auth {
            NativeWebhookAuth::LineSignature => hermes_platforms::line::verify_gateway_signature(
                secret.as_bytes(),
                &body,
                credential,
            ),
            NativeWebhookAuth::BlueBubblesPassword => {
                hermes_platforms::webhook::verify_webhook_token(secret.as_bytes(), credential)
            }
            NativeWebhookAuth::Bearer => false,
        };
        if !valid {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
        }
        authenticated = true;
    }
    if let Some(signature) = hermes_sig {
        if let Err(response) = verify_hermes_webhook_headers(
            platform,
            timestamp,
            header_event_id,
            signature,
            &body,
            &[secret.as_bytes()],
        ) {
            return response;
        }
        authenticated = true;
        signed_hermes = true;
    }
    if !authenticated {
        return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
    }
    // Email payloads carry a relay-asserted `from` mailbox that becomes the
    // gateway sender principal. Refuse authenticated deliveries unless the
    // operator explicitly opted in, before parsing or dispatching any payload.
    if platform == "email" && !state.config.email_trust_from_header {
        return error_response(
            StatusCode::FORBIDDEN,
            "email webhook ingress requires EMAIL_TRUST_FROM_HEADER=true to trust relay-asserted sender addresses",
        );
    }

    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let messages = match parse(&payload) {
        Ok(messages) => messages,
        Err(error) => return error_response(StatusCode::BAD_REQUEST, error.message()),
    };
    if messages.is_empty() {
        return (
            StatusCode::ACCEPTED,
            axum::Json(json!({ "accepted": true, "processed": 0 })),
        )
            .into_response();
    }
    let mut messages: Vec<WebhookMessage> =
        messages.into_iter().map(platform_webhook_message).collect();
    if signed_hermes
        && messages.len() == 1
        && let Some(message) = messages.first_mut()
    {
        match resolve_webhook_event_id(header_event_id, message.event_id.clone()) {
            Ok(event_id) => message.event_id = event_id,
            Err(response) => return response,
        }
    }
    process_webhook_messages(&state, platform, messages).await
}

async fn webhook(
    State(state): State<Arc<RuntimeState>>,
    Path(platform): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    webhook_inner(state, &platform, headers, body).await
}

/// Build the canonical length-prefixed HMAC input for `x-hermes-signature`.
///
/// Format: `v1:<plat_len>:<platform>:<ts_len>:<timestamp>:<has_id>:<id_len>:<event_id>:<body>`.
pub(crate) fn canonical_webhook_signing_bytes(
    platform: &str,
    timestamp: &str,
    event_id: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let (has_id, id_str) = match event_id {
        Some(id) => ('1', id),
        None => ('0', ""),
    };
    let header = format!(
        "v1:{}:{platform}:{}:{timestamp}:{has_id}:{}:{id_str}:",
        platform.len(),
        timestamp.len(),
        id_str.len(),
    );
    let mut signed = Vec::with_capacity(header.len() + body.len());
    signed.extend_from_slice(header.as_bytes());
    signed.extend_from_slice(body);
    signed
}

fn validate_webhook_timestamp(ts: &str) -> Result<(), Response> {
    if ts.is_empty() || !ts.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid webhook timestamp",
        ));
    }
    let Ok(timestamp_secs) = ts.parse::<i64>() else {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid webhook timestamp",
        ));
    };
    if OffsetDateTime::now_utc()
        .unix_timestamp()
        .abs_diff(timestamp_secs)
        > WEBHOOK_TIMESTAMP_MAX_SKEW_SECS
    {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Expired webhook timestamp",
        ));
    }
    Ok(())
}

fn verify_hermes_webhook_headers(
    platform: &str,
    timestamp: Option<&str>,
    header_event_id: Option<&str>,
    signature: &str,
    body: &[u8],
    secrets: &[&[u8]],
) -> Result<(), Response> {
    if let Some(event_id) = header_event_id
        && !is_valid_webhook_event_id(event_id)
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Invalid webhook event id",
        ));
    }
    let Some(ts) = timestamp else {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Missing webhook timestamp",
        ));
    };
    validate_webhook_timestamp(ts)?;
    let signed = canonical_webhook_signing_bytes(platform, ts, header_event_id, body);
    if !secrets
        .iter()
        .any(|secret| verify_webhook_signature(secret, &signed, signature))
    {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid webhook signature",
        ));
    }
    Ok(())
}

fn resolve_webhook_event_id(
    header_event_id: Option<&str>,
    payload_event_id: Option<String>,
) -> Result<Option<String>, Response> {
    match (header_event_id, payload_event_id) {
        (Some(header_id), Some(payload_id)) if header_id != payload_id => Err(error_response(
            StatusCode::BAD_REQUEST,
            "Conflicting webhook event id between header and payload",
        )),
        (Some(header_id), _) => Ok(Some(header_id.to_owned())),
        (None, payload_id) => Ok(payload_id),
    }
}

async fn webhook_inner(
    state: Arc<RuntimeState>,
    platform: &str,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !matches!(
        platform,
        "telegram" | "discord" | "slack" | "whatsapp" | "msgraph" | "webhook"
    ) {
        return error_response(StatusCode::NOT_FOUND, "Unsupported webhook platform");
    }
    let Some(secret) = state.webhook_secret.as_ref() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let signature = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value.unwrap_or(""),
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    if let Err(response) = verify_hermes_webhook_headers(
        platform,
        timestamp,
        header_event_id,
        signature,
        &body,
        &[secret.as_bytes()],
    ) {
        return response;
    }
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let event_id = match resolve_webhook_event_id(
        header_event_id,
        webhook_payload_event_id(platform, &payload),
    ) {
        Ok(event_id) => event_id,
        Err(response) => return response,
    };
    process_webhook_message(
        &state,
        platform,
        WebhookMessage {
            origin: webhook_origin(platform, &payload),
            event_id,
            text: webhook_text(&payload).unwrap_or_default(),
            chat_type: webhook_chat_type(platform, &payload),
        },
    )
    .await
}

struct WebhookMessage {
    origin: SessionOrigin,
    event_id: Option<String>,
    text: String,
    /// Chat kind reported by the platform payload, when it exposes one.
    chat_type: Option<String>,
}

/// Pins one turn's approval audience and clears it even on early return.
pub(crate) struct ApprovalAudiencePin {
    agent: Arc<dyn GatewayAgent>,
    session_id: SessionId,
}

impl ApprovalAudiencePin {
    pub(crate) fn new(
        agent: Arc<dyn GatewayAgent>,
        session_id: SessionId,
        audience: ApprovalAudience,
    ) -> Self {
        agent.set_approval_audience(&session_id, audience);
        Self { agent, session_id }
    }
}

impl Drop for ApprovalAudiencePin {
    fn drop(&mut self) {
        self.agent.clear_approval_audience(&self.session_id);
    }
}

async fn process_webhook_messages(
    state: &Arc<RuntimeState>,
    platform: &str,
    mut messages: Vec<WebhookMessage>,
) -> Response {
    if messages.len() > MAX_WEBHOOK_BATCH_MESSAGES {
        return error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Webhook batch exceeds maximum of {MAX_WEBHOOK_BATCH_MESSAGES} messages"),
        );
    }
    if messages.len() == 1 {
        return process_webhook_message(state, platform, messages.remove(0)).await;
    }
    let processed = messages.len();
    let mut accepted = 0_usize;
    let mut duplicate = 0_usize;
    let mut rejected = 0_usize;
    let mut error = 0_usize;
    let mut results = Vec::with_capacity(processed);
    for message in messages {
        let event_id = message.event_id.clone();
        let (status, value) = match dispatch_webhook_message(state, platform, &message).await {
            Ok((_status, value)) => {
                let outcome = if value.get("duplicate").and_then(Value::as_bool) == Some(true) {
                    duplicate += 1;
                    "duplicate"
                } else {
                    accepted += 1;
                    "accepted"
                };
                (
                    StatusCode::OK,
                    with_webhook_outcome(event_id.as_deref(), outcome, value),
                )
            }
            Err(response) => {
                let status = response.status();
                let outcome = if status.is_server_error() {
                    error += 1;
                    "error"
                } else {
                    rejected += 1;
                    "rejected"
                };
                (
                    status,
                    json!({
                        "event_id": event_id,
                        "outcome": outcome,
                        "status": status.as_u16(),
                    }),
                )
            }
        };
        results.push((status, value));
    }
    let has_503 = results
        .iter()
        .any(|(status, _)| *status == StatusCode::SERVICE_UNAVAILABLE);
    let has_429 = results
        .iter()
        .any(|(status, _)| *status == StatusCode::TOO_MANY_REQUESTS);
    let status = if has_503 {
        StatusCode::SERVICE_UNAVAILABLE
    } else if has_429 {
        StatusCode::TOO_MANY_REQUESTS
    } else if accepted + duplicate == 0 && error > 0 {
        StatusCode::INTERNAL_SERVER_ERROR
    } else if accepted + duplicate > 0 {
        StatusCode::OK
    } else {
        results
            .first()
            .map_or(StatusCode::OK, |(status, _)| *status)
    };
    let responses = results
        .into_iter()
        .map(|(_, value)| value)
        .collect::<Vec<_>>();
    (
        status,
        axum::Json(json!({
            "processed": processed,
            "summary": {
                "accepted": accepted,
                "duplicate": duplicate,
                "rejected": rejected,
                "error": error,
            },
            "responses": responses,
        })),
    )
        .into_response()
}

async fn process_webhook_message(
    state: &Arc<RuntimeState>,
    platform: &str,
    message: WebhookMessage,
) -> Response {
    let event_id = message.event_id.clone();
    match dispatch_webhook_message(state, platform, &message).await {
        Ok((status, value)) => {
            let outcome = if value.get("duplicate").and_then(Value::as_bool) == Some(true) {
                "duplicate"
            } else {
                "accepted"
            };
            (
                status,
                axum::Json(with_webhook_outcome(event_id.as_deref(), outcome, value)),
            )
                .into_response()
        }
        Err(response) => response,
    }
}

fn with_webhook_outcome(event_id: Option<&str>, outcome: &str, mut value: Value) -> Value {
    if let Some(object) = value.as_object_mut() {
        object.insert("event_id".to_owned(), json!(event_id));
        object.insert("outcome".to_owned(), json!(outcome));
    }
    value
}

#[allow(clippy::too_many_lines)]
async fn dispatch_webhook_message(
    state: &Arc<RuntimeState>,
    platform: &str,
    message: &WebhookMessage,
) -> Result<(StatusCode, Value), Response> {
    let Some(sender_id) = message.origin.user_id.as_deref() else {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Webhook sender id is required",
        ));
    };
    let Some(event_id) = message
        .event_id
        .as_deref()
        .filter(|id| is_valid_webhook_event_id(id))
    else {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Webhook event id must be 1-256 non-whitespace bytes without control characters",
        ));
    };
    let text = message.text.as_str();
    let session_id = webhook_session(
        platform,
        sender_id,
        message.origin.chat_id.as_deref(),
        message.origin.chat_type.as_deref(),
    );
    if let ControlAction::Pair(code) = control_action(text) {
        if shutdown_requested(state.shutdown.as_ref()) {
            return Err(error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Gateway is shutting down",
            ));
        }
        let sender_locked = match state.pairing.lock() {
            Ok(gate) => gate.is_locked() || gate.is_sender_locked(platform, sender_id),
            Err(_) => {
                return Err(error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Pairing registry is unavailable",
                ));
            }
        };
        if sender_locked {
            return Err(error_response(
                StatusCode::FORBIDDEN,
                "Sender is temporarily locked out after too many failed pairing attempts",
            ));
        }
        let Some(mut claim_guard) =
            claim_webhook_or_duplicate(state, platform, event_id, &session_id).await?
        else {
            return Ok((
                StatusCode::OK,
                duplicate_webhook_response(state, platform, event_id, None).await?,
            ));
        };
        let pair_attempt = state
            .pairing
            .lock()
            .ok()
            .map(|mut gate| gate.pair(platform, sender_id, &code));
        let Some(pair_outcome) = pair_attempt else {
            return Err(release_webhook_claim(
                state,
                &mut claim_guard,
                error_response_with_secrets(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Pairing registry is unavailable",
                    state.secrets(),
                ),
            )
            .await);
        };
        if let Err(error) =
            finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
        {
            return Err(hermes_error(&error, state.secrets()));
        }
        return match pair_outcome {
            Ok(()) => Ok((StatusCode::OK, json!({ "paired": true }))),
            Err(error) => Err(error_response_with_secrets(
                StatusCode::FORBIDDEN,
                sanitize_hermes_error_message(&error),
                state.secrets(),
            )),
        };
    }
    let qualified_sender = format!("{platform}:{sender_id}");
    let configured_sender = state
        .config
        .allow_from
        .iter()
        .any(|allowed| allowed == &qualified_sender);
    let paired_sender = match state.pairing.lock() {
        Ok(gate) => gate.is_authorized(platform, sender_id),
        Err(_) => {
            return Err(error_response_with_secrets(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Pairing registry is unavailable",
                state.secrets(),
            ));
        }
    };
    if !configured_sender && !paired_sender {
        return Err(error_response_with_secrets(
            StatusCode::FORBIDDEN,
            "Sender is not paired",
            state.secrets(),
        ));
    }
    let Some(mut claim_guard) =
        claim_webhook_or_duplicate(state, platform, event_id, &session_id).await?
    else {
        return Ok((
            StatusCode::OK,
            duplicate_webhook_response(state, platform, event_id, Some(&session_id)).await?,
        ));
    };
    match control_action(text) {
        ControlAction::Stop => {
            let outcome = cancel_session_blocking(
                Arc::clone(&state.agent),
                Arc::clone(&state.controls),
                session_id.clone(),
                &CONTROL_DB_SEMAPHORE,
            )
            .await;
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            return match outcome {
                Ok(cancelled) => Ok((
                    StatusCode::OK,
                    json!({ "session_id": session_id, "cancelled": cancelled }),
                )),
                Err(error) => Err(hermes_error(&error, state.secrets())),
            };
        }
        _ if shutdown_requested(state.shutdown.as_ref()) => {
            return Err(release_webhook_claim(
                state,
                &mut claim_guard,
                error_response_with_secrets(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Gateway is shutting down",
                    state.secrets(),
                ),
            )
            .await);
        }
        ControlAction::Approvals(argument) => {
            let config_path = state.agent.hermes_home().map(HermesHome::config_file);
            let actor_allowed = approvals_actor_allowed(
                config_path.as_deref(),
                platform,
                sender_id,
                configured_sender,
                message.origin.chat_type.as_deref(),
                message.origin.chat_id.as_deref(),
            );
            if !actor_allowed {
                if let Err(error) =
                    finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed)
                        .await
                {
                    return Err(hermes_error(&error, state.secrets()));
                }
                return Ok((
                    StatusCode::FORBIDDEN,
                    json!({
                        "accepted": false,
                        "error": "Only gateway admins in private chats may change approval state"
                    }),
                ));
            }
            let (accepted, reply) =
                approvals_command_reply(state.agent.as_ref(), &session_id, &argument);
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            return Ok((
                StatusCode::OK,
                json!({
                    "accepted": accepted,
                    "message": reply,
                    "session_id": session_id,
                }),
            ));
        }
        ControlAction::Approve(choice) => {
            let response =
                state
                    .approval_broker
                    .as_ref()
                    .map_or(ApprovalResponse::NotFound, |broker| {
                        broker.respond_for_session_settled_by_actor(
                            session_id.as_str(),
                            session_id.as_str(),
                            choice,
                            Some(sender_id),
                        )
                    });
            let actor_denied = matches!(&response, ApprovalResponse::ActorDenied);
            let effective = response.into_settled();
            let resolved = !actor_denied
                && (effective.is_some()
                    || state.agent.respond_approval(session_id.as_str(), choice));
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            if actor_denied {
                return Ok((
                    StatusCode::FORBIDDEN,
                    json!({
                        "accepted": false,
                        "resolved": false,
                        "error": "Only configured approvers may answer this approval"
                    }),
                ));
            }
            return Ok((
                StatusCode::OK,
                json!({ "accepted": true, "resolved": resolved, "effective": effective }),
            ));
        }
        ControlAction::ApproveAll(choice) => {
            let response =
                state
                    .approval_broker
                    .as_ref()
                    .map_or(ApprovalResponse::NotFound, |broker| {
                        broker.respond_all_for_session_by_actor(
                            session_id.as_str(),
                            choice,
                            Some(sender_id),
                        )
                    });
            let actor_denied = matches!(&response, ApprovalResponse::ActorDenied);
            let effective = response.into_settled().unwrap_or_default();
            let resolved = !actor_denied
                && (!effective.is_empty()
                    || state.agent.respond_approval(session_id.as_str(), choice));
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            if actor_denied {
                return Ok((
                    StatusCode::FORBIDDEN,
                    json!({
                        "accepted": false,
                        "resolved": false,
                        "settled": 0,
                        "error": "Only configured approvers may answer this approval"
                    }),
                ));
            }
            return Ok((
                StatusCode::OK,
                json!({
                    "accepted": true,
                    "resolved": resolved,
                    "settled": effective.len(),
                    "effective": effective
                }),
            ));
        }
        ControlAction::Pair(_) | ControlAction::Discard | ControlAction::None => {}
    }
    if text.trim().is_empty() {
        if let Err(error) =
            finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
        {
            return Err(hermes_error(&error, state.secrets()));
        }
        return Ok((StatusCode::ACCEPTED, json!({ "accepted": true })));
    }
    let plain_turn = matches!(control_action(text), ControlAction::None);
    // A session paused behind a lost worker queues the message instead of
    // running it: the person's `/discard` or a recovery pass settles the lost
    // turn, and the queue runs in that same drain. The payload persists
    // durably BEFORE the webhook event is acknowledged as completed, so a
    // process restart rehydrates the queue instead of losing the message to
    // webhook dedupe.
    if plain_turn && state.controls.would_queue_behind_lost_turn(&session_id) {
        match queue_behind_lost_turn_durably(state, &session_id, text).await {
            Ok(true) => {
                if let Some(broker) = state.approval_broker.as_ref() {
                    let _ =
                        broker.withdraw_optional_for_session(session_id.as_str(), INPUT_CAME_FIRST);
                }
                let response = json!({
                    "accepted": true,
                    "queued_behind_lost_turn": true,
                    "session_id": session_id,
                });
                if let Err(error) =
                    finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed)
                        .await
                {
                    return Err(hermes_error(&error, state.secrets()));
                }
                return Ok((StatusCode::ACCEPTED, response));
            }
            Ok(false) => {}
            Err(error) => {
                // The payload is not durably queued, so the event is never
                // acknowledged as completed: webhook dedupe stays open for
                // redelivery instead of silently dropping the message.
                return Err(release_webhook_claim(
                    state,
                    &mut claim_guard,
                    hermes_error(&error, state.secrets()),
                )
                .await);
            }
        }
    }
    let Ok(_turn_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
        return Err(release_webhook_claim(
            state,
            &mut claim_guard,
            error_response_with_secrets(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many concurrent turns",
                state.secrets(),
            ),
        )
        .await);
    };
    if let Err(error) = ensure_session_for_agent(state, &session_id, platform, "hermes").await {
        return Err(release_webhook_claim(
            state,
            &mut claim_guard,
            hermes_error(&error, state.secrets()),
        )
        .await);
    }
    record_webhook_session_origin(state, &session_id, &message.origin).await;
    let prebooked = match state.controls.begin(session_id.clone()) {
        Ok(pair) => pair,
        Err(error) => {
            let response = if matches!(error, HermesError::Cancelled(_))
                && shutdown_requested(state.shutdown.as_ref())
            {
                error_response_with_secrets(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Gateway is shutting down",
                    state.secrets(),
                )
            } else {
                hermes_error(&error, state.secrets())
            };
            return Err(release_webhook_claim(state, &mut claim_guard, response).await);
        }
    };
    if shutdown_requested(state.shutdown.as_ref()) || *prebooked.0.borrow() {
        drop(prebooked);
        return Err(release_webhook_claim(
            state,
            &mut claim_guard,
            error_response_with_secrets(
                StatusCode::SERVICE_UNAVAILABLE,
                "Gateway is shutting down",
                state.secrets(),
            ),
        )
        .await);
    }
    // Pin the chat kind this payload actually reported for the duration of the
    // turn. A platform that omits it leaves the audience unidentified, which
    // withholds permanent grants when the shared-chat policy is narrowed. The
    // guard clears the pin on every exit path.
    let audience = message
        .chat_type
        .as_deref()
        .map_or_else(ApprovalAudience::default, |chat_type| {
            ApprovalAudience::for_chat_type(chat_type).with_requester(sender_id, None)
        });
    let _audience_pin =
        ApprovalAudiencePin::new(Arc::clone(&state.agent), session_id.clone(), audience);
    let lease_heartbeat = WebhookLeaseHeartbeatGuard::new(
        Arc::clone(&state.store),
        Arc::clone(&state.storage_permits),
        platform,
        event_id,
        WEBHOOK_PROCESSING_LEASE_RENEW_INTERVAL,
    );
    let result = run_controlled_turn_prebooked_with_broker(
        state.agent.clone(),
        state.controls.clone(),
        state.approval_broker.clone(),
        session_id.clone(),
        text.to_owned(),
        None,
        prebooked,
    )
    .await;
    drop(lease_heartbeat);
    match result {
        Ok(output) => {
            let profile_secrets = state.agent.profile_secrets();
            let response = redact_with_secret_scopes(
                json!({ "response": output.content, "usage": output.usage }),
                state.secrets(),
                profile_secrets.as_deref(),
                redact_json_value_with_secrets,
            );
            let reply_json = serialize_durable_webhook_reply(
                &response,
                state.secrets(),
                profile_secrets.as_deref(),
            )
            .map_err(|error| hermes_error(&error, state.secrets()))?;
            if let Err(error) = finish_webhook_attempt_with_reply(
                state,
                &mut claim_guard,
                WebhookEventStatus::Completed,
                Some(&reply_json),
                "persisted",
                None,
            )
            .await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            Ok((StatusCode::OK, response))
        }
        Err(error) => {
            let profile_secrets = state.agent.profile_secrets();
            let redacted_error = redact_with_secret_scopes(
                error.to_string(),
                state.secrets(),
                profile_secrets.as_deref(),
                |text, secrets| Redactor::redact_text(&text, secrets),
            );
            if let Err(finish_error) = finish_webhook_attempt_with_reply(
                state,
                &mut claim_guard,
                WebhookEventStatus::Failed,
                None,
                "failed",
                Some(redacted_error),
            )
            .await
            {
                return Err(hermes_error(&finish_error, state.secrets()));
            }
            Err(hermes_error_with_secret_scopes(
                &error,
                state.secrets(),
                profile_secrets.as_deref(),
            ))
        }
    }
}

async fn record_webhook_session_origin(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
    origin: &SessionOrigin,
) {
    let store = Arc::clone(&state.store);
    let session_id = session_id.clone();
    let origin = origin.clone();
    if let Err(error) = run_blocking_storage(&state.storage_permits, move || {
        store.set_session_origin(&session_id, &origin).map(|_| ())
    })
    .await
    {
        tracing::warn!(
            error = %sanitize_hermes_error_message(&error),
            "failed to record webhook session origin"
        );
    }
}

fn optional_single_header<'a>(
    headers: &'a HeaderMap,
    name: &'static str,
) -> Result<Option<&'a str>, Response> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("Duplicate {name} header"),
        ));
    }
    first.to_str().map(Some).map_err(|_| {
        error_response(
            StatusCode::BAD_REQUEST,
            format!("Invalid non-UTF-8 {name} header"),
        )
    })
}

fn is_valid_webhook_event_id(event_id: &str) -> bool {
    !event_id.trim().is_empty() && event_id.len() <= 256 && !event_id.chars().any(char::is_control)
}

async fn update_webhook_delivery_ledger<F>(state: &RuntimeState, operation: F)
where
    F: FnOnce(&mut hermes_platforms::DeliveryLedger) -> HermesResult<()> + Send + 'static,
{
    let Some(delivery_ledger) = state.delivery_ledger.as_ref().map(Arc::clone) else {
        return;
    };
    if let Err(error) = run_blocking_storage(&state.storage_permits, move || {
        let mut durable = match delivery_ledger.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        operation(&mut durable.ledger)?;
        durable.persist()
    })
    .await
    {
        tracing::warn!(
            error = %sanitize_hermes_error_message(&error),
            "failed to persist webhook delivery ledger update"
        );
    }
}

async fn claim_webhook_delivery(
    state: &RuntimeState,
    platform: &str,
    event_id: &str,
    destination: &SessionId,
) {
    let delivery_key = format!("{platform}:{event_id}");
    let destination = destination.to_string();
    update_webhook_delivery_ledger(state, move |ledger| {
        ledger
            .claim_with_destination("webhook", &delivery_key, &destination)
            .map(|_| ())
    })
    .await;
}

async fn finish_webhook_delivery(
    state: &RuntimeState,
    platform: &str,
    event_id: &str,
    destination: &SessionId,
    status: WebhookEventStatus,
    error: Option<String>,
) {
    let delivery_key = format!("{platform}:{event_id}");
    let destination = destination.to_string();
    update_webhook_delivery_ledger(state, move |ledger| match status {
        WebhookEventStatus::Completed => {
            ledger.mark_persisted("webhook", &delivery_key, Some(&destination))
        }
        WebhookEventStatus::Failed => ledger.mark_failed(
            "webhook",
            &delivery_key,
            &destination,
            error.as_deref().unwrap_or("webhook turn failed"),
        ),
    })
    .await;
}

fn redact_with_secret_scopes<T>(
    value: T,
    secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
    redact: impl Fn(T, Option<&SecretScope>) -> T,
) -> T {
    let redacted = redact(value, secrets);
    redact(redacted, profile_secrets)
}

fn serialize_durable_webhook_reply(
    response: &Value,
    secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> HermesResult<String> {
    let redacted = redact_with_secret_scopes(
        response.clone(),
        secrets,
        profile_secrets,
        redact_json_value_with_secrets,
    );
    let complete = serde_json::to_string(&redacted)?;
    if complete.len() <= hermes_storage::MAX_WEBHOOK_REPLY_BYTES {
        return Ok(complete);
    }

    let response_text = redacted
        .get("response")
        .and_then(Value::as_str)
        .ok_or_else(|| HermesError::Validation("webhook reply response must be text".to_owned()))?
        .to_owned();
    let mut bounded_reply = redacted;
    let object = bounded_reply
        .as_object_mut()
        .ok_or_else(|| HermesError::Validation("webhook reply must be a JSON object".to_owned()))?;
    object.insert("truncated".to_owned(), Value::Bool(true));
    object.insert("response".to_owned(), Value::String(String::new()));
    let mut bounded = serde_json::to_string(&*object)?;
    if bounded.len() > hermes_storage::MAX_WEBHOOK_REPLY_BYTES {
        return Err(HermesError::Validation(format!(
            "webhook reply metadata exceeds {} bytes",
            hermes_storage::MAX_WEBHOOK_REPLY_BYTES
        )));
    }

    let mut boundaries = vec![0_usize];
    boundaries.extend(
        response_text
            .char_indices()
            .map(|(index, character)| index + character.len_utf8()),
    );
    let mut known_fitting = 0_usize;
    let mut known_oversized = boundaries.len().saturating_sub(1);
    while known_oversized - known_fitting > 1 {
        let candidate = known_fitting + (known_oversized - known_fitting) / 2;
        object.insert(
            "response".to_owned(),
            Value::String(response_text[..boundaries[candidate]].to_owned()),
        );
        let json = serde_json::to_string(&*object)?;
        if json.len() <= hermes_storage::MAX_WEBHOOK_REPLY_BYTES {
            known_fitting = candidate;
            bounded = json;
        } else {
            known_oversized = candidate;
        }
    }
    Ok(bounded)
}

async fn duplicate_webhook_response(
    state: &RuntimeState,
    platform: &str,
    event_id: &str,
    caller_session: Option<&SessionId>,
) -> Result<Value, Response> {
    let mut response = json!({ "duplicate": true });
    let Some(caller_session) = caller_session else {
        return Ok(response);
    };
    let store = Arc::clone(&state.store);
    let platform = platform.to_owned();
    let event_id = event_id.to_owned();
    let persisted = run_blocking_storage(&state.storage_permits, move || {
        store.load_webhook_event_reply(&platform, &event_id)
    })
    .await
    .map_err(|error| hermes_error(&error, state.secrets()))?;
    if let Some((_turn_status, delivery_status, reply_json, destination)) = persisted
        && destination.as_deref() == Some(caller_session.as_str())
        && let Some(object) = response.as_object_mut()
    {
        object.insert("delivery_status".to_owned(), json!(delivery_status));
        if let Some(reply_json) = reply_json {
            match serde_json::from_str::<Value>(&reply_json) {
                Ok(cached_response) => {
                    object.insert("cached_response".to_owned(), cached_response);
                }
                Err(_) => {
                    tracing::warn!(
                        "stored webhook reply is not valid JSON; omitting cached response"
                    );
                }
            }
        }
    }
    Ok(response)
}

async fn claim_webhook_or_duplicate(
    state: &RuntimeState,
    platform: &str,
    event_id: &str,
    destination: &SessionId,
) -> Result<Option<WebhookClaimGuard>, Response> {
    let store = Arc::clone(&state.store);
    let claimed_platform = platform.to_owned();
    let claimed_event_id = event_id.to_owned();
    match run_blocking_storage(&state.storage_permits, move || {
        store.claim_webhook_event(
            &claimed_platform,
            &claimed_event_id,
            OffsetDateTime::now_utc().unix_timestamp(),
            7 * 24 * 60 * 60,
        )
    })
    .await
    {
        Ok(WebhookEventClaim::Claimed) => {
            let claim_guard =
                WebhookClaimGuard::new(Arc::clone(&state.store), platform, event_id, destination);
            claim_webhook_delivery(state, platform, event_id, destination).await;
            Ok(Some(claim_guard))
        }
        Ok(WebhookEventClaim::Duplicate) => Ok(None),
        Ok(WebhookEventClaim::CapacityExceeded) => Err(error_response_with_secrets(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook replay ledger is at capacity",
            state.secrets(),
        )),
        Err(error) => Err(hermes_error(&error, state.secrets())),
    }
}

struct WebhookLeaseHeartbeatGuard {
    task: tokio::task::JoinHandle<()>,
}

impl WebhookLeaseHeartbeatGuard {
    fn new(
        store: Arc<StateStore>,
        storage_permits: Arc<tokio::sync::Semaphore>,
        platform: &str,
        event_id: &str,
        renew_interval: Duration,
    ) -> Self {
        let platform = platform.to_owned();
        let event_id = event_id.to_owned();
        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(renew_interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let store = Arc::clone(&store);
                let platform = platform.clone();
                let event_id = event_id.clone();
                match run_blocking_storage(&storage_permits, move || {
                    store.renew_webhook_event_lease(
                        &platform,
                        &event_id,
                        OffsetDateTime::now_utc().unix_timestamp(),
                    )
                })
                .await
                {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(error) => {
                        tracing::warn!(
                            error = %sanitize_hermes_error_message(&error),
                            "failed to renew webhook processing lease"
                        );
                    }
                }
            }
        });
        Self { task }
    }
}

impl Drop for WebhookLeaseHeartbeatGuard {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct WebhookClaimGuard {
    store: Arc<StateStore>,
    platform: String,
    event_id: String,
    destination: SessionId,
    armed: bool,
}

impl WebhookClaimGuard {
    fn new(
        store: Arc<StateStore>,
        platform: &str,
        event_id: &str,
        destination: &SessionId,
    ) -> Self {
        Self {
            store,
            platform: platform.to_owned(),
            event_id: event_id.to_owned(),
            destination: destination.clone(),
            armed: true,
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WebhookClaimGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                platform = %self.platform,
                event_id = %self.event_id,
                "abandoned webhook claim dropped outside a Tokio runtime; awaiting periodic reclaim"
            );
            return;
        };
        let Ok(permit) = Arc::clone(&WEBHOOK_CLEANUP_SEMAPHORE).try_acquire_owned() else {
            tracing::warn!(
                platform = %self.platform,
                event_id = %self.event_id,
                "webhook claim cleanup pool saturated; awaiting periodic reclaim"
            );
            return;
        };
        let store = Arc::clone(&self.store);
        let platform = std::mem::take(&mut self.platform);
        let event_id = std::mem::take(&mut self.event_id);
        handle.spawn_blocking(move || {
            let _permit = permit;
            if let Err(error) = store.finish_webhook_event(
                &platform,
                &event_id,
                WebhookEventStatus::Failed,
                OffsetDateTime::now_utc().unix_timestamp(),
            ) {
                tracing::warn!(
                    %error,
                    %platform,
                    %event_id,
                    "failed to mark abandoned webhook claim as failed; awaiting periodic reclaim"
                );
            }
        });
    }
}

/// Persist one lost-turn follower durably, then queue it in memory.
///
/// The payload is committed to the store BEFORE the caller acknowledges the
/// webhook event as completed, so a process restart rehydrates the queue
/// instead of losing the message while webhook dedupe blocks redelivery. An
/// in-memory queue that stopped admitting - the lost turn settled, or the
/// per-session cap was reached while the payload persisted - removes the
/// durable row again and reports `false`, so the message falls through to
/// ordinary admission and is not replayed at the next boot.
async fn queue_behind_lost_turn_durably(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
    text: &str,
) -> HermesResult<bool> {
    let store = Arc::clone(&state.store);
    let owned_session = session_id.clone();
    let owned_text = text.to_owned();
    let admission_id = match run_blocking_storage(&state.storage_permits, move || {
        store.record_lost_turn_admission(&owned_session, &owned_text)
    })
    .await
    {
        Ok(admission_id) => admission_id,
        // A payload the durable queue refuses to retain (an oversized text,
        // for example) is queued nowhere: fall through to ordinary
        // admission instead of failing the delivery.
        Err(HermesError::Validation(reason)) => {
            tracing::warn!(
                session_id = %session_id,
                reason,
                "lost-turn payload is not durably retainable; running it now"
            );
            return Ok(false);
        }
        Err(error) => return Err(error),
    };
    let controls = Arc::clone(&state.controls);
    if !controls.submit_lost_admission(session_id, &admission_id, text) {
        // The queue stopped admitting while the payload persisted: remove
        // the durable row so the ordinary admission is not replayed at the
        // next boot.
        let store = Arc::clone(&state.store);
        let owned_session = session_id.clone();
        let owned_admission = admission_id;
        if let Err(error) = run_blocking_storage(&state.storage_permits, move || {
            store.delete_lost_turn_admission(&owned_session, &owned_admission)
        })
        .await
        {
            tracing::warn!(
                %error,
                "failed to remove an unqueued durable lost-turn admission"
            );
        }
        return Ok(false);
    }
    Ok(true)
}

async fn release_webhook_claim(
    state: &RuntimeState,
    claim_guard: &mut WebhookClaimGuard,
    original_error: Response,
) -> Response {
    let store = Arc::clone(&claim_guard.store);
    let platform = claim_guard.platform.clone();
    let event_id = claim_guard.event_id.clone();
    match run_blocking_storage(&state.storage_permits, move || {
        store.release_webhook_event(&platform, &event_id)
    })
    .await
    {
        Ok(true) => {
            claim_guard.disarm();
            original_error
        }
        Ok(false) => {
            claim_guard.disarm();
            error_response_with_secrets(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Webhook event claim could not be released",
                state.secrets(),
            )
        }
        Err(error) => hermes_error(&error, state.secrets()),
    }
}

async fn finish_webhook_attempt(
    state: &RuntimeState,
    claim_guard: &mut WebhookClaimGuard,
    status: WebhookEventStatus,
) -> HermesResult<()> {
    let store = Arc::clone(&claim_guard.store);
    let platform = claim_guard.platform.clone();
    let event_id = claim_guard.event_id.clone();
    let updated = run_blocking_storage(&state.storage_permits, move || {
        store.finish_webhook_event(
            &platform,
            &event_id,
            status,
            OffsetDateTime::now_utc().unix_timestamp(),
        )
    })
    .await?;
    claim_guard.disarm();
    if !updated {
        return Err(HermesError::Storage(
            "webhook event claim is no longer processing".to_owned(),
        ));
    }
    finish_webhook_delivery(
        state,
        &claim_guard.platform,
        &claim_guard.event_id,
        &claim_guard.destination,
        status,
        None,
    )
    .await;
    Ok(())
}

async fn finish_webhook_attempt_with_reply(
    state: &RuntimeState,
    claim_guard: &mut WebhookClaimGuard,
    status: WebhookEventStatus,
    reply_json: Option<&str>,
    delivery_status: &str,
    error: Option<String>,
) -> HermesResult<()> {
    let store = Arc::clone(&claim_guard.store);
    let platform = claim_guard.platform.clone();
    let event_id = claim_guard.event_id.clone();
    let destination = claim_guard.destination.clone();
    let reply_json = reply_json.map(ToOwned::to_owned);
    let delivery_status = delivery_status.to_owned();
    let updated = run_blocking_storage(&state.storage_permits, move || {
        store.finish_webhook_event_with_reply(
            &platform,
            &event_id,
            status,
            OffsetDateTime::now_utc().unix_timestamp(),
            reply_json.as_deref(),
            &delivery_status,
            &destination,
        )
    })
    .await?;
    claim_guard.disarm();
    if !updated {
        return Err(HermesError::Storage(
            "webhook event claim is no longer processing".to_owned(),
        ));
    }
    finish_webhook_delivery(
        state,
        &claim_guard.platform,
        &claim_guard.event_id,
        &claim_guard.destination,
        status,
        error,
    )
    .await;
    Ok(())
}

fn platform_webhook_message(message: hermes_platforms::webhook::InboundWebhook) -> WebhookMessage {
    WebhookMessage {
        origin: SessionOrigin {
            user_id: message.sender_id,
            chat_id: message.channel_id,
            chat_type: message.chat_type,
        },
        event_id: message.event_id,
        text: message.text,
        chat_type: message.reported_chat_type,
    }
}

fn webhook_payload_event_id(platform: &str, payload: &Value) -> Option<String> {
    let value = match platform {
        "telegram" => payload
            .get("update_id")
            .or_else(|| payload.pointer("/message/message_id")),
        "discord" => payload.get("id").or_else(|| payload.get("event_id")),
        "slack" => payload
            .get("event_id")
            .or_else(|| payload.pointer("/event/client_msg_id"))
            .or_else(|| payload.pointer("/event/ts")),
        "whatsapp" => payload
            .pointer("/entry/0/changes/0/value/messages/0/id")
            .or_else(|| payload.get("event_id"))
            .or_else(|| payload.get("id")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/id")
            .or_else(|| payload.pointer("/value/0/id"))
            .or_else(|| payload.get("event_id"))
            .or_else(|| payload.get("id")),
        _ => payload
            .get("event_id")
            .or_else(|| payload.get("eventId"))
            .or_else(|| payload.get("id")),
    };
    webhook_event_id_value(value)
}

fn webhook_event_id_value(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(id) => Some(id.clone()),
        Value::Number(id) => Some(id.to_string()),
        _ => None,
    }
}

fn valid_webhook_sender_value(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(id) if !id.trim().is_empty() => Some(id.clone()),
        Value::Number(id) => Some(id.to_string()),
        _ => None,
    }
    .filter(|id| id.len() <= 128 && !id.chars().any(char::is_control))
}

pub(crate) fn verify_webhook_signature(secret: &[u8], body: &[u8], signature: &str) -> bool {
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return false;
    };
    mac.update(body);
    let expected = mac.finalize().into_bytes();
    let supplied = signature
        .strip_prefix("sha256=")
        .unwrap_or(signature)
        .trim();
    if let Ok(decoded) = hex::decode(supplied) {
        return Redactor::constant_time_eq(&expected, &decoded);
    }
    base64::engine::general_purpose::STANDARD
        .decode(supplied)
        .is_ok_and(|decoded| Redactor::constant_time_eq(&expected, &decoded))
}

fn webhook_sender(platform: &str, payload: &Value) -> Option<String> {
    let value = match platform {
        "telegram" => payload
            .pointer("/message/from/id")
            .or_else(|| payload.pointer("/callback_query/from/id")),
        "discord" => payload
            .pointer("/author/id")
            .or_else(|| payload.pointer("/member/user/id")),
        "slack" => payload
            .pointer("/event/user")
            .or_else(|| payload.get("user_id")),
        "whatsapp" => payload
            .pointer("/entry/0/changes/0/value/messages/0/from")
            .or_else(|| payload.get("sender_id")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/from/user/id")
            .or_else(|| payload.get("sender_id")),
        _ => payload.get("sender_id").or_else(|| payload.get("user_id")),
    };
    valid_webhook_sender_value(value)
}

/// Normalize a platform chat kind to the vocabulary used for audience gating.
///
/// Unknown or malformed values return `None`, which the approval policy treats
/// as an unidentified (and therefore fail-closed) chat.
fn normalized_webhook_chat_type(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.len() > 32
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return None;
    }
    let lowered = trimmed.to_ascii_lowercase();
    Some(match lowered.as_str() {
        "dm" | "im" | "direct" | "private" | "oneonone" | "one_on_one" => "private".to_owned(),
        other => other.to_owned(),
    })
}

/// Extract the chat kind a webhook payload actually reports, when it has one.
///
/// Platforms whose payloads do not identify group versus direct chats return
/// `None`, so the approval policy withholds permanent grants whenever
/// `shared_chat_always` is disabled instead of assuming a private chat.
fn webhook_chat_type(platform: &str, payload: &Value) -> Option<String> {
    let raw = match platform {
        "telegram" => payload
            .pointer("/message/chat/type")
            .or_else(|| payload.pointer("/callback_query/message/chat/type"))
            .and_then(Value::as_str),
        "discord" => {
            if payload.get("guild_id").is_some() {
                return Some("group".to_owned());
            }
            return payload
                .pointer("/channel/type")
                .and_then(Value::as_u64)
                .map(|kind| {
                    if kind == 1 {
                        "private".to_owned()
                    } else {
                        "group".to_owned()
                    }
                });
        }
        "slack" => {
            if let Some(kind) = payload
                .pointer("/event/channel_type")
                .and_then(Value::as_str)
                .and_then(normalized_webhook_chat_type)
            {
                return Some(kind);
            }
            if payload.pointer("/event/team").is_some() || payload.get("team_id").is_some() {
                return Some("group".to_owned());
            }
            return None;
        }
        "msgraph" => payload
            .pointer("/value/0/resourceData/chatType")
            .or_else(|| payload.get("chatType"))
            .and_then(Value::as_str),
        _ => payload.get("chat_type").and_then(Value::as_str),
    }?;
    normalized_webhook_chat_type(raw)
}

fn webhook_chat_kind(raw: Option<&str>) -> Option<&'static str> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "dm" | "private" | "im" | "direct" | "oneonone" => Some("dm"),
        "group" | "supergroup" | "channel" | "mpim" | "guild" | "meeting" => Some("group"),
        _ => None,
    }
}

fn webhook_origin(platform: &str, payload: &Value) -> SessionOrigin {
    let user_id = webhook_sender(platform, payload);
    let chat_value = match platform {
        "telegram" => payload.pointer("/message/chat/id"),
        "discord" => payload.get("channel_id"),
        "slack" => payload.pointer("/event/channel").or_else(|| {
            payload
                .get("channel_id")
                .or_else(|| payload.get("channel"))
                .or_else(|| payload.get("chat_id"))
        }),
        "whatsapp" => payload
            .pointer("/entry/0/changes/0/value/messages/0/from")
            .or_else(|| payload.get("sender_id")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/chatId")
            .or_else(|| payload.pointer("/resourceData/chatId"))
            .or_else(|| payload.get("chat_id")),
        _ => payload
            .get("chat_id")
            .or_else(|| payload.get("channel_id"))
            .or_else(|| payload.get("channel")),
    };
    let chat_id = valid_webhook_sender_value(chat_value).or_else(|| {
        if platform == "whatsapp" {
            user_id.clone()
        } else {
            None
        }
    });
    let chat_type_value = match platform {
        "telegram" => payload.pointer("/message/chat/type"),
        "slack" => payload
            .pointer("/event/channel_type")
            .or_else(|| payload.pointer("/event/chat_type"))
            .or_else(|| payload.get("channel_type"))
            .or_else(|| payload.get("chat_type")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/chatType")
            .or_else(|| payload.pointer("/resourceData/chatType"))
            .or_else(|| payload.get("chatType"))
            .or_else(|| payload.get("chat_type")),
        _ => payload
            .get("chat_type")
            .or_else(|| payload.get("channel_type")),
    };
    let chat_type = match chat_type_value {
        Some(value) => value
            .as_str()
            .and_then(|kind| webhook_chat_kind(Some(kind)))
            .map(str::to_owned),
        None if platform == "whatsapp" && chat_id.is_some() => Some("dm".to_owned()),
        None if platform == "slack" => chat_id.as_deref().and_then(|channel| {
            if channel.starts_with('D') {
                Some("dm".to_owned())
            } else if channel.starts_with('C') || channel.starts_with('G') {
                Some("group".to_owned())
            } else {
                None
            }
        }),
        None => None,
    };
    SessionOrigin {
        user_id,
        chat_id,
        chat_type,
    }
}

fn webhook_text(payload: &Value) -> Option<String> {
    payload
        .get("text")
        .or_else(|| payload.pointer("/message/text"))
        .or_else(|| payload.get("content"))
        .or_else(|| payload.pointer("/event/text"))
        .or_else(|| payload.pointer("/entry/0/changes/0/value/messages/0/text/body"))
        .or_else(|| payload.pointer("/value/0/resourceData/body/content"))
        .and_then(Value::as_str)
        .map(hermes_platforms::webhook::agent_readable_text)
}

pub(crate) fn webhook_session(
    platform: &str,
    sender_id: &str,
    chat_id: Option<&str>,
    chat_type: Option<&str>,
) -> SessionId {
    // Direct messages keep their historical per-sender ID. Every shared
    // non-DM chat (including a chat whose kind was not supplied) is isolated
    // per `(platform, chat_id, sender_id)` so one sender's DM and group turns
    // can never share a stored origin row.
    let shared_chat_id = chat_id.map(str::trim).filter(|id| !id.is_empty());
    let is_dm = chat_type.is_some_and(|kind| kind.trim().eq_ignore_ascii_case("dm"));
    let digest = match shared_chat_id {
        Some(chat_id) if !is_dm => {
            Sha256::digest(format!("{platform}:{chat_id}:{sender_id}").as_bytes())
        }
        _ => Sha256::digest(format!("{platform}:{sender_id}").as_bytes()),
    };
    SessionId(format!("webhook-{}", hex::encode(digest)[..32].to_owned()))
}

pub(crate) fn valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.eq_ignore_ascii_case("current")
        && id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
}

fn is_session_exists_error(error: &HermesError) -> bool {
    match error {
        HermesError::Conflict(_) => true,
        HermesError::Storage(message) => {
            let lower = message.to_ascii_lowercase();
            lower.contains("unique constraint failed")
                || lower.contains("primary key constraint failed")
                || lower.contains("already exists")
        }
        _ => false,
    }
}

pub(crate) async fn ensure_session_for_agent(
    state: &RuntimeState,
    id: &SessionId,
    platform: &str,
    model: &str,
) -> HermesResult<SessionMetadata> {
    let agent = Arc::clone(&state.agent);
    let store = Arc::clone(&state.store);
    let id_owned = id.clone();
    let platform_owned = platform.to_owned();
    let model_owned = model.to_owned();
    if !agent.uses_blocking_create_session() {
        let create_result = agent.create_session(id, platform).await;
        return run_blocking_storage(&state.storage_permits, move || match create_result {
            Ok(()) => ensure_session(&store, &id_owned, &platform_owned, &model_owned),
            Err(error) if is_session_exists_error(&error) => {
                store.get_session(&id_owned)?.ok_or(error)
            }
            Err(error) => Err(error),
        })
        .await;
    }
    run_blocking_storage(&state.storage_permits, move || {
        match agent.create_session_sync(&id_owned, &platform_owned) {
            Ok(()) => ensure_session(&store, &id_owned, &platform_owned, &model_owned),
            Err(error) if is_session_exists_error(&error) => {
                store.get_session(&id_owned)?.ok_or(error)
            }
            Err(error) => Err(error),
        }
    })
    .await
}

fn ensure_session(
    store: &StateStore,
    id: &SessionId,
    platform: &str,
    model: &str,
) -> HermesResult<SessionMetadata> {
    let now = OffsetDateTime::now_utc();
    let metadata = SessionMetadata {
        id: id.clone(),
        title: format!("{platform} session"),
        platform: platform.to_owned(),
        provider: "gateway".to_owned(),
        model: model.to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
    };
    let initial_message = Some(Message::system("You are Hermes, a helpful AI assistant."));
    store
        .ensure_session_atomic(&metadata, initial_message.as_ref())
        .map(|(metadata, _)| metadata)
}

pub(crate) fn sanitize_hermes_error_message(error: &HermesError) -> String {
    match error {
        HermesError::Storage(_) => "Internal storage error".to_owned(),
        HermesError::Io(_) => "Internal I/O error".to_owned(),
        HermesError::Serialization(_) => "Internal serialization error".to_owned(),
        HermesError::Config(_) => "Internal configuration error".to_owned(),
        _ => error.to_string(),
    }
}

pub(crate) fn hermes_error(error: &HermesError, secrets: Option<&SecretScope>) -> Response {
    hermes_error_with_secret_scopes(error, secrets, None)
}

fn hermes_error_with_secret_scopes(
    error: &HermesError,
    secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    let status = match error {
        HermesError::Validation(_) | HermesError::Protocol(_) => StatusCode::BAD_REQUEST,
        HermesError::NotFound(_) => StatusCode::NOT_FOUND,
        HermesError::Security(_) => StatusCode::FORBIDDEN,
        HermesError::Cancelled(_) | HermesError::Conflict(_) => StatusCode::CONFLICT,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error_response_with_secret_scopes(
        status,
        sanitize_hermes_error_message(error),
        secrets,
        profile_secrets,
    )
}

fn error_response_with_secrets(
    status: StatusCode,
    message: impl Into<String>,
    secrets: Option<&SecretScope>,
) -> Response {
    error_response_with_secret_scopes(status, message, secrets, None)
}

fn error_response_with_secret_scopes(
    status: StatusCode,
    message: impl Into<String>,
    secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    let message =
        redact_with_secret_scopes(message.into(), secrets, profile_secrets, |text, secrets| {
            Redactor::redact_text(&text, secrets)
        });
    (
        status,
        axum::Json(json!({ "error": { "message": message } })),
    )
        .into_response()
}

pub(crate) fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    error_response_with_secrets(status, message, None)
}

/// Options shared by production gateway serve entrypoints.
#[derive(Clone, Debug, Default)]
pub struct GatewayServeOptions {
    /// Reject invalid `session.create` parameters with JSON-RPC `-32602`.
    pub strict_session_create: bool,
    /// Optional Agent-to-Agent runtime mounted alongside the gateway routes.
    pub a2a: Option<crate::a2a::A2ARuntimeConfig>,
}

impl GatewayServeOptions {
    /// Return these options with `session.create` strictness selected.
    #[must_use]
    pub fn with_strict_session_create(mut self, strict_session_create: bool) -> Self {
        self.strict_session_create = strict_session_create;
        self
    }
}

/// Listen on the configured gateway address until `shutdown` becomes true.
///
/// Binding a non-loopback address without a bearer token fails closed unless
/// `HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1` is explicitly set.
///
/// # Errors
///
/// Returns an error if the bind address is invalid, an unauthenticated
/// non-loopback bind is refused, the listener cannot bind, or the HTTP server
/// fails.
pub async fn serve(state: Arc<GatewayState>, shutdown: watch::Receiver<bool>) -> HermesResult<()> {
    serve_with_home(state, None, shutdown).await
}

/// Bind and serve the HTTP and WebSocket gateway with an optional explicit
/// `HERMES_HOME` root used by the dashboard `.managed` write guard.
///
/// When `hermes_home` is `None`, dashboard mutating endpoints fail closed with
/// `409 Conflict` instead of reading ambient `HERMES_HOME`.
pub async fn serve_with_home(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    serve_with_options(state, hermes_home, shutdown, GatewayServeOptions::default()).await
}

/// Bind and serve the gateway with an explicit [`GatewayServeOptions`] set.
///
/// This is the production entrypoint for selecting strict `session.create`
/// validation and an optional A2A runtime without changing the defaults of
/// the older serve wrappers.
pub async fn serve_with_options(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    options: GatewayServeOptions,
) -> HermesResult<()> {
    let GatewayServeOptions {
        strict_session_create,
        a2a,
    } = options;
    serve_with_session_mode(
        state,
        hermes_home,
        shutdown,
        strict_session_create,
        a2a,
        None,
    )
    .await
}

/// Bind and serve the gateway with the opt-in A2A adapter mounted alongside
/// the normal HTTP and WebSocket routes.
pub async fn serve_with_home_and_a2a(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    a2a: crate::a2a::A2ARuntimeConfig,
) -> HermesResult<()> {
    serve_with_options(
        state,
        hermes_home,
        shutdown,
        GatewayServeOptions {
            a2a: Some(a2a),
            ..GatewayServeOptions::default()
        },
    )
    .await
}

/// Bind and serve the HTTP and WebSocket gateway with strict `session.create`
/// parameter validation.
///
/// See [`build_router_strict_session_create`] for the strict-mode contract.
pub async fn serve_strict_session_create(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    serve_with_options(
        state,
        hermes_home,
        shutdown,
        GatewayServeOptions::default().with_strict_session_create(true),
    )
    .await
}

const NATIVE_LOOP_SHUTDOWN_GRACE: Duration = Duration::from_secs(8);

enum NativeServeEvent {
    Shutdown,
    NativeStopped(Result<HermesResult<()>, tokio::task::JoinError>),
    ServerStopped(HermesResult<()>),
}

/// Bind and serve the gateway with supervised native platform loops.
///
/// Mounted loops are listed as running in `/api/status` and
/// `/api/platforms`, and their signed vendor callbacks are served at
/// `/native/webhooks/{platform}` outside the bearer-token layer. Every loop
/// stops when `shutdown` becomes true. A loop that fails terminally stops
/// the gateway, and its redacted error is returned.
pub async fn serve_with_native_loops(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    a2a: Option<crate::a2a::A2ARuntimeConfig>,
    native: crate::native_loops::NativeLoopSupervisor,
) -> HermesResult<()> {
    serve_with_native_loops_and_options(
        state,
        hermes_home,
        shutdown,
        GatewayServeOptions {
            a2a,
            ..GatewayServeOptions::default()
        },
        native,
    )
    .await
}

/// Bind and serve the gateway with supervised native platform loops and an
/// explicit [`GatewayServeOptions`] set.
pub async fn serve_with_native_loops_and_options(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    options: GatewayServeOptions,
    native: crate::native_loops::NativeLoopSupervisor,
) -> HermesResult<()> {
    if native.is_empty() {
        return serve_with_options(state, hermes_home, shutdown, options).await;
    }
    let GatewayServeOptions {
        strict_session_create,
        a2a,
    } = options;
    let replay_home = hermes_home.clone().or_else(|| {
        state
            .agent
            .hermes_home()
            .map(|home| home.root().to_path_buf())
    });
    let native = native.with_default_replay_ledger_home(replay_home.as_deref());
    if *shutdown.borrow() {
        return Ok(());
    }
    let mount = native.gateway_mount();
    let (stop_sender, stop_receiver) = watch::channel(false);
    let mut native_task = tokio::spawn(native.run(stop_receiver.clone()));
    let mut server = Box::pin(serve_with_session_mode(
        state,
        hermes_home,
        stop_receiver,
        strict_session_create,
        a2a,
        Some(mount),
    ));
    let mut external = shutdown;
    let event = tokio::select! {
        biased;
        () = wait_for_shutdown(&mut external) => NativeServeEvent::Shutdown,
        joined = &mut native_task => NativeServeEvent::NativeStopped(joined),
        result = &mut server => NativeServeEvent::ServerStopped(result),
    };
    let _ = stop_sender.send(true);
    match event {
        NativeServeEvent::Shutdown => {
            let server_result = server.await;
            let native_result = join_native_loops(native_task).await;
            server_result.and(native_result)
        }
        NativeServeEvent::NativeStopped(joined) => {
            let native_result = flatten_native_join(joined);
            let server_result = server.await;
            native_result.and(server_result)
        }
        NativeServeEvent::ServerStopped(result) => {
            let native_result = join_native_loops(native_task).await;
            result.and(native_result)
        }
    }
}

async fn join_native_loops(
    mut task: tokio::task::JoinHandle<HermesResult<()>>,
) -> HermesResult<()> {
    if let Ok(joined) = tokio::time::timeout(NATIVE_LOOP_SHUTDOWN_GRACE, &mut task).await {
        flatten_native_join(joined)
    } else {
        task.abort();
        Err(HermesError::Timeout(
            "native platform loops did not stop in time".to_owned(),
        ))
    }
}

fn flatten_native_join(
    joined: Result<HermesResult<()>, tokio::task::JoinError>,
) -> HermesResult<()> {
    joined.map_err(|_| {
        HermesError::Io(std::io::Error::other(
            "native platform loop supervisor task failed",
        ))
    })?
}

async fn serve_with_session_mode(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    strict_session_create: bool,
    a2a: Option<crate::a2a::A2ARuntimeConfig>,
    native: Option<crate::native_loops::NativeLoopMount>,
) -> HermesResult<()> {
    let ip: IpAddr = state.config.bind.parse().map_err(|error| {
        HermesError::Config(format!(
            "invalid gateway bind address '{}': {error}",
            state.config.bind
        ))
    })?;
    if !ip.is_loopback() && normalize_secret(state.bearer_token.clone()).is_none() {
        let explicitly_allowed =
            std::env::var("HERMES_GATEWAY_ALLOW_UNAUTHENTICATED").is_ok_and(|value| value == "1");
        if !explicitly_allowed {
            return Err(HermesError::Security(format!(
                "refusing unauthenticated non-loopback gateway bind on {ip}; configure a bearer token or set HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1"
            )));
        }
    }
    if *shutdown.borrow() {
        return Ok(());
    }
    let address = SocketAddr::new(ip, state.config.port);
    let listener = TcpListener::bind(address).await?;
    tracing::info!(%address, "Hermes gateway listening");
    let mut runtime = runtime_from_gateway(
        &state,
        hermes_home,
        Some(shutdown.clone()),
        strict_session_create,
    );
    let native_router = match native {
        Some(mount) => {
            let Some(runtime_state) = Arc::get_mut(&mut runtime) else {
                return Err(HermesError::Config(
                    "gateway runtime was shared before native platform loops mounted".to_owned(),
                ));
            };
            for platform in &mount.platforms {
                runtime_state.gateway_platforms.insert(
                    platform.slug().to_owned(),
                    json!({
                        "state": "running",
                        "transport": crate::native_loops::NATIVE_LOOP_TRANSPORT,
                        "needs_attention": false,
                    }),
                );
            }
            mount.router
        }
        None => None,
    };
    serve_runtime(listener, runtime, shutdown, a2a, native_router).await
}

fn reclaim_all_stale_webhook_events(store: &StateStore, lease_secs: i64) -> HermesResult<usize> {
    let now_secs = OffsetDateTime::now_utc().unix_timestamp();
    let mut total = 0_usize;
    loop {
        let reclaimed = store.reclaim_stale_processing_webhook_events(now_secs, lease_secs)?;
        total = total.saturating_add(reclaimed);
        if reclaimed < WEBHOOK_RECLAIM_BATCH_LIMIT {
            return Ok(total);
        }
    }
}

fn spawn_webhook_reclaim_task(
    runtime: Arc<RuntimeState>,
    interval: Duration,
    lease_secs: i64,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                _ = ticker.tick() => {
                    let store = Arc::clone(&runtime.store);
                    match tokio::task::spawn_blocking(move || {
                        reclaim_all_stale_webhook_events(&store, lease_secs)
                    })
                    .await
                    {
                        Ok(Ok(reclaimed)) if reclaimed > 0 => {
                            tracing::warn!(reclaimed, "reclaimed stale processing webhook events");
                        }
                        Ok(Ok(_)) => {}
                        Ok(Err(error)) => {
                            tracing::warn!(%error, "failed periodic webhook reclaim sweep");
                        }
                        Err(error) => {
                            tracing::warn!(%error, "periodic webhook reclaim task aborted");
                        }
                    }
                    // Every sweep is another recovery pass for sessions paused
                    // behind a lost worker: a row a concurrent `/discard`
                    // already settled runs its queue here, and a row that is
                    // still unknown stays paused.
                    let recovered = recover_lost_turns_at_boot(&runtime).await;
                    if recovered > 0 {
                        tracing::info!(recovered, "periodic recovery pass ran lost-turn queues");
                    }
                }
            }
        }
    })
}

fn spawn_detached_prune_task(
    store: Arc<StateStore>,
    interval: Duration,
    retention_secs: i64,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            let shutdown_check = shutdown.clone();
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                _ = ticker.tick() => {
                    if *shutdown_check.borrow() {
                        break;
                    }
                    let store = Arc::clone(&store);
                    let shutdown_for_prune = shutdown_check.clone();
                    let result = tokio::task::spawn_blocking(move || {
                        if *shutdown_for_prune.borrow() {
                            return Ok(0_usize);
                        }
                        let cutoff = OffsetDateTime::now_utc()
                            .unix_timestamp()
                            .saturating_sub(retention_secs);
                        store.prune_detached_results_before(cutoff)
                    })
                    .await;
                    match result {
                        Ok(Ok(pruned)) if pruned > 0 => {
                            tracing::info!(pruned, "pruned expired detached results");
                        }
                        Ok(Ok(_)) => {}
                        Ok(Err(error)) => {
                            tracing::warn!(%error, "failed periodic detached-result prune sweep");
                        }
                        Err(error) => {
                            tracing::warn!(%error, "periodic detached-result prune task aborted");
                        }
                    }
                    if *shutdown_check.borrow() {
                        break;
                    }
                }
            }
        }
    })
}

/// Interval between live session change-notice watcher reads.
const SESSION_WATCH_INTERVAL: Duration = Duration::from_millis(500);

/// Capacity of the gateway-wide live session-change broadcast channel.
const SESSION_CHANGE_CHANNEL_CAPACITY: usize = 128;

/// Build the gateway-wide live session-change broadcast channel.
fn session_change_sender() -> broadcast::Sender<crate::change_notice::ProfileSessionsChange> {
    let (sender, _receiver) = broadcast::channel(SESSION_CHANGE_CHANNEL_CAPACITY);
    sender
}

fn spawn_session_watch_task(
    runtime: Arc<RuntimeState>,
    interval: Duration,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                _ = ticker.tick() => {
                    let rt = Arc::clone(&runtime);
                    let notice =
                        tokio::task::spawn_blocking(move || rt.refresh_session_watch("default"))
                            .await;
                    match notice {
                        Ok(Some(change)) => {
                            tracing::debug!(
                                profile = %change.profile,
                                seq = change.seq,
                                full_refresh = change.full_refresh,
                                tree_changed = change.tree_changed,
                                "session change notice produced"
                            );
                            // Deliver the notice to every authenticated
                            // gateway subscriber, including live WebSocket
                            // sessions, instead of only logging it.
                            runtime.publish_session_change(change);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            tracing::warn!(%error, "session change watcher task aborted");
                        }
                    }
                }
            }
        }
    })
}

/// Run one session's claimed lost-turn followers, one at a time.
///
/// Each follower is claimed as its own turn and settles only after that turn
/// returned successfully; an error or interruption requeues the current
/// follower and leaves the later ones queued, so every message stays
/// recoverable for a later drain. Returns how many followers executed.
async fn run_lost_turn_followers(runtime: &Arc<RuntimeState>, session_id: &SessionId) -> usize {
    let mut executed = 0_usize;
    while let Some(text) = runtime.controls.claim_next_lost_turn_follower(session_id) {
        match runtime
            .agent
            .execute_turn(session_id, &text, None, watch::channel(false).1)
            .await
        {
            Ok(_) => {
                executed = executed.saturating_add(1);
                runtime
                    .controls
                    .settle_claimed_lost_admission(session_id, true);
            }
            Err(error) => {
                // The failed follower requeues and the later followers keep
                // their queued positions; stop this drain so the messages
                // stay recoverable for the next pass.
                runtime
                    .controls
                    .settle_claimed_lost_admission(session_id, false);
                tracing::warn!(
                    session_id = %session_id,
                    %error,
                    "recovery could not run a message queued behind a lost turn"
                );
                break;
            }
        }
    }
    executed
}

/// One boot recovery pass over every session a lost worker left paused.
///
/// Durable admissions queued behind a lost turn are rehydrated from the store
/// first, so a restart recovers the queue even though webhook dedupe blocks
/// redelivery of the payloads. Each pass then re-reads its session before
/// settling: a concurrent `/discard` (or a racing recovery pass) may already
/// have settled the row, in which case the chat's queue runs here; a row that
/// is still unknown right now keeps its queue paused. Returns how many
/// sessions ran their queue.
async fn recover_lost_turns_at_boot(runtime: &Arc<RuntimeState>) -> usize {
    // Rehydrate the durable queue before listing the books, so persisted
    // followers join their sessions before any pass claims them. A failed
    // rehydrate is logged and never aborts the pass: the in-memory books
    // still recover, and the durable rows simply stay on disk for the next
    // boot.
    let controls = Arc::clone(&runtime.controls);
    if let Err(error) = run_blocking_storage(&runtime.storage_permits, move || {
        controls.hydrate_lost_turns_from_store()
    })
    .await
    {
        tracing::warn!(
            %error,
            "boot recovery could not rehydrate durable lost-turn admissions"
        );
    }
    let mut recovered_sessions: BTreeSet<String> = BTreeSet::new();
    for session_id in runtime.controls.lost_turn_sessions() {
        let recovery = if runtime.controls.lost_turn_paused(&session_id) {
            BootRecovery::Unresolved
        } else {
            BootRecovery::AnotherPassSettled
        };
        if let LostTurnOutcome::Runnable = runtime
            .controls
            .recover_lost_turn_at_boot(&session_id, recovery)
            && run_lost_turn_followers(runtime, &session_id).await > 0
        {
            recovered_sessions.insert(session_id.as_str().to_owned());
        }
    }
    // Sessions with a runnable queue and nothing unknown - a hydrated
    // durable queue, or a discard that settled while the passes ran - drain
    // their followers here too.
    for session_id in runtime.controls.queued_lost_turn_sessions() {
        if run_lost_turn_followers(runtime, &session_id).await > 0 {
            recovered_sessions.insert(session_id.as_str().to_owned());
        }
    }
    recovered_sessions.len()
}

async fn serve_runtime(
    listener: TcpListener,
    runtime: Arc<RuntimeState>,
    mut shutdown: watch::Receiver<bool>,
    a2a: Option<crate::a2a::A2ARuntimeConfig>,
    native_router: Option<Router>,
) -> HermesResult<()> {
    let reclaimed = {
        let store = Arc::clone(&runtime.store);
        run_blocking_storage(&runtime.storage_permits, move || {
            reclaim_all_stale_webhook_events(&store, WEBHOOK_PROCESSING_LEASE_SECS)
        })
        .await?
    };
    if reclaimed > 0 {
        tracing::warn!(reclaimed, "reclaimed stale processing webhook events");
    }
    // Boot recovery settles sessions whose lost workers left their queue
    // paused: a row a concurrent `/discard` or racing pass already settled
    // runs its queue here, and a row that is still unknown stays paused
    // until a person discards it or a later recovery pass settles it.
    let recovered = recover_lost_turns_at_boot(&runtime).await;
    if recovered > 0 {
        tracing::warn!(recovered, "recovered lost turns at boot");
    }
    let pruned = {
        let store = Arc::clone(&runtime.store);
        let now_secs = OffsetDateTime::now_utc().unix_timestamp();
        let cutoff = now_secs.saturating_sub(DETACHED_RESULT_RETENTION_SECS);
        run_blocking_storage(&runtime.storage_permits, move || {
            store.prune_detached_results_before(cutoff)
        })
        .await?
    };
    if pruned > 0 {
        tracing::info!(pruned, "pruned expired detached results at startup");
    }
    let mut reclaim_task = spawn_webhook_reclaim_task(
        Arc::clone(&runtime),
        WEBHOOK_RECLAIM_INTERVAL,
        WEBHOOK_PROCESSING_LEASE_SECS,
        shutdown.clone(),
    );
    let mut prune_task = spawn_detached_prune_task(
        Arc::clone(&runtime.store),
        DETACHED_PRUNE_INTERVAL,
        DETACHED_RESULT_RETENTION_SECS,
        shutdown.clone(),
    );
    let mut watch_task = spawn_session_watch_task(
        Arc::clone(&runtime),
        SESSION_WATCH_INTERVAL,
        shutdown.clone(),
    );
    let controls = Arc::clone(&runtime.controls);
    let platform_outbox = runtime.platform_outbox.clone();
    let router = match a2a {
        Some(a2a) => router_from_runtime_with_a2a(runtime, a2a),
        None => router_from_runtime(runtime),
    };
    let router = match native_router {
        Some(native_router) => router.merge(native_router),
        None => router,
    };
    let serve_result = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            wait_for_shutdown(&mut shutdown).await;
            controls.begin_shutdown();
        })
        .await;
    if serve_result.is_ok() {
        for task in [&mut reclaim_task, &mut prune_task, &mut watch_task] {
            if tokio::time::timeout(Duration::from_secs(1), &mut *task)
                .await
                .is_err()
            {
                task.abort();
            }
        }
    } else {
        reclaim_task.abort();
        prune_task.abort();
        watch_task.abort();
    }
    if let Some(outbox) = platform_outbox {
        outbox.shutdown().await;
    }
    serve_result?;
    Ok(())
}

pub(crate) fn shutdown_requested(shutdown: Option<&watch::Receiver<bool>>) -> bool {
    let Some(receiver) = shutdown else {
        return false;
    };
    let mut probe = receiver.clone();
    *probe.borrow_and_update() || probe.has_changed().is_err()
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    loop {
        if *shutdown.borrow_and_update() {
            break;
        }
        if shutdown.changed().await.is_err() {
            break;
        }
    }
}

async fn wait_for_optional_shutdown(shutdown: &mut Option<watch::Receiver<bool>>) {
    match shutdown.as_mut() {
        Some(receiver) => wait_for_shutdown(receiver).await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
pub(crate) struct TestRouterOptions {
    pub(crate) bearer_token: Option<Zeroizing<String>>,
    pub(crate) webhook_secret: Option<Zeroizing<String>>,
    pub(crate) whatsapp_app_secret: Option<Zeroizing<String>>,
    pub(crate) whatsapp_verify_token: Option<Zeroizing<String>>,
    pub(crate) msgraph_client_state: Option<Zeroizing<String>>,
    pub(crate) matrix_webhook_token: Option<Zeroizing<String>>,
    pub(crate) mattermost_webhook_token: Option<Zeroizing<String>>,
    pub(crate) signal_webhook_token: Option<Zeroizing<String>>,
    pub(crate) approval_broker: Option<Arc<GatewayApprovalBroker>>,
    pub(crate) telegram_health: Option<Arc<TelegramPollerHealth>>,
    pub(crate) gateway_platforms: Map<String, Value>,
    pub(crate) configured_platforms: Option<HashSet<String>>,
    pub(crate) gateway_running: bool,
    pub(crate) gateway_state: Option<String>,
    pub(crate) web_dist_dir: Option<PathBuf>,
    pub(crate) platform_outbox: Option<Arc<crate::transports::PlatformOutbox>>,
    pub(crate) hermes_home: Option<PathBuf>,
    pub(crate) workspace_root: Option<PathBuf>,
    pub(crate) store: Option<Arc<StateStore>>,
    pub(crate) config: GatewayConfig,
    pub(crate) ws_auth_timeout: Duration,
    pub(crate) max_concurrent_turns_global: usize,
    pub(crate) max_concurrent_turns_per_conn: usize,
    pub(crate) max_concurrent_ws_controls_global: usize,
    pub(crate) max_concurrent_ws_controls_per_conn: usize,
    pub(crate) max_ws_connections_total: usize,
    pub(crate) max_ws_connections_preauth: usize,
    pub(crate) ws_outgoing_capacity: usize,
    pub(crate) sse_output_capacity: usize,
    pub(crate) stream_send_timeout: Duration,
    pub(crate) strict_session_create: bool,
    pub(crate) allowed_hosts: Vec<String>,
    pub(crate) shutdown: Option<watch::Receiver<bool>>,
    pub(crate) ws_read_hook: Option<Arc<WsReadHook>>,
}

#[cfg(test)]
impl Default for TestRouterOptions {
    fn default() -> Self {
        Self {
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            matrix_webhook_token: None,
            mattermost_webhook_token: None,
            signal_webhook_token: None,
            approval_broker: None,
            telegram_health: None,
            gateway_platforms: Map::new(),
            configured_platforms: None,
            gateway_running: true,
            gateway_state: Some("running".to_owned()),
            web_dist_dir: None,
            platform_outbox: None,
            hermes_home: None,
            workspace_root: None,
            store: None,
            config: GatewayConfig::default(),
            ws_auth_timeout: WS_AUTH_TIMEOUT,
            max_concurrent_turns_global: MAX_CONCURRENT_TURNS_GLOBAL,
            max_concurrent_turns_per_conn: MAX_CONCURRENT_TURNS_PER_CONN,
            max_concurrent_ws_controls_global: MAX_CONCURRENT_WS_CONTROLS_GLOBAL,
            max_concurrent_ws_controls_per_conn: MAX_CONCURRENT_WS_CONTROLS_PER_CONN,
            max_ws_connections_total: MAX_WS_CONNECTIONS_TOTAL,
            max_ws_connections_preauth: MAX_WS_CONNECTIONS_PREAUTH,
            ws_outgoing_capacity: WS_OUTGOING_CHANNEL_CAPACITY,
            sse_output_capacity: SSE_OUTPUT_CHANNEL_CAPACITY,
            stream_send_timeout: STREAM_SEND_TIMEOUT,
            strict_session_create: false,
            allowed_hosts: Vec::new(),
            shutdown: None,
            ws_read_hook: None,
        }
    }
}

#[cfg(test)]
pub(crate) fn build_router_for_test(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    bearer_token: Option<Zeroizing<String>>,
    webhook_secret: Option<Zeroizing<String>>,
    config: GatewayConfig,
) -> HermesResult<(Router, Arc<StateStore>, Arc<TurnControls>)> {
    build_router_for_test_with_web_dist(agent, pairing, bearer_token, webhook_secret, config, None)
}

#[cfg(test)]
pub(crate) fn build_router_for_test_with_web_dist(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    bearer_token: Option<Zeroizing<String>>,
    webhook_secret: Option<Zeroizing<String>>,
    config: GatewayConfig,
    web_dist_dir: Option<PathBuf>,
) -> HermesResult<(Router, Arc<StateStore>, Arc<TurnControls>)> {
    build_router_for_test_with_options(
        agent,
        pairing,
        TestRouterOptions {
            bearer_token,
            webhook_secret,
            web_dist_dir,
            config,
            ..TestRouterOptions::default()
        },
    )
}

#[cfg(test)]
pub(crate) fn build_router_for_test_with_options(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    options: TestRouterOptions,
) -> HermesResult<(Router, Arc<StateStore>, Arc<TurnControls>)> {
    let runtime = build_runtime_for_test_with_options(agent, pairing, options)?;
    let store = Arc::clone(&runtime.store);
    let controls = Arc::clone(&runtime.controls);
    Ok((router_from_runtime(runtime), store, controls))
}

#[cfg(test)]
pub(crate) fn build_runtime_for_test_with_options(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    options: TestRouterOptions,
) -> HermesResult<Arc<RuntimeState>> {
    let store = match options.store {
        Some(store) => store,
        None => Arc::new(StateStore::open_in_memory()?),
    };
    let cron = Arc::new(CronScheduler::new(
        store.clone(),
        2,
        hermes_cron::MissedRunPolicy::RunOnce,
    )?);
    // Test controls carry the store exactly like production, so durable
    // lost-turn admission bookkeeping is exercised end-to-end.
    let controls = Arc::new(TurnControls::default().with_store(Arc::clone(&store)));
    let bearer_token = normalize_secret(options.bearer_token);
    let webhook_secret = normalize_secret(options.webhook_secret);
    let whatsapp_app_secret = normalize_secret(options.whatsapp_app_secret);
    let whatsapp_verify_token = normalize_secret(options.whatsapp_verify_token);
    let msgraph_client_state = normalize_secret(options.msgraph_client_state);
    let matrix_webhook_token = normalize_secret(options.matrix_webhook_token);
    let mattermost_webhook_token = normalize_secret(options.mattermost_webhook_token);
    let signal_webhook_token = normalize_secret(options.signal_webhook_token);
    let redaction_secrets = Arc::new(build_gateway_secret_scope(&[
        ("HERMES_GATEWAY_BEARER_TOKEN", bearer_token.as_ref()),
        ("HERMES_GATEWAY_WEBHOOK_SECRET", webhook_secret.as_ref()),
        ("HERMES_WHATSAPP_APP_SECRET", whatsapp_app_secret.as_ref()),
        (
            "HERMES_WHATSAPP_VERIFY_TOKEN",
            whatsapp_verify_token.as_ref(),
        ),
        ("HERMES_MSGRAPH_CLIENT_STATE", msgraph_client_state.as_ref()),
        ("MATRIX_WEBHOOK_TOKEN", matrix_webhook_token.as_ref()),
        (
            "MATTERMOST_WEBHOOK_TOKEN",
            mattermost_webhook_token.as_ref(),
        ),
        ("SIGNAL_WEBHOOK_TOKEN", signal_webhook_token.as_ref()),
        ("GOOGLE_CHAT_WEBHOOK_TOKEN", None),
        ("LINE_CHANNEL_SECRET", None),
        ("BLUEBUBBLES_WEBHOOK_TOKEN", None),
        ("NTFY_WEBHOOK_TOKEN", None),
        ("DINGTALK_WEBHOOK_TOKEN", None),
        ("FEISHU_WEBHOOK_TOKEN", None),
        ("WECOM_WEBHOOK_TOKEN", None),
        ("WEIXIN_WEBHOOK_TOKEN", None),
        ("QQ_WEBHOOK_TOKEN", None),
        ("SMS_WEBHOOK_TOKEN", None),
        ("EMAIL_WEBHOOK_TOKEN", None),
        ("IRC_WEBHOOK_TOKEN", None),
        ("SIMPLEX_WEBHOOK_TOKEN", None),
        ("HOME_ASSISTANT_WEBHOOK_TOKEN", None),
    ]));
    let delivery_ledger_home = options
        .hermes_home
        .clone()
        .or_else(|| agent.hermes_home().map(|home| home.root().to_path_buf()));
    let local_rooms = crate::rooms::LocalRooms::for_home(delivery_ledger_home.clone());
    let delivery_ledger = DurableDeliveryLedger::for_home(delivery_ledger_home);
    if let Some(broker) = options.approval_broker.as_ref() {
        broker.attach_turn_controls(Arc::clone(&controls));
    }
    Ok(Arc::new(RuntimeState {
        agent,
        delivery_ledger,
        store: store.clone(),
        notifications: Arc::new(GatewayNotificationService::for_store(Arc::clone(&store))),
        cron,
        _coordinator: None,
        pairing,
        bearer_token,
        webhook_secret,
        whatsapp_app_secret,
        whatsapp_verify_token,
        msgraph_client_state,
        matrix_webhook_token,
        mattermost_webhook_token,
        signal_webhook_token,
        google_chat_webhook_token: None,
        line_channel_secret: None,
        bluebubbles_webhook_token: None,
        ntfy_webhook_token: None,
        dingtalk_webhook_token: None,
        feishu_webhook_token: None,
        wecom_webhook_token: None,
        weixin_webhook_token: None,
        qq_webhook_token: None,
        sms_webhook_token: None,
        email_webhook_token: None,
        irc_webhook_token: None,
        simplex_webhook_token: None,
        home_assistant_webhook_token: None,
        redaction_secrets,
        approval_broker: options.approval_broker,
        telegram_health: options.telegram_health,
        gateway_platforms: options.gateway_platforms,
        configured_platforms: options.configured_platforms,
        gateway_running: options.gateway_running,
        gateway_state: options.gateway_state,
        web_dist_dir: options.web_dist_dir,
        platform_outbox: options.platform_outbox,
        hermes_home: options.hermes_home,
        local_rooms,
        workspace_root: options.workspace_root,
        config: options.config,
        controls: controls.clone(),
        runs: Arc::new(crate::api_server::RunRegistry::default()),
        turn_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_concurrent_turns_global,
        )),
        read_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_READS_GLOBAL)),
        storage_permits: Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_STORAGE_OPS_GLOBAL,
        )),
        ws_control_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_concurrent_ws_controls_global,
        )),
        readyz_probes: Arc::new(tokio::sync::Semaphore::new(READYZ_MAX_CONCURRENT_PROBES)),
        ws_conn_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_ws_connections_total,
        )),
        ws_preauth_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_ws_connections_preauth,
        )),
        shutdown: options.shutdown,
        ws_auth_timeout: options.ws_auth_timeout,
        max_concurrent_turns_per_conn: options.max_concurrent_turns_per_conn,
        max_concurrent_ws_controls_per_conn: options.max_concurrent_ws_controls_per_conn,
        ws_outgoing_capacity: options.ws_outgoing_capacity,
        sse_output_capacity: options.sse_output_capacity,
        stream_send_timeout: options.stream_send_timeout,
        strict_session_create: options.strict_session_create,
        allowed_hosts: options.allowed_hosts,
        session_turns: Arc::new(SessionTurnHub::default()),
        active_ws_session_owners: Arc::new(Mutex::new(HashMap::new())),
        session_watch: Arc::new(Mutex::new(crate::change_notice::SessionWatchSet::new())),
        session_changes: session_change_sender(),
        ws_read_hook: options.ws_read_hook,
    }))
}

#[cfg(test)]
pub(crate) async fn serve_for_test(
    listener: TcpListener,
    agent: Arc<dyn GatewayAgent>,
    shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let store = Arc::new(StateStore::open_in_memory()?);
    let cron = Arc::new(CronScheduler::new(
        store.clone(),
        2,
        hermes_cron::MissedRunPolicy::RunOnce,
    )?);
    let delivery_ledger =
        DurableDeliveryLedger::for_home(agent.hermes_home().map(|home| home.root().to_path_buf()));
    let runtime = Arc::new(RuntimeState {
        agent,
        delivery_ledger,
        notifications: Arc::new(GatewayNotificationService::for_store(Arc::clone(&store))),
        store,
        cron,
        _coordinator: None,
        pairing: Arc::new(Mutex::new(PairingGate::new(b"serve-test-pairing")?)),
        bearer_token: None,
        webhook_secret: None,
        whatsapp_app_secret: None,
        whatsapp_verify_token: None,
        msgraph_client_state: None,
        matrix_webhook_token: None,
        mattermost_webhook_token: None,
        signal_webhook_token: None,
        google_chat_webhook_token: None,
        line_channel_secret: None,
        bluebubbles_webhook_token: None,
        ntfy_webhook_token: None,
        dingtalk_webhook_token: None,
        feishu_webhook_token: None,
        wecom_webhook_token: None,
        weixin_webhook_token: None,
        qq_webhook_token: None,
        sms_webhook_token: None,
        email_webhook_token: None,
        irc_webhook_token: None,
        simplex_webhook_token: None,
        home_assistant_webhook_token: None,
        redaction_secrets: Arc::new(SecretScope::in_memory()),
        approval_broker: None,
        telegram_health: None,
        gateway_platforms: Map::new(),
        configured_platforms: None,
        gateway_running: true,
        gateway_state: Some("running".to_owned()),
        web_dist_dir: None,
        platform_outbox: None,
        hermes_home: None,
        local_rooms: crate::rooms::LocalRooms::for_home(None),
        workspace_root: None,
        config: GatewayConfig::default(),
        controls: Arc::new(TurnControls::default()),
        runs: Arc::new(crate::api_server::RunRegistry::default()),
        turn_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_TURNS_GLOBAL)),
        read_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_READS_GLOBAL)),
        storage_permits: permit_pool(MAX_CONCURRENT_STORAGE_OPS_GLOBAL),
        ws_control_permits: permit_pool(MAX_CONCURRENT_WS_CONTROLS_GLOBAL),
        readyz_probes: permit_pool(READYZ_MAX_CONCURRENT_PROBES),
        ws_conn_permits: permit_pool(MAX_WS_CONNECTIONS_TOTAL),
        ws_preauth_permits: permit_pool(MAX_WS_CONNECTIONS_PREAUTH),
        shutdown: Some(shutdown.clone()),
        ws_auth_timeout: WS_AUTH_TIMEOUT,
        max_concurrent_turns_per_conn: MAX_CONCURRENT_TURNS_PER_CONN,
        max_concurrent_ws_controls_per_conn: MAX_CONCURRENT_WS_CONTROLS_PER_CONN,
        ws_outgoing_capacity: WS_OUTGOING_CHANNEL_CAPACITY,
        sse_output_capacity: SSE_OUTPUT_CHANNEL_CAPACITY,
        stream_send_timeout: STREAM_SEND_TIMEOUT,
        strict_session_create: false,
        allowed_hosts: Vec::new(),
        session_turns: Arc::new(SessionTurnHub::default()),
        active_ws_session_owners: Arc::new(Mutex::new(HashMap::new())),
        session_watch: Arc::new(Mutex::new(crate::change_notice::SessionWatchSet::new())),
        session_changes: session_change_sender(),
        ws_read_hook: None,
    });
    serve_runtime(listener, runtime, shutdown, None, None).await
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod approval_tests {
    use super::*;

    #[tokio::test]
    async fn respond_rejects_invalid_ids_but_accepts_valid_ids_and_current() {
        let overlong = "a".repeat(129);
        for invalid in ["", "call\r\nforged=true", overlong.as_str()] {
            let broker = GatewayApprovalBroker::new();
            let _pending = broker.register(invalid);
            assert!(!broker.respond(invalid, ApprovalChoice::ApproveOnce));
            assert_eq!(broker.pending_count(), 1, "invalid ID consumed a prompt");
        }

        let broker = GatewayApprovalBroker::new();
        let valid = broker.register("valid-approval");
        assert!(broker.respond("valid-approval", ApprovalChoice::ApproveOnce));
        assert_eq!(valid.await.unwrap(), ApprovalChoice::ApproveOnce);

        let current = broker.register("current-target");
        assert!(broker.respond("current", ApprovalChoice::Deny));
        assert_eq!(current.await.unwrap(), ApprovalChoice::Deny);
    }

    #[test]
    fn identical_call_ids_in_two_sessions_stay_isolated() {
        let broker = GatewayApprovalBroker::new();
        let mut first = broker.register_scoped("call_1", "session-a", true, true, "");
        let mut second = broker.register_scoped("call_1", "session-b", true, true, "");
        broker.associate_call_id("session-a", "call_1");
        broker.associate_call_id("session-b", "call_1");

        assert_eq!(broker.pending_count(), 2);
        // Unscoped legacy surfaces are ambiguous and must fail closed.
        assert!(!broker.respond("call_1", ApprovalChoice::ApproveOnce));
        assert!(!broker.respond_by_call_id("call_1", ApprovalChoice::ApproveOnce));
        assert_eq!(broker.pending_count(), 2);

        assert!(broker.respond_for_session("session-b", "call_1", ApprovalChoice::ApproveSession));
        assert_eq!(second.try_recv().unwrap(), ApprovalChoice::ApproveSession);
        assert!(
            first.try_recv().is_err(),
            "session-a was answered by mistake"
        );

        assert!(broker.respond_for_session("session-a", "call_1", ApprovalChoice::ApproveAlways));
        assert_eq!(first.try_recv().unwrap(), ApprovalChoice::ApproveAlways);
        assert_eq!(broker.pending_count(), 0);
    }

    #[test]
    fn session_scoped_denial_never_reaches_a_foreign_prompt() {
        let broker = GatewayApprovalBroker::new();
        let mut victim = broker.register_scoped("call_9", "victim", true, true, "");
        let mut attacker = broker.register_scoped("call_9", "attacker", true, true, "");

        assert!(broker.deny_for_session("attacker"));
        assert_eq!(attacker.try_recv().unwrap(), ApprovalChoice::Deny);
        assert!(victim.try_recv().is_err(), "foreign prompt was denied");
        assert_eq!(broker.pending_count_for_session("victim"), 1);
    }

    #[test]
    fn downgraded_permanent_choice_reports_the_effective_tier() {
        let broker = GatewayApprovalBroker::new();
        let _pending = broker.register_scoped("request-once", "shared", false, false, "");
        assert_eq!(
            broker.respond_for_session_settled(
                "shared",
                "request-once",
                ApprovalChoice::ApproveAlways
            ),
            Some(ApprovalChoice::ApproveOnce)
        );
    }

    #[test]
    fn settlement_summary_names_each_effective_tier() {
        assert_eq!(
            summarize_approval_choices(&[
                ApprovalChoice::ApproveAlways,
                ApprovalChoice::ApproveSession,
                ApprovalChoice::ApproveOnce,
            ]),
            "1 permanently, 1 for this session, 1 once"
        );
        assert_eq!(
            approval_choice_label(ApprovalChoice::ApproveSession),
            "approved for this session"
        );
        assert_eq!(summarize_approval_choices(&[]), "no decisions");
    }

    #[test]
    fn producer_context_adopts_the_claimed_wire_id_and_human_context_does_not() {
        let human = TurnApprovalContext {
            principal: "ws:human".to_owned(),
            turn_id: "human-wire-turn".to_owned(),
            display_kind: None,
        };
        assert_eq!(human.execution_context().wire_turn_id, None);

        for display_kind in ["process_complete", "async_delegation_complete"] {
            let producer = TurnApprovalContext {
                principal: "ws:background".to_owned(),
                turn_id: "background-wire-turn".to_owned(),
                display_kind: Some(display_kind.to_owned()),
            };
            let execution = producer.execution_context();
            assert_eq!(
                execution.wire_turn_id.as_deref(),
                Some("background-wire-turn")
            );
            assert_eq!(execution.display_kind.as_deref(), Some(display_kind));
        }
    }

    #[test]
    fn start_replay_retains_the_exact_background_turn_identity() {
        let hub = SessionTurnHub::default();
        let start = json!({
            "turn_id": "background-wire-turn",
            "text": "same summary",
            "display_kind": "async_delegation_complete"
        });
        hub.begin(
            "background-session",
            "background-wire-turn",
            WsTurnMode::PromptSubmit,
            start.clone(),
        );
        let replay = hub.subscribe("background-session").unwrap().unwrap();
        assert_eq!(replay.turn_id, "background-wire-turn");
        assert_eq!(replay.start_payload, start);
    }

    #[test]
    fn late_turn_binding_guard_never_clears_the_next_turn() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let session = SessionId("binding-owner".to_owned());
        let old_context = TurnApprovalContext {
            principal: "telegram:7".to_owned(),
            turn_id: "old-turn".to_owned(),
            display_kind: None,
        };
        let new_context = TurnApprovalContext {
            principal: "telegram:7".to_owned(),
            turn_id: "new-turn".to_owned(),
            display_kind: None,
        };
        let old_guard = bind_turn_approvals(Some(&broker), &session, Some(&old_context)).unwrap();
        let new_guard = bind_turn_approvals(Some(&broker), &session, Some(&new_context)).unwrap();

        // Dropping an abandoned worker's guard must not retire the turn that
        // already replaced it.
        drop(old_guard);
        assert_eq!(
            broker.turn_binding(session.as_str()),
            Some(ApprovalTurnBinding {
                principal: "telegram:7".to_owned(),
                turn_id: "new-turn".to_owned(),
            })
        );
        drop(new_guard);
        assert!(broker.turn_binding(session.as_str()).is_none());
    }

    #[tokio::test]
    async fn superseding_turn_binding_retires_the_old_prompt_and_rejects_both_capabilities() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let session = SessionId("prompt-owner".to_owned());
        let session_key = session.as_str().to_owned();
        broker.bind_turn(&session_key, "telegram:7", "old-turn");

        let old_broker = Arc::clone(&broker);
        let old_session = session.clone();
        let old_turn = tokio::spawn(async move {
            old_broker
                .park(
                    ApprovalRequest::new(
                        old_session,
                        "shell".to_owned(),
                        json!({"command": "true"}),
                        "old turn prompt".to_owned(),
                        hermes_security::approval::RiskLevel::High,
                    )
                    .with_request_id("old-question"),
                )
                .await
        });
        wait_until_pending(&broker, 1).await;

        // A newer turn becomes the session's current binding while the
        // abandoned worker is still parked on its old prompt.
        broker.bind_turn(&session_key, "telegram:7", "new-turn");

        // Superseded prompts are retired fail-closed: the abandoned worker
        // wakes immediately with Deny instead of waiting for the timeout.
        assert_eq!(old_turn.await.unwrap().unwrap(), ApprovalChoice::Deny);
        assert_eq!(broker.pending_count(), 0);

        // Neither the new capability nor the stale old capability may settle
        // the retired prompt.
        for capability in ["new-turn", "old-turn"] {
            assert_eq!(
                broker.respond_for_session_settled_bound(
                    &session_key,
                    "old-question",
                    ApprovalChoice::ApproveOnce,
                    "telegram:7",
                    capability,
                ),
                ApprovalResponse::NotFound,
                "{capability} settled a retired prompt"
            );
        }
        assert_eq!(broker.pending_count(), 0);

        // The current turn can still raise and settle its own prompt.
        let new_broker = Arc::clone(&broker);
        let new_session = session.clone();
        let new_turn = tokio::spawn(async move {
            new_broker
                .park(
                    ApprovalRequest::new(
                        new_session,
                        "shell".to_owned(),
                        json!({"command": "true"}),
                        "new turn prompt".to_owned(),
                        hermes_security::approval::RiskLevel::High,
                    )
                    .with_request_id("new-question"),
                )
                .await
        });
        wait_until_pending(&broker, 1).await;
        assert_eq!(
            broker.respond_for_session_settled_bound(
                &session_key,
                "new-question",
                ApprovalChoice::ApproveOnce,
                "telegram:7",
                "new-turn",
            ),
            ApprovalResponse::Settled(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            new_turn.await.unwrap().unwrap(),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(broker.pending_count(), 0);
    }

    // A one-shot deadline decides the value, not the timing: the timer always
    // fires, and only the denial it produces is asserted.
    #[tokio::test]
    async fn parked_approval_fails_closed_to_deny_when_no_answer_arrives() {
        let broker = GatewayApprovalBroker::with_timeout(Duration::from_millis(50));
        let session = SessionId("timeout-deny".to_owned());
        let choice = broker
            .park(ApprovalRequest::new(
                session.clone(),
                "write_file".to_owned(),
                json!({"path": "/tmp/edit.txt"}),
                "edit approval request".to_owned(),
                hermes_security::approval::RiskLevel::Medium,
            ))
            .await
            .unwrap();

        // An unanswered prompt denies at its deadline instead of waiting
        // forever or failing open.
        assert_eq!(choice, ApprovalChoice::Deny);
        assert_eq!(broker.pending_count(), 0);
        assert!(!broker.respond_for_session(
            session.as_str(),
            session.as_str(),
            ApprovalChoice::ApproveOnce
        ));
    }

    #[tokio::test]
    async fn parked_approval_denies_immediately_when_the_pending_map_is_saturated() {
        // A deadline far beyond the guard below: if saturation ever waited
        // for the prompt's own timeout, the guard fails the test instead.
        let broker = GatewayApprovalBroker::with_timeout(Duration::from_secs(600));
        let mut live = Vec::new();
        for index in 0..MAX_PENDING_APPROVALS {
            live.push(broker.register(format!("saturation-{index}")));
        }

        let choice = tokio::time::timeout(
            Duration::from_secs(5),
            broker.park(ApprovalRequest::new(
                SessionId("saturation-session".to_owned()),
                "write_file".to_owned(),
                json!({"path": "/tmp/edit.txt"}),
                "edit approval request".to_owned(),
                hermes_security::approval::RiskLevel::Medium,
            )),
        )
        .await
        .unwrap_or_else(|_| {
            panic!("parked approval waited for its deadline instead of denying at saturation")
        })
        .unwrap();

        assert_eq!(choice, ApprovalChoice::Deny);
        assert_eq!(broker.pending_count(), MAX_PENDING_APPROVALS);
        drop(live);
    }

    #[test]
    fn waiting_input_withdraws_only_optional_prompts_and_records_the_cause() {
        let broker = GatewayApprovalBroker::new();

        // A suggestion the person may type past, offered without any
        // standing choice (a job that can act beyond the chat): still
        // withdrawn, because withdrawal reads the optional marking, never the
        // "allow for this chat" choice.
        let mut once_only = broker.register_scoped_optional("jobs", "s1", false, false, "viewer");
        // A required approval (a job that acts outward) stays open.
        let mut outward = broker.register_scoped("outward", "s1", false, false, "viewer");
        // A plain command approval is required and stays open too.
        let mut command = broker.register_scoped("command", "s1", true, true, "viewer");
        // Another session's suggestion is untouched.
        let mut other = broker.register_scoped_optional("other", "s2", true, true, "viewer");
        assert_eq!(broker.pending_count(), 4);

        let withdrawn = broker.withdraw_optional_for_session("s1", INPUT_CAME_FIRST);
        assert_eq!(withdrawn.len(), 1);
        assert_eq!(withdrawn[0].session_id, "s1");
        assert_eq!(withdrawn[0].approval_id, "jobs");
        assert_eq!(withdrawn[0].cause, INPUT_CAME_FIRST);
        assert_eq!(broker.pending_count(), 3);

        // The withdrawn waiter settles fail-closed - a withdrawal never
        // approves - while every required prompt still waits.
        assert!(matches!(once_only.try_recv(), Ok(ApprovalChoice::Deny)));
        assert!(outward.try_recv().is_err());
        assert!(command.try_recv().is_err());
        assert!(other.try_recv().is_err());

        // The card nobody answered is remembered by its cause, never as a
        // refusal the person gave.
        assert_eq!(
            broker.withdrawn_suggestions("s1"),
            vec![WithdrawnSuggestion {
                session_id: "s1".to_owned(),
                approval_id: "jobs".to_owned(),
                cause: INPUT_CAME_FIRST.to_owned(),
            }]
        );
    }

    #[test]
    fn withdrawing_optional_prompts_is_idempotent_and_keeps_each_cause() {
        let broker = GatewayApprovalBroker::new();
        let mut card = broker.register_scoped_optional("card", "chat", true, true, "viewer");

        let typed_over =
            broker.withdraw_optional_for_session("chat", hermes_security::DISMISSED_BY_INPUT);
        assert_eq!(typed_over.len(), 1);
        assert_eq!(
            broker
                .withdraw_optional_for_session("chat", INPUT_CAME_FIRST)
                .len(),
            0
        );
        assert!(matches!(card.try_recv(), Ok(ApprovalChoice::Deny)));

        // The one withdrawal keeps the cause it was made with.
        let records = broker.withdrawn_suggestions("chat");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].cause, hermes_security::DISMISSED_BY_INPUT);
    }

    #[tokio::test]
    async fn parked_optional_routine_offer_sets_the_optional_flag() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let session = SessionId("parked-optional".to_owned());
        let parked = Arc::clone(&broker);
        let task = tokio::spawn(async move {
            parked
                .park(
                    ApprovalRequest::new(
                        session,
                        "cronjob".to_owned(),
                        json!({"action": "create"}),
                        "routine offer".to_owned(),
                        hermes_security::approval::RiskLevel::Medium,
                    )
                    .with_request_id("offer-1")
                    .with_optional(true),
                )
                .await
        });
        wait_until_pending(&broker, 1).await;
        let summaries = broker.pending_summary(|_| true);
        assert_eq!(summaries[0]["optional"], json!(true), "{summaries:?}");
        assert!(broker.respond_for_session("parked-optional", "offer-1", ApprovalChoice::Deny));
        assert_eq!(task.await.unwrap().unwrap(), ApprovalChoice::Deny);
    }

    #[test]
    fn pending_summary_marks_suggestions_optional_for_every_surface() {
        let broker = GatewayApprovalBroker::new();
        let _required = broker.register_scoped("command", "s1", true, true, "viewer");
        let _suggestion = broker.register_scoped_optional("jobs", "s1", false, false, "viewer");

        let summaries = broker.pending_summary(|_| true);
        let by_id = |approval_id: &str| {
            summaries
                .iter()
                .find(|summary| summary["approval_id"] == json!(approval_id))
                .unwrap_or_else(|| panic!("missing summary for {approval_id}"))
        };
        // A required prompt carries no optional key; a suggestion carries
        // exactly one optional flag, whatever choices it offered.
        assert_eq!(by_id("command").get("optional"), None);
        assert_eq!(by_id("jobs").get("optional"), Some(&json!(true)));
    }

    async fn wait_until_pending(broker: &GatewayApprovalBroker, expected: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while broker.pending_count() < expected {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod turn_control_tests {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

    use super::*;

    #[derive(Default)]
    struct StopAwareAgent {
        missing: bool,
        stops: AtomicUsize,
        root_was_active_during_lineage_stop: AtomicBool,
        cancel: Mutex<Option<watch::Receiver<bool>>>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for StopAwareAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
            })
        }

        fn stop_session(&self, session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            if self.missing {
                return Err(HermesError::NotFound(format!("session {session_id}")));
            }
            let root_was_active = self
                .cancel
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|cancel| *cancel.borrow());
            self.root_was_active_during_lineage_stop
                .store(root_was_active, Ordering::SeqCst);
            self.stops.fetch_add(1, Ordering::SeqCst);
            Ok(1)
        }
    }

    #[test]
    fn live_root_cancellation_precedes_lineage_stop() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("ordered-stop".to_owned());
        let (cancel, active) = controls.begin(session_id.clone()).unwrap();
        let agent = Arc::new(StopAwareAgent::default());
        *agent.cancel.lock().unwrap() = Some(cancel.clone());
        let backend: Arc<dyn GatewayAgent> = agent.clone();

        assert!(cancel_session(&backend, &controls, &session_id).unwrap());
        assert!(
            agent
                .root_was_active_during_lineage_stop
                .load(Ordering::SeqCst)
        );
        assert_eq!(agent.stops.load(Ordering::SeqCst), 1);
        assert!(*cancel.borrow());
        drop(active);
    }

    #[test]
    fn cancelling_a_missing_session_preserves_the_legacy_no_op_result() {
        let controls = Arc::new(TurnControls::default());
        let agent = Arc::new(StopAwareAgent {
            missing: true,
            ..StopAwareAgent::default()
        });
        let backend: Arc<dyn GatewayAgent> = agent;
        assert!(
            !cancel_session(&backend, &controls, &SessionId("not-created".to_owned()),).unwrap()
        );
    }

    #[test]
    fn returned_turn_rejects_steer_and_stop_but_stop_still_reaches_children() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("returned-parent".to_owned());
        let (cancel, active) = controls.begin(session_id.clone()).unwrap();
        let delivered_steer = AtomicBool::new(false);
        assert!(active.mark_returned());
        assert!(
            !controls
                .steer_running(&session_id, None, || {
                    delivered_steer.store(true, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap()
        );
        assert!(!delivered_steer.load(Ordering::SeqCst));

        let agent = Arc::new(StopAwareAgent::default());
        *agent.cancel.lock().unwrap() = Some(cancel.clone());
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        assert!(!cancel_session(&backend, &controls, &session_id).unwrap());
        assert!(!*cancel.borrow());
        assert_eq!(agent.stops.load(Ordering::SeqCst), 1);
        assert!(
            !agent
                .root_was_active_during_lineage_stop
                .load(Ordering::SeqCst)
        );
        drop(active);
    }

    #[test]
    fn returned_input_cancel_reports_finished_without_arming_a_tombstone() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("returned-input".to_owned());
        let Ok(InputAdmission::Admitted((cancel, active))) =
            controls.begin_input(session_id.clone(), 7, "input-a".to_owned())
        else {
            panic!("input must be admitted");
        };
        let generation = active.generation();
        assert!(active.mark_returned());

        assert!(matches!(
            controls.cancel_input_or_tombstone(&session_id, 7, "input-a"),
            Ok(InputCancelOutcome::Returned(returned)) if returned == generation
        ));
        assert!(!*cancel.borrow());
        assert_eq!(
            controls.cancel_tombstones.lock().unwrap().principal_count(),
            0
        );
        let receipt = cancelled_input_receipt(
            &session_id,
            "input-a",
            &InputCancelOutcome::Returned(generation),
        );
        assert_eq!(receipt["cancelled"], false);
        assert_eq!(receipt["outcome"], "finished");
        assert_eq!(
            receipt["cancelled_input_ids"].as_array().map(Vec::len),
            Some(0)
        );
        drop(active);
    }

    #[test]
    fn failed_or_cancelled_turn_without_a_live_slot_cannot_take_queued_steer() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("terminal-turn".to_owned());
        let (_cancel, active) = controls.begin(session_id.clone()).unwrap();
        drop(active);

        let delivered = AtomicBool::new(false);
        assert!(
            !controls
                .steer_running(&session_id, None, || {
                    delivered.store(true, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap()
        );
        assert!(!delivered.load(Ordering::SeqCst));
        assert!(!controls.cancel(&session_id));
    }

    #[test]
    fn stale_active_turn_drop_preserves_the_newer_generation() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("shared-session".to_owned());
        let (_first_cancel, first) = controls.begin(session_id.clone()).unwrap();

        controls.active.lock().unwrap().remove(&session_id);
        let (_second_cancel, second) = controls.begin(session_id.clone()).unwrap();
        let newer_generation = second.generation;
        assert_ne!(first.generation, newer_generation);

        drop(first);
        assert!(
            controls
                .active
                .lock()
                .unwrap()
                .get(&session_id)
                .is_some_and(|slot| slot.generation == newer_generation)
        );
        assert!(controls.cancel(&session_id));

        drop(second);
        assert!(!controls.active.lock().unwrap().contains_key(&session_id));
    }

    #[tokio::test]
    async fn cancelled_turn_is_released_without_a_user_visible_failure_status() {
        struct CancelledAgent;

        #[async_trait]
        impl GatewayAgent for CancelledAgent {
            async fn execute_turn(
                &self,
                _session_id: &SessionId,
                _prompt: &str,
                _events: Option<EventSender>,
                _cancel: watch::Receiver<bool>,
            ) -> HermesResult<TurnOutput> {
                Err(HermesError::Cancelled(
                    "turn stopped by control command".to_owned(),
                ))
            }
        }

        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("cancelled-turn".to_owned());
        let (events, mut received) = mpsc::channel(8);
        let result = run_controlled_turn(
            Arc::new(CancelledAgent),
            Arc::clone(&controls),
            session_id.clone(),
            "hello".to_owned(),
            Some(events),
        )
        .await;
        assert!(matches!(result, Err(HermesError::Cancelled(_))));
        assert!(!controls.cancel(&session_id));
        assert!(
            !controls
                .steer_running(&session_id, None, || {
                    panic!("cancelled turn accepted steering");
                })
                .unwrap()
        );

        let mut started = false;
        while let Ok(event) = received.try_recv() {
            match event {
                AgentEvent::TurnStarted { .. } => started = true,
                AgentEvent::Status { message, .. } => {
                    panic!("cancelled turn leaked a status notice: {message}")
                }
                _ => {}
            }
        }
        assert!(started, "the turn-start event must still be emitted");
    }

    #[tokio::test]
    async fn successful_return_rejects_stop_and_steer_before_final_events_finish() {
        struct SuccessfulAgent;

        #[async_trait]
        impl GatewayAgent for SuccessfulAgent {
            async fn execute_turn(
                &self,
                _session_id: &SessionId,
                _prompt: &str,
                _events: Option<EventSender>,
                _cancel: watch::Receiver<bool>,
            ) -> HermesResult<TurnOutput> {
                Ok(TurnOutput {
                    content: "done".to_owned(),
                    usage: TokenUsage::default(),
                })
            }
        }

        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("returned-before-events".to_owned());
        // TurnStarted fills this channel. The first final event then parks the task after the
        // execution result is stored and marked Returned, exposing the settlement window.
        let (events, received) = mpsc::channel(1);
        let task = tokio::spawn(run_controlled_turn(
            Arc::new(SuccessfulAgent),
            Arc::clone(&controls),
            session_id.clone(),
            "hello".to_owned(),
            Some(events),
        ));

        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if controls.has_active_turn(&session_id)
                    && !controls.ws_control_status(&session_id).0
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(controls.has_active_turn(&session_id));
        assert!(!controls.ws_control_status(&session_id).0);
        assert!(!controls.cancel(&session_id));
        assert!(
            !controls
                .steer_running(&session_id, None, || {
                    panic!("returned turn accepted steering");
                })
                .unwrap()
        );

        drop(received);
        assert_eq!(task.await.unwrap().unwrap().content, "done");
    }

    #[tokio::test]
    async fn production_turn_dispatch_defers_through_registered_detached_hygiene() {
        struct DispatchProbeAgent {
            gate: Arc<crate::compression_lock::CompressionHoldGate>,
            route: hermes_agent::DeferredRoute,
            marker_holder: std::sync::Mutex<Option<String>>,
            marker_active: std::sync::Mutex<bool>,
        }

        #[async_trait]
        impl GatewayAgent for DispatchProbeAgent {
            async fn execute_turn(
                &self,
                session_id: &SessionId,
                _prompt: &str,
                _events: Option<EventSender>,
                _cancel: watch::Receiver<bool>,
            ) -> HermesResult<TurnOutput> {
                // While the turn runs, the dispatch holds the hygiene guard
                // it published, so the registered path must hand a concurrent
                // fitting turn the live holder's deferred marker.
                let marker = self
                    .gate
                    .defer_in_place_turn(session_id.as_str(), &self.route)
                    .await;
                *self.marker_holder.lock().unwrap() =
                    marker.as_ref().map(|marker| marker.holder().to_owned());
                *self.marker_active.lock().unwrap() = marker
                    .as_ref()
                    .is_some_and(hermes_agent::DeferredCompression::is_active);
                Ok(TurnOutput {
                    content: "done".to_owned(),
                    usage: TokenUsage::default(),
                })
            }
        }

        // Production construction: the served registry's compression hold
        // gate over a real state store.
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let controls = Arc::new(TurnControls::with_store_compression_hold(Arc::clone(
            &store,
        )));
        let gate = controls
            .compression_hold_gate()
            .expect("the served registry arms the compression hold gate");
        let session_id = SessionId("live-fenced-hygiene".to_owned());
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
                id: session_id.clone(),
                title: "live fenced hygiene".to_owned(),
                platform: "gateway".to_owned(),
                provider: "mock".to_owned(),
                model: "hermes".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            })
            .unwrap();
        let route = hermes_agent::DeferredRoute::new(String::new(), None, "hermes");

        // A live in-process compression attempt: the durable lease the engine
        // claims, attested to the process-wide coordinator a watermark-fenced
        // compressor reaches.
        let holder = "engine-test-live-fenced";
        assert!(
            store
                .try_acquire_compression_lock(&session_id, holder, 600)
                .unwrap()
        );
        let coordinator = crate::compression_lock::global_compression_coordinator();
        let bound = coordinator
            .lease_bound(Duration::from_secs(600))
            .expect("a lease bound fits the clock range");
        coordinator.attest_in_place_fenced(holder, bound);

        // Before a turn dispatches, no hygiene hook is registered for it.
        assert!(
            gate.defer_in_place_turn(session_id.as_str(), &route)
                .await
                .is_none()
        );

        let probe = Arc::new(DispatchProbeAgent {
            gate: Arc::clone(&gate),
            route: route.clone(),
            marker_holder: std::sync::Mutex::new(None),
            marker_active: std::sync::Mutex::new(false),
        });
        // The ordinary hold would wait the full turn-hold budget behind the
        // live lease; the registered hygiene path admits the turn at once.
        let output = tokio::time::timeout(
            Duration::from_secs(5),
            run_controlled_turn(
                Arc::clone(&probe) as Arc<dyn GatewayAgent>,
                Arc::clone(&controls),
                session_id.clone(),
                "hello".to_owned(),
                None,
            ),
        )
        .await
        .expect("the fitting turn is admitted without the ordinary hold")
        .expect("the fitting turn runs beside its fenced holder");
        assert_eq!(output.content, "done");

        // The dispatch published the holder's hygiene hook and the
        // registered path returned its deferred marker while the turn ran.
        assert_eq!(probe.marker_holder.lock().unwrap().as_deref(), Some(holder));
        assert!(*probe.marker_active.lock().unwrap());

        // The published hook leaves with the turn, and the attestation leaves
        // with the attempt, so a later fitting turn waits again.
        assert!(
            gate.defer_in_place_turn(session_id.as_str(), &route)
                .await
                .is_none()
        );
        coordinator.withdraw(holder);
        assert!(store.release_compression_lock(&session_id, holder).unwrap());
    }

    /// A scripted provider that reports the canonical preset id, exactly like
    /// a production provider built through the router, while keeping the
    /// mock's request recording for send-path assertions.
    struct CanonicalNamedProvider {
        canonical: String,
        inner: hermes_providers::MockProvider,
    }

    #[async_trait]
    impl hermes_providers::LlmProvider for CanonicalNamedProvider {
        fn name(&self) -> &str {
            &self.canonical
        }

        async fn complete(
            &self,
            request: &hermes_providers::ChatRequest,
            stream_tx: Option<hermes_providers::ChunkSender>,
        ) -> HermesResult<hermes_providers::ChatResponse> {
            self.inner.complete(request, stream_tx).await
        }
    }

    #[tokio::test]
    async fn production_turn_alias_provider_admission_route_matches_send_route() {
        // A mixed-case, padded provider preset alias: production builds its
        // provider from the canonical preset id ("alibaba") while the raw
        // config keeps the accepted alias spelling. The engine's final send
        // builds its route from the live provider's name, so the admission
        // route must canonicalize the configured provider the same way or
        // the detached marker never matches and the send gate suppresses
        // every turn dispatched beside the live fenced compression.
        let alias = " Qwen ";
        let canonical = hermes_providers::canonical_provider_name(alias);
        assert_eq!(canonical, "alibaba");
        assert_ne!(alias, canonical);

        // Production construction: the served registry's compression hold
        // gate over the same real state store the agent persists through.
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let controls = Arc::new(TurnControls::with_store_compression_hold(Arc::clone(
            &store,
        )));
        let gate = controls
            .compression_hold_gate()
            .expect("the served registry arms the compression hold gate");

        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let config = HermesConfig {
            provider: alias.to_owned(),
            model: "qwen-plus".to_owned(),
            ..Default::default()
        };
        let provider = Arc::new(CanonicalNamedProvider {
            canonical: canonical.clone(),
            inner: hermes_providers::MockProvider::new(vec![hermes_providers::ChatResponse {
                message: Message::assistant(
                    "alias route admitted beside the live fence".to_owned(),
                    None,
                    Vec::new(),
                ),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: "qwen-plus".to_owned(),
            }]),
        });
        let agent = Arc::new(
            AIAgent::new_scripted_with_provider(
                hermes_agent::AgentConfig {
                    config,
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                provider.clone(),
            )
            .unwrap(),
        );

        let session_id = SessionId("alias-route-live-fenced".to_owned());
        agent.ensure_session(&session_id, "gateway").unwrap();

        // A live in-process compression attempt: the durable lease the engine
        // claims, attested to the process-wide coordinator a watermark-fenced
        // compressor reaches.
        let holder = "engine-test-live-fenced-alias";
        assert!(
            store
                .try_acquire_compression_lock(&session_id, holder, 600)
                .unwrap()
        );
        let coordinator = crate::compression_lock::global_compression_coordinator();
        let bound = coordinator
            .lease_bound(Duration::from_secs(600))
            .expect("a lease bound fits the clock range");
        coordinator.attest_in_place_fenced(holder, bound);

        // Before a turn dispatches, no hygiene hook is registered for it.
        let canonical_route =
            hermes_agent::DeferredRoute::new(canonical, None, agent.current_model());
        assert!(
            gate.defer_in_place_turn(session_id.as_str(), &canonical_route)
                .await
                .is_none()
        );

        // The provider reports the canonical preset id, exactly like a
        // production provider built through the router, so a nonempty answer
        // with a recorded provider request proves the admission handed this
        // turn a marker whose route matches the send route: with the raw
        // alias in the admission route the send would be deferred, the turn
        // would return empty output, and the provider would record nothing.
        let output = tokio::time::timeout(
            Duration::from_secs(5),
            run_controlled_turn(
                agent,
                Arc::clone(&controls),
                session_id.clone(),
                "hello".to_owned(),
                None,
            ),
        )
        .await
        .expect("the fitting turn is admitted without the ordinary hold")
        .expect("the fitting turn runs beside its fenced holder");
        assert_ne!(output.content, "");
        assert!(output.content.contains("alias route admitted"));

        // The provider genuinely received the send while the attempt was
        // still the live holder of this session's compression lock.
        let recorded = provider.inner.recorded_requests();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].model, "qwen-plus");
        assert_eq!(
            store
                .compression_lock_holder(&session_id)
                .unwrap()
                .as_deref(),
            Some(holder)
        );

        // The attestation leaves with the attempt, so a later fitting turn
        // waits again.
        coordinator.withdraw(holder);
        assert!(store.release_compression_lock(&session_id, holder).unwrap());
    }

    #[test]
    fn pre_admission_input_cancel_tombstones_then_consumes_on_submit() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("tombstone-submit".to_owned());

        assert!(matches!(
            controls.cancel_input_or_tombstone(&session, 7, "input-a"),
            Ok(InputCancelOutcome::PreAdmission)
        ));
        assert!(matches!(
            controls.begin_input(session.clone(), 7, "input-a".to_owned()),
            Ok(InputAdmission::PreCancelled)
        ));

        let Ok(InputAdmission::Admitted((cancel, active))) =
            controls.begin_input(session, 7, "input-a".to_owned())
        else {
            panic!("consumed tombstone must admit the next submit");
        };
        assert!(!*cancel.borrow());
        drop(active);
    }

    #[test]
    fn input_cancel_tombstones_are_scoped_to_the_calling_principal() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("cross-principal".to_owned());

        assert!(matches!(
            controls.cancel_input_or_tombstone(&session, 2, "shared-input"),
            Ok(InputCancelOutcome::PreAdmission)
        ));
        let Ok(InputAdmission::Admitted((cancel, active))) =
            controls.begin_input(session.clone(), 1, "shared-input".to_owned())
        else {
            panic!("another principal's tombstone must not block admission");
        };
        assert!(!*cancel.borrow());

        assert!(matches!(
            controls.cancel_input_or_tombstone(&session, 3, "shared-input"),
            Ok(InputCancelOutcome::PreAdmission)
        ));
        assert!(!*cancel.borrow());
        drop(active);
    }

    #[test]
    fn input_cancel_targets_only_the_matching_active_turn() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("in-flight-input".to_owned());
        let Ok(InputAdmission::Admitted((cancel, active))) =
            controls.begin_input(session.clone(), 1, "target".to_owned())
        else {
            panic!("fresh input must be admitted");
        };
        let generation = active.generation;

        assert!(matches!(
            controls.cancel_input_or_tombstone(&session, 1, "other"),
            Ok(InputCancelOutcome::PreAdmission)
        ));
        assert!(!*cancel.borrow());
        assert!(matches!(
            controls.cancel_input_or_tombstone(&session, 2, "target"),
            Ok(InputCancelOutcome::PreAdmission)
        ));
        assert!(!*cancel.borrow());

        match controls.cancel_input_or_tombstone(&session, 1, "target") {
            Ok(InputCancelOutcome::InFlight(cancelled)) => assert_eq!(cancelled, generation),
            _ => panic!("matching input must cancel the active turn"),
        }
        assert!(*cancel.borrow());
        drop(active);
    }

    #[test]
    fn stale_generation_never_cancels_a_newer_input_turn() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("stale-generation".to_owned());
        let Ok(InputAdmission::Admitted((_old_cancel, old_active))) =
            controls.begin_input(session.clone(), 1, "old".to_owned())
        else {
            panic!("fresh input must be admitted");
        };
        let stale_generation = old_active.generation;
        drop(old_active);

        let Ok(InputAdmission::Admitted((new_cancel, new_active))) =
            controls.begin_input(session.clone(), 1, "new".to_owned())
        else {
            panic!("fresh input must be admitted after the previous turn ended");
        };
        assert!(!*new_cancel.borrow());
        assert!(!controls.cancel_generation(&session, stale_generation));
        assert!(!*new_cancel.borrow());
        assert!(controls.cancel_generation(&session, new_active.generation));
        assert!(*new_cancel.borrow());
        drop(new_active);
    }

    #[test]
    fn cancel_tombstones_are_bounded_and_evict_oldest_first() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("bounded-tombstones".to_owned());
        let total = MAX_CANCEL_TOMBSTONES_PER_PRINCIPAL + 16;
        for index in 0..total {
            let input_id = format!("input-{index}");
            controls
                .cancel_input_or_tombstone(&session, 1, &input_id)
                .unwrap();
        }

        let tombstones = controls.cancel_tombstones.lock().unwrap();
        assert_eq!(tombstones.len(1), MAX_CANCEL_TOMBSTONES_PER_PRINCIPAL);
        assert_eq!(tombstones.principal_count(), 1);
        assert!(!tombstones.contains(1, "input-0"));
        assert!(tombstones.contains(1, &format!("input-{}", total - 1)));
    }

    #[test]
    fn tombstone_flood_from_one_principal_never_starves_another() {
        let controls = Arc::new(TurnControls::default());
        let session_a = SessionId("victim-connection".to_owned());
        let session_b = SessionId("flooding-connection".to_owned());

        assert!(matches!(
            controls.cancel_input_or_tombstone(&session_a, 1, "victim-input"),
            Ok(InputCancelOutcome::PreAdmission)
        ));
        for index in 0..=255 {
            let input_id = format!("flood-{index}");
            controls
                .cancel_input_or_tombstone(&session_b, 2, &input_id)
                .unwrap();
        }

        {
            let tombstones = controls.cancel_tombstones.lock().unwrap();
            assert_eq!(
                tombstones.len(2),
                MAX_CANCEL_TOMBSTONES_PER_PRINCIPAL,
                "the flooding principal's queue must stay capped"
            );
            assert!(tombstones.contains(1, "victim-input"));
        }
        assert!(matches!(
            controls.begin_input(session_a, 1, "victim-input".to_owned()),
            Ok(InputAdmission::PreCancelled)
        ));
    }

    #[test]
    fn tombstone_principal_capacity_fails_closed_and_teardown_frees_slots() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("principal-capacity".to_owned());
        let saturating_principal = MAX_CANCEL_TOMBSTONE_PRINCIPALS as u64;
        for principal in 1..=saturating_principal {
            controls
                .cancel_input_or_tombstone(&session, principal, "shared-input")
                .unwrap();
        }

        let newcomer = saturating_principal + 1;
        let refused = controls
            .cancel_input_or_tombstone(&session, newcomer, "shared-input")
            .unwrap_err();
        assert!(matches!(refused, HermesError::Security(_)));
        {
            let tombstones = controls.cancel_tombstones.lock().unwrap();
            assert_eq!(
                tombstones.principal_count(),
                MAX_CANCEL_TOMBSTONE_PRINCIPALS
            );
            assert!(tombstones.contains(1, "shared-input"));
            assert!(!tombstones.contains(newcomer, "shared-input"));
        }

        controls.clear_principal_tombstones(1);
        controls
            .cancel_input_or_tombstone(&session, newcomer, "shared-input")
            .unwrap();
        let tombstones = controls.cancel_tombstones.lock().unwrap();
        assert_eq!(
            tombstones.principal_count(),
            MAX_CANCEL_TOMBSTONE_PRINCIPALS
        );
        assert!(tombstones.contains(newcomer, "shared-input"));
    }

    #[test]
    fn begin_shutdown_cancels_active_turns_rejects_new_and_handles_poison() {
        let empty = Arc::new(TurnControls::default());
        empty.begin_shutdown();
        assert!(matches!(
            empty.begin(SessionId("after-empty".to_owned())),
            Err(HermesError::Cancelled(_))
        ));

        let controls = Arc::new(TurnControls::default());
        let (rx_a, _active_a) = controls.begin(SessionId("sess-a".to_owned())).unwrap();
        let (rx_b, _active_b) = controls.begin(SessionId("sess-b".to_owned())).unwrap();
        let (rx_dropped, _active_c) = controls.begin(SessionId("sess-c".to_owned())).unwrap();
        drop(rx_dropped);

        assert!(!*rx_a.borrow());
        assert!(!*rx_b.borrow());
        controls.begin_shutdown();
        assert!(*rx_a.borrow());
        assert!(*rx_b.borrow());
        assert!(matches!(
            controls.begin(SessionId("sess-late".to_owned())),
            Err(HermesError::Cancelled(_))
        ));

        // Poisoning the mutex must not cause begin_shutdown to panic.
        let poisoned = Arc::new(TurnControls::default());
        let (rx_p, _active_p) = poisoned.begin(SessionId("sess-p".to_owned())).unwrap();
        let poison_ref = Arc::clone(&poisoned);
        let _ = std::thread::spawn(move || {
            let _guard = poison_ref.active.lock().unwrap();
            panic!("intentional poison");
        })
        .join();
        poisoned.begin_shutdown();
        assert!(*rx_p.borrow());

        // shutdown_requested reflects both explicit true and dropped sender after spurious false.
        let (tx, rx) = watch::channel(false);
        let opt = Some(rx);
        assert!(!shutdown_requested(opt.as_ref()));
        let _ = tx.send(false);
        assert!(!shutdown_requested(opt.as_ref()));
        drop(tx);
        assert!(shutdown_requested(opt.as_ref()));
    }

    #[tokio::test]
    async fn readyz_probe_offloads_blocking_work_and_handles_error_panic_and_timeout() {
        let permits = Arc::new(tokio::sync::Semaphore::new(READYZ_MAX_CONCURRENT_PROBES));
        let worker_thread = std::thread::current().id();
        assert!(
            probe_ready_blocking(&permits, Duration::from_secs(1), move || {
                assert_ne!(std::thread::current().id(), worker_thread);
                Ok(())
            })
            .await
        );

        assert!(
            !probe_ready_blocking(&permits, Duration::from_secs(1), || {
                Err(HermesError::Storage("busy".to_owned()))
            })
            .await
        );

        assert!(
            !probe_ready_blocking(&permits, Duration::from_secs(1), || {
                panic!("simulated readiness probe panic");
            })
            .await
        );

        // When all probe permits are held, excess probes fail closed immediately
        // without spawning additional blocking tasks.
        let single = Arc::new(tokio::sync::Semaphore::new(1));
        let held = Arc::clone(&single).try_acquire_owned().unwrap();
        let sat_start = tokio::time::Instant::now();
        assert!(!probe_ready_blocking(&single, Duration::from_secs(5), || Ok(())).await);
        assert!(sat_start.elapsed() < Duration::from_millis(500));
        drop(held);
        assert!(probe_ready_blocking(&single, Duration::from_secs(1), || Ok(())).await);

        // On the default current_thread runtime, a blocking closure inside
        // the probe must NOT stall the timeout timer, and the permit stays
        // held until the blocking closure actually returns. The closure
        // parks on a std channel until the test has verified the timed-out
        // probe and the still-held permit, then the test releases the
        // closure and awaits the permit coming back with no wall-clock
        // sleep race.
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let started = tokio::time::Instant::now();
        assert!(
            !probe_ready_blocking(&single, Duration::from_millis(40), move || {
                let _ = release_rx.recv();
                Ok(())
            })
            .await
        );
        assert!(started.elapsed() < Duration::from_millis(250));
        assert_eq!(single.available_permits(), 0);
        drop(release_tx);
        let permit =
            tokio::time::timeout(Duration::from_secs(2), Arc::clone(&single).acquire_owned())
                .await
                .unwrap_or_else(|_| panic!("probe permit was not returned after closure release"))
                .unwrap();
        drop(permit);
        assert_eq!(single.available_permits(), 1);
    }

    #[tokio::test]
    async fn bounded_stream_forwarders_cancel_on_backpressure_and_exit_on_shutdown() {
        // 1. WS forwarder cancels its turn and exits when outgoing stays full past timeout.
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("ws-stalled".to_owned());
        let (cancel_rx, active) = controls.begin(session.clone()).unwrap();
        let (events_tx, events_rx) = mpsc::channel(4);
        let (outgoing_tx, _outgoing_rx) = mpsc::channel(1);
        outgoing_tx
            .send(WsMessage::Text("fill".into()))
            .await
            .unwrap();
        let forwarder = spawn_ws_event_forwarder_inner(
            events_rx,
            &outgoing_tx,
            session.clone(),
            None,
            None,
            Duration::from_millis(40),
            Some((Arc::clone(&controls), session, active.generation)),
            WsRedactionScopes {
                gateway: None,
                profile: None,
            },
        );
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "blocked ".repeat(32),
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_millis(500), forwarder)
            .await
            .unwrap()
            .unwrap();
        assert!(*cancel_rx.borrow());
        drop(active);

        // 2. WS forwarder wakes immediately on shutdown even with a long send timeout.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (events_tx, events_rx) = mpsc::channel(4);
        let (outgoing_tx, _outgoing_rx) = mpsc::channel(1);
        outgoing_tx
            .send(WsMessage::Text("fill".into()))
            .await
            .unwrap();
        let forwarder = spawn_ws_event_forwarder_inner(
            events_rx,
            &outgoing_tx,
            SessionId("ws-shutdown".to_owned()),
            None,
            Some(shutdown_rx),
            Duration::from_secs(30),
            None,
            WsRedactionScopes {
                gateway: None,
                profile: None,
            },
        );
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "waiting".to_owned(),
            })
            .await
            .unwrap();
        tokio::task::yield_now().await;
        let _ = shutdown_tx.send(true);
        tokio::time::timeout(Duration::from_millis(500), forwarder)
            .await
            .unwrap()
            .unwrap();

        // 3. SSE forwarder cancels its turn and exits when output stays full past timeout.
        let sse_session = SessionId("sse-stalled".to_owned());
        let (sse_cancel_rx, sse_active) = controls.begin(sse_session.clone()).unwrap();
        let (events_tx, events_rx) = mpsc::channel(4);
        let (_result_tx, result_rx) = oneshot::channel();
        let (output_tx, _output_rx) = mpsc::channel(1);
        output_tx.send("fill".to_owned()).await.unwrap();
        let sse_forwarder = tokio::spawn(forward_openai_events(
            events_rx,
            result_rx,
            output_tx,
            "chatcmpl-1".to_owned(),
            "hermes".to_owned(),
            None,
            Duration::from_millis(40),
            Some((Arc::clone(&controls), sse_session, sse_active.generation)),
            Arc::new(SecretScope::in_memory()),
            None,
        ));
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "blocked ".repeat(32),
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_millis(500), sse_forwarder)
            .await
            .unwrap()
            .unwrap();
        assert!(*sse_cancel_rx.borrow());
        drop(sse_active);
    }

    #[tokio::test]
    async fn subagent_updates_carry_their_delegation_id_over_native_ws_events() {
        let (events_tx, events_rx) = mpsc::channel(4);
        let (outgoing_tx, mut outgoing_rx) = mpsc::channel(8);
        let forwarder = spawn_ws_event_forwarder_inner(
            events_rx,
            &outgoing_tx,
            SessionId("ws-subagent-identity".to_owned()),
            None,
            None,
            Duration::from_secs(2),
            None,
            WsRedactionScopes {
                gateway: None,
                profile: None,
            },
        );
        events_tx
            .send(AgentEvent::SubagentUpdated {
                child_id: SessionId("child-1".to_owned()),
                label: "verifier".to_owned(),
                state: "running".to_owned(),
                delegation_id: Some("delegation-7".to_owned()),
            })
            .await
            .unwrap();
        events_tx
            .send(AgentEvent::SubagentUpdated {
                child_id: SessionId("child-2".to_owned()),
                label: "researcher".to_owned(),
                state: "failed".to_owned(),
                delegation_id: None,
            })
            .await
            .unwrap();
        drop(events_tx);
        tokio::time::timeout(Duration::from_secs(2), forwarder)
            .await
            .unwrap()
            .unwrap();

        let mut frames = Vec::new();
        while let Ok(message) = outgoing_rx.try_recv() {
            let WsMessage::Text(text) = message else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<Value>(text.as_str()) else {
                continue;
            };
            frames.push(value);
        }
        let subagent_frames: Vec<&Value> = frames
            .iter()
            .filter(|frame| {
                frame["method"] == "event" && frame["params"]["event"]["type"] == "subagent_updated"
            })
            .collect();
        assert_eq!(subagent_frames.len(), 2);
        let identified = subagent_frames[0];
        assert_eq!(
            identified["params"]["event"]["child_id"],
            json!("child-1".to_owned())
        );
        assert_eq!(
            identified["params"]["event"]["delegation_id"],
            json!("delegation-7".to_owned())
        );
        // An event without a run identity keeps the compact frame shape, so a
        // client can distinguish a bare notice from a continued run's identity.
        let bare = subagent_frames[1];
        assert_eq!(bare["params"]["event"]["child_id"], json!("child-2"));
        assert!(bare["params"]["event"].get("delegation_id").is_none());
    }

    #[test]
    fn steering_and_approval_maps_enforce_cardinality_caps() {
        let controls = TurnControls::default();
        let s0 = SessionId("steer-0".to_owned());
        assert!(controls.admit_steer(&s0, "   ").is_err());
        assert!(
            controls
                .admit_steer(&s0, &"x".repeat(MAX_STEERING_BYTES + 1))
                .is_err()
        );
        for i in 0..MAX_STEERING_PER_SESSION {
            controls.admit_steer(&s0, &format!("msg-{i}")).unwrap();
        }
        assert!(controls.admit_steer(&s0, "overflow").is_err());

        for i in 1..MAX_STEERING_SESSIONS {
            controls
                .admit_steer(&SessionId(format!("steer-{i}")), "msg")
                .unwrap();
        }
        assert!(
            controls
                .admit_steer(&SessionId("steer-overflow".to_owned()), "msg")
                .is_err()
        );

        let broker = GatewayApprovalBroker::new();
        let mut live = Vec::new();
        for i in 0..MAX_PENDING_APPROVALS {
            live.push(broker.register(format!("approval-{i}")));
        }
        let rejected = broker.register("approval-overflow");
        assert!(rejected.blocking_recv().is_err());
        assert_eq!(broker.pending_count(), MAX_PENDING_APPROVALS);

        // Dropping one receiver allows pruning and re-admitting a new approval.
        let _ = live.pop();
        let admitted = broker.register("approval-recovered");
        assert!(broker.respond("approval-recovered", ApprovalChoice::ApproveOnce));
        assert_eq!(
            admitted.blocking_recv().unwrap(),
            ApprovalChoice::ApproveOnce
        );
    }

    fn completed_with(stop: TurnStopReason, content: &str) -> SessionTurnCompleted {
        SessionTurnCompleted {
            turn_id: "turn-1".to_owned(),
            content: content.to_owned(),
            usage: TokenUsage::default(),
            stop,
            steer_evidence: BTreeMap::new(),
        }
    }

    #[test]
    fn turn_stop_reason_is_never_offered_as_a_user_prompt() {
        let answered = completed_with(TurnStopReason::Completed, "the answer");
        assert_eq!(answered.next_user_prompt(), Some("the answer"));
        assert_eq!(answered.stop.status(), "complete");
        assert_eq!(answered.stop.subscribe_status(), "completed");
        assert!(!TurnStopReason::is_user_input());

        let empty = completed_with(TurnStopReason::Completed, "   ");
        assert_eq!(empty.next_user_prompt(), None);

        // Even text that happens to spell the stop status never becomes a prompt
        // for a stopped turn.
        let interrupted = completed_with(TurnStopReason::Interrupted, "interrupted");
        assert_eq!(interrupted.next_user_prompt(), None);
        assert_eq!(interrupted.stop.status(), "interrupted");
        assert_eq!(interrupted.stop.subscribe_status(), "interrupted");
        assert!(interrupted.stop.is_interrupted());
        assert_eq!(interrupted.stop.error_message(), None);

        let failed = completed_with(
            TurnStopReason::Failed {
                message: "upstream read failed".to_owned(),
            },
            "upstream read failed",
        );
        assert_eq!(failed.next_user_prompt(), None);
        assert_eq!(failed.stop.status(), "error");
        assert_eq!(failed.stop.subscribe_status(), "error");
        assert_eq!(failed.stop.error_message(), Some("upstream read failed"));
        assert!(!TurnStopReason::is_user_input());
    }

    #[test]
    fn completed_turn_payloads_keep_stop_metadata_out_of_message_text() {
        let mut interrupted = completed_with(TurnStopReason::Interrupted, "");
        interrupted
            .steer_evidence
            .insert(7, SteerEvidence::NeedsConfirmation);
        let upstream = upstream_completed_payload(&interrupted);
        assert_eq!(upstream["text"], "");
        assert_eq!(upstream["status"], "interrupted");
        assert_eq!(upstream["steer_evidence"]["7"], "needs_confirmation");
        assert!(upstream.get("error").is_none());

        let failed = completed_with(
            TurnStopReason::Failed {
                message: "provider refused".to_owned(),
            },
            "",
        );
        let payload = completed_turn_payload(&failed);
        assert_eq!(payload["status"], "error");
        assert_eq!(payload["response"], "");
        assert_eq!(payload["error"], "provider refused");
        assert_eq!(payload["steer_evidence"], json!({}));

        let done = completed_with(TurnStopReason::Completed, "answer");
        let payload = completed_turn_payload(&done);
        assert_eq!(payload["status"], "complete");
        assert_eq!(payload["response"], "answer");
        assert!(payload["error"].is_null());
    }

    #[test]
    fn a_late_mid_turn_message_keeps_its_send_id_as_the_next_turn() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("late-steer-send-id".to_owned());
        let (_first_cancel, first) = controls.begin(session.clone()).unwrap();
        let (ticket, send_id) = controls
            .admit_steer_with_send_id(&session, "second message", Some("send-late".to_owned()))
            .unwrap();
        assert_eq!(send_id, "send-late");

        // The final tool batch already passed, so the turn finishes with the
        // correction still buffered for the turn that runs next.
        let states = controls.complete_steering(&session, true);
        assert_eq!(states.get(&ticket), Some(&SteerEvidence::Pending));
        drop(first);

        let (_second_cancel, second) = controls.begin(session.clone()).unwrap();
        let taken = controls.take_steering(&session, second.generation());
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].text, "second message");
        assert_eq!(
            taken[0].send_id, "send-late",
            "handing a late message to the next turn must keep its send id"
        );
        let metadata = steering_submission_metadata(&taken).unwrap();
        assert_eq!(
            metadata.get("submission_id"),
            Some(&serde_json::json!("send-late"))
        );
        let mut row = Message::user(taken[0].text.clone());
        row.display_metadata = Some(metadata);
        assert_eq!(
            row.display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get("submission_id")),
            Some(&serde_json::json!("send-late"))
        );
        drop(second);
    }

    #[test]
    fn steer_admissions_settle_with_delivery_evidence() {
        let controls = TurnControls::default();
        let session = SessionId("steer-evidence".to_owned());

        // Both are drained but the turn is stopped without an answer.
        let unanswered = controls.admit_steer(&session, "unanswered").unwrap();
        let drained = controls.admit_steer(&session, "drained").unwrap();
        let taken = controls.take_steering(&session, 1);
        assert_eq!(taken.len(), 2);
        assert_eq!(taken[0].ticket, unanswered);
        assert_eq!(
            controls.steer_evidence(&session, unanswered),
            Some(SteerEvidence::NeedsConfirmation)
        );

        let states = controls.complete_steering(&session, false);
        assert_eq!(
            states.get(&unanswered),
            Some(&SteerEvidence::NeedsConfirmation)
        );
        assert_eq!(
            states.get(&drained),
            Some(&SteerEvidence::NeedsConfirmation)
        );
        assert_eq!(controls.last_steer_evidence(&session), states);
        assert!(!states.values().any(|state| state.is_resendable()));

        // A correction still buffered when the turn ended stays pending: its
        // settlement returns it to the queue where it runs exactly once.
        let pending_session = SessionId("steer-pending".to_owned());
        let pending = controls
            .admit_steer(&pending_session, "pending correction")
            .unwrap();
        let states = controls.complete_steering(&pending_session, false);
        assert_eq!(states.get(&pending), Some(&SteerEvidence::Pending));
        assert!(
            states
                .get(&pending)
                .is_some_and(|state| state.is_resendable())
        );

        // A second turn on the first session sees only what it admits itself,
        // and a drained admission is consumed once a response returned.
        let answered = controls.admit_steer(&session, "answered").unwrap();
        let taken = controls.take_steering(&session, 2);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].ticket, answered);
        let states = controls.complete_steering(&session, true);
        assert_eq!(states.get(&answered), Some(&SteerEvidence::Consumed));
        assert!(!states.contains_key(&unanswered));
    }

    #[test]
    fn withdrawing_a_buffered_steer_settles_it_by_admission_id() {
        let controls = TurnControls::default();
        let session = SessionId("steer-withdraw".to_owned());
        let ticket = controls.admit_steer(&session, "first").unwrap();

        assert!(controls.withdraw_steer(&session, ticket).unwrap());
        assert_eq!(controls.steer_evidence(&session, ticket), None);
        assert!(controls.take_steering(&session, 1).is_empty());
        assert!(
            !controls.withdraw_steer(&session, ticket).unwrap(),
            "a repeated withdrawal of the same card is accepted"
        );

        let delivered = controls.admit_steer(&session, "second").unwrap();
        let _ = controls.take_steering(&session, 1);
        assert_eq!(
            controls.steer_evidence(&session, delivered),
            Some(SteerEvidence::NeedsConfirmation)
        );
        // A turn already took it: it never runs again.
        assert!(!controls.withdraw_steer(&session, delivered).unwrap());
        assert!(
            !controls.withdraw_steer(&session, delivered).unwrap(),
            "a repeated withdrawal of a delivered card is accepted too"
        );
    }

    #[test]
    fn withdrawal_idempotency_is_scoped_to_the_withdrawing_session() {
        let controls = TurnControls::default();
        let session = SessionId("steer-withdraw-owner".to_owned());
        let other = SessionId("steer-withdraw-other".to_owned());
        let ticket = controls
            .admit_steer(&session, "owner's correction")
            .unwrap();

        assert!(controls.withdraw_steer(&session, ticket).unwrap());

        // The same ticket number in another session was never admitted there:
        // withdrawing it reports an unknown admission instead of borrowing the
        // owner session's idempotency.
        assert!(matches!(
            controls.withdraw_steer(&other, ticket),
            Err(HermesError::NotFound(_))
        ));
        // The owner session keeps its own repeated-withdrawal idempotency.
        assert!(!controls.withdraw_steer(&session, ticket).unwrap());
    }

    /// Queue one follower behind the session's lost turn the way the durable
    /// webhook path submits a persisted admission: the book still holds an
    /// unknown admission and the per-session queue cap has room.
    fn queue_follower_behind_lost_turn(
        controls: &Arc<TurnControls>,
        session: &SessionId,
        text: &str,
    ) -> bool {
        static NEXT_ADMISSION: AtomicU64 = AtomicU64::new(0);
        let admission = NEXT_ADMISSION
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        let mut lost = controls.lock_lost_turns();
        let Some(recovery) = lost.get_mut(session) else {
            return false;
        };
        if !recovery.unknown_admission_current()
            || recovery.queued_texts().len() >= MAX_LOST_TURN_QUEUED
        {
            return false;
        }
        let queued = recovery.submit_follower(format!("queued-{admission}"), text);
        recovery.wake();
        queued
    }

    /// A turn worker that gates its first completion so a test can lose it.
    struct GatedLostTurnAgent {
        turn_calls: Arc<AtomicUsize>,
        turn_started: Mutex<mpsc::UnboundedSender<()>>,
        block_first: AtomicBool,
    }

    #[async_trait]
    impl GatewayAgent for GatedLostTurnAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.turn_calls.fetch_add(1, Ordering::SeqCst);
            if self.block_first.swap(false, Ordering::SeqCst) {
                let _ = self.turn_started.lock().unwrap().send(());
                // Park until the test aborts the turn task: the dropped
                // future is the lost worker.
                let _ = cancel.changed().await;
                return Err(HermesError::Cancelled("lost turn was cancelled".to_owned()));
            }
            Ok(TurnOutput {
                content: format!("ran:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    /// Lose one worker through the real turn pipeline and return the
    /// resulting paused session.
    async fn lose_one_turn(
        agent: &Arc<GatedLostTurnAgent>,
        controls: &Arc<TurnControls>,
        session: &SessionId,
        prompt: &str,
    ) {
        let (started_tx, mut started_rx) = mpsc::unbounded_channel();
        *agent.turn_started.lock().unwrap() = started_tx;
        let turn_agent: Arc<dyn GatewayAgent> = Arc::clone(agent) as Arc<dyn GatewayAgent>;
        let turn_controls = Arc::clone(controls);
        let turn_session = session.clone();
        let turn_prompt = prompt.to_owned();
        let lost_turn = tokio::spawn(async move {
            run_controlled_turn(turn_agent, turn_controls, turn_session, turn_prompt, None).await
        });
        assert!(started_rx.recv().await.is_some());
        lost_turn.abort();
        // Awaiting the aborted task guarantees its guards were dropped, so
        // the session authority has recorded the lost worker exit.
        let _ = lost_turn.await;
        assert!(
            controls.lost_turn_paused(session),
            "the lost worker leaves the session paused"
        );
    }

    #[tokio::test]
    async fn discard_settles_a_lost_turn_and_runs_the_queued_followers() {
        let turn_calls = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(GatedLostTurnAgent {
            turn_calls: Arc::clone(&turn_calls),
            turn_started: Mutex::new(mpsc::unbounded_channel().0),
            block_first: AtomicBool::new(true),
        });
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("lost-turn-discard".to_owned());

        lose_one_turn(&agent, &controls, &session, "lost prompt").await;
        // Messages that arrive behind the lost turn queue instead of running.
        assert!(queue_follower_behind_lost_turn(
            &controls,
            &session,
            "follower message"
        ));
        assert!(queue_follower_behind_lost_turn(
            &controls,
            &session,
            "second follower"
        ));
        assert_eq!(turn_calls.load(Ordering::SeqCst), 1);

        // The person's `/discard` settles the lost turn and runs the queued
        // followers in the same drain.
        let drain_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let reply = run_controlled_turn(
            drain_agent,
            Arc::clone(&controls),
            session.clone(),
            "/discard".to_owned(),
            None,
        )
        .await
        .unwrap();
        assert!(
            reply.content.contains("ran:follower message")
                && reply.content.contains("ran:second follower"),
            "the followers ran in the discard drain: {}",
            reply.content
        );
        assert_eq!(turn_calls.load(Ordering::SeqCst), 3);
        assert!(!controls.lost_turn_paused(&session));

        // A repeated discard is a no-op that runs nothing.
        let again_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let again = run_controlled_turn(
            again_agent,
            Arc::clone(&controls),
            session.clone(),
            "/discard".to_owned(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(again.content, "No lost turn to discard.");
        assert_eq!(turn_calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn a_discarded_session_accepts_new_turns_again() {
        let turn_calls = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(GatedLostTurnAgent {
            turn_calls: Arc::clone(&turn_calls),
            turn_started: Mutex::new(mpsc::unbounded_channel().0),
            block_first: AtomicBool::new(true),
        });
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("lost-turn-resume".to_owned());

        lose_one_turn(&agent, &controls, &session, "lost prompt").await;
        assert!(queue_follower_behind_lost_turn(
            &controls,
            &session,
            "follower message"
        ));
        let drain_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let _ = run_controlled_turn(
            drain_agent,
            Arc::clone(&controls),
            session.clone(),
            "/discard".to_owned(),
            None,
        )
        .await
        .unwrap();

        // The discarded session is free: an ordinary turn runs normally and
        // settles without pausing.
        let turn_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let output = run_controlled_turn(
            turn_agent,
            Arc::clone(&controls),
            session.clone(),
            "fresh turn".to_owned(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(output.content, "ran:fresh turn");
        assert_eq!(turn_calls.load(Ordering::SeqCst), 3);
        assert!(!controls.lost_turn_paused(&session));
        assert_eq!(controls.lost_turn_sessions(), Vec::<SessionId>::new());
    }

    #[tokio::test]
    async fn concurrent_boot_recovery_racing_a_discard_runs_the_queue_exactly_once() {
        let turn_calls = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(GatedLostTurnAgent {
            turn_calls: Arc::clone(&turn_calls),
            turn_started: Mutex::new(mpsc::unbounded_channel().0),
            block_first: AtomicBool::new(true),
        });
        let runtime = build_runtime_for_test_with_options(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Arc::new(Mutex::new(
                PairingGate::new(b"lost-turn-boot-pairing").unwrap(),
            )),
            TestRouterOptions::default(),
        )
        .unwrap();
        let session = SessionId("lost-turn-boot".to_owned());

        lose_one_turn(&agent, &runtime.controls, &session, "lost prompt").await;
        assert!(queue_follower_behind_lost_turn(
            &runtime.controls,
            &session,
            "follower message"
        ));

        // The first boot pass reads the row while it is still unknown: the
        // queue stays paused.
        assert_eq!(recover_lost_turns_at_boot(&runtime).await, 0);
        assert!(runtime.controls.lost_turn_paused(&session));

        // A `/discard` drain races the next boot pass. Whichever wins, the
        // follower runs exactly once and the session settles.
        let boot_runtime = Arc::clone(&runtime);
        let drain_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let drain_controls = Arc::clone(&runtime.controls);
        let drain_session = session.clone();
        let (boot, drain) = tokio::join!(
            async { recover_lost_turns_at_boot(&boot_runtime).await },
            async move {
                run_controlled_turn(
                    drain_agent,
                    drain_controls,
                    drain_session,
                    "/discard".to_owned(),
                    None,
                )
                .await
            }
        );
        let reply = drain.unwrap();
        assert!(
            reply.content.contains("ran:follower message")
                || reply.content == "No lost turn to discard.",
            "whichever drain won, the reply is a settled outcome: {}",
            reply.content
        );
        assert!(boot <= 1, "at most one pass runs the queue");
        assert_eq!(
            turn_calls.load(Ordering::SeqCst),
            2,
            "the queued follower ran exactly once across both drains"
        );
        assert!(!runtime.controls.lost_turn_paused(&session));
    }

    /// A turn worker that can lose its first turn, fail one follower once,
    /// and otherwise succeed.
    struct FailingFollowerAgent {
        turn_calls: Arc<AtomicUsize>,
        turn_started: Mutex<mpsc::UnboundedSender<()>>,
        block_first: AtomicBool,
        fail_once: (String, AtomicBool),
    }

    #[async_trait::async_trait]
    impl GatewayAgent for FailingFollowerAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.turn_calls.fetch_add(1, Ordering::SeqCst);
            if self.block_first.swap(false, Ordering::SeqCst) {
                let _ = self.turn_started.lock().unwrap().send(());
                // Park until the test aborts the turn task: the dropped
                // future is the lost worker.
                let _ = cancel.changed().await;
                return Err(HermesError::Cancelled("lost turn was cancelled".to_owned()));
            }
            if prompt == self.fail_once.0 && self.fail_once.1.swap(false, Ordering::SeqCst) {
                return Err(HermesError::Validation("follower one failed".to_owned()));
            }
            Ok(TurnOutput {
                content: format!("ran:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    /// Lose one `FailingFollowerAgent` worker through the real turn pipeline.
    async fn lose_one_failing_turn(
        agent: &Arc<FailingFollowerAgent>,
        controls: &Arc<TurnControls>,
        session: &SessionId,
        prompt: &str,
    ) {
        let (started_tx, mut started_rx) = mpsc::unbounded_channel();
        *agent.turn_started.lock().unwrap() = started_tx;
        let turn_agent: Arc<dyn GatewayAgent> = Arc::clone(agent) as Arc<dyn GatewayAgent>;
        let turn_controls = Arc::clone(controls);
        let turn_session = session.clone();
        let turn_prompt = prompt.to_owned();
        let lost_turn = tokio::spawn(async move {
            run_controlled_turn(turn_agent, turn_controls, turn_session, turn_prompt, None).await
        });
        assert!(started_rx.recv().await.is_some());
        lost_turn.abort();
        let _ = lost_turn.await;
        assert!(
            controls.lost_turn_paused(session),
            "the lost worker leaves the session paused"
        );
    }

    #[tokio::test]
    async fn a_failed_follower_is_preserved_with_the_rest_of_the_queue_for_recovery() {
        let turn_calls = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(FailingFollowerAgent {
            turn_calls: Arc::clone(&turn_calls),
            turn_started: Mutex::new(mpsc::unbounded_channel().0),
            block_first: AtomicBool::new(true),
            fail_once: ("follower one".to_owned(), AtomicBool::new(true)),
        });
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("lost-turn-follower-failure".to_owned());

        lose_one_failing_turn(&agent, &controls, &session, "lost prompt").await;
        assert!(queue_follower_behind_lost_turn(
            &controls,
            &session,
            "follower one"
        ));
        assert!(queue_follower_behind_lost_turn(
            &controls,
            &session,
            "follower two"
        ));

        // The `/discard` drain claims follower one; its turn fails, so the
        // drain surfaces the error instead of settling it.
        let drain_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let failed = run_controlled_turn(
            drain_agent,
            Arc::clone(&controls),
            session.clone(),
            "/discard".to_owned(),
            None,
        )
        .await;
        assert!(
            matches!(failed, Err(HermesError::Validation(ref error)) if error.contains("follower one failed")),
            "the failed follower surfaces its error: {failed:?}"
        );

        // The failed follower requeued and the later follower kept its
        // queued position, so both messages stay recoverable.
        assert!(!controls.lost_turn_paused(&session));
        assert_eq!(
            controls.queued_lost_turn_sessions(),
            vec![session.clone()],
            "both followers stay queued for subsequent recovery"
        );

        // A later drain runs both followers, in queue order, and each
        // settles only after its turn succeeded.
        let retry_agent: Arc<dyn GatewayAgent> = Arc::clone(&agent) as Arc<dyn GatewayAgent>;
        let reply = run_controlled_turn(
            retry_agent,
            Arc::clone(&controls),
            session.clone(),
            "/discard".to_owned(),
            None,
        )
        .await
        .unwrap();
        assert!(
            reply.content.contains("ran:follower one")
                && reply.content.contains("ran:follower two"),
            "both preserved followers ran in the later drain: {}",
            reply.content
        );
        assert_eq!(turn_calls.load(Ordering::SeqCst), 4);
        assert_eq!(
            controls.queued_lost_turn_sessions(),
            Vec::<SessionId>::new(),
            "the queue drained completely"
        );
    }

    #[test]
    fn queued_lost_turn_admissions_survive_a_fresh_controls_over_a_reopened_store() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("lost-turn-reopen.db");
        let session = SessionId("lost-turn-reopen".to_owned());
        let session_row = {
            let now = OffsetDateTime::now_utc();
            SessionMetadata {
                id: session.clone(),
                title: "Lost turn reopen".to_owned(),
                platform: "test".to_owned(),
                provider: "test".to_owned(),
                model: "test".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            }
        };

        let store = Arc::new(StateStore::open(&database).unwrap());
        store.create_session(&session_row).unwrap();
        let controls = Arc::new(TurnControls::default().with_store(Arc::clone(&store)));

        // The session's worker is lost, and two webhook messages queue behind
        // it durably: each payload persists before its webhook is
        // acknowledged, so the queue survives even though dedupe blocks
        // redelivery.
        controls.note_turn_admission(&session, 1, "lost prompt");
        controls.note_worker_exit(&session);
        assert!(controls.lost_turn_paused(&session));
        let first = store
            .record_lost_turn_admission(&session, "first message")
            .unwrap();
        assert!(controls.submit_lost_admission(&session, &first, "first message"));
        let second = store
            .record_lost_turn_admission(&session, "second message")
            .unwrap();
        assert!(controls.submit_lost_admission(&session, &second, "second message"));
        // The first follower was claimed when the process died mid-execution:
        // its durable row is left `running`.
        assert!(
            store
                .mark_lost_turn_admission(&session, &first, LostTurnAdmissionState::Running)
                .unwrap()
        );
        drop(controls);

        // A fresh registry over the reopened store rehydrates the queue: the
        // interrupted claim requeues and the untouched follower stays queued,
        // so neither message is lost to the restart.
        let reopened = Arc::new(StateStore::open(&database).unwrap());
        let fresh = Arc::new(TurnControls::default().with_store(Arc::clone(&reopened)));
        assert_eq!(fresh.hydrate_lost_turns_from_store().unwrap(), 2);
        assert_eq!(
            fresh.claim_next_lost_turn_follower(&session).as_deref(),
            Some("first message"),
            "the interrupted claim requeued and claims first"
        );
        assert!(fresh.claim_next_lost_turn_follower(&session).is_none());
        fresh.settle_claimed_lost_admission(&session, true);
        assert_eq!(
            fresh.claim_next_lost_turn_follower(&session).as_deref(),
            Some("second message")
        );
        fresh.settle_claimed_lost_admission(&session, true);
        assert!(fresh.claim_next_lost_turn_follower(&session).is_none());

        // Settled admissions leave the durable queue empty.
        assert_eq!(
            reopened
                .list_unsettled_lost_turn_admissions()
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn live_delivery_retires_the_admission_before_the_next_turn() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("steer-live-retire".to_owned());
        let ticket = controls.admit_steer(&session, "live correction").unwrap();
        let (_cancel, active) = controls.begin(session.clone()).unwrap();

        let mut deliveries = 0;
        assert!(
            controls
                .steer_running(&session, Some(ticket), || {
                    deliveries += 1;
                    Ok(())
                })
                .unwrap()
        );
        assert_eq!(deliveries, 1);
        assert_eq!(
            controls.steer_evidence(&session, ticket),
            Some(SteerEvidence::NeedsConfirmation)
        );
        // The active turn consumed the text, so the following turn has nothing
        // left to inject.
        assert!(
            controls
                .take_steering(&session, active.generation())
                .is_empty()
        );
        let states = controls.complete_steering(&session, true);
        assert_eq!(states.get(&ticket), Some(&SteerEvidence::Consumed));
        assert_eq!(controls.last_steer_evidence(&session), states);
        assert!(
            controls
                .take_steering(&session, active.generation())
                .is_empty()
        );
        drop(active);
    }

    #[test]
    fn live_delivery_skips_text_the_running_turn_already_drained() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("steer-live-drained".to_owned());
        let ticket = controls
            .admit_steer(&session, "drained correction")
            .unwrap();
        let (_cancel, active) = controls.begin(session.clone()).unwrap();
        let taken = controls.take_steering(&session, active.generation());
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].ticket, ticket);

        let mut live_deliveries = 0;
        assert!(
            controls
                .steer_running(&session, Some(ticket), || {
                    live_deliveries += 1;
                    Ok(())
                })
                .unwrap()
        );
        assert_eq!(live_deliveries, 0);
        assert!(
            controls
                .take_steering(&session, active.generation())
                .is_empty()
        );
        assert_eq!(
            controls.steer_evidence(&session, ticket),
            Some(SteerEvidence::NeedsConfirmation)
        );
        drop(active);
    }

    struct UnreachableAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for UnreachableAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Err(HermesError::Storage(
                "a refused turn must never execute".to_owned(),
            ))
        }
    }

    #[tokio::test]
    async fn refused_begin_keeps_queued_steering_untaken_and_unstamped() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("steer-refused-begin".to_owned());
        let (_busy_cancel, busy) = controls.begin(session.clone()).unwrap();
        let ticket = controls.admit_steer(&session, "still queued").unwrap();

        let result = run_controlled_turn(
            Arc::new(UnreachableAgent),
            Arc::clone(&controls),
            session.clone(),
            "second turn".to_owned(),
            None,
        )
        .await;
        assert!(matches!(result, Err(HermesError::Validation(_))));
        // Nothing was sent, so the admission is untouched: it is still pending
        // and still buffered for the turn that will actually run.
        assert_eq!(
            controls.steer_evidence(&session, ticket),
            Some(SteerEvidence::Pending)
        );
        let taken = controls.take_steering(&session, busy.generation() + 1);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].ticket, ticket);
        assert_eq!(taken[0].text, "still queued");
        drop(busy);
    }

    #[test]
    fn a_replacement_turn_never_drains_a_stale_generation_bound_steer() {
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("steer-stale-generation".to_owned());

        // Turn one holds the session; a steer is admitted bound to it.
        let (_cancel, first) = controls.begin(session.clone()).unwrap();
        let stale = controls
            .admit_steer_for_generation(&session, "bound to turn one", first.generation())
            .unwrap();
        let unbound = controls
            .admit_steer(&session, "unbound instruction")
            .unwrap();

        // The observed turn rotates away; a replacement turn begins and
        // drains the queue.
        drop(first);
        let (_cancel, second) = controls.begin(session.clone()).unwrap();
        let taken = controls.take_steering(&session, second.generation());

        // The replacement turn takes the unbound instruction only: the stale
        // generation-bound steer is never drained, no matter how long it sits
        // in the queue.
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].ticket, unbound);
        assert_eq!(taken[0].text, "unbound instruction");
        assert!(!taken.iter().any(|steer| steer.ticket == stale));

        // The discarded admission is settled out of the ledger and gone from
        // the buffer: no later turn can deliver it either.
        assert_eq!(controls.steer_evidence(&session, stale), None);
        assert!(
            controls
                .take_steering(&session, second.generation())
                .is_empty()
        );

        // An instruction bound to the replacement's own generation is taken
        // by it like an unbound one.
        let matching = controls
            .admit_steer_for_generation(&session, "bound to turn two", second.generation())
            .unwrap();
        let taken = controls.take_steering(&session, second.generation());
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].ticket, matching);
        drop(second);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod security_hardening_tests {
    use hermes_storage::CronJobRecord;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    use super::*;

    struct NoopAgent;

    #[async_trait]
    impl GatewayAgent for NoopAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: format!("echo:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    fn preapproved_test_agent(
        mode: ApprovalMode,
    ) -> (Arc<AIAgent>, Arc<StateStore>, tempfile::TempDir) {
        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let mut config = hermes_core::HermesConfig::default();
        config.approval.mode = mode;
        let agent = Arc::new(
            AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config,
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                Vec::new(),
            )
            .unwrap(),
        );
        (agent, store, directory)
    }

    #[test]
    fn approvals_control_parsing_rejects_extra_and_unknown_args_without_state_change() {
        assert_eq!(
            control_action("/approvals preapproved"),
            ControlAction::Approvals("preapproved".to_owned())
        );
        assert_eq!(
            control_action("/APPROVALS OFF"),
            ControlAction::Approvals("OFF".to_owned())
        );
        assert_eq!(
            control_action("/approvals preapproved extra"),
            ControlAction::Approvals("preapproved extra".to_owned())
        );

        let (agent, _store, _directory) = preapproved_test_agent(ApprovalMode::Ask);
        let session = SessionId("approvals-command-validation".to_owned());
        let (enabled, _) = approvals_command_reply(agent.as_ref(), &session, "preapproved");
        assert!(enabled);
        assert!(agent.is_preapproved_active(&session));
        for argument in ["", "unknown", "preapproved extra", "off now", "smart extra"] {
            let (accepted, reply) = approvals_command_reply(agent.as_ref(), &session, argument);
            assert!(!accepted, "{argument}");
            assert_eq!(reply, APPROVALS_USAGE, "{argument}");
            assert!(agent.is_preapproved_active(&session), "{argument}");
        }
        let (disabled, _) = approvals_command_reply(agent.as_ref(), &session, "off");
        assert!(disabled);
        assert!(!agent.is_preapproved_active(&session));
        assert!(!agent.agent_config().home.config_file().exists());

        let (yolo_agent, _store, _directory) = preapproved_test_agent(ApprovalMode::Yolo);
        let (accepted, reply) =
            approvals_command_reply(yolo_agent.as_ref(), &session, "preapproved");
        assert!(!accepted);
        assert!(reply.contains("YOLO"));
        assert!(!yolo_agent.is_preapproved_active(&session));
        assert!(!yolo_agent.agent_config().home.config_file().exists());
    }

    #[test]
    fn approvals_actor_gate_requires_a_private_admin_sender() {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        std::fs::write(&config, "gateway:\n  allow_admin_from: ['42']\n").unwrap();
        assert!(approvals_actor_allowed(
            Some(&config),
            "telegram",
            "42",
            false,
            Some("private"),
            Some("42"),
        ));
        for (sender, chat_type) in [("43", "private"), ("42", "group"), ("42", "channel")] {
            assert!(!approvals_actor_allowed(
                Some(&config),
                "telegram",
                sender,
                true,
                Some(chat_type),
                Some("chat"),
            ));
        }
        assert!(!approvals_actor_allowed(
            None,
            "telegram",
            "42",
            true,
            Some("private"),
            Some("42"),
        ));
    }

    #[test]
    fn gateway_fork_transfers_preapproved_activation() {
        let (agent, store, _directory) = preapproved_test_agent(ApprovalMode::Ask);
        let source = agent.new_session("Source", "test").unwrap();
        assert!(agent.enable_preapproved(&source.id, false).changed);
        let backend: &dyn GatewayAgent = agent.as_ref();

        let forked = backend
            .fork_session(store.as_ref(), &source.id, Some("Fork"))
            .unwrap();

        assert!(!agent.is_preapproved_active(&source.id));
        assert!(agent.is_preapproved_active(&forked.id));
        assert_eq!(agent.disable_preapproved(&forked.id).unwrap().total, 0);
        assert!(!agent.agent_config().home.config_file().exists());
    }

    async fn spawn_test_router(
        options: TestRouterOptions,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()));
        let (router, _store, _controls) =
            build_router_for_test_with_options(Arc::new(NoopAgent), pairing, options).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle)
    }

    async fn spawn_managed_write_test_router(
        hermes_home: Option<PathBuf>,
        bearer_token: Option<&str>,
    ) -> (
        SocketAddr,
        tokio::task::JoinHandle<()>,
        Arc<StateStore>,
        Arc<TurnControls>,
        tempfile::TempDir,
    ) {
        let agent_directory = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(
            agent_directory.path().join("home"),
            hermes_core::DEFAULT_PROFILE,
        )
        .unwrap();
        home.ensure_layout().unwrap();
        let workspace = agent_directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                vec!["managed-write router test response".to_owned()],
            )
            .unwrap(),
        );
        let controls = Arc::new(TurnControls::default());
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron: Arc::new(
                CronScheduler::new(Arc::clone(&store), 2, hermes_cron::MissedRunPolicy::RunOnce)
                    .unwrap(),
            ),
            coordinator: Arc::new(crate::guard::SessionTurnCoordinator::new()),
            controls: Arc::clone(&controls),
            pairing: test_pairing(),
            bearer_token: bearer_token.map(|token| Zeroizing::new(token.to_owned())),
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            matrix_webhook_token: None,
            mattermost_webhook_token: None,
            signal_webhook_token: None,
            google_chat_webhook_token: None,
            line_channel_secret: None,
            bluebubbles_webhook_token: None,
            ntfy_webhook_token: None,
            dingtalk_webhook_token: None,
            feishu_webhook_token: None,
            wecom_webhook_token: None,
            weixin_webhook_token: None,
            qq_webhook_token: None,
            sms_webhook_token: None,
            email_webhook_token: None,
            irc_webhook_token: None,
            simplex_webhook_token: None,
            home_assistant_webhook_token: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            platform_outbox: None,
            config: GatewayConfig::default(),
        });
        let router = build_router_with_home(state, hermes_home);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle, store, controls, agent_directory)
    }

    async fn raw_http(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    async fn raw_http_head(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = [0_u8; 1024];
        let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
            .await
            .unwrap()
            .unwrap();
        String::from_utf8_lossy(&buf[..read]).into_owned()
    }

    #[tokio::test]
    async fn web_app_manifest_is_served_with_its_media_type_and_never_as_the_spa_shell() {
        const MANIFEST: &[u8] = br#"{"name":"Hermes Dashboard","short_name":"Hermes"}"#;
        let request = |addr: SocketAddr| {
            format!(
                "GET /manifest.webmanifest HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            )
        };
        let dist = tempfile::tempdir().unwrap();
        std::fs::write(
            dist.path().join("index.html"),
            "<html><body>spa shell</body></html>",
        )
        .unwrap();
        std::fs::write(dist.path().join(WEB_APP_MANIFEST_FILENAME), MANIFEST).unwrap();
        let with_dashboard = || TestRouterOptions {
            web_dist_dir: Some(dist.path().to_owned()),
            ..TestRouterOptions::default()
        };

        let (addr, server) = spawn_test_router(with_dashboard()).await;
        let response = raw_http(addr, &request(addr)).await;
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let headers = response.to_ascii_lowercase();
        let media_type =
            format!("content-type: {WEB_APP_MANIFEST_MEDIA_TYPE}\r\n").to_ascii_lowercase();
        assert!(headers.contains(&media_type), "{response}");
        assert!(
            headers.contains("content-security-policy: default-src 'self';"),
            "{response}"
        );
        assert!(headers.contains("manifest-src 'self';"), "{response}");
        assert!(
            headers.contains("x-content-type-options: nosniff"),
            "{response}"
        );
        assert!(
            response.ends_with(std::str::from_utf8(MANIFEST).unwrap()),
            "{response}"
        );
        let shell = raw_http(
            addr,
            &format!("GET /unknown-route HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert!(shell.contains("spa shell"), "{shell}");
        server.abort();

        std::fs::remove_file(dist.path().join(WEB_APP_MANIFEST_FILENAME)).unwrap();
        let (addr, server) = spawn_test_router(with_dashboard()).await;
        let missing = raw_http(addr, &request(addr)).await;
        assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");
        assert!(!missing.contains("spa shell"), "{missing}");
        server.abort();

        #[cfg(unix)]
        {
            let elsewhere = tempfile::tempdir().unwrap();
            let linked_to = elsewhere.path().join("elsewhere.json");
            std::fs::write(&linked_to, MANIFEST).unwrap();
            std::os::unix::fs::symlink(&linked_to, dist.path().join(WEB_APP_MANIFEST_FILENAME))
                .unwrap();
            let (addr, server) = spawn_test_router(with_dashboard()).await;
            let linked = raw_http(addr, &request(addr)).await;
            assert!(linked.starts_with("HTTP/1.1 404"), "{linked}");
            assert!(!linked.contains("Hermes Dashboard"), "{linked}");
            server.abort();
        }

        let (addr, server) = spawn_test_router(TestRouterOptions::default()).await;
        assert!(
            raw_http(addr, &request(addr))
                .await
                .starts_with("HTTP/1.1 404")
        );
        server.abort();
    }

    #[tokio::test]
    async fn web_app_manifest_is_read_on_the_storage_pool() {
        const MANIFEST: &[u8] = br#"{"name":"Hermes Dashboard"}"#;
        let dist = tempfile::tempdir().unwrap();
        std::fs::write(dist.path().join(WEB_APP_MANIFEST_FILENAME), MANIFEST).unwrap();
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()));
        let state = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                web_dist_dir: Some(dist.path().to_owned()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        // With every storage permit held elsewhere the read waits for one
        // instead of touching the disk on the worker that answers requests.
        let permits = Arc::clone(&state.storage_permits);
        let held = permits
            .acquire_many(u32::try_from(state.storage_permits.available_permits()).unwrap())
            .await
            .unwrap();
        let waiting = tokio::time::timeout(
            Duration::from_millis(100),
            web_app_manifest(State(Arc::clone(&state))),
        )
        .await;
        assert!(
            waiting.is_err(),
            "the manifest read must wait for a storage permit"
        );
        drop(held);

        let response = web_app_manifest(State(Arc::clone(&state))).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some(WEB_APP_MANIFEST_MEDIA_TYPE)
        );
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        assert_eq!(body.as_ref(), MANIFEST);
    }

    async fn ws_handshake(
        addr: SocketAddr,
        host: &str,
        extra_headers: &str,
    ) -> (TcpStream, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let key = base64::engine::general_purpose::STANDARD.encode(Uuid::new_v4().as_bytes());
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: {host}\r\n{extra_headers}Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        loop {
            let mut chunk = [0_u8; 1024];
            let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut chunk))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "ws handshake closed early");
            buf.extend_from_slice(&chunk[..read]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..pos + 4]).into_owned();
                let rest = buf[pos + 4..].to_vec();
                return (stream, head, rest);
            }
        }
    }

    async fn ws_send_masked_text(stream: &mut TcpStream, text: &str) {
        let payload = text.as_bytes();
        let mut frame = Vec::with_capacity(payload.len() + 14);
        frame.push(0x81);
        let len = payload.len();
        if len < 126 {
            frame.push(0x80 | u8::try_from(len).unwrap());
        } else if let Ok(short_len) = u16::try_from(len) {
            frame.push(0x80 | 0x7e);
            frame.extend_from_slice(&short_len.to_be_bytes());
        } else {
            frame.push(0x80 | 0x7f);
            frame.extend_from_slice(&(len as u64).to_be_bytes());
        }
        let mask = [0x11_u8, 0x22, 0x33, 0x44];
        frame.extend_from_slice(&mask);
        for (idx, byte) in payload.iter().enumerate() {
            frame.push(byte ^ mask[idx & 3]);
        }
        stream.write_all(&frame).await.unwrap();
    }

    async fn ws_read_text(stream: &mut TcpStream, pending: &mut Vec<u8>) -> Option<String> {
        loop {
            if pending.len() >= 2 {
                let opcode = pending[0] & 0x0f;
                let len_byte = pending[1] & 0x7f;
                let (header_len, payload_len) = if len_byte < 126 {
                    (2, usize::from(len_byte))
                } else if len_byte == 126 && pending.len() >= 4 {
                    (4, usize::from(u16::from_be_bytes([pending[2], pending[3]])))
                } else if len_byte == 127 && pending.len() >= 10 {
                    let raw = u64::from_be_bytes(pending[2..10].try_into().unwrap());
                    (10, usize::try_from(raw).unwrap())
                } else {
                    (usize::MAX, 0)
                };
                if header_len != usize::MAX && pending.len() >= header_len + payload_len {
                    let body = pending[header_len..header_len + payload_len].to_vec();
                    pending.drain(..header_len + payload_len);
                    if opcode == 0x8 {
                        return None;
                    }
                    if opcode == 0x1 {
                        return Some(String::from_utf8(body).unwrap());
                    }
                    continue;
                }
            }
            let mut chunk = [0_u8; 1024];
            let read = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
                .await
                .unwrap()
                .unwrap();
            if read == 0 {
                return None;
            }
            pending.extend_from_slice(&chunk[..read]);
        }
    }

    #[tokio::test]
    async fn hs01_v1_rejects_csrf_content_type_origin_and_unauth_before_body() {
        let (addr, server) = spawn_test_router(TestRouterOptions::default()).await;
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;

        for bad_ct in [
            "",
            "Content-Type: text/plain\r\n",
            "Content-Type: application/x-www-form-urlencoded\r\n",
            "Content-Type: application/json; charset=iso-8859-1\r\n",
            "Content-Type: application/json\r\nContent-Type: text/plain\r\n",
        ] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{bad_ct}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let resp = raw_http(addr, &req).await;
            assert!(resp.starts_with("HTTP/1.1 415"), "ct={bad_ct:?}: {resp}");
        }

        // Cross-origin and DNS-rebound Origin rejected with 403.
        for (host, origin) in [
            (addr.to_string(), "https://attacker.example".to_owned()),
            (
                "attacker.example".to_owned(),
                "http://attacker.example".to_owned(),
            ),
        ] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let resp = raw_http(addr, &req).await;
            assert!(resp.starts_with("HTTP/1.1 403"), "{origin}: {resp}");
        }

        // Same-origin application/json; charset=utf-8 succeeds.
        let ok_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://{addr}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let ok_resp = raw_http(addr, &ok_req).await;
        assert!(ok_resp.starts_with("HTTP/1.1 200"), "{ok_resp}");
        server.abort();

        // Unauthenticated POST with huge declared Content-Length and 0 sent body bytes returns 401 immediately.
        let (auth_addr, auth_server) = spawn_test_router(TestRouterOptions {
            bearer_token: Some(Zeroizing::new("secret".to_owned())),
            ..TestRouterOptions::default()
        })
        .await;
        let head = raw_http_head(
            auth_addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {auth_addr}\r\nContent-Type: application/json\r\nContent-Length: 10485760\r\n\r\n"
            ),
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 401"), "{head}");
        auth_server.abort();
    }

    #[tokio::test]
    async fn hs02_ws_enforces_origin_with_bearer_conn_caps_preauth_size_and_id_bounds() {
        // Cross-origin rejected even when bearer_token is configured; same-origin works on 0.0.0.0.
        let (addr, server) = spawn_test_router(TestRouterOptions {
            bearer_token: Some(Zeroizing::new("ws-secret".to_owned())),
            config: GatewayConfig {
                bind: "0.0.0.0".to_owned(),
                ..GatewayConfig::default()
            },
            max_ws_connections_total: 2,
            max_ws_connections_preauth: 1,
            ws_auth_timeout: Duration::from_secs(5),
            allowed_hosts: vec!["hermes.example".to_owned()],
            ..TestRouterOptions::default()
        })
        .await;

        let (_s, bad_origin_head, _) =
            ws_handshake(addr, "hermes.example", "Origin: https://evil.example\r\n").await;
        assert!(
            bad_origin_head.starts_with("HTTP/1.1 403"),
            "{bad_origin_head}"
        );

        // 1st unauthenticated browser WS succeeds with matching Origin == Host.
        let (mut ws1, head1, mut pend1) =
            ws_handshake(addr, "hermes.example", "Origin: https://hermes.example\r\n").await;
        assert!(head1.starts_with("HTTP/1.1 101"), "{head1}");

        // 2nd unauthenticated WS exceeds pre-auth cap (1) -> 503.
        let (_s, preauth_full, _) =
            ws_handshake(addr, "hermes.example", "Origin: https://hermes.example\r\n").await;
        assert!(preauth_full.starts_with("HTTP/1.1 503"), "{preauth_full}");

        // Authenticating ws1 releases the pre-auth slot while retaining 1 of 2 total slots.
        ws_send_masked_text(
            &mut ws1,
            r#"{"jsonrpc":"2.0","id":1,"method":"auth","params":{"token":"ws-secret"}}"#,
        )
        .await;
        let auth_reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws1, &mut pend1).await.unwrap()).unwrap();
        assert_eq!(auth_reply["result"]["authenticated"], true);

        // Oversized string id and non-scalar ids return -32600 with id: null (no echo).
        let huge_id = "x".repeat(MAX_JSON_RPC_ID_BYTES + 1);
        for bad_id in [json!(huge_id), json!(true), json!([1, 2]), json!({"a": 1})] {
            let msg = json!({"jsonrpc": "2.0", "id": bad_id, "method": "health"}).to_string();
            ws_send_masked_text(&mut ws1, &msg).await;
            let reply_text = ws_read_text(&mut ws1, &mut pend1).await.unwrap();
            assert!(!reply_text.contains(&huge_id), "giant id was echoed");
            let reply: Value = serde_json::from_str(&reply_text).unwrap();
            assert_eq!(reply["id"], Value::Null);
            assert_eq!(reply["error"]["code"], -32600);
        }

        // Now a 2nd unauthenticated WS is admitted (total 2/2, pre-auth 1/1).
        let (mut ws2, head2, mut pend2) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head2.starts_with("HTTP/1.1 101"), "{head2}");

        // 3rd WS (even with Authorization header) exceeds total cap (2) -> 503.
        let (_s, total_full, _) = ws_handshake(
            addr,
            &addr.to_string(),
            "Authorization: Bearer ws-secret\r\n",
        )
        .await;
        assert!(total_full.starts_with("HTTP/1.1 503"), "{total_full}");

        // Sending a > 4 KiB frame on pre-auth ws2 gets -32600 with id: null and closes socket.
        let oversized_preauth = format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"auth","params":{{"token":"{}"}}}}"#,
            "a".repeat(WS_PREAUTH_MAX_FRAME_BYTES)
        );
        ws_send_masked_text(&mut ws2, &oversized_preauth).await;
        let err_reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws2, &mut pend2).await.unwrap()).unwrap();
        assert_eq!(err_reply["id"], Value::Null);
        assert_eq!(err_reply["error"]["code"], -32600);
        assert!(ws_read_text(&mut ws2, &mut pend2).await.is_none());

        drop(ws2);
        drop(ws1);
        server.abort();

        // Unauthenticated non-loopback bind rejects DNS-rebound Origin == Host.
        let (unauth_addr, unauth_server) = spawn_test_router(TestRouterOptions {
            config: GatewayConfig {
                bind: "0.0.0.0".to_owned(),
                ..GatewayConfig::default()
            },
            ..TestRouterOptions::default()
        })
        .await;
        let (_s, rebind_head, _) = ws_handshake(
            unauth_addr,
            "evil.example",
            "Origin: http://evil.example\r\n",
        )
        .await;
        assert!(rebind_head.starts_with("HTTP/1.1 403"), "{rebind_head}");
        unauth_server.abort();
    }

    #[tokio::test]
    async fn hs03_webhook_secret_alone_returns_503_for_whatsapp_and_msgraph() {
        let secret = "shared-hmac-secret";
        let (addr, server) = spawn_test_router(TestRouterOptions {
            webhook_secret: Some(Zeroizing::new(secret.to_owned())),
            ..TestRouterOptions::default()
        })
        .await;

        let wa_get = raw_http(
            addr,
            &format!(
                "GET /webhooks/whatsapp?hub.mode=subscribe&hub.verify_token={secret}&hub.challenge=ok HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(wa_get.starts_with("HTTP/1.1 503"), "{wa_get}");

        let body = r#"{"object":"whatsapp_business_account","entry":[]}"#;
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(body.as_bytes());
        let sig = hex::encode(mac.finalize().into_bytes());
        let wa_post = raw_http(
            addr,
            &format!(
                "POST /webhooks/whatsapp HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nX-Hub-Signature-256: sha256={sig}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            ),
        )
        .await;
        assert!(wa_post.starts_with("HTTP/1.1 503"), "{wa_post}");

        let graph_body = format!(r#"{{"value":[{{"clientState":"{secret}"}}]}}"#);
        let graph_post = raw_http(
            addr,
            &format!(
                "POST /webhooks/msgraph HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{graph_body}",
                graph_body.len()
            ),
        )
        .await;
        assert!(graph_post.starts_with("HTTP/1.1 503"), "{graph_post}");

        server.abort();
    }

    #[tokio::test]
    async fn hs06_and_hs16_approval_isolation_and_strict_control_action() {
        assert!(!valid_session_id("current"));
        assert!(!valid_session_id("CURRENT"));
        assert!(!valid_session_id("Current"));
        assert!(valid_session_id("sess-1"));

        // HS-16: unrecognized /approve tokens fail closed to ControlAction::None.
        assert_eq!(
            control_action("/approve"),
            ControlAction::Approve(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            control_action("/approve once"),
            ControlAction::Approve(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            control_action("/approve 1"),
            ControlAction::Approve(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            control_action("/approve deny"),
            ControlAction::Approve(ApprovalChoice::Deny)
        );
        assert_eq!(
            control_action("/approve no"),
            ControlAction::Approve(ApprovalChoice::Deny)
        );
        assert_eq!(
            control_action("/approve reject"),
            ControlAction::Approve(ApprovalChoice::Deny)
        );
        assert_eq!(
            control_action("/approve session"),
            ControlAction::Approve(ApprovalChoice::ApproveSession)
        );
        assert_eq!(
            control_action("/approve always"),
            ControlAction::Approve(ApprovalChoice::ApproveAlways)
        );
        assert_eq!(
            control_action("/approve all always"),
            ControlAction::ApproveAll(ApprovalChoice::ApproveAlways)
        );
        assert_eq!(
            control_action("/approve all session"),
            ControlAction::ApproveAll(ApprovalChoice::ApproveSession)
        );
        assert_eq!(
            control_action("/approve all"),
            ControlAction::ApproveAll(ApprovalChoice::ApproveOnce)
        );
        for unknown in [
            "/approve cancel",
            "/approve stop",
            "/approve not-now",
            "/approve once extra",
            "/approve all invalid",
            "/approve all always extra",
        ] {
            assert_eq!(control_action(unknown), ControlAction::None, "{unknown}");
        }

        // HS-06: alias overwrite across distinct sessions refused; cross-session /approve blocked.
        let broker = Arc::new(GatewayApprovalBroker::new());
        let mut victim_rx = broker.register("victim-session");
        broker.associate_call_id("victim-session", "shared-call");
        broker.associate_call_id("attacker-session", "shared-call");
        assert!(!broker.respond_for_session(
            "attacker-session",
            "shared-call",
            ApprovalChoice::ApproveOnce
        ));
        assert!(!broker.respond_for_session("current", "current", ApprovalChoice::ApproveOnce));

        let controls = Arc::new(TurnControls::default());
        let agent: Arc<dyn GatewayAgent> = Arc::new(NoopAgent);
        for spoofed in ["current", "shared-call"] {
            let out = run_controlled_turn_traced(
                Arc::clone(&agent),
                Arc::clone(&controls),
                Some(Arc::clone(&broker)),
                SessionId(spoofed.to_owned()),
                "/approve".to_owned(),
                None,
                None,
                None,
            )
            .await
            .unwrap();
            assert_eq!(out.content, "No approval prompt is pending.", "{spoofed}");
            assert!(victim_rx.try_recv().is_err(), "{spoofed} resolved victim");
        }

        // WS approval.respond rejects missing/unscoped "current" and scopes "current" to session_id.
        let (addr, server) = spawn_test_router(TestRouterOptions {
            approval_broker: Some(Arc::clone(&broker)),
            ..TestRouterOptions::default()
        })
        .await;
        let (mut ws, head, mut pend) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        for (id, params) in [
            (1, json!({"choice": "approve_once"})),
            (
                2,
                json!({"approval_id": "current", "choice": "approve_once"}),
            ),
            (
                3,
                json!({"approval_id": "shared-call", "session_id": "current", "choice": "approve_once"}),
            ),
            (4, json!({"approval_id": 123, "choice": "approve_once"})),
        ] {
            let msg =
                json!({"jsonrpc": "2.0", "id": id, "method": "approval.respond", "params": params})
                    .to_string();
            ws_send_masked_text(&mut ws, &msg).await;
            let reply: Value =
                serde_json::from_str(&ws_read_text(&mut ws, &mut pend).await.unwrap()).unwrap();
            assert_eq!(reply["error"]["code"], -32602, "id={id}: {reply}");
        }

        // Scoped to attacker-session does not resolve victim-session.
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "approval.respond",
            "params": {"approval_id": "current", "session_id": "attacker-session", "choice": "approve_once"}
        })
        .to_string();
        ws_send_masked_text(&mut ws, &msg).await;
        let reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws, &mut pend).await.unwrap()).unwrap();
        assert_eq!(reply["result"]["accepted"], false);
        assert!(victim_rx.try_recv().is_err());

        // Scoped to victim-session resolves victim-session.
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "approval.respond",
            "params": {"approval_id": "current", "session_id": "victim-session", "choice": "approve_once"}
        })
        .to_string();
        ws_send_masked_text(&mut ws, &msg).await;
        let reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws, &mut pend).await.unwrap()).unwrap();
        assert_eq!(reply["result"]["accepted"], true);
        assert_eq!(victim_rx.await.unwrap(), ApprovalChoice::ApproveOnce);

        server.abort();
    }

    #[tokio::test]
    async fn webhook_actor_denial_leaves_restricted_approval_pending() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let restricted = || {
            ApprovalAudience::for_chat_type("group")
                .with_approvers(vec!["allowed-actor".to_owned()], true)
        };
        let denied_session = webhook_session(
            "webhook",
            "disallowed-actor",
            Some("shared-room"),
            Some("group"),
        );
        let mut denied_pending = broker.register_scoped_for_audience(
            "restricted-approval",
            denied_session.as_str(),
            true,
            true,
            "",
            restricted(),
        );
        assert_eq!(broker.pending_count(), 1);

        let (addr, server) = spawn_test_router(TestRouterOptions {
            approval_broker: Some(Arc::clone(&broker)),
            webhook_secret: Some(Zeroizing::new("shared-sec".to_owned())),
            config: GatewayConfig {
                allow_from: vec![
                    "webhook:disallowed-actor".to_owned(),
                    "webhook:allowed-actor".to_owned(),
                ],
                ..GatewayConfig::default()
            },
            ..TestRouterOptions::default()
        })
        .await;
        let timestamp = OffsetDateTime::now_utc().unix_timestamp().to_string();
        let denied_request = json!({
            "sender_id": "disallowed-actor",
            "event_id": "approval-denied-1",
            "chat_id": "shared-room",
            "chat_type": "group",
            "text": "/approve"
        })
        .to_string();
        let denied_headers = canonical_headers(
            "shared-sec",
            "webhook",
            &timestamp,
            Some("approval-denied-1"),
            &denied_request,
        );
        let (status, denied_response) =
            raw_http_post(addr, "/webhooks/webhook", &denied_request, &denied_headers).await;
        assert_eq!(status, 403);
        let denied: Value = serde_json::from_str(&denied_response).unwrap();
        assert_eq!(denied["resolved"], false, "{denied}");
        assert_eq!(broker.pending_count(), 1);
        assert!(matches!(
            denied_pending.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));

        // Webhook sessions are sender-scoped, so the allowed actor's signed
        // request parks its own prompt after the denied one is dropped.
        drop(denied_pending);
        let allowed_session = webhook_session(
            "webhook",
            "allowed-actor",
            Some("shared-room"),
            Some("group"),
        );
        let mut allowed_pending = broker.register_scoped_for_audience(
            "restricted-approval",
            allowed_session.as_str(),
            true,
            true,
            "",
            restricted(),
        );
        assert_eq!(broker.pending_count(), 1);
        let allowed_request = json!({
            "sender_id": "allowed-actor",
            "event_id": "approval-allowed-1",
            "chat_id": "shared-room",
            "chat_type": "group",
            "text": "/approve"
        })
        .to_string();
        let allowed_headers = canonical_headers(
            "shared-sec",
            "webhook",
            &timestamp,
            Some("approval-allowed-1"),
            &allowed_request,
        );
        let (status, allowed_response) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &allowed_request,
            &allowed_headers,
        )
        .await;
        assert_eq!(status, 200);
        let allowed: Value = serde_json::from_str(&allowed_response).unwrap();
        assert_eq!(allowed["resolved"], true, "{allowed}");
        assert_eq!(
            allowed_pending.try_recv().unwrap(),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(broker.pending_count(), 0);
        server.abort();
    }

    #[tokio::test]
    async fn actorless_ws_approval_respond_denial_leaves_restricted_approval_pending() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let mut pending = broker.register_scoped_for_audience(
            "restricted-approval",
            "ws-shared-session",
            true,
            true,
            "",
            ApprovalAudience::for_chat_type("group")
                .with_approvers(vec!["allowed-actor".to_owned()], true),
        );
        let (addr, server) = spawn_test_router(TestRouterOptions {
            approval_broker: Some(Arc::clone(&broker)),
            ..TestRouterOptions::default()
        })
        .await;
        let (mut ws, head, mut incoming) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let reply = ws_rpc_call(
            &mut ws,
            &mut incoming,
            1,
            "approval.respond",
            json!({
                "session_id": "ws-shared-session",
                "approval_id": "restricted-approval",
                "choice": "approve_once"
            }),
        )
        .await;
        assert_eq!(reply["result"]["accepted"], false, "{reply}");
        assert!(matches!(
            pending.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(broker.pending_count(), 1);
        drop(ws);
        server.abort();
    }

    fn sign_hmac_bytes(secret: &str, bytes: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(bytes);
        hex::encode(mac.finalize().into_bytes())
    }

    async fn raw_http_post(
        addr: SocketAddr,
        path: &str,
        body: &str,
        headers: &[(&str, String)],
    ) -> (u16, String) {
        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (name, value) in headers {
            use std::fmt::Write as _;
            let _ = write!(req, "{name}: {value}\r\n");
        }
        req.push_str("\r\n");
        req.push_str(body);
        let raw = raw_http(addr, &req).await;
        let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        (status, resp_body.to_owned())
    }

    fn canonical_headers(
        secret: &str,
        platform: &str,
        timestamp: &str,
        event_id: Option<&str>,
        body: &str,
    ) -> Vec<(&'static str, String)> {
        let sig = sign_hmac_bytes(
            secret,
            &canonical_webhook_signing_bytes(platform, timestamp, event_id, body.as_bytes()),
        );
        let mut out = vec![
            ("x-hermes-signature", sig),
            ("x-webhook-timestamp", timestamp.to_owned()),
        ];
        if let Some(id) = event_id {
            out.push(("x-event-id", id.to_owned()));
        }
        out
    }

    struct CountingAgent(Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl GatewayAgent for CountingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(TurnOutput {
                content: format!("ok:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    struct FailingProfileAgent {
        detail: String,
        profile_secrets: Arc<SecretScope>,
    }

    #[async_trait]
    impl GatewayAgent for FailingProfileAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Err(HermesError::Validation(self.detail.clone()))
        }

        fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
            Some(Arc::clone(&self.profile_secrets))
        }
    }

    struct ScriptedSecretAgent {
        events: Vec<AgentEvent>,
        answer: String,
        profile_secrets: Arc<SecretScope>,
    }

    #[async_trait]
    impl GatewayAgent for ScriptedSecretAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            if let Some(events) = events {
                for event in &self.events {
                    events.send(event.clone()).await.map_err(|_| {
                        HermesError::Cancelled("scripted stream receiver closed".to_owned())
                    })?;
                }
            }
            Ok(TurnOutput {
                content: self.answer.clone(),
                usage: TokenUsage::default(),
            })
        }

        fn streams_events(&self) -> bool {
            !self.events.is_empty()
        }

        fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
            Some(Arc::clone(&self.profile_secrets))
        }
    }

    fn test_secret_scope(key: &str, value: &str) -> SecretScope {
        let mut scope = SecretScope::in_memory();
        scope.set(key, value).unwrap();
        scope
    }

    struct GateAgent {
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl GatewayAgent for GateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(TurnOutput {
                content: "done".to_owned(),
                usage: TokenUsage::default(),
            })
        }
    }

    async fn spawn_hs04_router() -> (
        SocketAddr,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs04-pairing").unwrap()));
        {
            let mut gate = pairing.lock().unwrap();
            for (platform, sender) in [
                ("telegram", "100"),
                ("slack", "100"),
                ("whatsapp", "15550001"),
                ("msgraph", "user-1"),
            ] {
                let code = gate.issue_code().unwrap();
                gate.pair(platform, sender, &code).unwrap();
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let config = GatewayConfig {
            allow_from: vec!["bare-alice".to_owned(), "webhook:scoped-bob".to_owned()],
            whatsapp_phone_number_id: Some("phone-123".to_owned()),
            msgraph_tenant_id: Some("tenant-abc".to_owned()),
            ..GatewayConfig::default()
        };
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(CountingAgent(Arc::clone(&calls))),
            pairing,
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("shared-sec".to_owned())),
                whatsapp_app_secret: Some(Zeroizing::new("wa-sec".to_owned())),
                msgraph_client_state: Some(Zeroizing::new("ms-state".to_owned())),
                config,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, calls, server)
    }

    #[tokio::test]
    async fn openai_non_streaming_response_redacts_gateway_and_profile_secrets() {
        let gateway_secret = ["gateway-http-", "value-", "123456"].concat();
        let profile_secret = ["profile-http-", "value-", "654321"].concat();
        let profile_scope = test_secret_scope("PROFILE_HTTP_SECRET", &profile_secret);
        let runtime = build_runtime_for_test_with_options(
            Arc::new(ScriptedSecretAgent {
                events: Vec::new(),
                answer: format!("answer {gateway_secret} {profile_secret} complete"),
                profile_secrets: Arc::new(profile_scope),
            }),
            test_pairing(),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new(gateway_secret.clone())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (addr, server) = spawn_runtime_router(runtime).await;
        let request = json!({
            "model": "hermes",
            "messages": [{ "role": "user", "content": "hello" }]
        })
        .to_string();
        let (status, body) = raw_http_post(addr, "/v1/chat/completions", &request, &[]).await;
        assert_eq!(status, 200, "{body}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["object"], "chat.completion");
        assert_eq!(
            response["choices"][0]["message"]["content"],
            "answer [REDACTED] [REDACTED] complete"
        );
        assert!(!body.contains(&gateway_secret), "{body}");
        assert!(!body.contains(&profile_secret), "{body}");
        server.abort();
    }

    #[tokio::test]
    async fn openai_sse_redacts_gateway_and_profile_secrets_split_across_deltas() {
        let gateway_secret = ["gateway-sse-", "value-", "123456"].concat();
        let profile_secret = ["profile-sse-", "value-", "654321"].concat();
        let gateway_scope = test_secret_scope("GATEWAY_SSE_SECRET", &gateway_secret);
        let profile_scope = test_secret_scope("PROFILE_SSE_SECRET", &profile_secret);
        let expected_scopes = vec![gateway_scope, profile_scope.clone()];
        let prefix = "streaming prefix ".repeat(16);
        let tail = " streaming suffix ".repeat(16);
        let gateway_split = gateway_secret.len() / 2;
        let profile_split = profile_secret.len() / 2;
        let answer = format!("{prefix}{gateway_secret} {profile_secret}{tail}");
        let events = vec![
            AgentEvent::TextDelta { delta: prefix },
            AgentEvent::TextDelta {
                delta: gateway_secret[..gateway_split].to_owned(),
            },
            AgentEvent::TextDelta {
                delta: format!(
                    "{} {}",
                    &gateway_secret[gateway_split..],
                    &profile_secret[..profile_split]
                ),
            },
            AgentEvent::TextDelta {
                delta: format!("{}{}", &profile_secret[profile_split..], tail),
            },
        ];
        let runtime = build_runtime_for_test_with_options(
            Arc::new(ScriptedSecretAgent {
                events,
                answer: answer.clone(),
                profile_secrets: Arc::new(profile_scope),
            }),
            test_pairing(),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new(gateway_secret.clone())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (addr, server) = spawn_runtime_router(runtime).await;
        let request = json!({
            "model": "hermes",
            "stream": true,
            "messages": [{ "role": "user", "content": "hello" }]
        })
        .to_string();
        let (status, body) = raw_http_post(addr, "/v1/chat/completions", &request, &[]).await;
        assert_eq!(status, 200, "{body}");
        let mut streamed = String::new();
        let mut done = false;
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                done = true;
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            if let Some(text) = chunk["choices"][0]["delta"]["content"].as_str() {
                streamed.push_str(text);
            }
        }
        assert!(done, "{body}");
        let expected = redact_text_with_ordered_scopes(&answer, &expected_scopes);
        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 2);
        assert!(!body.contains(&gateway_secret), "{body}");
        assert!(!body.contains(&profile_secret), "{body}");
        assert!(!streamed.contains(&gateway_secret[..gateway_split]));
        assert!(!streamed.contains(&profile_secret[..profile_split]));
        server.abort();
    }

    #[tokio::test]
    async fn live_webhook_http_response_redacts_gateway_and_profile_secrets() {
        let gateway_secret = ["gateway-webhook-", "value-", "123456"].concat();
        let profile_secret = ["profile-webhook-", "value-", "654321"].concat();
        let profile_scope = test_secret_scope("PROFILE_WEBHOOK_SECRET", &profile_secret);
        let runtime = build_runtime_for_test_with_options(
            Arc::new(ScriptedSecretAgent {
                events: Vec::new(),
                answer: format!("hook {gateway_secret} {profile_secret} done"),
                profile_secrets: Arc::new(profile_scope),
            }),
            test_pairing(),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new(gateway_secret.clone())),
                config: GatewayConfig {
                    allow_from: vec!["webhook:alice".to_owned()],
                    ..GatewayConfig::default()
                },
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let store = Arc::clone(&runtime.store);
        let (addr, server) = spawn_runtime_router(runtime).await;
        let timestamp = OffsetDateTime::now_utc().unix_timestamp().to_string();
        let body = json!({
            "sender_id": "alice",
            "event_id": "live-redaction",
            "text": "hello"
        })
        .to_string();
        let headers = canonical_headers(
            &gateway_secret,
            "webhook",
            &timestamp,
            Some("live-redaction"),
            &body,
        );
        let (status, body) = raw_http_post(addr, "/webhooks/webhook", &body, &headers).await;
        assert_eq!(status, 200, "{body}");
        assert!(!body.contains(&gateway_secret), "{body}");
        assert!(!body.contains(&profile_secret), "{body}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["outcome"], "accepted");
        assert_eq!(response["response"], "hook [REDACTED] [REDACTED] done");

        let (_, _, reply_json, _) = store
            .load_webhook_event_reply("webhook", "live-redaction")
            .unwrap()
            .unwrap();
        let reply_json = reply_json.unwrap();
        assert!(!reply_json.contains(&gateway_secret), "{reply_json}");
        assert!(!reply_json.contains(&profile_secret), "{reply_json}");
        assert!(reply_json.contains("[REDACTED]"), "{reply_json}");
        server.abort();
    }

    #[tokio::test]
    async fn native_ws_stream_and_completed_replay_redact_gateway_and_profile_secrets() {
        let gateway_secret = ["gateway-ws-", "value-", "123456"].concat();
        let profile_secret = ["profile-ws-", "value-", "654321"].concat();
        let gateway_scope = test_secret_scope("GATEWAY_WS_SECRET", &gateway_secret);
        let profile_scope = test_secret_scope("PROFILE_WS_SECRET", &profile_secret);
        let expected_scopes = vec![gateway_scope, profile_scope.clone()];
        let prefix = "native stream prefix ".repeat(12);
        let tail = " native stream tail marker";
        let gateway_split = gateway_secret.len() / 2;
        let profile_split = profile_secret.len() / 2;
        let answer = format!("{prefix}{gateway_secret} {profile_secret}{tail}");
        let reasoning = format!("{profile_secret} reasoning tail {}", "r".repeat(160));
        let events = vec![
            AgentEvent::Status {
                level: "info".to_owned(),
                message: format!("status {gateway_secret}"),
            },
            AgentEvent::TextDelta { delta: prefix },
            AgentEvent::ReasoningDelta { delta: reasoning },
            AgentEvent::TextDelta {
                delta: gateway_secret[..gateway_split].to_owned(),
            },
            AgentEvent::TextDelta {
                delta: format!(
                    "{} {}",
                    &gateway_secret[gateway_split..],
                    &profile_secret[..profile_split]
                ),
            },
            AgentEvent::TextDelta {
                delta: format!("{}{}", &profile_secret[profile_split..], tail),
            },
        ];
        let runtime = build_runtime_for_test_with_options(
            Arc::new(ScriptedSecretAgent {
                events,
                answer: answer.clone(),
                profile_secrets: Arc::new(profile_scope),
            }),
            test_pairing(),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new(gateway_secret.clone())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "native-redaction-session");
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "turn.send",
            "params": {
                "session_id": "native-redaction-session",
                "prompt": "stream secrets"
            }
        })
        .to_string();
        ws_send_masked_text(&mut socket, &request).await;

        let mut streamed = String::new();
        let mut reasoning = String::new();
        let mut saw_status = false;
        let mut detached_response = None;
        for _ in 0..200 {
            let raw = ws_read_text(&mut socket, &mut pending).await.unwrap();
            assert!(!raw.contains(&gateway_secret), "{raw}");
            assert!(!raw.contains(&profile_secret), "{raw}");
            let value: Value = serde_json::from_str(&raw).unwrap();
            if value["method"] == "event" {
                let event = &value["params"]["event"];
                match event["type"].as_str() {
                    Some("text_delta") => {
                        if let Some(delta) = event["delta"].as_str() {
                            streamed.push_str(delta);
                        }
                    }
                    Some("reasoning_delta") => {
                        let delta = event["delta"].as_str().unwrap_or_default();
                        assert!(!delta.contains(&profile_secret), "{delta}");
                        reasoning.push_str(delta);
                    }
                    Some("status") => {
                        let message = event["message"].as_str().unwrap_or_default();
                        assert!(!message.contains(&gateway_secret), "{message}");
                        assert!(message.contains("[REDACTED]"), "{message}");
                        saw_status = true;
                    }
                    _ => {}
                }
            } else if value["id"] == json!(1) {
                if let Some(error) = value.get("error") {
                    panic!("turn.send failed: {error}");
                }
                detached_response = value["result"]["response"].as_str().map(str::to_owned);
            }
            if detached_response.is_some()
                && streamed.contains("native stream tail marker")
                && reasoning.contains("reasoning tail")
                && saw_status
            {
                break;
            }
        }
        assert!(!reasoning.contains(&profile_secret), "{reasoning}");
        assert!(reasoning.contains("[REDACTED]"), "{reasoning}");
        assert!(reasoning.contains("reasoning tail"), "{reasoning}");

        let expected = redact_text_with_ordered_scopes(&answer, &expected_scopes);
        let detached_response =
            detached_response.unwrap_or_else(|| panic!("detached completion response missing"));
        assert_eq!(detached_response, expected);
        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 2);
        drop(socket);

        let (mut replay, replay_head, mut replay_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(replay_head.starts_with("HTTP/1.1 101"), "{replay_head}");
        let mut completed = None;
        for id in 2_i64..200 {
            let response = ws_rpc_call(
                &mut replay,
                &mut replay_pending,
                id,
                "turn.subscribe",
                json!({ "session_id": "native-redaction-session" }),
            )
            .await;
            if response["result"]["status"] == "completed" {
                completed = Some(response);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let completed = completed.unwrap_or_else(|| panic!("completed replay response missing"));
        assert_eq!(completed["result"]["response"], expected.as_str());
        let serialized = completed.to_string();
        assert!(!serialized.contains(&gateway_secret), "{serialized}");
        assert!(!serialized.contains(&profile_secret), "{serialized}");
        drop(replay);
        server.abort();
    }

    #[tokio::test]
    async fn hs04_webhook_binds_platform_timestamp_and_allow_from() {
        let (addr, calls, server) = spawn_hs04_router().await;
        let ts = OffsetDateTime::now_utc().unix_timestamp().to_string();

        // Missing timestamp -> 401 even with legacy raw signature.
        let body = json!({"sender_id": "scoped-bob", "event_id": "e1", "text": "hi"}).to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &body,
            &[(
                "x-hermes-signature",
                sign_hmac_bytes("shared-sec", body.as_bytes()),
            )],
        )
        .await;
        assert_eq!(status, 401);

        // Signature for `telegram` replayed against `slack` -> 401.
        let cross = json!({"event": {"user": "100", "text": "hi"}, "event_id": "x1", "update_id": "x1", "message": {"from": {"id": "100"}, "text": "hi"}}).to_string();
        let tg_headers = canonical_headers("shared-sec", "telegram", &ts, None, &cross);
        let (status, _) = raw_http_post(addr, "/webhooks/slack", &cross, &tg_headers).await;
        assert_eq!(status, 401);

        // `allow_from` ignores bare IDs and scopes `platform:sender_id` to that platform only.
        let bare = json!({"sender_id": "bare-alice", "event_id": "a1", "text": "hi"}).to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &bare,
            &canonical_headers("shared-sec", "webhook", &ts, None, &bare),
        )
        .await;
        assert_eq!(status, 403);
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &body,
            &canonical_headers("shared-sec", "webhook", &ts, None, &body),
        )
        .await;
        assert_eq!(status, 200);
        let slack_bob =
            json!({"user_id": "scoped-bob", "event_id": "sb1", "text": "hi"}).to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/slack",
            &slack_bob,
            &canonical_headers("shared-sec", "slack", &ts, None, &slack_bob),
        )
        .await;
        assert_eq!(status, 403);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        server.abort();
    }

    fn durable_webhook_runtime(
        home: &StdPath,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(CountingAgent(calls)),
            Arc::new(Mutex::new(
                PairingGate::new(b"durable-webhook-pairing").unwrap(),
            )),
            TestRouterOptions {
                hermes_home: Some(home.to_path_buf()),
                config: GatewayConfig {
                    allow_from: vec!["webhook:alice".to_owned(), "webhook:bob".to_owned()],
                    ..GatewayConfig::default()
                },
                ..TestRouterOptions::default()
            },
        )
        .unwrap()
    }

    fn durable_webhook_message(event_id: &str, text: &str) -> WebhookMessage {
        durable_webhook_message_for_sender(event_id, "alice", text)
    }

    fn durable_webhook_message_for_sender(
        event_id: &str,
        sender_id: &str,
        text: &str,
    ) -> WebhookMessage {
        WebhookMessage {
            origin: SessionOrigin {
                user_id: Some(sender_id.to_owned()),
                chat_id: Some("chat-1".to_owned()),
                chat_type: Some("private".to_owned()),
            },
            event_id: Some(event_id.to_owned()),
            text: text.to_owned(),
            chat_type: Some("private".to_owned()),
        }
    }

    async fn durable_response_json(response: Response) -> Value {
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    #[tokio::test]
    async fn webhook_lease_heartbeat_renews_until_guard_drop() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let created_at = OffsetDateTime::now_utc().unix_timestamp().saturating_sub(1);
        assert_eq!(
            store
                .claim_webhook_event("webhook", "heartbeat", created_at, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        let heartbeat = WebhookLeaseHeartbeatGuard::new(
            Arc::clone(&store),
            Arc::new(tokio::sync::Semaphore::new(1)),
            "webhook",
            "heartbeat",
            Duration::from_millis(25),
        );

        tokio::time::sleep(Duration::from_millis(100)).await;
        let (stored_created_at, renewed_at) = store
            .webhook_event_lease_timestamps_for_test("webhook", "heartbeat")
            .unwrap()
            .unwrap();
        assert_eq!(stored_created_at, created_at);
        assert!(
            renewed_at > stored_created_at,
            "active turn lease was not renewed: {stored_created_at} -> {renewed_at}"
        );

        let task = heartbeat.task.abort_handle();
        drop(heartbeat);
        tokio::time::timeout(Duration::from_secs(1), async {
            while !task.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (_, stopped_at) = store
            .webhook_event_lease_timestamps_for_test("webhook", "heartbeat")
            .unwrap()
            .unwrap();
        tokio::time::sleep(Duration::from_millis(75)).await;
        let (_, after_drop) = store
            .webhook_event_lease_timestamps_for_test("webhook", "heartbeat")
            .unwrap()
            .unwrap();
        assert_eq!(after_drop, stopped_at);
    }

    #[tokio::test]
    async fn durable_webhook_reply_is_redacted_before_sqlite() {
        let sentinel = ["durable-webhook-", "val-", "123456"].concat();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = build_runtime_for_test_with_options(
            Arc::new(CountingAgent(calls)),
            Arc::new(Mutex::new(
                PairingGate::new(b"durable-webhook-redaction").unwrap(),
            )),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new(sentinel.clone())),
                config: GatewayConfig {
                    allow_from: vec!["webhook:alice".to_owned()],
                    ..GatewayConfig::default()
                },
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (status, response) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message("redacted-reply", &sentinel),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response["response"], "ok:[REDACTED]");
        assert!(!response.to_string().contains(&sentinel));

        let (_, _, reply_json, _) = runtime
            .store
            .load_webhook_event_reply("webhook", "redacted-reply")
            .unwrap()
            .unwrap();
        let reply_json = reply_json.unwrap();
        assert!(!reply_json.contains(&sentinel), "{reply_json}");
        assert!(reply_json.contains("[REDACTED]"), "{reply_json}");
    }

    #[test]
    fn durable_webhook_reply_redacts_custom_secret_scopes() {
        let platform_val = ["platform-custom-", "val-", "123456"].concat();
        let profile_val = ["profile-custom-", "val-", "123456"].concat();
        let mut platform_secrets = SecretScope::in_memory();
        platform_secrets
            .set("CUSTOM_PLATFORM_SECRET", &platform_val)
            .unwrap();
        let mut profile_secrets = SecretScope::in_memory();
        profile_secrets
            .set("CUSTOM_PROFILE_SECRET", &profile_val)
            .unwrap();
        let response = json!({
            "response": format!("{platform_val} and {profile_val}"),
            "usage": TokenUsage::default(),
        });

        let reply_json = serialize_durable_webhook_reply(
            &response,
            Some(&platform_secrets),
            Some(&profile_secrets),
        )
        .unwrap();
        let persisted: Value = serde_json::from_str(&reply_json).unwrap();
        assert!(!reply_json.contains(&platform_val));
        assert!(!reply_json.contains(&profile_val));
        assert_eq!(persisted["response"], "[REDACTED] and [REDACTED]");
    }

    #[tokio::test]
    async fn failed_webhook_turn_redacts_profile_secret_before_persistence() {
        let home = tempfile::tempdir().unwrap();
        let profile_val = ["profile-failure-", "val-", "123456"].concat();
        let mut profile_secrets = SecretScope::in_memory();
        profile_secrets
            .set("PROFILE_FAILURE_VALUE", &profile_val)
            .unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(FailingProfileAgent {
                detail: format!("turn failed with {profile_val}"),
                profile_secrets: Arc::new(profile_secrets),
            }),
            Arc::new(Mutex::new(
                PairingGate::new(b"durable-webhook-failure").unwrap(),
            )),
            TestRouterOptions {
                hermes_home: Some(home.path().to_path_buf()),
                config: GatewayConfig {
                    allow_from: vec!["webhook:alice".to_owned()],
                    ..GatewayConfig::default()
                },
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        let response = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message("profile-secret-failure", "fail this turn"),
        )
        .await
        .unwrap_err();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response_body = durable_response_json(response).await;
        let http_detail = response_body["error"]["message"].as_str().unwrap();
        assert!(!http_detail.contains(&profile_val));
        assert!(http_detail.contains("[REDACTED]"));

        let snapshot = std::fs::read_to_string(home.path().join(DELIVERY_LEDGER_FILENAME)).unwrap();
        assert!(!snapshot.contains(&profile_val));
        let restored = hermes_platforms::DeliveryLedger::from_json(&snapshot).unwrap();
        let record = restored
            .get("webhook", "webhook:profile-secret-failure")
            .unwrap();
        assert_eq!(record.status, hermes_platforms::DeliveryStatus::Failed);
        let detail = record.error.as_deref().unwrap();
        assert!(!detail.contains(&profile_val));
        assert!(detail.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn deleted_session_webhook_replay_omits_cached_reply() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));
        let message = durable_webhook_message("deleted-session-reply", "private reply");
        let (status, _) = dispatch_webhook_message(&runtime, "webhook", &message)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);

        let session_id = webhook_session("webhook", "alice", Some("chat-1"), Some("private"));
        assert!(runtime.store.delete_session(&session_id).unwrap());
        let (turn_status, delivery_status, reply_json, destination) = runtime
            .store
            .load_webhook_event_reply("webhook", "deleted-session-reply")
            .unwrap()
            .unwrap();
        assert_eq!(turn_status, WebhookEventStatus::Completed);
        assert_eq!(delivery_status, "persisted");
        assert_eq!(reply_json, None);
        assert_eq!(destination.as_deref(), Some(session_id.as_str()));

        let (status, duplicate) = dispatch_webhook_message(&runtime, "webhook", &message)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            duplicate,
            json!({ "duplicate": true, "delivery_status": "persisted" })
        );
        assert!(duplicate.get("cached_response").is_none());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn duplicate_webhook_recovers_lost_response_without_rerunning_turn() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));

        let first = process_webhook_message(
            &runtime,
            "webhook",
            durable_webhook_message("lost-response", "durable prompt"),
        )
        .await;
        assert_eq!(first.status(), StatusCode::OK);
        let first = durable_response_json(first).await;
        assert_eq!(first["outcome"], "accepted");
        assert_eq!(first["response"], "ok:durable prompt");

        let duplicate = process_webhook_message(
            &runtime,
            "webhook",
            durable_webhook_message("lost-response", "durable prompt"),
        )
        .await;
        assert_eq!(duplicate.status(), StatusCode::OK);
        let duplicate = durable_response_json(duplicate).await;
        assert_eq!(duplicate["duplicate"], true);
        assert_eq!(duplicate["outcome"], "duplicate");
        assert_eq!(duplicate["event_id"], "lost-response");
        assert_eq!(duplicate["delivery_status"], "persisted");
        assert_eq!(
            duplicate["cached_response"]["response"],
            "ok:durable prompt"
        );
        assert_eq!(
            duplicate["cached_response"]["usage"], first["usage"],
            "the durable replay must preserve usage"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a duplicate must recover without another model turn"
        );

        let (_, delivery_status, reply_json, _) = runtime
            .store
            .load_webhook_event_reply("webhook", "lost-response")
            .unwrap()
            .unwrap();
        assert_eq!(delivery_status, "persisted");
        assert_eq!(
            serde_json::from_str::<Value>(&reply_json.unwrap()).unwrap()["response"],
            "ok:durable prompt"
        );
    }

    #[tokio::test]
    async fn duplicate_webhook_recovery_is_principal_bound() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));
        let (status, _) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message_for_sender("shared-event", "alice", "private reply"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);

        let (status, cross_principal) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message_for_sender("shared-event", "bob", "private reply"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cross_principal, json!({ "duplicate": true }));

        let (status, pairing) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message_for_sender("shared-event", "charlie", "/pair INVALID"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(pairing, json!({ "duplicate": true }));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn failed_duplicate_reveals_status_only_to_original_principal() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));
        let principal = webhook_session("webhook", "alice", Some("chat-1"), Some("private"));
        let now = OffsetDateTime::now_utc().unix_timestamp();
        assert_eq!(
            runtime
                .store
                .claim_webhook_event("webhook", "failed-turn", now, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            runtime
                .store
                .finish_webhook_event_with_reply(
                    "webhook",
                    "failed-turn",
                    WebhookEventStatus::Failed,
                    now + 1,
                    None,
                    "failed",
                    &principal,
                )
                .unwrap()
        );

        let (status, same_principal) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message("failed-turn", "retry"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            same_principal,
            json!({ "duplicate": true, "delivery_status": "failed" })
        );
        assert!(same_principal.get("cached_response").is_none());

        let (status, different_principal) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message_for_sender("failed-turn", "bob", "retry"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(different_principal, json!({ "duplicate": true }));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn legacy_unknown_duplicate_is_principal_bound() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));
        let principal = webhook_session("webhook", "alice", Some("chat-1"), Some("private"));
        let now = OffsetDateTime::now_utc().unix_timestamp();
        assert_eq!(
            runtime
                .store
                .claim_webhook_event("webhook", "historical-turn", now, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            runtime
                .store
                .finish_webhook_event_with_reply(
                    "webhook",
                    "historical-turn",
                    WebhookEventStatus::Completed,
                    now + 1,
                    None,
                    "legacy_unknown",
                    &principal,
                )
                .unwrap()
        );

        let (status, same_principal) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message("historical-turn", "retry"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            same_principal,
            json!({ "duplicate": true, "delivery_status": "legacy_unknown" })
        );
        assert!(same_principal.get("cached_response").is_none());

        let (status, cross_principal) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message_for_sender("historical-turn", "bob", "retry"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cross_principal, json!({ "duplicate": true }));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn oversized_webhook_reply_persists_valid_json_and_recovers() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));
        let prompt = "\u{4E2D}\"".repeat(hermes_storage::MAX_WEBHOOK_REPLY_BYTES / 4);
        let message = durable_webhook_message("oversized-reply", &prompt);
        let (status, response) = dispatch_webhook_message(&runtime, "webhook", &message)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert!(
            response["response"].as_str().unwrap().len() > hermes_storage::MAX_WEBHOOK_REPLY_BYTES
        );

        let principal = webhook_session("webhook", "alice", Some("chat-1"), Some("private"));
        let (turn_status, delivery_status, reply_json, destination) = runtime
            .store
            .load_webhook_event_reply("webhook", "oversized-reply")
            .unwrap()
            .unwrap();
        assert_eq!(turn_status, WebhookEventStatus::Completed);
        assert_eq!(delivery_status, "persisted");
        assert_eq!(destination.as_deref(), Some(principal.as_str()));
        let reply_json = reply_json.unwrap();
        assert!(reply_json.len() <= hermes_storage::MAX_WEBHOOK_REPLY_BYTES);
        let persisted: Value = serde_json::from_str(&reply_json).unwrap();
        assert_eq!(persisted["truncated"], true);
        assert_eq!(persisted["usage"], response["usage"]);
        assert!(
            persisted["response"].as_str().unwrap().len()
                < response["response"].as_str().unwrap().len()
        );

        let (status, duplicate) = dispatch_webhook_message(&runtime, "webhook", &message)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(duplicate["delivery_status"], "persisted");
        assert_eq!(duplicate["cached_response"], persisted);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn durable_webhook_delivery_ledger_persists_with_0600_and_reloads() {
        let home = tempfile::tempdir().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = durable_webhook_runtime(home.path(), Arc::clone(&calls));
        let (status, _) = dispatch_webhook_message(
            &runtime,
            "webhook",
            &durable_webhook_message("ledger-event", "persist this"),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        let (_, sqlite_delivery_status, _, _) = runtime
            .store
            .load_webhook_event_reply("webhook", "ledger-event")
            .unwrap()
            .unwrap();
        assert_eq!(sqlite_delivery_status, "persisted");

        let path = home.path().join(DELIVERY_LEDGER_FILENAME);
        let snapshot = std::fs::read_to_string(&path).unwrap();
        let restored = hermes_platforms::DeliveryLedger::from_json(&snapshot).unwrap();
        assert_eq!(restored.len(), 1);
        let record = restored.get("webhook", "webhook:ledger-event").unwrap();
        assert_eq!(record.status, hermes_platforms::DeliveryStatus::Persisted);
        let destination = webhook_session("webhook", "alice", Some("chat-1"), Some("private"));
        assert_eq!(record.destination.as_deref(), Some(destination.as_str()));
        assert_eq!(record.error, None);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }

        let reloaded = durable_webhook_runtime(
            home.path(),
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        );
        let durable = reloaded.delivery_ledger.as_ref().unwrap().lock().unwrap();
        assert_eq!(durable.ledger.len(), 1);
        assert_eq!(
            durable
                .ledger
                .get("webhook", "webhook:ledger-event")
                .unwrap()
                .status,
            hermes_platforms::DeliveryStatus::Persisted
        );
    }

    #[test]
    fn slack_origin_normalizes_group_dm_and_missing_metadata() {
        let group = webhook_origin(
            "slack",
            &json!({"event": {"user": "U1", "channel": "C123", "channel_type": "channel"}}),
        );
        assert_eq!(group.chat_id.as_deref(), Some("C123"));
        assert_eq!(group.chat_type.as_deref(), Some("group"));
        let dm = webhook_origin(
            "slack",
            &json!({"event": {"user": "U1", "channel": "D123"}}),
        );
        assert_eq!(dm.chat_type.as_deref(), Some("dm"));
        let missing = webhook_origin("slack", &json!({"event": {"user": "U1"}}));
        assert_eq!(missing.user_id.as_deref(), Some("U1"));
        assert_eq!(missing.chat_id, None);
        assert_eq!(missing.chat_type, None);
    }

    #[tokio::test]
    async fn slack_turn_records_its_session_origin_before_running() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"origin-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing.lock().unwrap().pair("slack", "U1", &code).unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let payload = json!({
            "event": {"user": "U1", "channel": "C123", "channel_type": "channel", "text": "hello"},
            "event_id": "origin-1"
        });
        let message = WebhookMessage {
            origin: webhook_origin("slack", &payload),
            chat_type: webhook_chat_type("slack", &payload),
            event_id: Some("origin-1".to_owned()),
            text: "hello".to_owned(),
        };

        let (status, _) = dispatch_webhook_message(&runtime, "slack", &message)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            store
                .get_session_origin(&webhook_session("slack", "U1", Some("C123"), Some("group"),))
                .unwrap(),
            Some(SessionOrigin {
                user_id: Some("U1".to_owned()),
                chat_id: Some("C123".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
    }

    #[tokio::test]
    async fn slack_dm_and_group_turns_use_distinct_sessions_and_origins() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"origin-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing.lock().unwrap().pair("slack", "U1", &code).unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        let dm_payload = json!({
            "event": {"user": "U1", "channel": "D123", "text": "dm turn"},
            "event_id": "origin-dm"
        });
        let group_payload = json!({
            "event": {"user": "U1", "channel": "C123", "channel_type": "channel", "text": "group turn"},
            "event_id": "origin-group"
        });
        let dm = WebhookMessage {
            origin: webhook_origin("slack", &dm_payload),
            chat_type: webhook_chat_type("slack", &dm_payload),
            event_id: Some("origin-dm".to_owned()),
            text: "dm turn".to_owned(),
        };
        let group = WebhookMessage {
            origin: webhook_origin("slack", &group_payload),
            chat_type: webhook_chat_type("slack", &group_payload),
            event_id: Some("origin-group".to_owned()),
            text: "group turn".to_owned(),
        };

        let (status, _) = dispatch_webhook_message(&runtime, "slack", &dm)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        let (status, _) = dispatch_webhook_message(&runtime, "slack", &group)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);

        let dm_session = webhook_session("slack", "U1", Some("D123"), Some("dm"));
        let group_session = webhook_session("slack", "U1", Some("C123"), Some("group"));
        assert_eq!(
            dm_session,
            webhook_session("slack", "U1", None, None),
            "DM session IDs must remain backward-compatible"
        );
        assert_ne!(dm_session, group_session);
        assert_eq!(
            store.get_session_origin(&dm_session).unwrap(),
            Some(SessionOrigin {
                user_id: Some("U1".to_owned()),
                chat_id: Some("D123".to_owned()),
                chat_type: Some("dm".to_owned()),
            })
        );
        assert_eq!(
            store.get_session_origin(&group_session).unwrap(),
            Some(SessionOrigin {
                user_id: Some("U1".to_owned()),
                chat_id: Some("C123".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
    }

    #[tokio::test]
    async fn hs04_webhook_filters_whatsapp_phone_and_msgraph_tenant() {
        let (addr, calls, server) = spawn_hs04_router().await;
        let ts = OffsetDateTime::now_utc().unix_timestamp().to_string();

        // WhatsApp `x-hermes-signature` requires timestamp + platform="whatsapp" + phone_number_id.
        let wa_missing_phone = json!({
            "entry": [{"changes": [{"value": {"messages": [{"from": "15550001", "id": "w0", "text": {"body": "hi"}}]}}]}]
        })
        .to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_missing_phone,
            &[(
                "x-hermes-signature",
                sign_hmac_bytes("wa-sec", wa_missing_phone.as_bytes()),
            )],
        )
        .await;
        assert_eq!(status, 401);
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_missing_phone,
            &canonical_headers("wa-sec", "webhook", &ts, None, &wa_missing_phone),
        )
        .await;
        assert_eq!(status, 401);
        let (status, resp) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_missing_phone,
            &canonical_headers("wa-sec", "whatsapp", &ts, None, &wa_missing_phone),
        )
        .await;
        assert_eq!(status, 202, "{resp}");
        assert!(resp.contains("\"processed\":0"), "{resp}");
        let wa_ok = json!({
            "entry": [{"changes": [{"value": {
                "metadata": {"phone_number_id": "phone-123"},
                "messages": [{"from": "15550001", "id": "w1", "text": {"body": "hi"}}]
            }}]}]
        })
        .to_string();
        let (status, resp) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_ok,
            &canonical_headers("wa-sec", "whatsapp", &ts, None, &wa_ok),
        )
        .await;
        assert_eq!(status, 200, "{resp}");

        // MS Graph filters by configured `tenantId` (case-insensitive, missing/wrong skipped).
        for tenant_opt in [None, Some("other-tenant")] {
            let mut item = json!({
                "clientState": "ms-state",
                "id": format!("m-{tenant_opt:?}"),
                "resourceData": {"id": format!("m-{tenant_opt:?}"), "from": {"user": {"id": "user-1"}}, "body": {"content": "hi"}}
            });
            if let Some(t) = tenant_opt {
                item.as_object_mut()
                    .unwrap()
                    .insert("tenantId".to_owned(), json!(t));
            }
            let payload = json!({"value": [item]}).to_string();
            let (status, resp) = raw_http_post(addr, "/webhooks/msgraph", &payload, &[]).await;
            assert_eq!(status, 202, "{resp}");
            assert!(resp.contains("\"processed\":0"), "{resp}");
        }
        let ms_ok = json!({
            "value": [{
                "clientState": "ms-state",
                "tenantId": "TENANT-ABC",
                "resourceData": {"id": "m-ok", "from": {"user": {"id": "user-1"}}, "body": {"content": "hi"}}
            }]
        })
        .to_string();
        let (status, resp) = raw_http_post(addr, "/webhooks/msgraph", &ms_ok, &[]).await;
        assert_eq!(status, 200, "{resp}");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        server.abort();
    }

    #[tokio::test]
    async fn hs05_webhook_batch_cap_and_locked_out_pair_skip_ledger() {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs05-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing
            .lock()
            .unwrap()
            .pair("whatsapp", "15550001", &code)
            .unwrap();
        let (router, store, _controls) = build_router_for_test_with_options(
            Arc::new(NoopAgent),
            Arc::clone(&pairing),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("hs05-sec".to_owned())),
                whatsapp_app_secret: Some(Zeroizing::new("wa-sec".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let ts = OffsetDateTime::now_utc().unix_timestamp().to_string();

        let messages = (0..=MAX_WEBHOOK_BATCH_MESSAGES)
            .map(|idx| json!({"from": "15550001", "id": format!("wamid.{idx}"), "text": {"body": "hi"}}))
            .collect::<Vec<_>>();
        let batch =
            json!({"entry": [{"changes": [{"value": {"messages": messages}}]}]}).to_string();
        let hub_sig = format!("sha256={}", sign_hmac_bytes("wa-sec", batch.as_bytes()));
        let (status, resp) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &batch,
            &[("x-hub-signature-256", hub_sig)],
        )
        .await;
        assert_eq!(status, 413, "{resp}");
        assert_eq!(
            store
                .claim_webhook_event(
                    "whatsapp",
                    "wamid.0",
                    OffsetDateTime::now_utc().unix_timestamp(),
                    600
                )
                .unwrap(),
            WebhookEventClaim::Claimed
        );

        // 5 distinct invalid `/pair` attempts lock out `mallory`; 6th must not write to the ledger.
        for idx in 1..=5 {
            let body = json!({
                "sender_id": "mallory",
                "event_id": format!("pair-{idx}"),
                "text": format!("/pair WRONG{idx}")
            })
            .to_string();
            let (status, _) = raw_http_post(
                addr,
                "/webhooks/webhook",
                &body,
                &canonical_headers("hs05-sec", "webhook", &ts, None, &body),
            )
            .await;
            assert_eq!(status, 403);
        }
        assert!(
            pairing
                .lock()
                .unwrap()
                .is_sender_locked("webhook", "mallory")
        );
        let locked_body = json!({
            "sender_id": "mallory",
            "event_id": "pair-6-after-lock",
            "text": "/pair WRONG6"
        })
        .to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &locked_body,
            &canonical_headers("hs05-sec", "webhook", &ts, None, &locked_body),
        )
        .await;
        assert_eq!(status, 403);
        assert_eq!(
            store
                .claim_webhook_event(
                    "webhook",
                    "pair-6-after-lock",
                    OffsetDateTime::now_utc().unix_timestamp(),
                    600
                )
                .unwrap(),
            WebhookEventClaim::Claimed
        );

        server.abort();
    }

    #[tokio::test]
    async fn hs15_aborted_webhook_claim_marked_failed_and_periodic_reclaim_runs() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs15-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing
            .lock()
            .unwrap()
            .pair("webhook", "alice", &code)
            .unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(GateAgent {
                started: Arc::clone(&started),
                release: Arc::clone(&release),
            }),
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let task = tokio::spawn({
            let runtime = Arc::clone(&runtime);
            async move {
                let msg = WebhookMessage {
                    origin: SessionOrigin {
                        user_id: Some("alice".to_owned()),
                        chat_id: None,
                        chat_type: None,
                    },
                    event_id: Some("abort-evt-1".to_owned()),
                    text: "slow".to_owned(),
                    chat_type: Some("group".to_owned()),
                };
                let _ = dispatch_webhook_message(&runtime, "webhook", &msg).await;
            }
        });
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        task.abort();
        let _ = task.await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while store
            .webhook_event_status_for_test("webhook", "abort-evt-1")
            .unwrap()
            .as_deref()
            != Some("failed")
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "aborted claim remained in status {:?}",
                store
                    .webhook_event_status_for_test("webhook", "abort-evt-1")
                    .unwrap()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            store
                .claim_webhook_event(
                    "webhook",
                    "abort-evt-1",
                    OffsetDateTime::now_utc().unix_timestamp(),
                    600
                )
                .unwrap(),
            WebhookEventClaim::Duplicate
        );

        // Periodic reclaim drains > WEBHOOK_RECLAIM_BATCH_LIMIT stale rows while preserving fresh ones.
        let now = OffsetDateTime::now_utc().unix_timestamp();
        for idx in 0..(WEBHOOK_RECLAIM_BATCH_LIMIT + 5) {
            assert_eq!(
                store
                    .claim_webhook_event(
                        "webhook",
                        &format!("stale-{idx}"),
                        now - 1_000,
                        7 * 86_400
                    )
                    .unwrap(),
                WebhookEventClaim::Claimed
            );
        }
        assert_eq!(
            store
                .claim_webhook_event("webhook", "fresh-processing", now - 10, 7 * 86_400)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let reclaim_task = spawn_webhook_reclaim_task(
            Arc::clone(&runtime),
            Duration::from_millis(20),
            900,
            shutdown_rx,
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while store
            .count_webhook_events_by_status_for_test("processing")
            .unwrap()
            > 1
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "stale processing rows were not reclaimed; remaining={}",
                store
                    .count_webhook_events_by_status_for_test("processing")
                    .unwrap()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            store
                .webhook_event_status_for_test("webhook", "fresh-processing")
                .unwrap()
                .as_deref(),
            Some("processing")
        );
        assert_eq!(
            store
                .webhook_event_status_for_test(
                    "webhook",
                    &format!("stale-{}", WEBHOOK_RECLAIM_BATCH_LIMIT + 4),
                )
                .unwrap()
                .as_deref(),
            Some("failed")
        );
        let _ = shutdown_tx.send(true);
        tokio::time::timeout(Duration::from_secs(1), reclaim_task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn negative_content_length_is_rejected_at_http_edge() {
        let (control_addr, control_server) = spawn_test_router(TestRouterOptions::default()).await;
        let control =
            format!("GET /v1/models HTTP/1.1\r\nHost: {control_addr}\r\nConnection: close\r\n\r\n");
        let resp = raw_http(control_addr, &control).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "control: {resp}");

        let (negative_addr, negative_server) =
            spawn_test_router(TestRouterOptions::default()).await;
        let negative = format!(
            "GET /v1/models HTTP/1.1\r\nHost: {negative_addr}\r\nContent-Length: -1\r\nConnection: close\r\n\r\n"
        );
        let resp = raw_http(negative_addr, &negative).await;
        assert!(
            resp.starts_with("HTTP/1.1 400"),
            "negative content-length: {resp}"
        );

        control_server.abort();
        negative_server.abort();
    }

    fn test_pairing() -> Arc<Mutex<PairingGate>> {
        Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()))
    }

    fn test_cron_job_record(id: &str, target: Option<&str>, prompt: &str) -> CronJobRecord {
        let now = OffsetDateTime::now_utc();
        CronJobRecord {
            id: id.to_owned(),
            name: format!("job-{id}"),
            schedule: "0 * * * *".to_owned(),
            prompt: prompt.to_owned(),
            platform: "test".to_owned(),
            target: target.map(str::to_owned),
            enabled: true,
            next_run_at: Some(now),
            last_run_at: None,
            last_status: None,
            created_at: now,
        }
    }

    fn seed_detached_session(store: &StateStore, id: &str) {
        let stamp = OffsetDateTime::from_unix_timestamp(0).unwrap();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("Fixture {id}"),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: stamp,
                updated_at: stamp,
            })
            .unwrap();
    }

    async fn spawn_runtime_router(
        runtime: Arc<RuntimeState>,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = router_from_runtime(runtime);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle)
    }

    fn detached_json_body(result_key: &str, display_kind: &str, content: &str) -> String {
        json!({
            "result_key": result_key,
            "display_kind": display_kind,
            "content": content
        })
        .to_string()
    }

    fn detached_http_request(
        addr: SocketAddr,
        session_id: &str,
        bearer_token: Option<&str>,
        body: &str,
    ) -> String {
        let authorization = bearer_token.map_or_else(String::new, |token| {
            format!("Authorization: Bearer {token}\r\n")
        });
        format!(
            "POST /api/sessions/{session_id}/detached-results HTTP/1.1\r\nHost: {addr}\r\n{authorization}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    async fn ws_rpc_call(
        socket: &mut TcpStream,
        pending: &mut Vec<u8>,
        id: i64,
        method: &str,
        params: Value,
    ) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        })
        .to_string();
        ws_send_masked_text(socket, &request).await;
        serde_json::from_str(&ws_read_text(socket, pending).await.unwrap()).unwrap()
    }

    fn ws_direct_read(
        runtime: &Arc<RuntimeState>,
        conn_id: u64,
        id: i64,
        method: &str,
        params: &Value,
    ) -> Value {
        handle_ws_read_request(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            runtime,
            conn_id,
        )
        .unwrap()
    }

    async fn ws_direct_write(
        runtime: &Arc<RuntimeState>,
        connection: &mut WsConnectionState,
        id: i64,
        method: &str,
        params: Value,
    ) -> Value {
        let (tx, _rx) = mpsc::channel(4);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        handle_ws_request(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            runtime,
            &tx,
            &turn_permits,
            &control_permits,
            &mut tasks,
            connection,
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn websocket_created_session_is_private_until_creator_disconnects() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let created = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "session.create",
            json!({"session_id": "owned-live"}),
        )
        .await;
        assert_eq!(created["result"]["id"], "owned-live");
        runtime
            .store
            .append_message(
                &SessionId("owned-live".to_owned()),
                &Message::user("private-history-marker"),
            )
            .unwrap();

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");
        let attempts = [
            ("session.history", json!({"session_id": "owned-live"})),
            ("session.interrupt", json!({"session_id": "owned-live"})),
            (
                "session.steer",
                json!({"session_id": "owned-live", "text": "foreign steer"}),
            ),
            (
                "turn.send",
                json!({"session_id": "owned-live", "prompt": "foreign turn"}),
            ),
            (
                "prompt.submit",
                json!({"session_id": "owned-live", "text": "foreign submit"}),
            ),
            (
                "approval.respond",
                json!({
                    "session_id": "owned-live",
                    "approval_id": "current",
                    "choice": "approve_once"
                }),
            ),
            (
                "approval.respond",
                json!({"approval_id": "owned-live", "choice": "approve_once"}),
            ),
            ("session.create", json!({"session_id": "owned-live"})),
            (
                "turn.steer",
                json!({"session_id": "owned-live", "text": "foreign alias"}),
            ),
            ("turn.cancel", json!({"session_id": "owned-live"})),
            (
                "detached.deliver",
                json!({
                    "result_key": "foreign-detached-key",
                    "session_id": "owned-live",
                    "display_kind": "hidden",
                    "content": "foreign detached result"
                }),
            ),
        ];
        for (id, (method, params)) in (10_i64..).zip(attempts) {
            let response = ws_rpc_call(&mut second, &mut second_pending, id, method, params).await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(
                response["error"]["message"], WS_SESSION_OWNERSHIP_ERROR,
                "{method}: {response}"
            );
            assert!(response.get("result").is_none(), "{method}: {response}");
            assert!(!response.to_string().contains("private-history-marker"));
        }
        assert!(
            !runtime
                .store
                .has_detached_result("foreign-detached-key")
                .unwrap()
        );

        let listed = ws_rpc_call(
            &mut second,
            &mut second_pending,
            100,
            "session.list",
            json!({}),
        )
        .await;
        assert!(
            listed["result"]
                .as_array()
                .unwrap()
                .iter()
                .all(|session| session["id"] != "owned-live"),
            "{listed}"
        );
        let first_health =
            ws_rpc_call(&mut first, &mut first_pending, 2, "health", json!({})).await;
        assert_eq!(first_health["result"]["status"], "ok");
        drop(first);

        let mut resumed = None;
        for id in 200_i64..700 {
            let response = ws_rpc_call(
                &mut second,
                &mut second_pending,
                id,
                "session.history",
                json!({"session_id": "owned-live"}),
            )
            .await;
            if response.get("error").is_none() {
                resumed = Some(response);
                break;
            }
            assert_eq!(response["error"]["code"], -32001, "{response}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let resumed = resumed.unwrap();
        assert!(resumed.to_string().contains("private-history-marker"));
        let interrupted = ws_rpc_call(
            &mut second,
            &mut second_pending,
            1000,
            "session.interrupt",
            json!({"session_id": "owned-live"}),
        )
        .await;
        assert_eq!(interrupted["result"]["status"], "not_interrupted");
        drop(second);
        server.abort();
    }

    #[tokio::test]
    async fn websocket_legacy_cron_list_hides_foreign_session_jobs() {
        const SESSION_A: &str = "cron-owned-live";
        const SESSION_PROMPT: &str = "connection-a private cron prompt";

        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        for job in [
            test_cron_job_record("session-job", Some(SESSION_A), SESSION_PROMPT),
            test_cron_job_record("global-job", None, "global cron prompt"),
            test_cron_job_record(
                "platform-job",
                Some("telegram:12345"),
                "platform cron prompt",
            ),
        ] {
            runtime.store.upsert_cron_job(&job).unwrap();
        }

        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let created = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "session.create",
            json!({"session_id": SESSION_A}),
        )
        .await;
        assert_eq!(created["result"]["id"], SESSION_A);

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");

        let owner_list =
            ws_rpc_call(&mut first, &mut first_pending, 2, "cron.list", json!({})).await;
        let owner_jobs = owner_list["result"].as_array().unwrap();
        for id in ["session-job", "global-job", "platform-job"] {
            assert!(owner_jobs.iter().any(|job| job["id"] == id), "{owner_list}");
        }

        let foreign_list =
            ws_rpc_call(&mut second, &mut second_pending, 3, "cron.list", json!({})).await;
        let foreign_jobs = foreign_list["result"].as_array().unwrap();
        assert!(
            foreign_jobs.iter().all(|job| job["id"] != "session-job"),
            "{foreign_list}"
        );
        for id in ["global-job", "platform-job"] {
            assert!(
                foreign_jobs.iter().any(|job| job["id"] == id),
                "{foreign_list}"
            );
        }
        let serialized = foreign_list.to_string();
        assert!(!serialized.contains(SESSION_PROMPT));
        assert!(!serialized.contains(SESSION_A));

        drop(second);
        drop(first);
        server.abort();
    }

    #[tokio::test]
    async fn unscoped_call_alias_response_is_atomic_with_ownership() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let mut pending =
            broker.register_scoped("alias-request", "alias-owner", true, true, String::new());
        broker.associate_call_id("alias-owner", "shared-call-alias");
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (addr, server) = spawn_runtime_router(runtime).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let created = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "session.create",
            json!({"session_id": "alias-owner"}),
        )
        .await;
        assert_eq!(created["result"]["id"], "alias-owner");

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");
        let foreign = ws_rpc_call(
            &mut second,
            &mut second_pending,
            2,
            "approval.respond",
            json!({"approval_id": "shared-call-alias", "choice": "approve_once"}),
        )
        .await;
        let unknown = ws_rpc_call(
            &mut second,
            &mut second_pending,
            3,
            "approval.respond",
            json!({"approval_id": "unknown-approval-id", "choice": "approve_once"}),
        )
        .await;
        assert!(foreign.get("error").is_none(), "{foreign}");
        assert!(unknown.get("error").is_none(), "{unknown}");
        assert_eq!(
            foreign["result"],
            json!({"approval_id": "shared-call-alias", "accepted": false}),
            "{foreign}"
        );
        assert_eq!(
            unknown["result"],
            json!({"approval_id": "unknown-approval-id", "accepted": false}),
            "{unknown}"
        );
        assert_eq!(foreign["result"]["accepted"], unknown["result"]["accepted"]);
        assert!(matches!(
            pending.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(broker.pending_count(), 1);

        let approved = ws_rpc_call(
            &mut first,
            &mut first_pending,
            4,
            "approval.respond",
            json!({"approval_id": "shared-call-alias", "choice": "approve_once"}),
        )
        .await;
        assert_eq!(approved["result"]["accepted"], true, "{approved}");
        assert_eq!(pending.try_recv().unwrap(), ApprovalChoice::ApproveOnce);
        drop(second);
        drop(first);
        server.abort();
    }

    #[tokio::test]
    async fn mutating_ws_operation_claims_unclaimed_session_until_disconnect() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "implicit-claim");
        let (addr, server) = spawn_runtime_router(runtime).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let cancelled = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "turn.cancel",
            json!({"session_id": "implicit-claim"}),
        )
        .await;
        assert!(cancelled.get("error").is_none(), "{cancelled}");
        assert!(cancelled.get("result").is_some(), "{cancelled}");

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");
        for (id, method) in [(2, "session.create"), (3, "session.history")] {
            let rejected = ws_rpc_call(
                &mut second,
                &mut second_pending,
                id,
                method,
                json!({"session_id": "implicit-claim"}),
            )
            .await;
            assert_eq!(rejected["error"]["code"], -32001, "{method}: {rejected}");
            assert_eq!(rejected["error"]["message"], WS_SESSION_OWNERSHIP_ERROR);
        }
        drop(first);

        let mut resumed = None;
        for id in 10_i64..110 {
            let response = ws_rpc_call(
                &mut second,
                &mut second_pending,
                id,
                "session.history",
                json!({"session_id": "implicit-claim"}),
            )
            .await;
            if response.get("error").is_none() {
                resumed = Some(response);
                break;
            }
            assert_eq!(response["error"]["code"], -32001, "{response}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(resumed.unwrap().get("result").is_some());
        drop(second);
        server.abort();
    }

    #[test]
    fn websocket_session_ownership_cap_fails_closed_and_drop_releases_claims() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let mut connection = WsConnectionState::new(&runtime);
        for index in 0..MAX_OWNED_SESSIONS_PER_CONN {
            assert!(
                connection
                    .claim(&SessionId(format!("cap-{index}")))
                    .unwrap()
            );
        }
        assert_eq!(connection.owned_sessions.len(), MAX_OWNED_SESSIONS_PER_CONN);
        assert_eq!(
            runtime.active_ws_session_owners.lock().unwrap().len(),
            MAX_OWNED_SESSIONS_PER_CONN
        );

        let error = connection
            .claim(&SessionId("cap-overflow".to_owned()))
            .unwrap_err();
        assert_eq!(error.0, -32001);
        assert_eq!(connection.owned_sessions.len(), MAX_OWNED_SESSIONS_PER_CONN);
        assert_eq!(
            runtime.active_ws_session_owners.lock().unwrap().len(),
            MAX_OWNED_SESSIONS_PER_CONN
        );
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key("cap-overflow")
        );
        assert!(!connection.claim(&SessionId("cap-0".to_owned())).unwrap());

        drop(connection);
        assert!(runtime.active_ws_session_owners.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn stale_connection_cannot_reclaim_recreated_session() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let session = SessionId("reclaimed-session".to_owned());
        seed_detached_session(&runtime.store, session.as_str());
        let mut first = WsConnectionState::new(&runtime);
        assert!(first.claim(&session).unwrap());
        assert!(
            delete_session_with_cleanup(&runtime, &session)
                .await
                .unwrap()
        );
        assert!(runtime.store.get_session(&session).unwrap().is_none());
        seed_detached_session(&runtime.store, session.as_str());

        let mut second = WsConnectionState::new(&runtime);
        assert!(second.claim(&session).unwrap());
        assert_eq!(
            runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(session.as_str()),
            Some(&second.conn_id)
        );
        let error = first.claim(&session).unwrap_err();
        assert_eq!(error.0, -32001);
        assert_eq!(error.1.as_str(), WS_SESSION_OWNERSHIP_ERROR);
        for (id, method) in [(1, "turn.subscribe"), (2, "session.turn.subscribe")] {
            let response = ws_direct_write(
                &runtime,
                &mut first,
                id,
                method,
                json!({ "session_id": session.as_str() }),
            )
            .await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(
                response["error"]["message"], WS_SESSION_OWNERSHIP_ERROR,
                "{method}: {response}"
            );
        }
        drop(second);
        drop(first);
    }

    #[tokio::test]
    async fn live_turn_subscription_capacity_fails_closed_and_drop_frees_capacity() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let session = SessionId("bounded-live-turn".to_owned());
        let _events = runtime.session_turns.begin(
            session.as_str(),
            "bounded-turn",
            WsTurnMode::Native,
            json!({}),
        );
        let mut held = Vec::new();
        for _ in 0..MAX_LIVE_TURN_SUBSCRIBERS_PER_SESSION {
            held.push(
                runtime
                    .session_turns
                    .subscribe(session.as_str())
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_eq!(held.len(), MAX_LIVE_TURN_SUBSCRIBERS_PER_SESSION);

        let mut connection = WsConnectionState::new(&runtime);
        let rejected = ws_direct_write(
            &runtime,
            &mut connection,
            1,
            "turn.subscribe",
            json!({ "session_id": session.as_str() }),
        )
        .await;
        assert_eq!(rejected["error"]["code"], -32029, "{rejected}");

        held.pop();
        let accepted = ws_direct_write(
            &runtime,
            &mut connection,
            2,
            "turn.subscribe",
            json!({ "session_id": session.as_str() }),
        )
        .await;
        assert_eq!(accepted["result"]["status"], "running", "{accepted}");
        assert_eq!(accepted["result"]["subscribed"], true, "{accepted}");
    }

    #[tokio::test]
    async fn repeated_turn_subscribe_on_one_connection_delivers_each_event_once() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let session = SessionId("single-subscriber-turn".to_owned());
        let _events = runtime.session_turns.begin(
            session.as_str(),
            "turn-once",
            WsTurnMode::PromptSubmit,
            json!({ "turn_id": "turn-once", "text": "hello" }),
        );

        let (outgoing, mut outgoing_rx) = mpsc::channel(16);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        let mut connection = WsConnectionState::new(&runtime);

        for id in [1_i64, 2] {
            let response = handle_ws_request(
                &json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "turn.subscribe",
                    "params": { "session_id": session.as_str() },
                }),
                &runtime,
                &outgoing,
                &turn_permits,
                &control_permits,
                &mut tasks,
                &mut connection,
            )
            .await
            .unwrap();
            assert_eq!(response["result"]["session_id"], session.as_str());
            assert_eq!(response["result"]["turn_id"], "turn-once");
            assert_eq!(response["result"]["status"], "running");
            assert_eq!(response["result"]["subscribed"], true);
        }
        assert_eq!(tasks.len(), 1, "a duplicate subscribe spawned another task");

        runtime.session_turns.publish(
            session.as_str(),
            "turn-once",
            SessionTurnEvent::Agent(AgentEvent::TextDelta {
                delta: "streamed once".to_owned(),
            }),
        );
        runtime.session_turns.complete(
            session.as_str(),
            SessionTurnCompleted {
                turn_id: "turn-once".to_owned(),
                content: "answer once".to_owned(),
                usage: TokenUsage::default(),
                stop: TurnStopReason::Completed,
                steer_evidence: BTreeMap::new(),
            },
        );

        let mut event_names = Vec::new();
        let mut streamed = String::new();
        let mut completed_text = None;
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let message = outgoing_rx.recv().await.unwrap();
                let WsMessage::Text(text) = message else {
                    continue;
                };
                let frame: Value = serde_json::from_str(text.as_str()).unwrap();
                if frame["method"] != "event" {
                    continue;
                }
                let event_name = frame
                    .pointer("/params/type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                event_names.push(event_name.clone());
                if event_name == "message.delta" {
                    if let Some(delta) = frame
                        .pointer("/params/payload/text")
                        .and_then(Value::as_str)
                    {
                        streamed.push_str(delta);
                    }
                } else if event_name == "message.complete" {
                    completed_text = frame
                        .pointer("/params/payload/text")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    break;
                }
            }
        })
        .await
        .unwrap();

        assert_eq!(
            event_names
                .iter()
                .filter(|name| name.as_str() == "message.start")
                .count(),
            1,
            "{event_names:?}"
        );
        assert_eq!(
            event_names
                .iter()
                .filter(|name| name.as_str() == "message.delta")
                .count(),
            1,
            "{event_names:?}"
        );
        assert_eq!(
            event_names
                .iter()
                .filter(|name| name.as_str() == "message.complete")
                .count(),
            1,
            "{event_names:?}"
        );
        assert_eq!(streamed, "streamed once");
        assert_eq!(completed_text.as_deref(), Some("answer once"));

        tokio::time::timeout(Duration::from_secs(2), tasks.join_next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(tasks.is_empty());
        assert!(
            runtime
                .session_turns
                .inner
                .lock()
                .unwrap()
                .subscribers
                .is_empty(),
            "subscriber registration leaked after task exit"
        );
    }

    #[test]
    fn websocket_teardown_clears_that_connections_tombstone_slot() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let connection = WsConnectionState::new(&runtime);
        let session = SessionId("teardown-tombstones".to_owned());
        let principal = connection.conn_id;
        runtime
            .controls
            .cancel_input_or_tombstone(&session, principal, "pending-input")
            .unwrap();
        assert!(
            runtime
                .controls
                .cancel_tombstones
                .lock()
                .unwrap()
                .contains(principal, "pending-input")
        );

        drop(connection);
        let tombstones = runtime.controls.cancel_tombstones.lock().unwrap();
        assert_eq!(tombstones.principal_count(), 0);
        assert!(!tombstones.contains(principal, "pending-input"));
    }

    #[tokio::test]
    async fn websocket_batch_one_rejects_foreign_sessions_and_hides_reads() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let _foreign_pending =
            broker.register_scoped("private-approval", "zz-private", true, true, String::new());
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "zz-private");
        seed_detached_session(&runtime.store, "mm-public");
        let private = SessionId("zz-private".to_owned());
        let public = SessionId("mm-public".to_owned());
        let mut creator = WsConnectionState::new(&runtime);
        let mut outsider = WsConnectionState::new(&runtime);
        assert!(creator.claim(&private).unwrap());
        let (_private_cancel, _private_turn) = runtime.controls.begin(private.clone()).unwrap();
        let (_public_cancel, _public_turn) = runtime.controls.begin(public).unwrap();

        let denied = ws_direct_read(
            &runtime,
            outsider.conn_id,
            1,
            "session.status",
            &json!({"session_id": "zz-private"}),
        );
        assert_eq!(denied["error"]["code"], -32001);
        for (id, method, params) in [
            (
                10_i64,
                "session.title",
                json!({"session_id": "zz-private", "title": "stolen"}),
            ),
            (11_i64, "session.close", json!({"session_id": "zz-private"})),
            (
                12_i64,
                "session.delete",
                json!({"session_id": "zz-private"}),
            ),
        ] {
            let response = ws_direct_write(&runtime, &mut outsider, id, method, params).await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(response["error"]["message"], WS_SESSION_OWNERSHIP_ERROR);
        }

        let recent = ws_direct_read(
            &runtime,
            outsider.conn_id,
            20,
            "session.most_recent",
            &json!({}),
        );
        assert_eq!(recent["result"]["id"], "mm-public");
        assert!(!recent.to_string().contains("zz-private"));
        let active = ws_direct_read(
            &runtime,
            outsider.conn_id,
            21,
            "session.active_list",
            &json!({}),
        );
        assert_eq!(active["result"], json!(["mm-public"]));
        let pending = ws_direct_read(
            &runtime,
            outsider.conn_id,
            22,
            "approval.pending",
            &json!({}),
        );
        assert_eq!(pending["result"], json!([]));
        assert!(
            runtime
                .store
                .get_session(&private)
                .unwrap()
                .is_some_and(|session| session.title == "Fixture zz-private")
        );
        assert_eq!(
            runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(private.as_str()),
            Some(&creator.conn_id)
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn websocket_batch_one_creator_lifecycle_and_approval_summary() {
        let raw_command = "raw-tool-argument-secret-314159";
        let broker = Arc::new(GatewayApprovalBroker::new());
        let _owned_pending = broker.register_scoped_for_audience(
            "owned-approval",
            "aa-owned",
            true,
            true,
            raw_command,
            ApprovalAudience::for_chat_type("group").with_approvers(
                vec![" reviewer-2 ".to_owned(), "reviewer-1".to_owned()],
                true,
            ),
        );
        broker.associate_call_id("aa-owned", "owned-call");
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "aa-owned");
        seed_detached_session(&runtime.store, "zz-delete");
        let owned = SessionId("aa-owned".to_owned());
        let deleted = SessionId("zz-delete".to_owned());
        let mut creator = WsConnectionState::new(&runtime);
        let mut second = WsConnectionState::new(&runtime);
        assert!(creator.claim(&owned).unwrap());
        assert!(creator.claim(&deleted).unwrap());
        let (close_cancel, _close_turn) = runtime.controls.begin(owned.clone()).unwrap();

        let status = ws_direct_read(
            &runtime,
            creator.conn_id,
            1,
            "session.status",
            &json!({"session_id": "aa-owned"}),
        );
        assert_eq!(status["result"]["exists"], true);
        assert_eq!(status["result"]["active"], true);
        assert_eq!(status["result"]["owned_by_connection"], true);
        assert_eq!(status["result"]["metadata"]["id"], "aa-owned");
        let pending = ws_direct_read(&runtime, creator.conn_id, 2, "approval.pending", &json!({}));
        assert_eq!(
            pending["result"],
            json!([{
                "approval_id": "owned-approval",
                "session_id": "aa-owned",
                "call_id": "owned-call",
                "restricted_approvers": ["reviewer-1", "reviewer-2"],
            }])
        );
        assert!(!pending.to_string().contains(raw_command));

        let renamed = ws_direct_write(
            &runtime,
            &mut creator,
            3,
            "session.title",
            json!({"session_id": "aa-owned", "title": "  Renamed session  "}),
        )
        .await;
        assert_eq!(renamed["result"]["updated"], true);
        assert_eq!(
            runtime
                .store
                .get_session(&owned)
                .unwrap()
                .map(|session| session.title),
            Some("Renamed session".to_owned())
        );
        let recent = ws_direct_read(
            &runtime,
            creator.conn_id,
            4,
            "session.most_recent",
            &json!({}),
        );
        assert_eq!(recent["result"]["id"], "aa-owned");
        assert_eq!(recent["result"]["title"], "Renamed session");

        let closed = ws_direct_write(
            &runtime,
            &mut creator,
            5,
            "session.close",
            json!({"session_id": "aa-owned"}),
        )
        .await;
        assert_eq!(
            closed["result"],
            json!({"session_id": "aa-owned", "closed": true})
        );
        assert!(*close_cancel.borrow());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(owned.as_str())
        );
        let resumed = ws_direct_write(
            &runtime,
            &mut second,
            6,
            "session.title",
            json!({"session_id": "aa-owned", "title": "Resumed session"}),
        )
        .await;
        assert_eq!(resumed["result"]["updated"], true);
        let second_status = ws_direct_read(
            &runtime,
            second.conn_id,
            7,
            "session.status",
            &json!({"session_id": "aa-owned"}),
        );
        assert_eq!(second_status["result"]["owned_by_connection"], true);
        assert_eq!(
            second_status["result"]["metadata"]["title"],
            "Resumed session"
        );

        let removed = ws_direct_write(
            &runtime,
            &mut creator,
            8,
            "session.delete",
            json!({"session_id": "zz-delete"}),
        )
        .await;
        assert_eq!(
            removed["result"],
            json!({"session_id": "zz-delete", "deleted": true})
        );
        assert!(runtime.store.get_session(&deleted).unwrap().is_none());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(deleted.as_str())
        );
        let missing = ws_direct_read(
            &runtime,
            second.conn_id,
            9,
            "session.status",
            &json!({"session_id": "zz-delete"}),
        );
        assert_eq!(missing["result"]["exists"], false);
        assert_eq!(missing["result"]["active"], false);
        assert_eq!(missing["result"]["owned_by_connection"], false);
        assert_eq!(missing["result"]["metadata"], Value::Null);
    }

    #[tokio::test]
    async fn websocket_session_title_rejects_empty_long_and_control_titles() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "title-validation");
        let session_id = SessionId("title-validation".to_owned());
        let mut connection = WsConnectionState::new(&runtime);
        assert!(connection.claim(&session_id).unwrap());
        for (id, title) in (1_i64..).zip([
            json!(""),
            json!("   "),
            json!("x".repeat(MAX_SESSION_TITLE_CHARS + 1)),
            json!("bad\ntitle"),
            json!("bad\u{7f}title"),
            json!(42),
        ]) {
            let response = ws_direct_write(
                &runtime,
                &mut connection,
                id,
                "session.title",
                json!({"session_id": session_id, "title": title}),
            )
            .await;
            assert_eq!(response["error"]["code"], -32602, "{title}: {response}");
        }
        assert_eq!(
            runtime
                .store
                .get_session(&session_id)
                .unwrap()
                .map(|session| session.title),
            Some("Fixture title-validation".to_owned())
        );
    }

    #[tokio::test]
    async fn websocket_invalid_session_title_does_not_leak_ownership_claim() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "title-claim");
        let session_id = SessionId("title-claim".to_owned());
        let mut first = WsConnectionState::new(&runtime);
        let mut second = WsConnectionState::new(&runtime);
        for (id, title) in (1_i64..).zip([json!("bad\n"), json!("\tbad"), json!("\u{202e}bad")]) {
            let response = ws_direct_write(
                &runtime,
                &mut first,
                id,
                "session.title",
                json!({"session_id": session_id, "title": title}),
            )
            .await;
            assert_eq!(response["error"]["code"], -32602, "{title}: {response}");
            assert!(!first.owned_sessions.contains(session_id.as_str()));
            assert!(
                runtime
                    .active_ws_session_owners
                    .lock()
                    .unwrap()
                    .get(session_id.as_str())
                    .is_none()
            );
        }
        assert!(second.claim(&session_id).unwrap());
        assert_eq!(
            runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(session_id.as_str()),
            Some(&second.conn_id)
        );
    }

    #[tokio::test]
    async fn websocket_session_close_and_delete_claim_ownership_atomically() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        for session in ["close-owned", "delete-owned", "close-fresh", "delete-fresh"] {
            seed_detached_session(&runtime.store, session);
        }
        let close_owned = SessionId("close-owned".to_owned());
        let delete_owned = SessionId("delete-owned".to_owned());
        let close_fresh = SessionId("close-fresh".to_owned());
        let delete_fresh = SessionId("delete-fresh".to_owned());
        let mut owner = WsConnectionState::new(&runtime);
        let mut outsider = WsConnectionState::new(&runtime);
        assert!(owner.claim(&close_owned).unwrap());
        assert!(owner.claim(&delete_owned).unwrap());

        for (id, method, session_id) in [
            (1_i64, "session.close", close_owned.as_str()),
            (2_i64, "session.delete", delete_owned.as_str()),
        ] {
            let response = ws_direct_write(
                &runtime,
                &mut outsider,
                id,
                method,
                json!({"session_id": session_id}),
            )
            .await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(
                runtime
                    .active_ws_session_owners
                    .lock()
                    .unwrap()
                    .get(session_id),
                Some(&owner.conn_id)
            );
        }
        assert!(runtime.store.get_session(&delete_owned).unwrap().is_some());

        let closed = ws_direct_write(
            &runtime,
            &mut owner,
            3,
            "session.close",
            json!({"session_id": close_owned.as_str()}),
        )
        .await;
        assert_eq!(
            closed["result"],
            json!({"session_id": "close-owned", "closed": true})
        );
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(close_owned.as_str())
        );

        let removed = ws_direct_write(
            &runtime,
            &mut owner,
            4,
            "session.delete",
            json!({"session_id": delete_owned.as_str()}),
        )
        .await;
        assert_eq!(
            removed["result"],
            json!({"session_id": "delete-owned", "deleted": true})
        );
        assert!(runtime.store.get_session(&delete_owned).unwrap().is_none());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(delete_owned.as_str())
        );

        for (id, method, session_id) in [
            (5_i64, "session.close", close_fresh.as_str()),
            (6_i64, "session.delete", delete_fresh.as_str()),
        ] {
            let response = ws_direct_write(
                &runtime,
                &mut outsider,
                id,
                method,
                json!({"session_id": session_id}),
            )
            .await;
            assert_eq!(
                response["result"]["session_id"], session_id,
                "{method}: {response}"
            );
            assert!(
                !runtime
                    .active_ws_session_owners
                    .lock()
                    .unwrap()
                    .contains_key(session_id)
            );
            assert!(!outsider.owned_sessions.contains(session_id));
        }
        assert!(runtime.store.get_session(&close_fresh).unwrap().is_some());
        assert!(runtime.store.get_session(&delete_fresh).unwrap().is_none());
    }

    #[tokio::test]
    async fn detached_http_delivery_auth_and_outcomes() {
        let bearer = "detached-http-token";
        let home = tempfile::tempdir().unwrap();
        let (addr, server, store, controls, _agent_directory) =
            spawn_managed_write_test_router(Some(home.path().to_path_buf()), Some(bearer)).await;
        seed_detached_session(&store, "http-session");
        seed_detached_session(&store, "http-active");

        let body = detached_json_body("http-key", "process_complete", "http body");
        let unauthorized = raw_http(
            addr,
            &detached_http_request(addr, "http-session", None, &body),
        )
        .await;
        assert!(unauthorized.starts_with("HTTP/1.1 401"), "{unauthorized}");

        let recorded = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &body),
        )
        .await;
        assert!(recorded.starts_with("HTTP/1.1 201"), "{recorded}");
        assert!(recorded.contains("\"status\":\"recorded\""), "{recorded}");

        let duplicate = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &body),
        )
        .await;
        assert!(duplicate.starts_with("HTTP/1.1 200"), "{duplicate}");
        assert!(
            duplicate.contains("\"status\":\"duplicate\""),
            "{duplicate}"
        );

        let changed = detached_json_body("http-key", "process_complete", "changed body");
        let conflict = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &changed),
        )
        .await;
        assert!(conflict.starts_with("HTTP/1.1 409"), "{conflict}");
        assert!(
            conflict.contains("\"code\":\"digest_conflict\""),
            "{conflict}"
        );

        let cross_session = raw_http(
            addr,
            &detached_http_request(addr, "http-active", Some(bearer), &body),
        )
        .await;
        assert!(cross_session.starts_with("HTTP/1.1 409"), "{cross_session}");
        assert!(
            cross_session.contains("\"code\":\"digest_conflict\""),
            "{cross_session}"
        );

        let unknown_field = json!({
            "result_key": "http-unknown-field",
            "display_kind": "process_complete",
            "content": "http body",
            "unexpected": true
        })
        .to_string();
        let unknown = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &unknown_field),
        )
        .await;
        assert!(unknown.starts_with("HTTP/1.1 400"), "{unknown}");

        let invalid_kind = detached_json_body("http-bad-kind", "unsupported", "http body");
        let invalid_kind_response = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &invalid_kind),
        )
        .await;
        assert!(
            invalid_kind_response.starts_with("HTTP/1.1 400"),
            "{invalid_kind_response}"
        );

        let invalid_key = detached_json_body("", "process_complete", "http body");
        let invalid_key_response = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &invalid_key),
        )
        .await;
        assert!(
            invalid_key_response.starts_with("HTTP/1.1 400"),
            "{invalid_key_response}"
        );

        let missing_body = detached_json_body("http-missing-key", "hidden", "missing body");
        let missing = raw_http(
            addr,
            &detached_http_request(addr, "http-missing", Some(bearer), &missing_body),
        )
        .await;
        assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");

        let active_session = SessionId("http-active".to_owned());
        let guard = controls
            .try_begin_detached(active_session.clone())
            .unwrap()
            .unwrap();
        assert!(controls.has_active_turn(&active_session));
        let active_body = detached_json_body("http-active-key", "hidden", "active body");
        let deferred = raw_http(
            addr,
            &detached_http_request(addr, "http-active", Some(bearer), &active_body),
        )
        .await;
        assert!(deferred.starts_with("HTTP/1.1 409"), "{deferred}");
        assert!(deferred.contains("\"code\":\"active_turn\""), "{deferred}");
        assert!(deferred.contains("\"retryable\":true"), "{deferred}");
        drop(guard);
        assert!(!controls.has_active_turn(&active_session));
        let after_release = raw_http(
            addr,
            &detached_http_request(addr, "http-active", Some(bearer), &active_body),
        )
        .await;
        assert!(after_release.starts_with("HTTP/1.1 201"), "{after_release}");

        std::fs::write(home.path().join(".managed"), b"managed").unwrap();
        let managed_body = detached_json_body("http-managed-key", "hidden", "managed body");
        let managed = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &managed_body),
        )
        .await;
        assert!(managed.starts_with("HTTP/1.1 409"), "{managed}");
        assert!(managed.contains("managed"), "{managed}");
        assert!(!store.has_detached_result("http-managed-key").unwrap());
        assert_eq!(
            store
                .load_messages(&SessionId("http-session".to_owned()))
                .unwrap()
                .len(),
            1
        );

        server.abort();
    }

    #[tokio::test]
    async fn detached_http_without_managed_home_fails_closed_without_persisting() {
        let bearer = "detached-http-no-home-token";
        let (addr, server, store, _controls, _agent_directory) =
            spawn_managed_write_test_router(None, Some(bearer)).await;
        seed_detached_session(&store, "no-home-session");
        let body = detached_json_body("no-home-key", "process_complete", "no home body");

        let refused = raw_http(
            addr,
            &detached_http_request(addr, "no-home-session", Some(bearer), &body),
        )
        .await;
        assert!(refused.starts_with("HTTP/1.1 409"), "{refused}");
        assert!(refused.contains("managed lock state"), "{refused}");
        assert!(!store.has_detached_result("no-home-key").unwrap());
        assert_eq!(
            store
                .load_messages(&SessionId("no-home-session".to_owned()))
                .unwrap()
                .len(),
            0
        );

        server.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn detached_ws_delivery_outcomes_keep_socket_open() {
        let bearer = "detached-ws-token";
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new(bearer.to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "ws-session");
        seed_detached_session(&runtime.store, "ws-active");
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        let auth = ws_rpc_call(
            &mut socket,
            &mut pending,
            1,
            "auth",
            json!({ "token": bearer }),
        )
        .await;
        assert_eq!(auth["result"]["authenticated"], true);

        let recorded = ws_rpc_call(
            &mut socket,
            &mut pending,
            2,
            "detached.deliver",
            json!({
                "result_key": "ws-key",
                "session_id": "ws-session",
                "display_kind": "process_complete",
                "content": "ws body"
            }),
        )
        .await;
        assert_eq!(recorded["result"]["status"], "recorded");

        let duplicate = ws_rpc_call(
            &mut socket,
            &mut pending,
            3,
            "detached.deliver",
            json!({
                "result_key": "ws-key",
                "session_id": "ws-session",
                "display_kind": "process_complete",
                "content": "ws body"
            }),
        )
        .await;
        assert_eq!(duplicate["result"]["status"], "duplicate");

        let conflict = ws_rpc_call(
            &mut socket,
            &mut pending,
            4,
            "detached.deliver",
            json!({
                "result_key": "ws-key",
                "session_id": "ws-session",
                "display_kind": "process_complete",
                "content": "different body"
            }),
        )
        .await;
        assert_eq!(conflict["error"]["code"], -32009);
        assert!(
            conflict["error"]["message"]
                .as_str()
                .unwrap()
                .contains("different session or payload")
        );

        let missing = ws_rpc_call(
            &mut socket,
            &mut pending,
            5,
            "detached.deliver",
            json!({
                "result_key": "ws-missing-key",
                "session_id": "ws-missing",
                "display_kind": "hidden",
                "content": "missing body"
            }),
        )
        .await;
        assert_eq!(missing["error"]["code"], -32004);

        for (id, params) in [
            (
                6,
                json!({
                    "result_key": "ws-unknown-field",
                    "session_id": "ws-session",
                    "display_kind": "process_complete",
                    "content": "ws body",
                    "unexpected": true
                }),
            ),
            (
                7,
                json!({
                    "result_key": "ws-bad-kind",
                    "session_id": "ws-session",
                    "display_kind": "unsupported",
                    "content": "ws body"
                }),
            ),
            (
                8,
                json!({
                    "result_key": "",
                    "session_id": "ws-session",
                    "display_kind": "process_complete",
                    "content": "ws body"
                }),
            ),
        ] {
            let invalid =
                ws_rpc_call(&mut socket, &mut pending, id, "detached.deliver", params).await;
            assert_eq!(invalid["error"]["code"], -32602, "{invalid}");
        }

        let active_session = SessionId("ws-active".to_owned());
        let guard = runtime
            .controls
            .try_begin_detached(active_session.clone())
            .unwrap()
            .unwrap();
        assert!(runtime.controls.has_active_turn(&active_session));
        let deferred = ws_rpc_call(
            &mut socket,
            &mut pending,
            9,
            "detached.deliver",
            json!({
                "result_key": "ws-active-key",
                "session_id": "ws-active",
                "display_kind": "hidden",
                "content": "active body"
            }),
        )
        .await;
        assert_eq!(deferred["error"]["code"], -32009);
        assert!(
            deferred["error"]["message"]
                .as_str()
                .unwrap()
                .contains("active turn")
        );
        drop(guard);
        assert!(!runtime.controls.has_active_turn(&active_session));

        let after_release = ws_rpc_call(
            &mut socket,
            &mut pending,
            10,
            "detached.deliver",
            json!({
                "result_key": "ws-active-key",
                "sessionId": "ws-active",
                "display_kind": "hidden",
                "content": "active body"
            }),
        )
        .await;
        assert_eq!(after_release["result"]["status"], "recorded");

        let health = ws_rpc_call(&mut socket, &mut pending, 11, "health", json!({})).await;
        assert_eq!(health["result"]["status"], "ok");
        server.abort();
    }

    #[tokio::test]
    async fn detached_concurrent_same_key_records_exactly_once() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "race-session");
        let dispatcher = runtime.detached_dispatcher();
        let request = DetachedDeliveryRequest {
            result_key: "race-key".to_owned(),
            session_id: SessionId("race-session".to_owned()),
            display_kind: DetachedDisplayKind::ProcessComplete,
            content: "race body".to_owned(),
            process_ids: Vec::new(),
            recorded_at: Some(4_000),
        };
        let (first, second) = tokio::join!(
            dispatcher.deliver(request.clone()),
            dispatcher.deliver(request.clone())
        );
        let outcomes = [first.unwrap(), second.unwrap()];
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(outcome, DetachedDeliveryOutcome::Recorded { .. }))
                .count(),
            1
        );
        assert!(outcomes.iter().all(|outcome| matches!(
            outcome,
            DetachedDeliveryOutcome::Recorded { .. }
                | DetachedDeliveryOutcome::Duplicate { .. }
                | DetachedDeliveryOutcome::DeferredActiveTurn
        )));
        let session = SessionId("race-session".to_owned());
        assert_eq!(runtime.store.load_messages(&session).unwrap().len(), 1);
        assert!(matches!(
            dispatcher.deliver(request).await.unwrap(),
            DetachedDeliveryOutcome::Duplicate { .. }
        ));
        assert_eq!(runtime.store.load_messages(&session).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn drain_marker_gates_live_websocket_methods_and_allows_ping() {
        let home = tempfile::tempdir().unwrap();
        let (addr, server) = spawn_test_router(TestRouterOptions {
            hermes_home: Some(home.path().to_path_buf()),
            ..TestRouterOptions::default()
        })
        .await;
        crate::drain_control::write_drain_request(home.path(), "ws-test", false).unwrap();

        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        let ping = ws_rpc_call(&mut socket, &mut pending, 1, "ping", json!({})).await;
        assert_eq!(ping["result"]["ok"], true);
        assert_eq!(ping["result"]["pong"], true);

        for (id, method) in [(2_i64, "config.set"), (3, "session.save"), (4, "health")] {
            let response = ws_rpc_call(&mut socket, &mut pending, id, method, json!({})).await;
            assert_eq!(response["error"]["code"], 4001, "{method}: {response}");
            assert_eq!(
                response["error"]["message"], "runtime_draining",
                "{method}: {response}"
            );
            assert_eq!(
                response["error"]["data"]["reason"], "runtime_draining",
                "{method}: {response}"
            );
        }

        assert!(crate::drain_control::cancel_drain_request(home.path()).unwrap());
        let health = ws_rpc_call(&mut socket, &mut pending, 5, "health", json!({})).await;
        assert_eq!(health["result"]["status"], "ok", "{health}");
        server.abort();
    }

    #[tokio::test]
    async fn drain_marker_refuses_live_prompt_submit_without_running_turns_and_allows_ping() {
        let home = tempfile::tempdir().unwrap();
        crate::drain_control::write_drain_request(home.path(), "ws-test", false).unwrap();
        let turn_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(CountingAgent(Arc::clone(&turn_calls))),
            pairing,
            TestRouterOptions {
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        let ping = ws_rpc_call(&mut socket, &mut pending, 1, "ping", json!({})).await;
        assert_eq!(ping["result"]["ok"], true, "{ping}");
        assert_eq!(ping["result"]["pong"], true, "{ping}");

        let response = ws_rpc_call(
            &mut socket,
            &mut pending,
            2,
            "prompt.submit",
            json!({
                "session_id": "drain-guard-session",
                "text": "must not execute while draining"
            }),
        )
        .await;
        assert_eq!(response["error"]["code"], 4001, "{response}");
        assert_eq!(
            response["error"]["message"], "runtime_draining",
            "{response}"
        );
        assert_eq!(
            response["error"]["data"]["reason"], "runtime_draining",
            "{response}"
        );
        assert!(response.get("result").is_none(), "{response}");

        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            turn_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "prompt.submit during an active drain must execute zero agent turns"
        );
        server.abort();
    }

    #[tokio::test]
    async fn stale_epoch_and_expired_drain_markers_do_not_refuse_websocket_methods() {
        let current_epoch = crate::drain_control::current_instantiation_epoch();
        let mut markers = Vec::new();
        if !current_epoch.is_empty() {
            markers.push((
                "stale-epoch",
                json!({
                    "action": "drain",
                    "requested_at": OffsetDateTime::now_utc()
                        .format(&time::format_description::well_known::Rfc3339)
                        .unwrap(),
                    "principal": "ws-test",
                    "epoch": "prior-instantiation:0",
                    "suppress_notification": true,
                }),
            ));
        }
        markers.push((
            "expired",
            json!({
                "action": "drain",
                "requested_at": (OffsetDateTime::now_utc() - time::Duration::seconds(3601))
                    .format(&time::format_description::well_known::Rfc3339)
                    .unwrap(),
                "principal": "ws-test",
                "epoch": current_epoch,
                "suppress_notification": true,
            }),
        ));
        for (name, marker) in markers {
            let home = tempfile::tempdir().unwrap();
            std::fs::write(
                crate::drain_control::drain_request_path(home.path()),
                marker.to_string(),
            )
            .unwrap();
            let (addr, server) = spawn_test_router(TestRouterOptions {
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            })
            .await;
            let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
            assert!(head.starts_with("HTTP/1.1 101"), "{name}: {head}");
            let health = ws_rpc_call(&mut socket, &mut pending, 1, "health", json!({})).await;
            assert_eq!(health["result"]["status"], "ok", "{name}: {health}");
            let ping = ws_rpc_call(&mut socket, &mut pending, 2, "ping", json!({})).await;
            assert_eq!(ping["result"]["pong"], true, "{name}: {ping}");
            server.abort();
        }
    }

    #[tokio::test]
    async fn w42d1_gateway_requires_auth_and_rejects_foreign_host() {
        let (addr, server) = spawn_test_router(TestRouterOptions {
            bearer_token: Some(Zeroizing::new("wave42-secret".to_owned())),
            allowed_hosts: vec!["dashboard.example".to_owned()],
            ..TestRouterOptions::default()
        })
        .await;

        for path in ["/v1/models", "/api/sessions"] {
            let response = raw_http(
                addr,
                &format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
            )
            .await;
            assert!(response.starts_with("HTTP/1.1 401"), "{path}: {response}");
        }

        let foreign_host = raw_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: attacker.example\r\nAuthorization: Bearer wave42-secret\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(foreign_host.starts_with("HTTP/1.1 403"), "{foreign_host}");

        let foreign_health = raw_http(
            addr,
            "GET /healthz HTTP/1.1\r\nHost: attacker.example\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            foreign_health.starts_with("HTTP/1.1 403"),
            "{foreign_health}"
        );

        let allowed = raw_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: dashboard.example\r\nAuthorization: Bearer wave42-secret\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(allowed.starts_with("HTTP/1.1 200"), "{allowed}");
        server.abort();
    }

    #[tokio::test]
    async fn w42r2_gateway_auth_exempts_status_and_signed_peer_files_only() {
        const GATEWAY_SECRET: &str = "wave42-r2-gateway-secret";
        const PEER_SECRET: &str = "wave42-r2-peer-secret";
        let home = tempfile::tempdir().unwrap();
        std::fs::write(
            home.path().join(".env"),
            format!("HERMES_PEER_PASS_SECRET={PEER_SECRET}\n"),
        )
        .unwrap();
        let (addr, server) = spawn_test_router(TestRouterOptions {
            bearer_token: Some(Zeroizing::new(GATEWAY_SECRET.to_owned())),
            hermes_home: Some(home.path().to_path_buf()),
            ..TestRouterOptions::default()
        })
        .await;

        let signed_out = raw_http(
            addr,
            &format!("GET /api/status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert!(signed_out.starts_with("HTTP/1.1 200"), "{signed_out}");
        let signed_out_body = signed_out
            .split_once("\r\n\r\n")
            .map_or("", |(_, body)| body);
        let status: Value = serde_json::from_str(signed_out_body).unwrap();
        assert_eq!(
            status["peer_access"].as_u64(),
            Some(u64::from(crate::peer_files::PEER_ACCESS_CONTRACT)),
            "{signed_out_body}"
        );
        for private in [
            "install_id",
            "session_count",
            "job_count",
            "platforms",
            "profiles",
        ] {
            assert!(
                status.get(private).is_none(),
                "{private}: {signed_out_body}"
            );
        }
        let home_text = home.path().to_string_lossy().into_owned();
        assert!(
            !signed_out_body.contains(home_text.as_str()),
            "{signed_out_body}"
        );

        let authenticated = raw_http(
            addr,
            &format!(
                "GET /api/status HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {GATEWAY_SECRET}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(authenticated.starts_with("HTTP/1.1 200"), "{authenticated}");
        let authenticated_body = authenticated
            .split_once("\r\n\r\n")
            .map_or("", |(_, body)| body);
        assert!(
            authenticated_body.contains("\"session_count\""),
            "{authenticated_body}"
        );

        let peer_pass = crate::peer_files::issue_peer_pass(
            PEER_SECRET.as_bytes(),
            "peer-router-test",
            &[crate::peer_files::SCOPE_FILES],
            Duration::from_secs(600),
        )
        .unwrap();
        let peer_files = raw_http(
            addr,
            &format!(
                "GET /api/peer/files HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {peer_pass}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(peer_files.starts_with("HTTP/1.1 200"), "{peer_files}");
        assert!(
            peer_files
                .split_once("\r\n\r\n")
                .is_some_and(|(_, body)| body.contains("\"entries\"")),
            "{peer_files}"
        );

        let peer_on_dashboard = raw_http(
            addr,
            &format!(
                "GET /api/sessions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {peer_pass}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(
            peer_on_dashboard.starts_with("HTTP/1.1 401"),
            "{peer_on_dashboard}"
        );

        for request in [
            format!(
                "GET /api/peer/files HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {GATEWAY_SECRET}\r\nConnection: close\r\n\r\n"
            ),
            format!(
                "GET /api/peer/files HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {GATEWAY_SECRET}\r\nX-Hermes-Peer-Scope: agents:files\r\nX-Hermes-Peer-Principal: forged\r\nConnection: close\r\n\r\n"
            ),
            format!(
                "GET /api/peer/files HTTP/1.1\r\nHost: {addr}\r\nX-Hermes-Peer-Scope: agents:files\r\nX-Hermes-Peer-Principal: forged\r\nConnection: close\r\n\r\n"
            ),
        ] {
            let rejected = raw_http(addr, &request).await;
            assert!(
                rejected.starts_with("HTTP/1.1 401") || rejected.starts_with("HTTP/1.1 403"),
                "{rejected}"
            );
        }
        server.abort();
    }

    fn write_managed_marker(home: &std::path::Path) {
        std::fs::create_dir_all(home).unwrap();
        std::fs::write(home.join(".managed"), b"").unwrap();
    }

    fn test_runtime_with_home(home: &std::path::Path) -> Arc<RuntimeState> {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wave42-d4-pairing").unwrap()));
        build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                hermes_home: Some(home.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap()
    }

    async fn spawn_router_for_home(
        home: &std::path::Path,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wave42-d4-http").unwrap()));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                hermes_home: Some(home.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle)
    }

    #[tokio::test]
    async fn w42d4_managed_and_drain_states_reject_every_mutating_method() {
        let managed = tempfile::tempdir().unwrap();
        write_managed_marker(managed.path());
        let managed_state = test_runtime_with_home(managed.path());
        for method in WS_MUTATING_METHODS {
            let refusal = managed_state.check_ws_write_allowed(method).unwrap_err();
            assert_eq!(
                refusal,
                GatewayWriteRefusal::ManagedInstall,
                "managed install allowed {method}"
            );
        }
        assert!(managed_state.check_ws_write_allowed("health").is_ok());
        let managed_http = chat_completions(
            State(Arc::clone(&managed_state)),
            HeaderMap::new(),
            Bytes::from_static(b"{}"),
        )
        .await;
        assert_eq!(managed_http.status(), StatusCode::CONFLICT);
        let (managed_addr, managed_server) = spawn_router_for_home(managed.path()).await;
        let (managed_job_status, _) =
            raw_http_post(managed_addr, "/api/jobs/wave42-job/run", "", &[]).await;
        assert_eq!(managed_job_status, 409);
        managed_server.abort();

        let draining = tempfile::tempdir().unwrap();
        crate::drain_control::write_drain_request(draining.path(), "wave42-test", true).unwrap();
        let draining_state = test_runtime_with_home(draining.path());
        for method in WS_MUTATING_METHODS {
            let refusal = draining_state.check_ws_write_allowed(method).unwrap_err();
            assert_eq!(
                refusal,
                GatewayWriteRefusal::Draining,
                "drain allowed {method}"
            );
            assert_ne!(refusal.ws_reason(), "");
        }
        let draining_http = chat_completions(
            State(Arc::clone(&draining_state)),
            HeaderMap::new(),
            Bytes::from_static(b"{}"),
        )
        .await;
        assert_eq!(draining_http.status(), StatusCode::SERVICE_UNAVAILABLE);
        let (draining_addr, draining_server) = spawn_router_for_home(draining.path()).await;
        let (draining_job_status, draining_job_body) =
            raw_http_post(draining_addr, "/api/jobs/wave42-job/run", "", &[]).await;
        assert_eq!(draining_job_status, 503);
        assert!(
            draining_job_body.contains("draining"),
            "{draining_job_body}"
        );
        draining_server.abort();
    }

    struct DetachedTurnAgent {
        store: Arc<StateStore>,
        started: tokio::sync::mpsc::UnboundedSender<String>,
        release: Arc<tokio::sync::Notify>,
        answer: String,
    }

    #[async_trait]
    impl GatewayAgent for DetachedTurnAgent {
        async fn execute_turn(
            &self,
            session_id: &SessionId,
            prompt: &str,
            events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            let _ = self.started.send(prompt.to_owned());
            if let Some(events) = events {
                let _ = events
                    .send(AgentEvent::TextDelta {
                        delta: "partial".to_owned(),
                    })
                    .await;
            }
            self.release.notified().await;
            self.store.append_message(
                session_id,
                &Message::assistant(self.answer.clone(), None, Vec::new()),
            )?;
            Ok(TurnOutput {
                content: self.answer.clone(),
                usage: TokenUsage::default(),
            })
        }
    }

    #[tokio::test]
    async fn w42d2_ws_disconnect_does_not_cancel_session_owned_turn() {
        let home = tempfile::tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let release = Arc::new(tokio::sync::Notify::new());
        let answer = "detached turn completed".to_owned();
        let agent = Arc::new(DetachedTurnAgent {
            store: Arc::clone(&store),
            started: started_tx,
            release: Arc::clone(&release),
            answer: answer.clone(),
        });
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wave42-d2-pairing").unwrap()));
        let (router, router_store, _controls) = build_router_for_test_with_options(
            agent,
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let (mut first, head, _pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "turn.send",
            "params": {"session_id": "detached-session", "prompt": "slow tool"}
        });
        ws_send_masked_text(&mut first, &request.to_string()).await;
        let prompt = tokio::time::timeout(Duration::from_secs(2), started_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prompt, "slow tool");
        drop(first);
        release.notify_one();

        let session = SessionId("detached-session".to_owned());
        let persisted = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let messages = router_store.load_messages(&session).unwrap();
                if messages.iter().any(|message| message.content == answer) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(persisted.is_ok(), "turn was cancelled by the disconnect");

        let mut reconnected = None;
        for attempt in 0..40 {
            let (mut socket, reconnect_head, mut reconnect_pending) =
                ws_handshake(addr, &addr.to_string(), "").await;
            assert!(
                reconnect_head.starts_with("HTTP/1.1 101"),
                "{reconnect_head}"
            );
            let reply = ws_rpc_call(
                &mut socket,
                &mut reconnect_pending,
                2,
                "turn.subscribe",
                json!({"session_id": "detached-session"}),
            )
            .await;
            if reply["result"]["status"] == "completed" {
                assert_eq!(reply["result"]["response"], answer.as_str());
                let history = ws_rpc_call(
                    &mut socket,
                    &mut reconnect_pending,
                    3,
                    "session.history",
                    json!({"session_id": "detached-session"}),
                )
                .await;
                assert!(
                    history["result"].to_string().contains(answer.as_str()),
                    "{history}"
                );
                reconnected = Some(reply);
                break;
            }
            drop(socket);
            tokio::time::sleep(Duration::from_millis(25)).await;
            assert!(attempt < 39, "reconnect never observed completed turn");
        }
        assert!(reconnected.is_some());
        server.abort();
    }

    #[tokio::test]
    async fn w42d2_active_prompt_submit_reconnect_emits_message_start_before_complete() {
        let home = tempfile::tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let release = Arc::new(tokio::sync::Notify::new());
        let answer = "prompt submit reconnect answer".to_owned();
        let agent = Arc::new(DetachedTurnAgent {
            store: Arc::clone(&store),
            started: started_tx,
            release: Arc::clone(&release),
            answer: answer.clone(),
        });
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wave42-d2-prompt").unwrap()));
        let (router, _router_store, _controls) = build_router_for_test_with_options(
            agent,
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let (mut first, head, _pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "prompt.submit",
            "params": {"session_id": "prompt-reconnect-session", "text": "slow upstream turn"}
        });
        ws_send_masked_text(&mut first, &request.to_string()).await;
        let prompt = tokio::time::timeout(Duration::from_secs(2), started_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prompt, "slow upstream turn");
        drop(first);

        let (mut second, mut reconnect_pending) = {
            let mut subscribed = None;
            for attempt in 0..40 {
                let (mut socket, reconnect_head, mut pending) =
                    ws_handshake(addr, &addr.to_string(), "").await;
                assert!(
                    reconnect_head.starts_with("HTTP/1.1 101"),
                    "{reconnect_head}"
                );
                let reply = ws_rpc_call(
                    &mut socket,
                    &mut pending,
                    2,
                    "turn.subscribe",
                    json!({"session_id": "prompt-reconnect-session"}),
                )
                .await;
                if reply["result"]["subscribed"] == true {
                    subscribed = Some((socket, pending));
                    break;
                }
                drop(socket);
                tokio::time::sleep(Duration::from_millis(25)).await;
                assert!(attempt < 39, "reconnect never subscribed: {reply}");
            }
            subscribed.unwrap()
        };

        release.notify_one();

        let mut observed_events = Vec::new();
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let raw = ws_read_text(&mut second, &mut reconnect_pending)
                    .await
                    .unwrap();
                let frame: Value = serde_json::from_str(&raw).unwrap();
                if frame.get("method").and_then(Value::as_str) == Some("event")
                    && let Some(event_name) = frame.pointer("/params/type").and_then(Value::as_str)
                {
                    observed_events.push(event_name.to_owned());
                    if event_name == "message.complete" {
                        assert_eq!(
                            frame.pointer("/params/payload/status"),
                            Some(&json!("complete"))
                        );
                        assert_eq!(
                            frame.pointer("/params/payload/text"),
                            Some(&json!(answer.as_str()))
                        );
                        break;
                    }
                }
            }
        })
        .await
        .unwrap();

        assert_eq!(
            observed_events.first().map(String::as_str),
            Some("message.start"),
            "reconnect must receive message.start first: {observed_events:?}"
        );
        assert_eq!(
            observed_events
                .iter()
                .filter(|name| name.as_str() == "message.start")
                .count(),
            1,
            "duplicate message.start observed: {observed_events:?}"
        );
        assert_eq!(
            observed_events.last().map(String::as_str),
            Some("message.complete"),
            "reconnect must end with message.complete: {observed_events:?}"
        );
        server.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn w42d3_responses_api_binds_approval_to_turn_capability() {
        struct ApprovalParkingAgent {
            broker: Arc<GatewayApprovalBroker>,
        }

        #[async_trait]
        impl GatewayAgent for ApprovalParkingAgent {
            async fn execute_turn(
                &self,
                session_id: &SessionId,
                _prompt: &str,
                _events: Option<EventSender>,
                _cancel: watch::Receiver<bool>,
            ) -> HermesResult<TurnOutput> {
                let choice = self
                    .broker
                    .request_approval(ApprovalRequest::new(
                        session_id.clone(),
                        "shell".to_owned(),
                        json!({"command": "true"}),
                        "responses approval test".to_owned(),
                        hermes_security::approval::RiskLevel::High,
                    ))
                    .await?;
                Ok(TurnOutput {
                    content: format!("approved:{choice:?}"),
                    usage: TokenUsage::default(),
                })
            }
        }

        let home = tempfile::tempdir().unwrap();
        let broker = Arc::new(GatewayApprovalBroker::new());
        let agent = Arc::new(ApprovalParkingAgent {
            broker: Arc::clone(&broker),
        });
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wave42-d3-resp").unwrap()));
        let bearer = "wave42-d3-responses-secret";
        let runtime = build_runtime_for_test_with_options(
            agent,
            pairing,
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new(bearer.to_owned())),
                hermes_home: Some(home.path().to_path_buf()),
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let expected_principal = authenticated_principal(&runtime, "http");
        let router = router_from_runtime(Arc::clone(&runtime));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let session = "resp-session";
        let turn_cap = "resp-turn-capability";
        let auth_header = format!("Bearer {bearer}");
        let start_headers = vec![
            ("authorization", auth_header.clone()),
            ("x-hermes-turn-id", turn_cap.to_owned()),
        ];
        let start_body = json!({
            "model": "hermes",
            "input": "run gated step",
            "session_id": session,
        })
        .to_string();
        let response_task = tokio::spawn(async move {
            raw_http_post(addr, "/v1/responses", &start_body, &start_headers).await
        });

        let (parked_session, approval_id, parked_turn) =
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let summaries = broker.pending_summary(|_| true);
                    if let Some(first) = summaries.first() {
                        let sid = first["session_id"].as_str().unwrap().to_owned();
                        let aid = first["approval_id"].as_str().unwrap().to_owned();
                        let tid = first["turn_id"].as_str().unwrap().to_owned();
                        return (sid, aid, tid);
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();

        assert_eq!(parked_session, session);
        assert_eq!(parked_turn, turn_cap);
        assert_eq!(
            broker.turn_binding(session),
            Some(ApprovalTurnBinding {
                principal: expected_principal.clone(),
                turn_id: turn_cap.to_owned(),
            }),
            "parked approval must be bound to the authenticated HTTP principal and turn capability"
        );

        // Supported HTTP control grammar is `/approve [once|session|always]`;
        // this session has exactly one parked prompt (`approval_id`).
        let control_body = |input: &str| {
            json!({
                "model": "hermes",
                "input": input,
                "session_id": session,
            })
            .to_string()
        };

        // Missing turn capability: the control call must not settle the approval.
        let body = control_body("/approve");
        let (status, body) = raw_http_post(
            addr,
            "/v1/responses",
            &body,
            &[("authorization", auth_header.clone())],
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("No approval prompt is pending."), "{body}");
        assert_eq!(
            broker.pending_count(),
            1,
            "unbound control settled {approval_id}"
        );
        assert!(
            !response_task.is_finished(),
            "original turn was settled without a turn capability"
        );

        // Wrong turn capability: the control call must also fail closed.
        let body = control_body("/approve");
        let (status, body) = raw_http_post(
            addr,
            "/v1/responses",
            &body,
            &[
                ("authorization", auth_header.clone()),
                ("x-hermes-turn-id", "resp-wrong-turn-capability".to_owned()),
            ],
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("No approval prompt is pending."), "{body}");
        assert_eq!(
            broker.pending_count(),
            1,
            "mismatched control settled {approval_id}"
        );
        assert!(
            !response_task.is_finished(),
            "original turn was settled by a wrong turn capability"
        );

        // Matching capability: the HTTP control call settles the parked approval.
        let body = control_body("/approve");
        let (status, body) = raw_http_post(
            addr,
            "/v1/responses",
            &body,
            &[
                ("authorization", auth_header),
                ("x-hermes-turn-id", turn_cap.to_owned()),
            ],
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(
            body.contains("Approval decision recorded: approved once."),
            "{body}"
        );
        assert_eq!(
            broker.pending_count(),
            0,
            "matching control left {approval_id} pending"
        );

        let (status, body) = tokio::time::timeout(Duration::from_secs(2), response_task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("approved:ApproveOnce"), "{body}");
        server.abort();
    }

    #[tokio::test]
    async fn w42d3a_http_approval_requires_principal_and_turn_capability() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let session_id = SessionId("victim-session".to_owned());
        broker.bind_turn(session_id.as_str(), "http:owner", "owner-turn");
        let parked = {
            let broker = Arc::clone(&broker);
            let session_id = session_id.clone();
            tokio::spawn(async move {
                broker
                    .request_approval(ApprovalRequest::new(
                        session_id,
                        "shell".to_owned(),
                        json!({"command": "true"}),
                        "test approval".to_owned(),
                        hermes_security::approval::RiskLevel::High,
                    ))
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            while broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        let controls = Arc::new(TurnControls::default());
        let denied = run_controlled_turn_traced(
            Arc::new(NoopAgent),
            Arc::clone(&controls),
            Some(Arc::clone(&broker)),
            session_id.clone(),
            "/approve".to_owned(),
            None,
            None,
            Some(TurnApprovalContext {
                principal: "http:attacker".to_owned(),
                turn_id: "guessed-turn".to_owned(),
                display_kind: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(denied.content, "No approval prompt is pending.");
        assert!(!parked.is_finished());
        assert_eq!(broker.pending_count(), 1);

        let accepted = run_controlled_turn_traced(
            Arc::new(NoopAgent),
            controls,
            Some(Arc::clone(&broker)),
            session_id,
            "/approve".to_owned(),
            None,
            None,
            Some(TurnApprovalContext {
                principal: "http:owner".to_owned(),
                turn_id: "owner-turn".to_owned(),
                display_kind: None,
            }),
        )
        .await
        .unwrap();
        assert!(accepted.content.contains("Approval decision recorded"));
        assert_eq!(parked.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);
    }

    struct ControlledDeleteAgent {
        started: Option<Arc<tokio::sync::Notify>>,
        release: Option<Arc<Mutex<std::sync::mpsc::Receiver<()>>>>,
        fail: bool,
    }

    #[async_trait]
    impl GatewayAgent for ControlledDeleteAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "delete test".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn delete_session(
            &self,
            _store: &StateStore,
            _session_id: &SessionId,
        ) -> HermesResult<bool> {
            if let Some(started) = self.started.as_ref() {
                started.notify_one();
            }
            if let Some(release) = self.release.as_ref() {
                let receiver = release
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = receiver.recv();
            }
            if self.fail {
                Err(HermesError::Storage(
                    "synthetic backend delete failure".to_owned(),
                ))
            } else {
                Ok(true)
            }
        }
    }

    struct DeleteRecordingAgent {
        store: Arc<StateStore>,
        deleted: Arc<AtomicBool>,
    }

    #[async_trait]
    impl GatewayAgent for DeleteRecordingAgent {
        async fn execute_turn(
            &self,
            session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: session_id.as_str().to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn delete_session(&self, store: &StateStore, session_id: &SessionId) -> HermesResult<bool> {
            self.deleted.store(true, Ordering::Release);
            let _ = &self.store;
            store.delete_session(session_id)
        }
    }

    #[tokio::test]
    async fn w42d3c_session_deletion_clears_broker_and_session_turn_state() {
        let home = tempfile::tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let deleted = Arc::new(AtomicBool::new(false));
        let agent = Arc::new(DeleteRecordingAgent {
            store: Arc::clone(&store),
            deleted: Arc::clone(&deleted),
        });
        let broker = Arc::new(GatewayApprovalBroker::new());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wave42-d3-pairing").unwrap()));
        let runtime = build_runtime_for_test_with_options(
            agent,
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                hermes_home: Some(home.path().to_path_buf()),
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let session = SessionId("deletion-session".to_owned());
        ensure_session_for_agent(&runtime, &session, "test", "hermes")
            .await
            .unwrap();
        let _pending = broker.register_scoped("delete-me", session.as_str(), true, true, "");
        broker.bind_turn(session.as_str(), "http:owner", "delete-turn");
        runtime.session_turns.begin(
            session.as_str(),
            "delete-turn",
            WsTurnMode::Native,
            json!({}),
        );
        assert!(
            runtime
                .session_turns
                .active_turn_id(session.as_str())
                .is_some()
        );

        let removed = delete_session_with_cleanup(&runtime, &session)
            .await
            .unwrap();
        assert!(removed);
        assert!(deleted.load(Ordering::Acquire));
        assert_eq!(broker.pending_count(), 0);
        assert!(
            runtime
                .session_turns
                .active_turn_id(session.as_str())
                .is_none()
        );
        assert!(store.get_session(&session).unwrap().is_none());
    }

    #[tokio::test]
    async fn failed_or_inflight_backend_deletion_keeps_global_session_owner() {
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let started = Arc::new(tokio::sync::Notify::new());
        let runtime = build_runtime_for_test_with_options(
            Arc::new(ControlledDeleteAgent {
                started: Some(Arc::clone(&started)),
                release: Some(Arc::new(Mutex::new(release_rx))),
                fail: false,
            }),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let session = SessionId("delete-owner-pin".to_owned());
        let mut connection = WsConnectionState::new(&runtime);
        assert!(connection.claim(&session).unwrap());
        let conn_id = connection.conn_id;
        let deletion = {
            let runtime = Arc::clone(&runtime);
            let session = session.clone();
            tokio::spawn(async move { delete_session_with_cleanup(&runtime, &session).await })
        };
        started.notified().await;
        assert_eq!(
            runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(session.as_str()),
            Some(&conn_id)
        );
        release_tx.send(()).unwrap();
        assert!(deletion.await.unwrap().unwrap());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(session.as_str())
        );
        drop(connection);

        let failing_runtime = build_runtime_for_test_with_options(
            Arc::new(ControlledDeleteAgent {
                started: None,
                release: None,
                fail: true,
            }),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let failing_session = SessionId("delete-owner-error".to_owned());
        let mut failing_connection = WsConnectionState::new(&failing_runtime);
        assert!(failing_connection.claim(&failing_session).unwrap());
        let failing_owner = failing_connection.conn_id;
        let error = delete_session_with_cleanup(&failing_runtime, &failing_session)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Storage(_)));
        assert_eq!(
            failing_runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(failing_session.as_str()),
            Some(&failing_owner)
        );
        drop(failing_connection);
        assert!(
            failing_runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .is_empty()
        );
    }

    /// A local conversation of a hosted room (bot_room) or a cron job, rotated
    /// once by a reset: the creation receipt stays on the logical owner while
    /// the session list moves to the fresh segment.
    fn seed_local_segment_conversation(store: &StateStore, owner: &str, label: &str) {
        let stamp = OffsetDateTime::from_unix_timestamp(0).unwrap();
        let owner_id = SessionId(owner.to_owned());
        let mut rows = Vec::new();
        rows.push(SessionMetadata {
            id: owner_id.clone(),
            title: format!("Fixture {owner}"),
            platform: label.to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: stamp,
            updated_at: stamp,
        });
        // The reset segment, then a compression tip chained onto it.
        rows.push(SessionMetadata {
            id: SessionId("gw-reset-segment".to_owned()),
            title: "Fixture gw-reset-segment".to_owned(),
            platform: label.to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: Some(owner_id.clone()),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: stamp,
            updated_at: stamp,
        });
        rows.push(SessionMetadata {
            id: SessionId("gw-tip-segment".to_owned()),
            title: "Fixture gw-tip-segment".to_owned(),
            platform: label.to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: Some(SessionId("gw-reset-segment".to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: stamp,
            updated_at: stamp,
        });
        for row in rows {
            let id = row.id.clone();
            store.create_session(&row).unwrap();
            store
                .set_session_origin(
                    &id,
                    &hermes_storage::SessionOrigin {
                        user_id: Some("owner".to_owned()),
                        chat_id: Some(owner.to_owned()),
                        chat_type: Some("dm".to_owned()),
                    },
                )
                .unwrap();
        }
        store
            .append_message(&owner_id, &Message::user("owner-history-marker"))
            .unwrap();
    }

    #[tokio::test]
    async fn resume_by_a_room_or_cron_segment_opens_the_logical_owner() {
        for label in ["bot_room", "cron"] {
            let runtime = build_runtime_for_test_with_options(
                Arc::new(NoopAgent),
                test_pairing(),
                TestRouterOptions::default(),
            )
            .unwrap();
            seed_local_segment_conversation(&runtime.store, "local-gw-owner", label);
            let mut connection = WsConnectionState::new(&runtime);
            for segment in ["gw-reset-segment", "gw-tip-segment"] {
                let resumed = ws_direct_write(
                    &runtime,
                    &mut connection,
                    1,
                    "session.resume",
                    json!({"session_id": segment}),
                )
                .await;
                assert_eq!(
                    resumed["result"]["session_id"], "local-gw-owner",
                    "label {label}, segment {segment}: {resumed}"
                );
            }
        }
    }

    #[tokio::test]
    async fn ws_session_lifecycle_is_live_in_the_notification_service() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let mut connection = WsConnectionState::new(&runtime);

        let created = ws_direct_write(
            &runtime,
            &mut connection,
            1,
            "session.create",
            json!({"session_id": "notify-tab"}),
        )
        .await;
        assert_eq!(created["result"]["id"], "notify-tab", "{created}");
        assert!(
            runtime
                .notifications()
                .session("notify-tab")
                .is_some_and(|tab| tab.session_key() == "notify-tab")
        );

        // A resumed compression segment anchors the tab on the logical
        // owner conversation the segment continues.
        seed_local_segment_conversation(&runtime.store, "local-gw-owner", "bot_room");
        let resumed = ws_direct_write(
            &runtime,
            &mut connection,
            2,
            "session.resume",
            json!({"session_id": "gw-reset-segment"}),
        )
        .await;
        assert_eq!(
            resumed["result"]["session_id"], "local-gw-owner",
            "{resumed}"
        );
        assert!(
            runtime
                .notifications()
                .session("local-gw-owner")
                .is_some_and(|tab| tab.session_key() == "local-gw-owner")
        );

        let closed = ws_direct_write(
            &runtime,
            &mut connection,
            3,
            "session.close",
            json!({"session_id": "notify-tab"}),
        )
        .await;
        assert_eq!(
            closed["result"],
            json!({"session_id": "notify-tab", "closed": true}),
            "{closed}"
        );
        assert!(runtime.notifications().session("notify-tab").is_none());
    }

    #[tokio::test]
    async fn stored_reads_by_a_room_segment_read_the_owner() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_local_segment_conversation(&runtime.store, "local-gw-owner", "bot_room");
        let conn_id = WsConnectionState::new(&runtime).conn_id;
        for (id, method) in [
            (1_i64, "session.status"),
            (2_i64, "session.history"),
            (3_i64, "session.usage"),
            (4_i64, "session.context_breakdown"),
        ] {
            let reply = ws_direct_read(
                &runtime,
                conn_id,
                id,
                method,
                &json!({"session_id": "gw-reset-segment"}),
            );
            assert!(reply["error"].is_null(), "{method}: {reply}");
            assert!(!reply["result"].is_null(), "{method}: {reply}");
        }
        // The history read lands on the owner's rows, not the segment's.
        let history = ws_direct_read(
            &runtime,
            conn_id,
            5,
            "session.history",
            &json!({"session_id": "gw-reset-segment"}),
        );
        assert!(
            history["result"]
                .to_string()
                .contains("owner-history-marker"),
            "{history}"
        );
        // events.since deliberately keeps the id the caller holds: the replay
        // state is keyed by the live id, never the owner mapping.
        let events = ws_direct_read(
            &runtime,
            conn_id,
            6,
            "session.events.since",
            &json!({"session_id": "gw-reset-segment"}),
        );
        assert!(events["error"].is_null(), "{events}");
        assert!(
            !events["result"]["events"]
                .to_string()
                .contains("owner-history-marker"),
            "{events}"
        );
        // A read that already names the owner stays on its own target.
        let owner_read = ws_direct_read(
            &runtime,
            conn_id,
            7,
            "session.context_breakdown",
            &json!({"session_id": "local-gw-owner"}),
        );
        assert!(owner_read["error"].is_null(), "{owner_read}");
    }

    #[tokio::test]
    async fn resolved_segment_reads_reject_a_foreign_owner_or_segment_claim() {
        for claim in ["resume-owner", "resume-segment", "claim-segment"] {
            let runtime = build_runtime_for_test_with_options(
                Arc::new(NoopAgent),
                test_pairing(),
                TestRouterOptions::default(),
            )
            .unwrap();
            seed_local_segment_conversation(&runtime.store, "local-gw-owner", "bot_room");
            let mut owner_connection = WsConnectionState::new(&runtime);
            if claim == "claim-segment" {
                let claimed = owner_connection
                    .claim(&SessionId("gw-reset-segment".to_owned()))
                    .unwrap();
                assert!(claimed);
            } else {
                let resume_id = if claim == "resume-owner" {
                    "local-gw-owner"
                } else {
                    "gw-reset-segment"
                };
                let resumed = ws_direct_write(
                    &runtime,
                    &mut owner_connection,
                    1,
                    "session.resume",
                    json!({"session_id": resume_id}),
                )
                .await;
                assert_eq!(
                    resumed["result"]["session_id"], "local-gw-owner",
                    "{claim}: {resumed}"
                );
            }

            let intruder = WsConnectionState::new(&runtime);
            for (id, method) in [
                (2_i64, "session.usage"),
                (3_i64, "session.context_breakdown"),
                (4_i64, "session.events.stats"),
                (5_i64, "session.control.read"),
            ] {
                let refused = ws_direct_read(
                    &runtime,
                    intruder.conn_id,
                    id,
                    method,
                    &json!({"session_id": "gw-reset-segment"}),
                );
                assert_eq!(
                    refused["error"]["code"],
                    serde_json::json!(-32001),
                    "{claim}, {method}: {refused}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_fork_that_copied_the_owner_chat_id_is_refused_by_name_over_ws() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_local_segment_conversation(&runtime.store, "local-gw-owner", "local");
        // A stray fork carries the owner's chat id without the lineage that
        // owns it: refused by name, never as an internal error.
        let stamp = OffsetDateTime::from_unix_timestamp(0).unwrap();
        runtime
            .store
            .create_session(&SessionMetadata {
                id: SessionId("gw-stray-fork".to_owned()),
                title: "Fixture gw-stray-fork".to_owned(),
                platform: "local".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: stamp,
                updated_at: stamp,
            })
            .unwrap();
        runtime
            .store
            .set_session_origin(
                &SessionId("gw-stray-fork".to_owned()),
                &hermes_storage::SessionOrigin {
                    user_id: Some("owner".to_owned()),
                    chat_id: Some("local-gw-owner".to_owned()),
                    chat_type: Some("dm".to_owned()),
                },
            )
            .unwrap();
        let mut connection = WsConnectionState::new(&runtime);
        let refused = ws_direct_write(
            &runtime,
            &mut connection,
            1,
            "session.resume",
            json!({"session_id": "gw-stray-fork"}),
        )
        .await;
        assert_eq!(
            refused["error"]["code"],
            serde_json::json!(crate::ws_rpc::NOT_FOUND),
            "{refused}"
        );
        assert_eq!(refused["error"]["message"], "Session not found");
    }

    struct CompressGateAgent {
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl GatewayAgent for CompressGateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        async fn compact_session(
            &self,
            _session_id: &SessionId,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<CompactSummary> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(CompactSummary {
                compressed: true,
                before_messages: 4,
                after_messages: 2,
            })
        }
    }

    async fn ws_next_frame(socket: &mut TcpStream, pending: &mut Vec<u8>) -> Value {
        let text = ws_read_text(socket, pending).await.unwrap();
        serde_json::from_str(text.as_str()).unwrap()
    }

    async fn ws_send_json(socket: &mut TcpStream, frame: Value) {
        ws_send_masked_text(socket, &frame.to_string()).await;
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn live_compress_lane_holds_only_its_chat_and_lets_reopen_overtake() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let runtime = build_runtime_for_test_with_options(
            Arc::new(CompressGateAgent {
                started: Arc::clone(&started),
                release: Arc::clone(&release),
            }),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "A");
        seed_detached_session(&runtime.store, "B");
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let frame = |id: &str, method: &str, params: Value| {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            })
        };

        ws_send_json(
            &mut socket,
            frame(
                "compress",
                "session.mutate",
                json!({"session_id": "A", "operation": "compress"}),
            ),
        )
        .await;
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();

        // Reopening the compressing chat overtakes the running summary.
        ws_send_json(
            &mut socket,
            frame("reopen-A", "session.resume", json!({"session_id": "A"})),
        )
        .await;
        let reopen = tokio::time::timeout(
            Duration::from_secs(2),
            ws_next_frame(&mut socket, &mut pending),
        )
        .await
        .unwrap();
        assert_eq!(reopen["id"], json!("reopen-A"), "{reopen}");

        // A change to the compressing chat queues behind it, in arrival order,
        // while another chat's prompt and a heartbeat keep moving.
        ws_send_json(
            &mut socket,
            frame(
                "send-A",
                "prompt.submit",
                json!({"session_id": "A", "text": "queued A"}),
            ),
        )
        .await;
        ws_send_json(
            &mut socket,
            frame(
                "resume-A-late",
                "session.resume",
                json!({"session_id": "A"}),
            ),
        )
        .await;
        ws_send_json(
            &mut socket,
            frame(
                "send-B",
                "prompt.submit",
                json!({"session_id": "B", "text": "move B"}),
            ),
        )
        .await;
        ws_send_json(&mut socket, frame("beat", "ping", json!({}))).await;
        let mut early_ids = Vec::new();
        while !early_ids.contains(&json!("beat")) || !early_ids.contains(&json!("send-B")) {
            let next = tokio::time::timeout(
                Duration::from_secs(2),
                ws_next_frame(&mut socket, &mut pending),
            )
            .await
            .unwrap();
            let id = next["id"].clone();
            assert_ne!(id, json!("compress"), "{next}");
            assert_ne!(id, json!("send-A"), "{next}");
            assert_ne!(id, json!("resume-A-late"), "{next}");
            early_ids.push(id);
        }

        release.notify_one();
        let expected_later = [json!("compress"), json!("send-A"), json!("resume-A-late")];
        let mut later_ids = Vec::new();
        while later_ids.len() < expected_later.len() {
            let next = tokio::time::timeout(
                Duration::from_secs(2),
                ws_next_frame(&mut socket, &mut pending),
            )
            .await
            .unwrap();
            let id = next["id"].clone();
            if expected_later.contains(&id) {
                later_ids.push(id);
            }
        }
        assert_eq!(
            later_ids,
            vec![json!("compress"), json!("send-A"), json!("resume-A-late")]
        );
        server.abort();
    }

    #[tokio::test]
    async fn live_session_watch_delivers_change_notices_to_a_live_consumer() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(StateStore::open(&dir.path().join("watch.db")).unwrap());
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                store: Some(store),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        // A real broadcast consumer and a real WebSocket session both subscribe
        // to the gateway-wide change stream, and the production watcher task
        // owns the file-backed read loop.
        let mut consumer = runtime.subscribe_session_changes();
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task =
            spawn_session_watch_task(Arc::clone(&runtime), Duration::from_millis(20), shutdown_rx);

        let first = tokio::time::timeout(Duration::from_secs(2), consumer.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(first.full_refresh && first.tree_changed, "{first:?}");
        let first_frame = loop {
            let frame = tokio::time::timeout(
                Duration::from_secs(2),
                ws_next_frame(&mut socket, &mut pending),
            )
            .await
            .unwrap();
            if frame["method"] == json!("sessions.changed") {
                break frame;
            }
        };
        assert_eq!(first_frame["params"]["full_refresh"], json!(true));

        // Mutate the file-backed SQLite database; the watcher must observe the
        // committed row and deliver the live change notice to both consumers.
        seed_detached_session(&runtime.store, "watched-session");
        let changed = loop {
            let notice = tokio::time::timeout(Duration::from_secs(2), consumer.recv())
                .await
                .unwrap()
                .unwrap();
            if notice.session_ids == vec!["watched-session".to_owned()] {
                break notice;
            }
        };
        assert!(changed.tree_changed, "{changed:?}");
        assert!(!changed.full_refresh, "{changed:?}");
        let changed_frame = loop {
            let frame = tokio::time::timeout(
                Duration::from_secs(2),
                ws_next_frame(&mut socket, &mut pending),
            )
            .await
            .unwrap();
            if frame["method"] == json!("sessions.changed")
                && frame["params"]["session_ids"] == json!(["watched-session"])
            {
                break frame;
            }
        };
        assert_eq!(changed_frame["params"]["tree_changed"], json!(true));
        {
            let watch = runtime.session_watch.lock().unwrap();
            let profile = watch.profile("default").unwrap();
            assert!(profile.last().is_some());
        }

        shutdown_tx.send(true).unwrap();
        task.await.unwrap();
        server.abort();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::assert_is_empty, clippy::too_many_lines)]
mod hs16_35_tests {
    use std::sync::{Condvar, Mutex};

    use axum::body::to_bytes;

    use super::*;

    struct DummyAgent;

    #[async_trait]
    impl GatewayAgent for DummyAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }
    }

    struct BlockingStopAgent {
        started: Arc<std::sync::atomic::AtomicUsize>,
        release: Arc<(Mutex<bool>, Condvar)>,
    }

    #[async_trait]
    impl GatewayAgent for BlockingStopAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.started
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let (lock, cvar) = &*self.release;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cvar.wait(released).unwrap();
            }
            Ok(0)
        }
    }

    struct RacingCreateAgent {
        store: Arc<StateStore>,
    }

    #[async_trait]
    impl GatewayAgent for RacingCreateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn uses_blocking_create_session(&self) -> bool {
            true
        }

        fn create_session_sync(&self, session_id: &SessionId, platform: &str) -> HermesResult<()> {
            let now = OffsetDateTime::now_utc();
            let meta = SessionMetadata {
                id: session_id.clone(),
                title: "winner".to_owned(),
                platform: platform.to_owned(),
                provider: "gateway".to_owned(),
                model: "winner-model".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            };
            let _ = self.store.create_session(&meta);
            Err(HermesError::Storage(
                "UNIQUE constraint failed: sessions.id".to_owned(),
            ))
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum InternalErrorKind {
        Storage,
        Config,
        Io,
        Serialization,
    }

    impl InternalErrorKind {
        const MARKER: &str = "a2a-internal-error-detail";

        fn error(self) -> HermesError {
            match self {
                Self::Storage => HermesError::Storage(format!(
                    "sqlite /var/lib/hermes/state.db {}",
                    Self::MARKER
                )),
                Self::Config => {
                    HermesError::Config(format!("config /etc/hermes/config.yaml {}", Self::MARKER))
                }
                Self::Io => HermesError::Io(std::io::Error::other(format!(
                    "open /etc/hermes/config.yaml: {}",
                    Self::MARKER
                ))),
                Self::Serialization => {
                    HermesError::Serialization(format!("serde_json failed for {}", Self::MARKER))
                }
            }
        }

        fn sanitized_message(self) -> &'static str {
            match self {
                Self::Storage => "Internal storage error",
                Self::Config => "Internal configuration error",
                Self::Io => "Internal I/O error",
                Self::Serialization => "Internal serialization error",
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum InternalFailureStage {
        CreateSession,
        ExecuteTurn,
    }

    struct InternalErrorAgent {
        kind: InternalErrorKind,
        stage: InternalFailureStage,
    }

    #[async_trait]
    impl GatewayAgent for InternalErrorAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            match self.stage {
                InternalFailureStage::ExecuteTurn => Err(self.kind.error()),
                InternalFailureStage::CreateSession => Ok(TurnOutput {
                    content: "unexpected success".to_owned(),
                    usage: TokenUsage::default(),
                }),
            }
        }

        async fn create_session(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            match self.stage {
                InternalFailureStage::CreateSession => Err(self.kind.error()),
                InternalFailureStage::ExecuteTurn => Ok(()),
            }
        }
    }

    fn test_pairing() -> Arc<Mutex<PairingGate>> {
        Arc::new(Mutex::new(PairingGate::new(b"hs16-35-pairing").unwrap()))
    }

    async fn response_text(response: Response) -> String {
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn chat_completions_controls_do_not_create_sessions() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                max_concurrent_turns_global: 0,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        for (prompt, stream) in [
            ("/stop", false),
            ("/approve once", false),
            ("/stop", true),
            ("/approve deny", true),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-hermes-session-id",
                HeaderValue::from_static("unknown-ctrl-sess"),
            );
            let body = serde_json::to_vec(&json!({
                "model": "hermes",
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
            }))
            .unwrap();
            let resp =
                chat_completions(State(Arc::clone(&runtime)), headers, Bytes::from(body)).await;
            let _ = response_text(resp).await;
        }
        assert!(runtime.store.list_sessions(50, 0).unwrap().is_empty());
    }

    #[tokio::test]
    async fn ws_control_commands_are_capped_and_offloaded_without_creating_sessions() {
        let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let agent = Arc::new(BlockingStopAgent {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
        });
        let runtime = build_runtime_for_test_with_options(
            agent,
            test_pairing(),
            TestRouterOptions {
                max_concurrent_turns_global: 0,
                max_concurrent_ws_controls_per_conn: 2,
                max_concurrent_ws_controls_global: 2,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (tx, _rx) = mpsc::channel(16);
        let conn_turn_permits = Arc::new(tokio::sync::Semaphore::new(0));
        let conn_control_permits = Arc::new(tokio::sync::Semaphore::new(2));
        let mut tasks = JoinSet::new();

        for i in 1..=2 {
            let immediate = spawn_ws_turn(
                &runtime,
                &tx,
                &conn_turn_permits,
                &conn_control_permits,
                &mut tasks,
                SessionId(format!("ws-stop-{i}")),
                "/stop".to_owned(),
                json!(i),
                WsTurnMode::Native,
                0,
                None,
                None,
                None,
            )
            .await;
            assert!(
                immediate.is_none(),
                "control {i} should spawn: {immediate:?}"
            );
        }
        assert_eq!(tasks.len(), 2);

        // Wait until both blocking stop_session calls entered the blocking pool.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while started.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 3rd /stop fails fast with JSON-RPC busy error and does not grow JoinSet.
        let rejected = spawn_ws_turn(
            &runtime,
            &tx,
            &conn_turn_permits,
            &conn_control_permits,
            &mut tasks,
            SessionId("ws-stop-3".to_owned()),
            "/stop".to_owned(),
            json!(3),
            WsTurnMode::Native,
            0,
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(rejected["error"]["code"], json!(-32029));
        assert_eq!(tasks.len(), 2);

        // Release blocked tasks and confirm permits recover and no sessions were created.
        {
            let (lock, cvar) = &*release;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        while tasks.join_next().await.is_some() {}
        assert!(runtime.store.list_sessions(50, 0).unwrap().is_empty());

        let recovered = spawn_ws_turn(
            &runtime,
            &tx,
            &conn_turn_permits,
            &conn_control_permits,
            &mut tasks,
            SessionId("ws-stop-4".to_owned()),
            "/stop".to_owned(),
            json!(4),
            WsTurnMode::Native,
            0,
            None,
            None,
            None,
        )
        .await;
        assert!(recovered.is_none());
        while tasks.join_next().await.is_some() {}
    }

    #[tokio::test]
    async fn ensure_session_handles_concurrent_race_and_agent_unique_conflict() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let mut join = JoinSet::new();
        for _ in 0..8 {
            let state = Arc::clone(&runtime);
            join.spawn(async move {
                ensure_session_for_agent(&state, &SessionId("race-1".to_owned()), "ws", "hermes")
                    .await
            });
        }
        while let Some(res) = join.join_next().await {
            assert!(res.unwrap().is_ok());
        }
        let messages = runtime
            .store
            .load_messages(&SessionId("race-1".to_owned()))
            .unwrap();
        assert_eq!(messages.len(), 1);

        // Simulated concurrent race inside blocking agent create_session_sync.
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let race_runtime = build_runtime_for_test_with_options(
            Arc::new(RacingCreateAgent {
                store: Arc::clone(&store),
            }),
            test_pairing(),
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let meta = ensure_session_for_agent(
            &race_runtime,
            &SessionId("race-2".to_owned()),
            "ws",
            "loser-model",
        )
        .await
        .unwrap();
        assert_eq!(meta.model, "winner-model");
        assert!(
            store
                .load_messages(&SessionId("race-2".to_owned()))
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn hs35_bounds_normalization_redaction_and_headers() {
        let empty_runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("   ".to_owned())),
                webhook_secret: Some(Zeroizing::new(String::new())),
                whatsapp_app_secret: Some(Zeroizing::new("\t".to_owned())),
                whatsapp_verify_token: Some(Zeroizing::new("\n".to_owned())),
                msgraph_client_state: Some(Zeroizing::new("  ".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        assert!(empty_runtime.bearer_token.is_none());
        assert!(empty_runtime.webhook_secret.is_none());
        assert!(empty_runtime.whatsapp_app_secret.is_none());
        assert!(empty_runtime.whatsapp_verify_token.is_none());
        assert!(empty_runtime.msgraph_client_state.is_none());

        let bearer = "gw-bearer-secret-998877";
        let webhook = "gw-webhook-secret-665544";
        let runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new(bearer.to_owned())),
                webhook_secret: Some(Zeroizing::new(webhook.to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        // Storage/IO errors return generic 500 strings without internal paths.
        let storage_resp = hermes_error(
            &HermesError::Storage("sqlite /var/lib/hermes/state.db UNIQUE".to_owned()),
            runtime.secrets(),
        );
        assert_eq!(storage_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let storage_body = response_text(storage_resp).await;
        assert!(
            storage_body.contains("Internal storage error"),
            "{storage_body}"
        );
        assert!(!storage_body.contains("/var/lib"), "{storage_body}");

        let io_resp = hermes_error(
            &HermesError::Io(std::io::Error::other("/etc/shadow")),
            runtime.secrets(),
        );
        assert_eq!(io_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let io_body = response_text(io_resp).await;
        assert!(io_body.contains("Internal I/O error"), "{io_body}");
        assert!(!io_body.contains("/etc/shadow"), "{io_body}");

        // Gateway configured secrets are redacted in both HTTP and WS errors.
        let leak_resp = hermes_error(
            &HermesError::Provider(format!("boom {bearer} {webhook}")),
            runtime.secrets(),
        );
        let leak_body = response_text(leak_resp).await;
        assert!(!leak_body.contains(bearer), "{leak_body}");
        assert!(!leak_body.contains(webhook), "{leak_body}");
        assert!(leak_body.contains("[REDACTED]"), "{leak_body}");

        let ws_err = ws_rpc_error(
            json!(1),
            -32603,
            &format!("msg {bearer}"),
            Some(json!({"secret": webhook})),
            runtime.secrets(),
        )
        .to_string();
        assert!(!ws_err.contains(bearer), "{ws_err}");
        assert!(!ws_err.contains(webhook), "{ws_err}");

        // Model bounds on chat_completions and WS session.create + generic JSON error.
        let bad_json = chat_completions(
            State(Arc::clone(&runtime)),
            HeaderMap::new(),
            Bytes::from_static(b"{not-json"),
        )
        .await;
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
        assert!(
            response_text(bad_json)
                .await
                .contains("Invalid JSON request body")
        );

        for bad_model in [
            "m".repeat(257),
            "gpt\n4".to_owned(),
            "gpt\u{0085}4".to_owned(),
        ] {
            let body = serde_json::to_vec(&json!({
                "model": bad_model,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = chat_completions(
                State(Arc::clone(&runtime)),
                HeaderMap::new(),
                Bytes::from(body),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }

        let (tx, _rx) = mpsc::channel(4);
        let p1 = Arc::new(tokio::sync::Semaphore::new(1));
        let p2 = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        let mut connection = WsConnectionState::new(&runtime);
        let ws_bad_model = handle_ws_request(
            &json!({"jsonrpc": "2.0", "id": 1, "method": "session.create", "params": {"model": "x".repeat(257)}}),
            &runtime,
            &tx,
            &p1,
            &p2,
            &mut tasks,
            &mut connection,
        )
        .await
        .unwrap();
        assert_eq!(ws_bad_model["error"]["code"], json!(-32602));

        // WS pagination offset bounds on session.list and session.history.
        for bad_offset in [json!(-1), json!(MAX_WS_PAGINATION_OFFSET + 1), json!("10")] {
            let list_err = handle_ws_read_request(
                &json!({"jsonrpc": "2.0", "id": 2, "method": "session.list", "params": {"offset": bad_offset}}),
                &runtime,
                connection.conn_id,
            )
            .unwrap();
            assert_eq!(list_err["error"]["code"], json!(-32602));

            let hist_err = handle_ws_read_request(
                &json!({"jsonrpc": "2.0", "id": 3, "method": "session.history", "params": {"session_id": "s1", "offset": bad_offset}}),
                &runtime,
                connection.conn_id,
            )
            .unwrap();
            assert_eq!(hist_err["error"]["code"], json!(-32602));
        }

        // Security headers applied on outer router (/v1/* and /webhooks/*).
        let router = router_from_runtime(runtime);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = reqwest::Client::new();
        for url in [
            format!("http://{addr}/v1/models"),
            format!("http://{addr}/webhooks/unknown"),
            format!("http://{addr}/healthz"),
        ] {
            let resp = client.get(&url).bearer_auth(bearer).send().await.unwrap();
            assert_eq!(resp.headers()["x-content-type-options"], "nosniff");
            assert_eq!(resp.headers()["x-frame-options"], "DENY");
            assert_eq!(resp.headers()["referrer-policy"], "no-referrer");
        }
        server.abort();
    }

    async fn ws_session_create(runtime: &Arc<RuntimeState>, params: &Value) -> Value {
        let (tx, _rx) = mpsc::channel(4);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        let mut connection = WsConnectionState::new(runtime);
        handle_ws_request(
            &json!({"jsonrpc": "2.0", "id": 1, "method": "session.create", "params": params}),
            runtime,
            &tx,
            &turn_permits,
            &control_permits,
            &mut tasks,
            &mut connection,
        )
        .await
        .unwrap()
    }

    fn lenient_session_create_runtime() -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap()
    }

    fn strict_session_create_runtime() -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                strict_session_create: true,
                ..TestRouterOptions::default()
            },
        )
        .unwrap()
    }

    #[tokio::test]
    async fn session_create_lenient_default_ignores_unknown_params_and_regenerates() {
        let runtime = lenient_session_create_runtime();
        // Unknown params are ignored and an invalid session_id silently
        // regenerates, matching the historical lenient behavior exactly.
        let response = ws_session_create(
            &runtime,
            &json!({"session_id": "bad id!", "unknown_key": true, "cols": 0, "gui": "yes"}),
        )
        .await;
        assert!(response["result"]["id"].is_string());
        assert_ne!(response["result"]["id"], json!("bad id!"));
        assert_eq!(response["result"]["platform"], json!("ws"));

        let response = ws_session_create(&runtime, &json!({"session_id": "lenient-1"})).await;
        assert_eq!(response["result"]["id"], json!("lenient-1"));
        assert_eq!(response["result"]["platform"], json!("ws"));
    }

    #[tokio::test]
    async fn session_create_strict_rejects_unknown_param_naming_the_key() {
        let runtime = strict_session_create_runtime();
        let response = ws_session_create(&runtime, &json!({"bogus_param": 1})).await;
        assert_eq!(response["error"]["code"], json!(-32602));
        let message = response["error"]["message"].as_str().unwrap();
        assert!(message.contains("bogus_param"), "{message}");
        // Upstream SessionCreateParams keys stay accepted in strict mode.
        let response = ws_session_create(
            &runtime,
            &json!({
                "session_id": "strict-known",
                "title": "t",
                "cwd": "/tmp",
                "idempotency_key": "k"
            }),
        )
        .await;
        assert_eq!(response["result"]["id"], json!("strict-known"));
    }

    #[tokio::test]
    async fn session_create_strict_unknown_param_echo_is_sanitized_and_capped() {
        let runtime = strict_session_create_runtime();
        // A long unknown key is echoed truncated to 64 scalars plus `...`.
        let long_key = "k".repeat(80);
        let mut params = serde_json::Map::new();
        params.insert(long_key, json!(1));
        let response = ws_session_create(&runtime, &Value::Object(params)).await;
        assert_eq!(response["error"]["code"], json!(-32602));
        let message = response["error"]["message"].as_str().unwrap();
        assert_eq!(
            message,
            format!("unknown session.create parameter '{}...'", "k".repeat(64))
        );

        // Control characters never reach the echoed key name.
        let dirty_key = "bad\u{1}\u{7f}key";
        let mut params = serde_json::Map::new();
        params.insert(dirty_key.to_owned(), json!(1));
        let response = ws_session_create(&runtime, &Value::Object(params)).await;
        assert_eq!(response["error"]["code"], json!(-32602));
        let message = response["error"]["message"].as_str().unwrap();
        assert_eq!(message, "unknown session.create parameter 'badkey'");
        assert!(!message.contains('\u{1}'), "{message}");
    }

    #[tokio::test]
    async fn session_create_model_validation_applies_in_both_modes() {
        for runtime in [
            lenient_session_create_runtime(),
            strict_session_create_runtime(),
        ] {
            // A non-string, non-null model is rejected with -32602 in both modes.
            for bad_model in [json!(123), json!(true), json!(["hermes"])] {
                let response = ws_session_create(&runtime, &json!({"model": bad_model})).await;
                assert_eq!(response["error"]["code"], json!(-32602), "{bad_model}");
                assert!(response.get("result").is_none(), "{bad_model}");
            }
            // Null keeps the absent meaning and falls back to the default model.
            let response = ws_session_create(
                &runtime,
                &json!({"model": null, "session_id": "model-null"}),
            )
            .await;
            assert_eq!(response["result"]["id"], json!("model-null"));
        }
    }

    #[tokio::test]
    async fn session_create_strict_rejects_invalid_session_id_instead_of_regenerating() {
        let runtime = strict_session_create_runtime();
        for params in [
            json!({"session_id": "bad id!"}),
            json!({"session_id": ""}),
            json!({"session_id": 123}),
            json!({"sessionId": "current"}),
            json!({"session_id": "strict-a", "sessionId": "strict-b"}),
        ] {
            let response = ws_session_create(&runtime, &params).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{params}");
            assert!(response.get("result").is_none(), "{params}");
        }
        // An equal session_id/sessionId pair is accepted.
        let response = ws_session_create(
            &runtime,
            &json!({"session_id": "strict-same", "sessionId": "strict-same"}),
        )
        .await;
        assert_eq!(response["result"]["id"], json!("strict-same"));
    }

    #[tokio::test]
    async fn session_create_strict_rejects_non_object_params() {
        let runtime = strict_session_create_runtime();
        for params in [json!([]), json!(5), json!("x"), json!(true)] {
            let response = ws_session_create(&runtime, &params).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{params}");
        }
        // Null params keep the absent-params meaning.
        let response = ws_session_create(&runtime, &Value::Null).await;
        assert!(response["result"]["id"].is_string());
    }

    #[tokio::test]
    async fn session_create_cols_alias_is_validated_in_strict_mode_only() {
        let strict = strict_session_create_runtime();
        let response =
            ws_session_create(&strict, &json!({"cols": 80, "session_id": "cols-ok"})).await;
        assert_eq!(response["result"]["id"], json!("cols-ok"));
        for bad_cols in [json!(0), json!(-3), json!("80"), json!(1.5), json!(true)] {
            let response = ws_session_create(&strict, &json!({"cols": bad_cols})).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{bad_cols}");
        }
        // Lenient mode keeps ignoring invalid cols.
        let lenient = lenient_session_create_runtime();
        let response = ws_session_create(&lenient, &json!({"cols": 0})).await;
        assert!(response["result"]["id"].is_string());
    }

    #[tokio::test]
    async fn session_create_gui_true_maps_source_to_gui() {
        for runtime in [
            lenient_session_create_runtime(),
            strict_session_create_runtime(),
        ] {
            let response =
                ws_session_create(&runtime, &json!({"gui": true, "session_id": "gui-1"})).await;
            assert_eq!(response["result"]["platform"], json!("gui"));
            // An explicit source still wins over gui: true.
            let response = ws_session_create(
                &runtime,
                &json!({"gui": true, "source": "desktop", "session_id": "gui-2"}),
            )
            .await;
            assert_eq!(response["result"]["platform"], json!("desktop"));
        }
        // gui: false keeps the "ws" default and strict rejects non-boolean gui.
        let response =
            ws_session_create(&lenient_session_create_runtime(), &json!({"gui": false})).await;
        assert_eq!(response["result"]["platform"], json!("ws"));
        let response =
            ws_session_create(&strict_session_create_runtime(), &json!({"gui": "yes"})).await;
        assert_eq!(response["error"]["code"], json!(-32602));
    }

    #[tokio::test]
    async fn session_create_explicit_source_is_preserved_and_validated() {
        for runtime in [
            lenient_session_create_runtime(),
            strict_session_create_runtime(),
        ] {
            let response = ws_session_create(
                &runtime,
                &json!({"source": "desktop-cli", "session_id": "source-1"}),
            )
            .await;
            assert_eq!(response["result"]["platform"], json!("desktop-cli"));
        }
        // Strict mode rejects malformed sources with -32602.
        let strict = strict_session_create_runtime();
        for bad_source in [
            json!(""),
            json!(" "),
            json!(123),
            json!("x".repeat(65)),
            json!("gui\r\ninjected"),
        ] {
            let response = ws_session_create(&strict, &json!({"source": bad_source})).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{bad_source}");
        }
        // Lenient mode falls back to the "ws" default for malformed sources.
        let lenient = lenient_session_create_runtime();
        let response = ws_session_create(&lenient, &json!({"source": "gui\r\ninjected"})).await;
        assert_eq!(response["result"]["platform"], json!("ws"));
    }

    #[tokio::test]
    async fn gateway_a2a_backend_sanitizes_internal_errors() {
        use crate::a2a::A2AExecutionBackend as _;

        for kind in [
            InternalErrorKind::Storage,
            InternalErrorKind::Config,
            InternalErrorKind::Io,
            InternalErrorKind::Serialization,
        ] {
            for stage in [
                InternalFailureStage::CreateSession,
                InternalFailureStage::ExecuteTurn,
            ] {
                let runtime = build_runtime_for_test_with_options(
                    Arc::new(InternalErrorAgent { kind, stage }),
                    test_pairing(),
                    TestRouterOptions::default(),
                )
                .unwrap();
                let backend = GatewayA2ABackend::new(runtime);
                let error = backend
                    .execute_task("internal-error", "hello")
                    .await
                    .unwrap_err();
                let message = error.to_string();
                assert!(
                    message.contains(kind.sanitized_message()),
                    "{kind:?}/{stage:?}: {message}"
                );
                assert!(
                    !message.contains(InternalErrorKind::MARKER),
                    "{kind:?}/{stage:?}: {message}"
                );
                assert!(
                    !message.contains("/var/lib/hermes") && !message.contains("/etc/hermes"),
                    "{kind:?}/{stage:?}: {message}"
                );
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::http::header::{CACHE_CONTROL, WWW_AUTHENTICATE};
    use hermes_agent::{AIAgent, AgentConfig, ChatRequest, ChatResponse, ChunkSender, LlmProvider};
    use hermes_core::{HermesConfig, HermesHome};
    use hermes_cron::MissedRunPolicy;
    use tempfile::{TempDir, tempdir};
    use tokio::task::JoinHandle;

    use super::*;
    use crate::a2a::{A2AAgentCard, A2AAuthConfig, A2AAuthScheme, A2AExecutionBackend, A2ASkill};

    const A2A_TEST_TOKEN: &str = "a2a-router-mount-test-token";
    const A2A_AGENT_NAME: &str = "Hermes A2A Mount Test";

    #[derive(Default)]
    struct A2ATestBackend {
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl A2AExecutionBackend for A2ATestBackend {
        async fn execute_task(&self, _task_id: &str, prompt: &str) -> HermesResult<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(format!("a2a:{prompt}"))
        }
    }

    fn card() -> A2AAgentCard {
        A2AAgentCard {
            name: A2A_AGENT_NAME.to_owned(),
            description: "A2A mount integration test agent".to_owned(),
            url: "https://agent.example.invalid/a2a".to_owned(),
            version: "1.0.0".to_owned(),
            skills: vec![A2ASkill {
                id: "chat".to_owned(),
                name: "Chat".to_owned(),
                description: "Execute prompts".to_owned(),
            }],
            authentication: A2AAuthScheme::bearer(),
        }
    }

    fn auth() -> A2AAuthConfig {
        A2AAuthConfig::new(A2A_TEST_TOKEN).unwrap()
    }

    struct GatewayFixture {
        state: Arc<GatewayState>,
        directory: TempDir,
    }

    fn gateway_fixture() -> GatewayFixture {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                vec!["gateway test response".to_owned()],
            )
            .unwrap(),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent,
            store,
            cron,
            coordinator: Arc::new(crate::guard::SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"a2a-router-mount-pairing").unwrap(),
            )),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            matrix_webhook_token: None,
            mattermost_webhook_token: None,
            signal_webhook_token: None,
            google_chat_webhook_token: None,
            line_channel_secret: None,
            bluebubbles_webhook_token: None,
            ntfy_webhook_token: None,
            dingtalk_webhook_token: None,
            feishu_webhook_token: None,
            wecom_webhook_token: None,
            weixin_webhook_token: None,
            qq_webhook_token: None,
            sms_webhook_token: None,
            email_webhook_token: None,
            irc_webhook_token: None,
            simplex_webhook_token: None,
            home_assistant_webhook_token: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            platform_outbox: None,
            config: GatewayConfig::default(),
        });
        GatewayFixture { state, directory }
    }

    fn mounted_router(backend: Arc<A2ATestBackend>) -> (Router, TempDir) {
        let GatewayFixture { state, directory } = gateway_fixture();
        (
            build_router_with_a2a(state, card(), auth(), backend),
            directory,
        )
    }

    fn production_mounted_router() -> (Router, TempDir) {
        let GatewayFixture { state, directory } = gateway_fixture();
        let runtime = runtime_from_gateway(&state, None, None, false);
        (
            router_from_runtime_with_a2a(
                runtime,
                crate::a2a::A2ARuntimeConfig {
                    card: card(),
                    auth: auth(),
                },
            ),
            directory,
        )
    }

    fn tasks_send_request(id: &str, prompt: &str) -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tasks/send",
            "params": { "id": id, "prompt": prompt }
        })
    }

    struct TestServer {
        address: SocketAddr,
        client: reqwest::Client,
        task: JoinHandle<()>,
    }

    impl TestServer {
        async fn new(router: Router) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let task = tokio::spawn(async move {
                axum::serve(listener, router).await.unwrap();
            });
            Self {
                address,
                client: reqwest::Client::new(),
                task,
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{path}", self.address)
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    #[test]
    fn webhook_text_delivers_whole_up_to_the_tool_result_limit_with_a_visible_cut() {
        // An agent's prompt carries the payload whole up to the tool-result
        // limit, so a reader never sees less than before the limit rose.
        let whole = json!({ "text": "p".repeat(50_000) });
        assert_eq!(
            webhook_text(&whole),
            Some("p".repeat(50_000)),
            "text under the limit must arrive whole"
        );
        let over_old_cap = json!({ "text": "q".repeat(65_537) });
        assert_eq!(
            webhook_text(&over_old_cap),
            Some("q".repeat(65_537)),
            "text the old caps cut must still arrive whole"
        );

        // Past the tool-result limit both ends survive around a counted,
        // visible notice; the payload is never silently dropped.
        let total = hermes_platforms::webhook::MAX_AGENT_TEXT_CHARS + 3_000;
        let long = json!({ "text": format!("HEAD{}TAIL", "m".repeat(total - 8)) });
        let rendered = webhook_text(&long).unwrap_or_default();
        assert!(
            rendered.chars().count() <= hermes_platforms::webhook::MAX_AGENT_TEXT_CHARS,
            "{}",
            rendered.chars().count()
        );
        assert!(rendered.starts_with("HEAD"), "{rendered}");
        assert!(rendered.ends_with("TAIL"), "{rendered}");
        assert!(
            rendered.contains("[WEBHOOK PAYLOAD TRUNCATED - ")
                && rendered.contains(" chars omitted out of "),
            "{rendered}"
        );

        // Field discovery and missing text behave as before.
        assert_eq!(
            webhook_text(&json!({ "content": "hi" })),
            Some("hi".to_owned())
        );
        assert_eq!(webhook_text(&json!({})), None);
        assert_eq!(
            webhook_text(&json!({ "text": "  " })),
            Some("  ".to_owned())
        );
    }

    #[tokio::test]
    async fn default_router_does_not_mount_a2a_routes() {
        let GatewayFixture {
            state,
            directory: _directory,
        } = gateway_fixture();
        let server = TestServer::new(build_router(state)).await;

        let card_response = server
            .client
            .get(server.url("/.well-known/agent.json"))
            .send()
            .await
            .unwrap();
        assert_eq!(card_response.status(), StatusCode::NOT_FOUND);

        let rpc_response = server
            .client
            .post(server.url("/a2a"))
            .json(&tasks_send_request("unmounted", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(rpc_response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn gateway_agent_retry_last_turn_takes_back_and_re_runs_the_exchange() {
        let GatewayFixture {
            state,
            directory: _directory,
        } = gateway_fixture();
        let session = state.agent.new_session("gateway-retry", "cli").unwrap();
        state
            .store
            .append_message(
                &session.id,
                &hermes_core::Message::user("question to run again"),
            )
            .unwrap();
        state
            .store
            .append_message(
                &session.id,
                &hermes_core::Message::assistant("stale answer", None, Vec::new()),
            )
            .unwrap();

        // A missing session fails the takeback; an empty session reports
        // there is nothing to retry.
        let missing = SessionId("missing-retry-session".to_owned());
        assert!(matches!(
            state
                .agent
                .retry_last_turn(&missing, watch::channel(false).1)
                .await
                .unwrap_err(),
            HermesError::NotFound(_)
        ));
        let fresh = state
            .agent
            .new_session("gateway-retry-empty", "cli")
            .unwrap();
        assert!(
            state
                .agent
                .retry_last_turn(&fresh.id, watch::channel(false).1)
                .await
                .unwrap()
                .is_none(),
            "a session without a user exchange has nothing to retry"
        );

        let retried = state
            .agent
            .retry_last_turn(&session.id, watch::channel(false).1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(retried.prompt, "question to run again");
        assert_eq!(retried.removed_rows, 2);
        assert_eq!(retried.output.content, "gateway test response");

        let stored = state.store.load_messages(&session.id).unwrap();
        let contents: Vec<&str> = stored
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents
                .iter()
                .filter(|content| **content == "question to run again")
                .count(),
            1,
            "the taken-back prompt ran again exactly once"
        );
        assert!(
            contents.contains(&"gateway test response"),
            "the fresh turn answered: {contents:?}"
        );
        assert!(
            !contents.contains(&"stale answer"),
            "the taken-back answer is gone: {contents:?}"
        );
    }

    #[tokio::test]
    async fn gateway_agent_retry_restores_the_exchange_when_the_re_run_fails() {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        // An empty script: the replacement turn's provider call fails.
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                Vec::new(),
            )
            .unwrap(),
        );
        let session = agent.new_session("gateway-retry-failure", "cli").unwrap();
        store
            .append_message(
                &session.id,
                &hermes_core::Message::user("please keep this exchange"),
            )
            .unwrap();
        store
            .append_message(
                &session.id,
                &hermes_core::Message::assistant("kept answer", None, Vec::new()),
            )
            .unwrap();
        let before = store.load_messages(&session.id).unwrap();
        assert_eq!(before.len(), 3);

        let result = agent
            .retry_last_turn(&session.id, watch::channel(false).1)
            .await;
        assert!(
            result.is_err(),
            "the replacement turn fails without a scripted response"
        );

        // The failed retry restored the exact prior exchange and rolled its
        // tombstones back, so the original exchange is intact, not destroyed.
        let after = store.load_messages(&session.id).unwrap();
        assert_eq!(
            after, before,
            "a failing retry restores the original exchange intact"
        );
        let page = store
            .load_display_history_page_bounded(&session.id, None, 0, 16, 1024 * 1024)
            .unwrap();
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert!(
            contents.contains(&"please keep this exchange") && contents.contains(&"kept answer"),
            "the restored exchange is visible in display history: {contents:?}"
        );
    }

    /// A provider whose completions park inside the live turn until the
    /// cancellation receiver fires, so a retry can be cancelled or aborted
    /// mid-turn on demand.
    struct GatedRetryProvider {
        started: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl LlmProvider for GatedRetryProvider {
        fn name(&self) -> &'static str {
            "gated-retry"
        }

        async fn complete(
            &self,
            _request: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            self.started.notify_waiters();
            std::future::pending().await
        }

        async fn complete_with_cancellation(
            &self,
            _request: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<ChatResponse> {
            self.started.notify_waiters();
            loop {
                if *cancel.borrow() {
                    return Err(HermesError::Cancelled(
                        "gated retry provider was cancelled".to_owned(),
                    ));
                }
                if cancel.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        }
    }

    /// One gated-retry fixture: a real [`AIAgent`] whose provider parks
    /// inside the live turn, plus its store and the provider-started signal.
    struct GatedRetryFixture {
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        started: Arc<tokio::sync::Notify>,
    }

    fn gated_retry_fixture() -> GatedRetryFixture {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let started = Arc::new(tokio::sync::Notify::new());
        let agent = Arc::new(
            AIAgent::new_scripted_with_provider(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                Arc::new(GatedRetryProvider {
                    started: Arc::clone(&started),
                }),
            )
            .unwrap(),
        );
        GatedRetryFixture {
            agent,
            store,
            started,
        }
    }

    /// Seed one retryable exchange and return the session with the stored
    /// transcript before the retry.
    fn seed_gated_retry_exchange(
        fixture: &GatedRetryFixture,
        label: &str,
    ) -> (SessionId, Vec<hermes_core::Message>) {
        let session = fixture.agent.new_session(label, "cli").unwrap();
        fixture
            .store
            .append_message(
                &session.id,
                &hermes_core::Message::user("please keep this exchange"),
            )
            .unwrap();
        fixture
            .store
            .append_message(
                &session.id,
                &hermes_core::Message::assistant("kept answer", None, Vec::new()),
            )
            .unwrap();
        let before = fixture.store.load_messages(&session.id).unwrap();
        assert_eq!(before.len(), 3);
        (session.id.clone(), before)
    }

    /// Assert the original exchange is restored exactly and its retry
    /// tombstones rolled back, so display history shows it again.
    fn assert_gated_retry_restored(
        store: &StateStore,
        session_id: &SessionId,
        before: &[hermes_core::Message],
    ) {
        let after = store.load_messages(session_id).unwrap();
        assert_eq!(
            after, before,
            "the interrupted retry restores the original exchange exactly"
        );
        let page = store
            .load_display_history_page_bounded(session_id, None, 0, 16, 1024 * 1024)
            .unwrap();
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert!(
            contents.contains(&"please keep this exchange") && contents.contains(&"kept answer"),
            "the restored exchange is visible in display history: {contents:?}"
        );
    }

    #[tokio::test]
    async fn gateway_agent_retry_cancellation_restores_the_exchange() {
        let fixture = gated_retry_fixture();
        let (session_id, before) = seed_gated_retry_exchange(&fixture, "gateway-retry-cancel");

        // The replacement turn parks inside the provider; the real cancel
        // receiver propagated through the retry fails the re-run promptly.
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let agent = Arc::clone(&fixture.agent);
        let retry_session = session_id.clone();
        let retry =
            tokio::spawn(async move { agent.retry_last_turn(&retry_session, cancel_rx).await });
        tokio::time::timeout(Duration::from_secs(5), fixture.started.notified())
            .await
            .unwrap();
        cancel_tx.send_replace(true);
        let result = tokio::time::timeout(Duration::from_secs(5), retry)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result, Err(HermesError::Cancelled(_))),
            "cooperative cancellation fails the replacement turn: {result:?}"
        );

        assert_gated_retry_restored(&fixture.store, &session_id, &before);
    }

    #[tokio::test]
    async fn gateway_agent_retry_abort_restores_the_exchange() {
        let fixture = gated_retry_fixture();
        let (session_id, before) = seed_gated_retry_exchange(&fixture, "gateway-retry-abort");

        // A cancel receiver that never fires: only aborting the retry task
        // can end the parked replacement turn.
        let agent = Arc::clone(&fixture.agent);
        let retry_session = session_id.clone();
        let retry = tokio::spawn(async move {
            agent
                .retry_last_turn(&retry_session, watch::channel(false).1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), fixture.started.notified())
            .await
            .unwrap();
        retry.abort();
        // Awaiting the aborted task guarantees its guards were dropped, so
        // the takeback guard has restored the exchange.
        let join_error = retry.await.unwrap_err();
        assert!(join_error.is_cancelled());

        assert_gated_retry_restored(&fixture.store, &session_id, &before);
    }

    #[tokio::test]
    async fn mounted_router_still_serves_health() {
        let (router, _directory) = mounted_router(Arc::new(A2ATestBackend::default()));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .get(server.url("/healthz"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.json::<Value>().await.unwrap()["status"], "ok");
    }

    #[tokio::test]
    async fn mounted_router_serves_agent_card_with_a2a_headers() {
        let (router, _directory) = mounted_router(Arc::new(A2ATestBackend::default()));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .get(server.url("/.well-known/agent.json"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get("x-content-type-options"),
            Some(&HeaderValue::from_static("nosniff"))
        );
        assert_eq!(
            response.headers().get(CACHE_CONTROL),
            Some(&HeaderValue::from_static("no-store"))
        );
        let card: Value = response.json().await.unwrap();
        assert_eq!(card["name"], A2A_AGENT_NAME);
    }

    #[tokio::test]
    async fn mounted_router_rejects_unauthenticated_a2a_with_bearer_challenge() {
        let (router, _directory) = mounted_router(Arc::new(A2ATestBackend::default()));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .post(server.url("/a2a"))
            .json(&tasks_send_request("unauthenticated", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response.headers().get(WWW_AUTHENTICATE),
            Some(&HeaderValue::from_static("Bearer"))
        );
        assert_eq!(
            response.headers().get("x-content-type-options"),
            Some(&HeaderValue::from_static("nosniff"))
        );
        assert_eq!(
            response.headers().get(CACHE_CONTROL),
            Some(&HeaderValue::from_static("no-store"))
        );
    }

    #[tokio::test]
    async fn mounted_router_completes_authenticated_tasks_send() {
        let backend = Arc::new(A2ATestBackend::default());
        let (router, _directory) = mounted_router(Arc::clone(&backend));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .post(server.url("/a2a"))
            .bearer_auth(A2A_TEST_TOKEN)
            .json(&tasks_send_request("task-1", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["result"]["id"], "task-1");
        assert_eq!(body["result"]["state"], "completed");
        assert_eq!(body["result"]["output"], "a2a:hello");
        assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn production_runtime_mounts_a2a_and_executes_agent_task() {
        let (router, _directory) = production_mounted_router();
        let server = TestServer::new(router).await;

        let response = server
            .client
            .post(server.url("/a2a"))
            .bearer_auth(A2A_TEST_TOKEN)
            .json(&tasks_send_request("production-task", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["result"]["state"], "completed");
        assert_eq!(body["result"]["output"], "gateway test response");
    }

    #[tokio::test]
    async fn approve_all_settles_mixed_requests_at_their_own_offered_tier() {
        let broker = GatewayApprovalBroker::new();
        let always = broker.register_scoped(
            "request-always",
            "shared-session",
            true,
            true,
            "Shared chat approval - any authorized member of this chat can answer.",
        );
        let session_only =
            broker.register_scoped("request-session", "shared-session", false, true, "");
        let once_only = broker.register_scoped("request-once", "shared-session", false, false, "");

        let settled =
            broker.respond_all_for_session("shared-session", ApprovalChoice::ApproveAlways);

        assert_eq!(
            settled,
            vec![
                ApprovalChoice::ApproveAlways,
                ApprovalChoice::ApproveSession,
                ApprovalChoice::ApproveOnce,
            ]
        );
        assert_eq!(always.await.unwrap(), ApprovalChoice::ApproveAlways);
        assert_eq!(session_only.await.unwrap(), ApprovalChoice::ApproveSession);
        assert_eq!(once_only.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(broker.pending_count_for_session("shared-session"), 0);

        let forged = broker.register_scoped("forged-always", "shared-session", false, true, "");
        assert!(broker.respond_for_session(
            "shared-session",
            "forged-always",
            ApprovalChoice::ApproveAlways
        ));
        assert_eq!(forged.await.unwrap(), ApprovalChoice::ApproveSession);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod answering_read_tests {
    use super::*;

    struct ListingAgent;

    #[async_trait]
    impl GatewayAgent for ListingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: format!("echo:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    fn answering_error(message: &str) -> HermesError {
        HermesError::Storage(message.to_owned())
    }

    fn seed_gateway_session(
        store: &StateStore,
        id: &str,
        parent: Option<&str>,
        usage: TokenUsage,
    ) -> HermesResult<()> {
        let id = SessionId(id.to_owned());
        store.create_session(&SessionMetadata {
            id: id.clone(),
            title: format!("Gateway fixture {id}"),
            platform: "fixture".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
        })?;
        if usage != TokenUsage::default() {
            store.update_session_usage(&id, usage, 0)?;
        }
        Ok(())
    }

    fn build_answering_runtime(store: Arc<StateStore>) -> HermesResult<Arc<RuntimeState>> {
        build_runtime_for_test_with_options(
            Arc::new(ListingAgent),
            Arc::new(Mutex::new(PairingGate::new(
                b"answering-read-test-pairing",
            )?)),
            TestRouterOptions {
                store: Some(store),
                ..TestRouterOptions::default()
            },
        )
    }

    fn direct_read(
        runtime: &Arc<RuntimeState>,
        conn_id: u64,
        id: i64,
        method: &str,
        params: &Value,
    ) -> Value {
        handle_ws_read_request(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            runtime,
            conn_id,
        )
        .unwrap()
    }

    async fn direct_write(
        runtime: &Arc<RuntimeState>,
        connection: &mut WsConnectionState,
        id: i64,
        method: &str,
        params: Value,
    ) -> Value {
        let (outgoing, _receiver) = mpsc::channel(4);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        handle_ws_request(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            runtime,
            &outgoing,
            &turn_permits,
            &control_permits,
            &mut tasks,
            connection,
        )
        .await
        .unwrap()
    }

    struct WriterHold {
        release: Option<std::sync::mpsc::Sender<()>>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl WriterHold {
        fn start(store: Arc<StateStore>) -> HermesResult<Self> {
            let (locked, locked_rx) = std::sync::mpsc::channel();
            let (release, release_rx) = std::sync::mpsc::channel::<()>();
            let handle = std::thread::spawn(move || {
                let _ = store.with_writer_locked_for_test(|_connection| {
                    let _ = locked.send(());
                    let _ = release_rx.recv();
                });
            });
            locked_rx
                .recv_timeout(Duration::from_secs(2))
                .map_err(|_| answering_error("writer lock was not acquired"))?;
            Ok(Self {
                release: Some(release),
                handle: Some(handle),
            })
        }
    }

    impl Drop for WriterHold {
        fn drop(&mut self) {
            if let Some(release) = self.release.take() {
                let _ = release.send(());
            }
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[tokio::test]
    async fn client_reads_answer_while_token_accounting_holds_the_writer() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let store = Arc::new(StateStore::open(
            &directory.path().join("gateway-reads.db"),
        )?);
        seed_gateway_session(
            &store,
            "root",
            None,
            TokenUsage {
                input_tokens: 7,
                output_tokens: 2,
                ..TokenUsage::default()
            },
        )?;
        seed_gateway_session(
            &store,
            "child",
            Some("root"),
            TokenUsage {
                input_tokens: 11,
                output_tokens: 3,
                ..TokenUsage::default()
            },
        )?;
        let runtime = build_answering_runtime(Arc::clone(&store))?;
        let hold = WriterHold::start(Arc::clone(&store))?;

        let list_runtime = Arc::clone(&runtime);
        let list = tokio::time::timeout(
            Duration::from_secs(2),
            tokio::task::spawn_blocking(move || {
                direct_read(&list_runtime, 1, 1, "session.list", &json!({}))
            }),
        )
        .await
        .map_err(|_| answering_error("session.list waited for the writer"))?
        .map_err(|_| answering_error("session.list task failed"))?;
        let rows = list["result"]
            .as_array()
            .ok_or_else(|| answering_error("session.list result was not an array"))?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], "root");
        assert_eq!(rows[0]["usage"]["input_tokens"], json!(7));

        let roster_runtime = Arc::clone(&runtime);
        let roster = tokio::time::timeout(
            Duration::from_secs(2),
            tokio::task::spawn_blocking(move || {
                direct_read(
                    &roster_runtime,
                    1,
                    2,
                    "subagent.roster",
                    &json!({"session_id": "root"}),
                )
            }),
        )
        .await
        .map_err(|_| answering_error("subagent.roster waited for the writer"))?
        .map_err(|_| answering_error("subagent.roster task failed"))?;
        let subagents = roster["result"]["subagents"]
            .as_array()
            .ok_or_else(|| answering_error("subagent.roster was not an array"))?;
        assert_eq!(subagents.len(), 1);
        assert_eq!(subagents[0]["child_session_id"], "child");
        assert_eq!(subagents[0]["metadata"]["usage"]["input_tokens"], json!(11));

        let mut connection = WsConnectionState::new(&runtime);
        let resumed = tokio::time::timeout(
            Duration::from_secs(2),
            direct_write(
                &runtime,
                &mut connection,
                3,
                "session.resume",
                json!({"session_id": "root"}),
            ),
        )
        .await
        .map_err(|_| answering_error("session.resume waited for the writer"))?;
        assert_eq!(resumed["result"]["resumed"], true);
        assert_eq!(
            resumed["result"]["metadata"]["usage"]["input_tokens"],
            json!(7)
        );
        drop(hold);
        Ok(())
    }

    #[tokio::test]
    async fn stored_session_list_returns_the_real_listed_rows() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let store = Arc::new(StateStore::open(&directory.path().join("gateway-list.db"))?);
        seed_gateway_session(
            &store,
            "root-a",
            None,
            TokenUsage {
                input_tokens: 3,
                output_tokens: 1,
                ..TokenUsage::default()
            },
        )?;
        seed_gateway_session(
            &store,
            "root-b",
            None,
            TokenUsage {
                input_tokens: 5,
                output_tokens: 4,
                ..TokenUsage::default()
            },
        )?;
        seed_gateway_session(
            &store,
            "child",
            Some("root-a"),
            TokenUsage {
                input_tokens: 8,
                output_tokens: 6,
                ..TokenUsage::default()
            },
        )?;
        let runtime = build_answering_runtime(store)?;
        let list = direct_read(&runtime, 7, 1, "session.list", &json!({"limit": 100}));
        let rows = list["result"]
            .as_array()
            .ok_or_else(|| answering_error("session.list result was not an array"))?;
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|row| row.get("id").and_then(Value::as_str) != Some("child"))
        );
        let first = rows
            .iter()
            .find(|row| row.get("id").and_then(Value::as_str) == Some("root-a"))
            .ok_or_else(|| answering_error("root-a row missing"))?;
        assert_eq!(first["usage"]["input_tokens"], json!(3));
        assert_eq!(first["usage"]["output_tokens"], json!(1));
        let second = rows
            .iter()
            .find(|row| row.get("id").and_then(Value::as_str) == Some("root-b"))
            .ok_or_else(|| answering_error("root-b row missing"))?;
        assert_eq!(second["usage"]["input_tokens"], json!(5));
        assert_eq!(second["usage"]["output_tokens"], json!(4));
        Ok(())
    }

    #[tokio::test]
    async fn resume_started_work_reads_exact_token_totals() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let store = Arc::new(StateStore::open(
            &directory.path().join("gateway-exact.db"),
        )?);
        seed_gateway_session(&store, "root", None, TokenUsage::default())?;
        let runtime = build_answering_runtime(Arc::clone(&store))?;
        let mut connection = WsConnectionState::new(&runtime);
        let resumed = direct_write(
            &runtime,
            &mut connection,
            1,
            "session.resume",
            json!({"session_id": "root"}),
        )
        .await;
        assert_eq!(
            resumed["result"]["metadata"]["usage"]["input_tokens"],
            json!(0)
        );

        // Token accounting commits after the client-facing reply. Detached
        // work the resume starts uses the exact reader, never a request mark.
        store.update_session_usage(
            &SessionId("root".to_owned()),
            TokenUsage {
                input_tokens: 23,
                output_tokens: 5,
                ..TokenUsage::default()
            },
            0,
        )?;
        let exact_store = Arc::clone(&store);
        let exact = tokio::task::spawn_blocking(move || {
            exact_store.get_session(&SessionId("root".to_owned()))
        })
        .await
        .map_err(|_| answering_error("exact read task failed"))??
        .ok_or_else(|| answering_error("root row missing"))?;
        assert_eq!(exact.usage.input_tokens, 23);
        assert_eq!(exact.usage.output_tokens, 5);
        Ok(())
    }
}
