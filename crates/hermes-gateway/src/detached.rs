//! Detached-result routing, sanitization, and durable delivery.
//!
//! A detached result is addressed by an injective route key
//! (`agent:<namespace>:detached:<session_id>`) and delivered exactly once.
//! Content is bounded and redacted before hashing, the canonical digest covers
//! only the persisted kind, session, and content fields, and the dedupe row is
//! committed atomically with its transcript message.

use std::sync::Arc;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, Message, Role, SecretScope, SessionId};
use hermes_security::Redactor;
use hermes_storage::{DetachedStoreOutcome, StateStore};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::sync::Semaphore;

use crate::server::{TurnControls, run_blocking_storage};

/// Route slot identifying a detached session key.
pub const DETACHED_ROUTE_SLOT: &str = "detached";
/// Namespace used when a route does not carry an explicit namespace.
pub const DEFAULT_DETACHED_NAMESPACE: &str = "main";
/// Maximum UTF-8 byte length of one route namespace or session segment.
pub const MAX_DETACHED_SEGMENT_BYTES: usize = 128;
/// Maximum UTF-8 byte length of persisted detached content (64 KiB).
pub const MAX_DETACHED_CONTENT_BYTES: usize = 64 * 1024;
/// Maximum UTF-8 byte length of raw detached input accepted before redaction (256 KiB).
pub const MAX_RAW_DETACHED_INPUT_BYTES: usize = 256 * 1024;
/// Retention window for detached dedupe rows (7 days).
pub const DETACHED_RESULT_RETENTION_SECS: i64 = 7 * 24 * 60 * 60;
/// Interval between periodic detached-result prune sweeps.
pub const DETACHED_PRUNE_INTERVAL: Duration = Duration::from_mins(15);

const MAX_DETACHED_RESULT_KEY_BYTES: usize = 256;
const MAX_DETACHED_SESSION_ID_BYTES: usize = 256;
const MAX_DETACHED_ROUTE_KEY_BYTES: usize = "agent:".len()
    + MAX_DETACHED_SEGMENT_BYTES
    + 1
    + DETACHED_ROUTE_SLOT.len()
    + 1
    + MAX_DETACHED_SEGMENT_BYTES;

/// Closed display classification attached to a delivered detached result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetachedDisplayKind {
    /// A delegated task finished.
    #[serde(rename = "async_delegation_complete")]
    AsyncDelegationComplete,
    /// A background process finished.
    #[serde(rename = "process_complete")]
    ProcessComplete,
    /// The result is retained without a visible transcript marker.
    #[serde(rename = "hidden")]
    Hidden,
}

impl DetachedDisplayKind {
    /// Canonical wire string.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AsyncDelegationComplete => "async_delegation_complete",
            Self::ProcessComplete => "process_complete",
            Self::Hidden => "hidden",
        }
    }

    /// Parse a canonical display string.
    ///
    /// Unknown values fail closed with [`HermesError::Validation`].
    pub fn parse(raw: &str) -> HermesResult<Self> {
        match raw {
            "async_delegation_complete" => Ok(Self::AsyncDelegationComplete),
            "process_complete" => Ok(Self::ProcessComplete),
            "hidden" => Ok(Self::Hidden),
            _ => Err(HermesError::Validation(
                "invalid detached display_kind".to_owned(),
            )),
        }
    }
}

/// Request to deliver one detached result into a session transcript.
#[derive(Clone, PartialEq, Eq)]
pub struct DetachedDeliveryRequest {
    /// Stable deduplication key.
    pub result_key: String,
    /// Target session.
    pub session_id: SessionId,
    /// Closed display classification.
    pub display_kind: DetachedDisplayKind,
    /// Raw result content (bounded and redacted before persistence).
    pub content: String,
    /// Processes whose terminal output this process-only completion reports.
    /// Empty for subagent and mixed batches, which cannot be checked off here.
    pub process_ids: Vec<String>,
    /// Optional deterministic timestamp in Unix seconds.
    pub recorded_at: Option<i64>,
}

impl std::fmt::Debug for DetachedDeliveryRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DetachedDeliveryRequest")
            .field("result_key", &self.result_key)
            .field("session_id", &self.session_id)
            .field("display_kind", &self.display_kind)
            .field("content_len", &self.content.len())
            .field("process_ids_len", &self.process_ids.len())
            .field("recorded_at", &self.recorded_at)
            .finish()
    }
}

/// Result of one detached delivery attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetachedDeliveryOutcome {
    /// The result and its transcript message were committed.
    Recorded {
        /// SQLite row ID of the appended message.
        message_id: i64,
        /// Canonical digest of the persisted payload.
        payload_sha256: String,
        /// Whether content was truncated at the byte cap.
        truncated: bool,
    },
    /// Every process in the result was already consumed, so no recap row exists.
    WithdrawnAlreadyRead {
        /// Canonical digest of the persisted payload.
        payload_sha256: String,
    },
    /// The same key, session, and payload were already recorded.
    Duplicate {
        /// Canonical digest of the persisted payload.
        payload_sha256: String,
    },
    /// The key exists with a different session or payload.
    DigestConflict {
        /// Canonical digest of the attempted payload.
        payload_sha256: String,
    },
    /// The target session already holds an active turn lease.
    DeferredActiveTurn,
}

type CompletionConsumedFn = Arc<dyn Fn(&str, &str) -> bool + Send + Sync>;

/// Validated, bounded detached-result dispatcher.
pub struct DetachedResultDispatcher {
    store: Arc<StateStore>,
    storage_permits: Arc<Semaphore>,
    controls: Arc<TurnControls>,
    secrets: Arc<SecretScope>,
    completion_consumed: CompletionConsumedFn,
}

impl std::fmt::Debug for DetachedResultDispatcher {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DetachedResultDispatcher")
            .finish_non_exhaustive()
    }
}

impl DetachedResultDispatcher {
    /// Build a dispatcher over shared storage and turn-control state.
    pub fn new(
        store: Arc<StateStore>,
        storage_permits: Arc<Semaphore>,
        controls: Arc<TurnControls>,
        secrets: Arc<SecretScope>,
    ) -> Self {
        Self {
            store,
            storage_permits,
            controls,
            secrets,
            completion_consumed: Arc::new(|_, _| false),
        }
    }

    /// Attach the process registry's session-scoped completion-read probe.
    #[must_use]
    pub fn with_completion_consumption<F>(mut self, is_consumed: F) -> Self
    where
        F: Fn(&str, &str) -> bool + Send + Sync + 'static,
    {
        self.completion_consumed = Arc::new(is_consumed);
        self
    }

    /// Deliver one detached result, or withdraw it after every result was read.
    ///
    /// Withdrawal precedes the active-turn reservation so a deferred retry whose
    /// output was consumed meanwhile never claims a recap turn or inserts a row.
    pub async fn deliver(
        &self,
        request: DetachedDeliveryRequest,
    ) -> HermesResult<DetachedDeliveryOutcome> {
        validate_result_key(&request.result_key)?;
        validate_session_id(request.session_id.as_str())?;
        validate_process_ids(&request.process_ids)?;
        if request.content.len() > MAX_RAW_DETACHED_INPUT_BYTES {
            return Err(HermesError::Validation(format!(
                "detached content must not exceed {MAX_RAW_DETACHED_INPUT_BYTES} bytes"
            )));
        }
        if request.content.trim().is_empty() {
            return Err(HermesError::Validation(
                "detached content must not be empty".to_owned(),
            ));
        }

        let (persisted_content, truncated) = sanitize_content(&request.content, &self.secrets);
        let payload_sha256 = detached_delivery_sha256(
            request.display_kind,
            request.session_id.as_str(),
            &persisted_content,
            &request.process_ids,
        );
        let withdrawn = hermes_core::background_results::should_withdraw_read_completion(
            Some(request.display_kind.as_str()),
            &request.process_ids,
            |process_id| (self.completion_consumed)(request.session_id.as_str(), process_id),
        );
        let turn_guard = if withdrawn {
            None
        } else {
            let Some(guard) = self
                .controls
                .try_begin_detached(request.session_id.clone())?
            else {
                return Ok(DetachedDeliveryOutcome::DeferredActiveTurn);
            };
            Some(guard)
        };

        let recorded_at = request
            .recorded_at
            .unwrap_or_else(|| OffsetDateTime::now_utc().unix_timestamp());
        let created_at = OffsetDateTime::from_unix_timestamp(recorded_at)
            .unwrap_or_else(|_| OffsetDateTime::now_utc());
        // A visible machinery notice declares its producer presentation so the
        // shared fold boundary and provenance projection never mistake it for
        // human words; a hidden marker row keeps no metadata at all.
        let display_metadata =
            hermes_core::is_producer_notice_display_kind(Some(request.display_kind.as_str()))
                .then(|| hermes_core::notice_presentation_value(None));
        let message = Message {
            role: Role::User,
            content: persisted_content,
            images: Vec::new(),
            videos: Vec::new(),
            audio: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            display_kind: Some(request.display_kind.as_str().to_owned()),
            display_metadata,
            uid: None,
            created_at,
        };
        let store = Arc::clone(&self.store);
        let result_key = request.result_key;
        let session_id = request.session_id;
        let digest_for_store = payload_sha256.clone();
        let stored = run_blocking_storage(&self.storage_permits, move || {
            let _turn_guard = turn_guard;
            if withdrawn {
                store.withdraw_detached_result_once(
                    &result_key,
                    &session_id,
                    &digest_for_store,
                    recorded_at,
                )
            } else {
                store.deliver_detached_result_once(
                    &result_key,
                    &session_id,
                    &digest_for_store,
                    recorded_at,
                    &message,
                )
            }
        })
        .await?;

        Ok(match stored {
            DetachedStoreOutcome::Recorded { message_id } => DetachedDeliveryOutcome::Recorded {
                message_id,
                payload_sha256,
                truncated,
            },
            DetachedStoreOutcome::Withdrawn => {
                DetachedDeliveryOutcome::WithdrawnAlreadyRead { payload_sha256 }
            }
            DetachedStoreOutcome::Duplicate => {
                DetachedDeliveryOutcome::Duplicate { payload_sha256 }
            }
            DetachedStoreOutcome::DigestConflict => {
                DetachedDeliveryOutcome::DigestConflict { payload_sha256 }
            }
        })
    }
}

/// Build the injective route key for a detached result.
///
/// A route beginning with `agent:` contributes its second colon-separated
/// segment as the namespace; every other route uses
/// [`DEFAULT_DETACHED_NAMESPACE`]. Invalid namespaces and session segments fail
/// closed with [`HermesError::Validation`].
pub fn detached_key(route: &str, session_id: &str) -> HermesResult<String> {
    if !is_valid_detached_segment(session_id) {
        return Err(HermesError::Validation(
            "detached session_id must be a non-empty segment of at most 128 bytes without colons, whitespace, or control characters".to_owned(),
        ));
    }
    let namespace = if let Some(rest) = route.strip_prefix("agent:") {
        let candidate = rest.split(':').next().unwrap_or_default();
        if !is_valid_detached_segment(candidate) {
            return Err(HermesError::Validation(
                "detached route namespace must be a non-empty segment of at most 128 bytes without colons, whitespace, or control characters".to_owned(),
            ));
        }
        candidate
    } else {
        DEFAULT_DETACHED_NAMESPACE
    };
    Ok(format!(
        "agent:{namespace}:{DETACHED_ROUTE_SLOT}:{session_id}"
    ))
}

/// Extract the session segment from a canonical detached route key.
///
/// Returns `None` unless the key has exactly four colon-separated parts, a
/// literal `agent` prefix, the [`DETACHED_ROUTE_SLOT`] slot, and valid bounded
/// namespace and session segments.
pub fn detached_session_id(key: &str) -> Option<&str> {
    if key.len() > MAX_DETACHED_ROUTE_KEY_BYTES {
        return None;
    }
    let mut parts = key.split(':');
    let prefix = parts.next()?;
    let namespace = parts.next()?;
    let slot = parts.next()?;
    let session_id = parts.next()?;
    if parts.next().is_some()
        || prefix != "agent"
        || slot != DETACHED_ROUTE_SLOT
        || !is_valid_detached_segment(namespace)
        || !is_valid_detached_segment(session_id)
    {
        return None;
    }
    Some(session_id)
}

/// Return whether `key` is a canonical detached route key.
pub fn is_detached_route(key: &str) -> bool {
    detached_session_id(key).is_some()
}

/// Compute the canonical length-prefixed SHA-256 digest of persisted fields.
///
/// Each field is prefixed with its UTF-8 byte length, so content cannot forge a
/// boundary between the session and the payload. The result is 64 lowercase
/// hex characters.
pub fn detached_payload_sha256(
    display_kind: DetachedDisplayKind,
    session_id: &str,
    content: &str,
) -> String {
    let kind = display_kind.as_str();
    let canonical = format!(
        "{}:{}\n{}:{}\n{}:{}",
        kind.len(),
        kind,
        session_id.len(),
        session_id,
        content.len(),
        content
    );
    Redactor::sha256_hex(canonical.as_bytes())
}

fn detached_delivery_sha256(
    display_kind: DetachedDisplayKind,
    session_id: &str,
    content: &str,
    process_ids: &[String],
) -> String {
    let payload = detached_payload_sha256(display_kind, session_id, content);
    if process_ids.is_empty() {
        return payload;
    }
    let mut canonical = format!("process_ids:{}\n", process_ids.len());
    for process_id in process_ids {
        let _ = std::fmt::Write::write_fmt(
            &mut canonical,
            format_args!("{}:{}\n", process_id.len(), process_id),
        );
    }
    canonical.push_str(&payload);
    Redactor::sha256_hex(canonical.as_bytes())
}

fn validate_process_ids(process_ids: &[String]) -> HermesResult<()> {
    const MAX_PROCESSES_PER_COMPLETION: usize = 64;
    if process_ids.len() > MAX_PROCESSES_PER_COMPLETION {
        return Err(HermesError::Validation(format!(
            "detached process_ids must not exceed {MAX_PROCESSES_PER_COMPLETION} entries"
        )));
    }
    let mut unique = std::collections::BTreeSet::new();
    for process_id in process_ids {
        if process_id.is_empty()
            || process_id.len() > MAX_DETACHED_RESULT_KEY_BYTES
            || process_id.chars().any(char::is_control)
        {
            return Err(HermesError::Validation(
                "detached process_ids entries must be non-empty, at most 256 bytes, and contain no control characters".to_owned(),
            ));
        }
        if !unique.insert(process_id) {
            return Err(HermesError::Validation(
                "detached process_ids entries must be unique".to_owned(),
            ));
        }
    }
    Ok(())
}

fn is_valid_detached_segment(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_DETACHED_SEGMENT_BYTES
        && !value.contains(':')
        && !value.contains('\0')
        && !value.chars().any(char::is_control)
        && !value.chars().any(char::is_whitespace)
}

fn validate_result_key(result_key: &str) -> HermesResult<()> {
    if result_key.is_empty() {
        return Err(HermesError::Validation(
            "detached result_key must not be empty".to_owned(),
        ));
    }
    if result_key.len() > MAX_DETACHED_RESULT_KEY_BYTES {
        return Err(HermesError::Validation(format!(
            "detached result_key must not exceed {MAX_DETACHED_RESULT_KEY_BYTES} bytes"
        )));
    }
    if result_key.chars().any(char::is_control) || result_key.contains('\0') {
        return Err(HermesError::Validation(
            "detached result_key must not contain control characters or NUL".to_owned(),
        ));
    }
    Ok(())
}

fn validate_session_id(session_id: &str) -> HermesResult<()> {
    if session_id.is_empty() {
        return Err(HermesError::Validation(
            "detached session_id must not be empty".to_owned(),
        ));
    }
    if session_id.len() > MAX_DETACHED_SESSION_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "detached session_id must not exceed {MAX_DETACHED_SESSION_ID_BYTES} bytes"
        )));
    }
    if session_id.chars().any(char::is_control) || session_id.contains('\0') {
        return Err(HermesError::Validation(
            "detached session_id must not contain control characters or NUL".to_owned(),
        ));
    }
    Ok(())
}

fn sanitize_content(raw: &str, secrets: &SecretScope) -> (String, bool) {
    let mut content = Redactor::redact_text(raw, Some(secrets));
    let truncated = content.len() > MAX_DETACHED_CONTENT_BYTES;
    if truncated {
        content.truncate(content.floor_char_boundary(MAX_DETACHED_CONTENT_BYTES));
    }
    (content, truncated)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn scoped_secret_straddling_truncation_boundary_is_redacted_before_cut() {
        let marker = ["opaque", "boundary", "marker", "731"].join("-");
        let mut scope = SecretScope::in_memory();
        scope.set("BOUNDARY_SECRET", &marker).unwrap();

        let mut raw = "a".repeat(MAX_DETACHED_CONTENT_BYTES - 6);
        raw.push_str(&marker);
        raw.push_str(" suffix");
        let (content, truncated) = sanitize_content(&raw, &scope);

        assert!(truncated);
        assert!(content.len() <= MAX_DETACHED_CONTENT_BYTES);
        assert!(!content.contains(&marker));
        assert!(!content.contains(&marker[..6]));
    }

    #[test]
    fn detached_request_debug_reports_content_length_without_content() {
        let marker = ["opaque", "debug", "only", "991"].join("-");
        let request = DetachedDeliveryRequest {
            result_key: "debug-key".to_owned(),
            session_id: SessionId("debug-session".to_owned()),
            display_kind: DetachedDisplayKind::ProcessComplete,
            content: format!("prefix {marker} suffix"),
            process_ids: Vec::new(),
            recorded_at: Some(1),
        };

        let rendered = format!("{request:?}");
        assert!(rendered.contains("content_len"));
        assert!(!rendered.contains(&marker));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod withdrawal_tests {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    use hermes_core::{SessionMetadata, TokenUsage};

    use super::*;

    fn session(session_id: &SessionId) -> SessionMetadata {
        SessionMetadata {
            id: session_id.clone(),
            title: "withdrawal fixture".to_owned(),
            platform: "test".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        }
    }

    #[tokio::test]
    async fn deferred_completion_withdraws_only_after_every_process_was_read() {
        let session_id = SessionId("withdrawal-session".to_owned());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        store.create_session(&session(&session_id)).unwrap();
        let controls = Arc::new(TurnControls::default());
        let consumed = Arc::new(Mutex::new(BTreeSet::new()));
        let observed = Arc::clone(&consumed);
        let dispatcher = DetachedResultDispatcher::new(
            Arc::clone(&store),
            Arc::new(Semaphore::new(2)),
            Arc::clone(&controls),
            Arc::new(SecretScope::in_memory()),
        )
        .with_completion_consumption(move |_, process_id| {
            observed.lock().unwrap().contains(process_id)
        });
        let request = DetachedDeliveryRequest {
            result_key: "process-batch".to_owned(),
            session_id: session_id.clone(),
            display_kind: DetachedDisplayKind::ProcessComplete,
            content: "both processes finished".to_owned(),
            process_ids: vec!["process-a".to_owned(), "process-b".to_owned()],
            recorded_at: Some(1),
        };
        let (_cancel, active) = controls.begin(session_id.clone()).unwrap();

        assert!(matches!(
            dispatcher.deliver(request.clone()).await.unwrap(),
            DetachedDeliveryOutcome::DeferredActiveTurn
        ));
        consumed.lock().unwrap().insert("process-a".to_owned());
        assert!(matches!(
            dispatcher.deliver(request.clone()).await.unwrap(),
            DetachedDeliveryOutcome::DeferredActiveTurn
        ));
        assert!(!store.has_detached_result("process-batch").unwrap());

        consumed.lock().unwrap().insert("process-b".to_owned());
        assert!(matches!(
            dispatcher.deliver(request.clone()).await.unwrap(),
            DetachedDeliveryOutcome::WithdrawnAlreadyRead { .. }
        ));
        assert!(store.has_detached_result("process-batch").unwrap());
        assert_eq!(store.load_messages(&session_id).unwrap().len(), 0);
        assert!(matches!(
            dispatcher.deliver(request).await.unwrap(),
            DetachedDeliveryOutcome::Duplicate { .. }
        ));
        assert_eq!(store.load_messages(&session_id).unwrap().len(), 0);
        drop(active);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod presentation_tests {
    use hermes_core::{NOTICE_PRESENTATION, PRESENTATION_KEY, SessionMetadata, TokenUsage};
    use serde_json::Value;
    use time::OffsetDateTime;

    use super::*;

    fn session(session_id: &SessionId) -> SessionMetadata {
        SessionMetadata {
            id: session_id.clone(),
            title: "presentation fixture".to_owned(),
            platform: "test".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        }
    }

    fn dispatcher(store: &Arc<StateStore>) -> DetachedResultDispatcher {
        DetachedResultDispatcher::new(
            Arc::clone(store),
            Arc::new(Semaphore::new(2)),
            Arc::new(TurnControls::default()),
            Arc::new(SecretScope::in_memory()),
        )
    }

    async fn delivered_row(
        dispatcher: &DetachedResultDispatcher,
        store: &Arc<StateStore>,
        session_id: &SessionId,
        result_key: &str,
        display_kind: DetachedDisplayKind,
        content: &str,
    ) -> Message {
        let request = DetachedDeliveryRequest {
            result_key: result_key.to_owned(),
            session_id: session_id.clone(),
            display_kind,
            content: content.to_owned(),
            process_ids: Vec::new(),
            recorded_at: Some(1),
        };
        assert!(matches!(
            dispatcher.deliver(request).await.unwrap(),
            DetachedDeliveryOutcome::Recorded { .. }
        ));
        store.load_messages(session_id).unwrap().pop().unwrap()
    }

    fn presentation(row: &Message) -> Option<&str> {
        row.display_metadata
            .as_ref()
            .and_then(|metadata| metadata.get(PRESENTATION_KEY))
            .and_then(Value::as_str)
    }

    #[tokio::test]
    async fn machinery_notices_declare_notice_presentation_and_hidden_stays_bare() {
        let session_id = SessionId("presentation-session".to_owned());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        store.create_session(&session(&session_id)).unwrap();
        let dispatcher = dispatcher(&store);

        for kind in [
            DetachedDisplayKind::ProcessComplete,
            DetachedDisplayKind::AsyncDelegationComplete,
        ] {
            let row = delivered_row(
                &dispatcher,
                &store,
                &session_id,
                &format!("presentation-key-{}", kind.as_str()),
                kind,
                "finished",
            )
            .await;
            assert_eq!(row.display_kind.as_deref(), Some(kind.as_str()));
            assert_eq!(presentation(&row), Some(NOTICE_PRESENTATION), "{kind:?}");
        }

        let hidden = delivered_row(
            &dispatcher,
            &store,
            &session_id,
            "presentation-hidden-key",
            DetachedDisplayKind::Hidden,
            "quiet marker",
        )
        .await;
        assert_eq!(hidden.display_kind.as_deref(), Some("hidden"));
        assert!(hidden.display_metadata.is_none());

        assert_eq!(store.load_messages(&session_id).unwrap().len(), 3);
    }

    #[tokio::test]
    async fn notice_presentation_survives_sqlite_reload() {
        let session_id = SessionId("presentation-reload".to_owned());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        store.create_session(&session(&session_id)).unwrap();
        let dispatcher = dispatcher(&store);
        let delivered = delivered_row(
            &dispatcher,
            &store,
            &session_id,
            "reload-key",
            DetachedDisplayKind::ProcessComplete,
            "checks finished",
        )
        .await;
        assert_eq!(presentation(&delivered), Some(NOTICE_PRESENTATION));

        let reloaded = store.load_messages(&session_id).unwrap();
        let row = reloaded.last().unwrap();
        assert_eq!(presentation(row), Some(NOTICE_PRESENTATION));
        assert_eq!(row.content, "checks finished");
        assert_eq!(row.display_kind.as_deref(), Some("process_complete"));
    }
}
