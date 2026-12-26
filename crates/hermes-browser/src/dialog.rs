//! Bounded JavaScript dialog supervision and the `browser_dialog` tool.
//!
//! Native `alert`/`confirm`/`prompt`/`beforeunload` dialogs block a page's
//! JavaScript thread. [`DialogQueue`] and [`DialogRegistry`] retain at most
//! [`MAX_PENDING_DIALOGS`] dialogs per browser session, while
//! [`BrowserDialogTool`] responds to one dialog at a time through
//! `Page.handleJavaScriptDialog` on the transport that reported it.

#![allow(clippy::unnecessary_literal_bound)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::real_profile::ensure_real_profile_route;
use crate::{BrowserSessionManager, CdpTransport};

/// Maximum number of dialogs retained for one browser session.
pub const MAX_PENDING_DIALOGS: usize = 32;

/// Maximum UTF-8 byte length of dialog messages, prompts, and URLs.
pub const MAX_DIALOG_TEXT_BYTES: usize = 16 * 1024;

/// Maximum ASCII byte length of a dialog identifier.
pub const MAX_DIALOG_ID_BYTES: usize = 64;

const MAX_RAW_DIALOG_INPUT_BYTES: usize = 64 * 1024;

#[derive(Clone, PartialEq, Eq)]
struct OriginalDialogText {
    message: String,
    default_prompt: String,
    url: String,
}

impl OriginalDialogText {
    fn new(message: &str, default_prompt: &str, url: &str) -> Self {
        Self {
            message: bounded_dialog_input(message),
            default_prompt: bounded_dialog_input(default_prompt),
            url: bounded_dialog_input(url),
        }
    }
}

/// One native JavaScript dialog waiting for an agent response.
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct PendingDialog {
    /// Stable queue identifier used by `dialog_id`.
    pub id: String,
    /// CDP dialog type: `alert`, `confirm`, `prompt`, or `beforeunload`.
    pub dialog_type: String,
    /// Page-supplied dialog message, redacted on ingress and egress.
    #[serde(serialize_with = "serialize_dialog_text")]
    pub message: String,
    /// Page-supplied initial `prompt()` value, redacted on ingress and egress.
    #[serde(serialize_with = "serialize_dialog_text")]
    pub default_prompt: String,
    /// Page URL that opened the dialog, with credentials/fragments stripped,
    /// query values redacted, and remaining credential shapes redacted.
    #[serde(serialize_with = "serialize_dialog_url")]
    pub url: String,
    /// Attached CDP target/session identifier that reported the dialog.
    pub target_id: String,
    #[serde(skip)]
    original_text: Option<OriginalDialogText>,
}

#[derive(Deserialize)]
struct PendingDialogFields {
    id: String,
    #[serde(alias = "type")]
    dialog_type: String,
    message: String,
    default_prompt: String,
    url: String,
    target_id: String,
}

impl<'de> Deserialize<'de> for PendingDialog {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let fields = PendingDialogFields::deserialize(deserializer)?;
        PendingDialog::new(
            fields.id,
            fields.dialog_type,
            fields.message,
            fields.default_prompt,
            fields.url,
            fields.target_id,
        )
        .bounded()
        .map_err(serde::de::Error::custom)
    }
}

impl PendingDialog {
    /// Construct a dialog record from page-originated fields.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        dialog_type: impl Into<String>,
        message: impl Into<String>,
        default_prompt: impl Into<String>,
        url: impl Into<String>,
        target_id: impl Into<String>,
    ) -> Self {
        let message = message.into();
        let default_prompt = default_prompt.into();
        let url = url.into();
        let original_text = OriginalDialogText::new(&message, &default_prompt, &url);
        Self {
            id: id.into(),
            dialog_type: dialog_type.into(),
            message: redact_dialog_text(&original_text.message, None),
            default_prompt: redact_dialog_text(&original_text.default_prompt, None),
            url: sanitize_dialog_url(&original_text.url, None),
            target_id: target_id.into(),
            original_text: Some(original_text),
        }
    }

    /// Validate the identifier and type, retaining bounded text for invocation-scoped redaction.
    pub fn bounded(mut self) -> HermesResult<Self> {
        validate_dialog_id(&self.id)?;
        validate_dialog_type(&self.dialog_type)?;
        let original_text = self.original_text.take().unwrap_or_else(|| {
            OriginalDialogText::new(&self.message, &self.default_prompt, &self.url)
        });
        self.message = redact_dialog_text(&original_text.message, None);
        self.default_prompt = redact_dialog_text(&original_text.default_prompt, None);
        self.url = sanitize_dialog_url(&original_text.url, None);
        let bounded_target_id = truncate_utf8(&self.target_id, MAX_DIALOG_TEXT_BYTES).to_owned();
        self.target_id = bounded_target_id;
        self.original_text = Some(original_text);
        Ok(self)
    }

    /// Whether this dialog accepts a `promptText` response.
    #[must_use]
    pub fn is_prompt(&self) -> bool {
        self.dialog_type == "prompt"
    }

    /// Render model-visible metadata with redaction before byte-bounded truncation.
    #[must_use]
    pub fn redacted_value(&self, secrets: Option<&SecretScope>) -> Value {
        let original = self.original_text.as_ref();
        let message = original.map_or(&self.message, |text| &text.message);
        let default_prompt = original.map_or(&self.default_prompt, |text| &text.default_prompt);
        let url = original.map_or(&self.url, |text| &text.url);
        let redact = |text: &str| redact_dialog_text(text, secrets);
        json!({
            "id": redact(&self.id),
            "dialog_type": redact(&self.dialog_type),
            "message": redact(message),
            "default_prompt": redact(default_prompt),
            "url": sanitize_dialog_url(url, secrets),
            "target_id": redact(&self.target_id),
        })
    }
}

impl std::fmt::Debug for PendingDialog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PendingDialog")
            .field("id", &redact_dialog_text(&self.id, None))
            .field("dialog_type", &redact_dialog_text(&self.dialog_type, None))
            .field("message", &redact_dialog_text(&self.message, None))
            .field(
                "default_prompt",
                &redact_dialog_text(&self.default_prompt, None),
            )
            .field("url", &sanitize_dialog_url(&self.url, None))
            .field("target_id", &redact_dialog_text(&self.target_id, None))
            .finish_non_exhaustive()
    }
}

fn validate_dialog_type(dialog_type: &str) -> HermesResult<()> {
    if matches!(dialog_type, "alert" | "confirm" | "prompt" | "beforeunload") {
        return Ok(());
    }
    Err(HermesError::Validation(
        "CDP dialog type must be alert, confirm, prompt, or beforeunload".to_owned(),
    ))
}

fn bounded_dialog_input(text: &str) -> String {
    truncate_utf8(text, MAX_RAW_DIALOG_INPUT_BYTES).to_owned()
}

fn redact_dialog_text(text: &str, secrets: Option<&SecretScope>) -> String {
    let redacted = Redactor::redact_text(text, secrets);
    let sanitized = crate::url_policy::redact_display_text(&redacted);
    truncate_utf8(&sanitized, MAX_DIALOG_TEXT_BYTES).to_owned()
}

fn sanitize_dialog_url(text: &str, secrets: Option<&SecretScope>) -> String {
    let scoped = Redactor::redact_text(text, secrets);
    let trimmed = scoped.trim();
    let fallback = || {
        let stripped = crate::session::strip_url_sensitive_parts(&scoped);
        if let Some((scheme, _)) = trimmed.split_once(':')
            && scheme
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"+-.".contains(&byte))
            && trimmed.contains(['@', '?', '#'])
        {
            let scheme = scheme.to_ascii_lowercase();
            return if trimmed.contains("://") {
                format!("{scheme}://[REDACTED_URL]")
            } else {
                format!("{scheme}:[REDACTED_URL]")
            };
        }
        stripped
    };
    let sanitized = if trimmed
        .chars()
        .any(|character| character.is_whitespace() || character.is_control())
    {
        fallback()
    } else {
        match url::Url::parse(trimmed) {
            // Opaque-path URLs (`blob:`, `mailto:`, …) embed userinfo, query,
            // and fragment data inside a path the component mutators below
            // cannot reach, so they are redacted wholesale like any other
            // untrusted shape instead of leaking those parts verbatim.
            Ok(parsed) if parsed.cannot_be_a_base() && trimmed.contains(['@', '?', '#']) => {
                fallback()
            }
            Ok(mut parsed) => {
                let had_explicit_path = trimmed.split_once("://").is_some_and(|(_, rest)| {
                    rest.find(['/', '?', '#'])
                        .is_some_and(|index| rest.as_bytes().get(index).copied() == Some(b'/'))
                });
                if !parsed.cannot_be_a_base() {
                    let _ = parsed.set_username("");
                    let _ = parsed.set_password(None);
                }
                parsed.set_fragment(None);
                let redacted_query = parsed.query().map(|query| {
                    query
                        .split('&')
                        .map(|segment| match segment.split_once('=') {
                            Some((key, _)) => format!("{key}=[REDACTED]"),
                            None => "[REDACTED]".to_owned(),
                        })
                        .collect::<Vec<_>>()
                        .join("&")
                });
                if let Some(query) = redacted_query {
                    parsed.set_query(Some(&query));
                }
                let remove_synthetic_path =
                    !had_explicit_path && parsed.path() == "/" && parsed.query().is_none();
                let mut sanitized = parsed.as_str().to_owned();
                if remove_synthetic_path && sanitized.ends_with('/') {
                    sanitized.pop();
                }
                sanitized
            }
            _ => fallback(),
        }
    };
    let redacted = Redactor::redact_text(&sanitized, None);
    truncate_utf8(&redacted, MAX_DIALOG_TEXT_BYTES).to_owned()
}

#[allow(clippy::ptr_arg)]
fn serialize_dialog_text<S>(value: &String, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&redact_dialog_text(value, None))
}

#[allow(clippy::ptr_arg)]
fn serialize_dialog_url<S>(value: &String, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&sanitize_dialog_url(value, None))
}

/// Validate one bounded ASCII dialog identifier.
pub fn validate_dialog_id(id: &str) -> HermesResult<()> {
    let bytes = id.as_bytes();
    let valid = bytes.len() <= MAX_DIALOG_ID_BYTES
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    if valid {
        return Ok(());
    }
    Err(HermesError::Validation(format!(
        "dialog identifier must be 1..={MAX_DIALOG_ID_BYTES} ASCII identifier bytes starting with an alphanumeric"
    )))
}

/// A bounded FIFO of pending dialogs.
#[derive(Debug, Clone, Default)]
pub struct DialogQueue {
    entries: VecDeque<PendingDialog>,
}

impl DialogQueue {
    /// Create an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of queued dialogs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no dialogs are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clone every queued dialog in arrival order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<PendingDialog> {
        self.entries.iter().cloned().collect()
    }

    /// Append one dialog after validating and bounding its fields.
    pub fn push(&mut self, dialog: PendingDialog) -> HermesResult<()> {
        let dialog = dialog.bounded()?;
        if self.entries.iter().any(|existing| existing.id == dialog.id) {
            return Err(HermesError::Conflict(format!(
                "pending JavaScript dialog '{}' is already queued",
                dialog.id
            )));
        }
        if self.entries.len() >= MAX_PENDING_DIALOGS {
            return Err(HermesError::Validation(format!(
                "pending JavaScript dialog queue is full ({MAX_PENDING_DIALOGS})"
            )));
        }
        self.entries.push_back(dialog);
        Ok(())
    }

    /// Remove and return the dialog with `id`.
    pub fn remove(&mut self, id: &str) -> Option<PendingDialog> {
        let index = self.entries.iter().position(|dialog| dialog.id == id)?;
        self.entries.remove(index)
    }

    /// Remove and return the oldest queued dialog.
    pub fn pop_front(&mut self) -> Option<PendingDialog> {
        self.entries.pop_front()
    }

    /// Drain every queued dialog in arrival order.
    pub fn drain(&mut self) -> Vec<PendingDialog> {
        self.entries.drain(..).collect()
    }

    /// Remove the first dialog selected by `predicate`.
    pub fn remove_first_matching(
        &mut self,
        predicate: impl FnMut(&PendingDialog) -> bool,
    ) -> Option<PendingDialog> {
        let index = self.entries.iter().position(predicate)?;
        self.entries.remove(index)
    }
}

#[derive(Clone)]
struct QueuedDialog {
    dialog: PendingDialog,
    transport: Option<Arc<dyn CdpTransport>>,
    /// Dialog-owner tag of the CDP connection that reported this dialog, so
    /// a terminating connection can drop exactly its own entries. `None`
    /// for transports without a shared CDP connection.
    owner_id: Option<u64>,
    in_flight: bool,
    claim_id: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum DialogSelectionError {
    Empty,
    Unknown { known: Vec<String> },
    Multiple { ids: Vec<String> },
}

const MAX_DIALOG_REGISTRY_SESSIONS: usize = 64;

/// Per-session registry of pending dialogs and the transports that reported them.
///
/// Every enqueued entry carries a monotonic `claim_id` so a claim, finish, or
/// restore operation can only ever act on the exact enqueued generation it
/// observed: a dialog id re-enqueued after a `clear`, `close_target`, or
/// `remove_transport` removal cannot be finished or restored by a stale claim
/// (ABA prevention). Entries also carry the dialog-owner tag of their
/// reporting transport, so a terminating CDP connection drops exactly its own
/// dialogs via `DialogRegistry::remove_owner` and never the dialogs queued
/// for a reopened tab sharing the session id.
#[derive(Default)]
pub struct DialogRegistry {
    queues: StdMutex<BTreeMap<String, VecDeque<QueuedDialog>>>,
    next_claim_id: AtomicU64,
}

impl std::fmt::Debug for DialogRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DialogRegistry")
            .field("sessions", &self.lock_queues().len())
            .finish_non_exhaustive()
    }
}

impl DialogRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_queues(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, VecDeque<QueuedDialog>>> {
        match self.queues.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Queue one dialog without an associated transport.
    pub fn enqueue(&self, session_id: &str, dialog: PendingDialog) -> HermesResult<()> {
        self.enqueue_with_transport(session_id, dialog, None)
    }

    /// Queue one dialog and remember the transport that reported it.
    pub fn enqueue_with_transport(
        &self,
        session_id: &str,
        dialog: PendingDialog,
        transport: Option<Arc<dyn CdpTransport>>,
    ) -> HermesResult<()> {
        if session_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "dialog session identifier must not be empty".to_owned(),
            ));
        }
        let dialog = dialog.bounded()?;
        let mut queues = self.lock_queues();
        queues.retain(|_, queue| !queue.is_empty());
        if !queues.contains_key(session_id) && queues.len() >= MAX_DIALOG_REGISTRY_SESSIONS {
            return Err(HermesError::Validation(format!(
                "dialog registry session limit is full ({MAX_DIALOG_REGISTRY_SESSIONS})"
            )));
        }
        let queue = queues.entry(session_id.to_owned()).or_default();
        if queue.iter().any(|existing| existing.dialog.id == dialog.id) {
            return Err(HermesError::Conflict(format!(
                "pending JavaScript dialog '{}' is already queued",
                dialog.id
            )));
        }
        if queue.len() >= MAX_PENDING_DIALOGS {
            return Err(HermesError::Validation(format!(
                "pending JavaScript dialog queue is full ({MAX_PENDING_DIALOGS})"
            )));
        }
        let owner_id = transport
            .as_ref()
            .and_then(|origin| origin.dialog_owner_id());
        queue.push_back(QueuedDialog {
            dialog,
            transport,
            owner_id,
            in_flight: false,
            claim_id: self.next_claim_id.fetch_add(1, Ordering::SeqCst),
        });
        Ok(())
    }

    /// Clone every unclaimed dialog for `session_id` in arrival order.
    #[must_use]
    pub fn pending_dialogs(&self, session_id: &str) -> Vec<PendingDialog> {
        self.lock_queues().get(session_id).map_or_default(|queue| {
            queue
                .iter()
                .filter(|entry| !entry.in_flight)
                .map(|entry| entry.dialog.clone())
                .collect()
        })
    }

    /// Number of unclaimed dialogs for `session_id`.
    #[must_use]
    pub fn len(&self, session_id: &str) -> usize {
        self.lock_queues().get(session_id).map_or(0, |queue| {
            queue.iter().filter(|entry| !entry.in_flight).count()
        })
    }

    /// Whether `session_id` has no unclaimed dialogs.
    #[must_use]
    pub fn is_empty(&self, session_id: &str) -> bool {
        self.len(session_id) == 0
    }

    /// Drop every queued dialog for `session_id`, releasing its transport references.
    pub fn clear(&self, session_id: &str) {
        let mut queues = self.lock_queues();
        queues.remove(session_id);
    }

    fn claim(
        &self,
        session_id: &str,
        dialog_id: Option<&str>,
    ) -> Result<QueuedDialog, DialogSelectionError> {
        let mut queues = self.lock_queues();
        let Some(queue) = queues.get_mut(session_id) else {
            return Err(DialogSelectionError::Empty);
        };
        let available = sorted_ids(
            queue
                .iter()
                .filter(|entry| !entry.in_flight)
                .map(|entry| entry.dialog.id.as_str()),
        );
        if available.is_empty() {
            return Err(DialogSelectionError::Empty);
        }
        if let Some(dialog_id) = dialog_id {
            let index = queue
                .iter()
                .position(|entry| !entry.in_flight && entry.dialog.id == dialog_id)
                .ok_or(DialogSelectionError::Unknown { known: available })?;
            let entry = queue.get_mut(index).ok_or(DialogSelectionError::Empty)?;
            entry.in_flight = true;
            return Ok(entry.clone());
        }
        if available.len() > 1 {
            return Err(DialogSelectionError::Multiple { ids: available });
        }
        let index = queue
            .iter()
            .position(|entry| !entry.in_flight)
            .ok_or(DialogSelectionError::Empty)?;
        let entry = queue.get_mut(index).ok_or(DialogSelectionError::Empty)?;
        entry.in_flight = true;
        Ok(entry.clone())
    }

    fn finish(&self, session_id: &str, dialog_id: &str, claim_id: u64) {
        let mut queues = self.lock_queues();
        let empty = {
            let Some(queue) = queues.get_mut(session_id) else {
                return;
            };
            if let Some(index) = queue
                .iter()
                .position(|entry| entry.dialog.id == dialog_id && entry.claim_id == claim_id)
            {
                queue.remove(index);
            }
            queue.is_empty()
        };
        if empty {
            queues.remove(session_id);
        }
    }

    fn restore(&self, session_id: &str, dialog_id: &str, claim_id: u64) {
        let mut queues = self.lock_queues();
        if let Some(entry) = queues.get_mut(session_id).and_then(|queue| {
            queue
                .iter_mut()
                .find(|entry| entry.dialog.id == dialog_id && entry.claim_id == claim_id)
        }) && entry.in_flight
        {
            entry.in_flight = false;
        }
    }

    pub(crate) fn close_target(&self, session_id: &str, target_id: &str) {
        self.retain(session_id, |entry| entry.dialog.target_id != target_id);
    }

    pub(crate) fn remove_transport(&self, session_id: &str, transport: &Arc<dyn CdpTransport>) {
        let root_target = transport.dialog_target_id().map(str::to_owned);
        self.retain(session_id, |entry| {
            let same_transport = entry
                .transport
                .as_ref()
                .is_some_and(|origin| Arc::ptr_eq(origin, transport));
            let unbound_root = entry.transport.is_none()
                && root_target
                    .as_deref()
                    .is_some_and(|target| entry.dialog.target_id == target);
            !same_transport && !unbound_root
        });
    }

    /// Remove only the queued dialogs that the CDP connection owning
    /// `owner_id` reported, leaving dialogs from every other transport of
    /// the session namespace - for example a tab reopened under the same
    /// session id - completely intact.
    pub(crate) fn remove_owner(&self, session_id: &str, owner_id: u64) {
        self.retain(session_id, |entry| entry.owner_id != Some(owner_id));
    }

    fn retain(&self, session_id: &str, predicate: impl FnMut(&QueuedDialog) -> bool) {
        let mut queues = self.lock_queues();
        let empty = {
            let Some(queue) = queues.get_mut(session_id) else {
                return;
            };
            queue.retain(predicate);
            queue.is_empty()
        };
        if empty {
            queues.remove(session_id);
        }
    }
}

/// Drop-safe claim on a dialog: restores it to the queue unless the owning
/// tool future finishes or restores it first, so a cancelled future cannot
/// strand a dialog in the `in_flight` state. The recorded `claim_id` ties the
/// guard to the exact enqueued generation, so a dialog re-enqueued with the
/// same id after the queue was cleared can never be restored or finished by
/// a stale claim.
struct ClaimGuard<'a> {
    dialogs: &'a DialogRegistry,
    session_id: String,
    dialog_id: String,
    claim_id: u64,
    armed: bool,
}

impl<'a> ClaimGuard<'a> {
    fn new(dialogs: &'a DialogRegistry, session_id: &str, dialog_id: &str, claim_id: u64) -> Self {
        Self {
            dialogs,
            session_id: session_id.to_owned(),
            dialog_id: dialog_id.to_owned(),
            claim_id,
            armed: true,
        }
    }

    fn defuse(&mut self) {
        self.armed = false;
    }
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.dialogs
                .restore(&self.session_id, &self.dialog_id, self.claim_id);
        }
    }
}

/// Model-facing tool that accepts or dismisses one pending native dialog.
#[derive(Clone)]
pub struct BrowserDialogTool {
    sessions: Arc<BrowserSessionManager>,
    dialogs: Arc<DialogRegistry>,
}

impl BrowserDialogTool {
    /// Construct a dialog tool sharing `sessions` with the browser tool.
    #[must_use]
    pub fn new(sessions: Arc<BrowserSessionManager>) -> Self {
        let dialogs = sessions.dialog_registry();
        Self { sessions, dialogs }
    }

    /// Construct a dialog tool over an explicit shared dialog registry.
    #[must_use]
    pub fn with_registry(
        sessions: Arc<BrowserSessionManager>,
        dialogs: Arc<DialogRegistry>,
    ) -> Self {
        sessions.set_dialog_registry(Arc::clone(&dialogs));
        Self { sessions, dialogs }
    }

    /// Return the shared browser session manager.
    #[must_use]
    pub const fn sessions(&self) -> &Arc<BrowserSessionManager> {
        &self.sessions
    }

    /// Return the shared dialog registry.
    #[must_use]
    pub const fn dialogs(&self) -> &Arc<DialogRegistry> {
        &self.dialogs
    }

    /// Queue one dialog for `session_id`.
    pub fn enqueue_dialog(&self, session_id: &str, dialog: PendingDialog) -> HermesResult<()> {
        self.dialogs.enqueue(session_id, dialog)
    }

    /// Queue one dialog with the transport that reported it.
    pub fn enqueue_dialog_with_transport(
        &self,
        session_id: &str,
        dialog: PendingDialog,
        transport: Arc<dyn CdpTransport>,
    ) -> HermesResult<()> {
        self.dialogs
            .enqueue_with_transport(session_id, dialog, Some(transport))
    }

    /// Return the pending dialogs currently queued for `session_id`.
    #[must_use]
    pub fn pending_dialogs(&self, session_id: &str) -> Vec<PendingDialog> {
        self.dialogs.pending_dialogs(session_id)
    }

    async fn absorb_transport_dialogs(&self, session_id: &str) -> Vec<Arc<dyn CdpTransport>> {
        let transports = self.sessions.transports_for_session(session_id).await;
        let mut dismissals = Vec::new();
        for transport in &transports {
            for dialog in transport.take_pending_dialogs() {
                let target_id = dialog.target_id.clone();
                // Fence the enqueue on the transport still being a live tab
                // of the namespace, with the sessions read lock held across
                // the enqueue itself: close_all and close_session need that
                // lock's write half before clearing the dialog registry, so
                // a dialog captured from this snapshot can never resurrect
                // an already-cleared queue and is instead dropped alongside
                // its stale transport.
                let enqueued = self
                    .sessions
                    .with_live_transport(session_id, transport, || {
                        self.dialogs.enqueue_with_transport(
                            session_id,
                            dialog,
                            Some(Arc::clone(transport)),
                        )
                    })
                    .await;
                match enqueued {
                    Some(Ok(())) => {}
                    Some(Err(error)) => {
                        if matches!(error, HermesError::Conflict(_)) {
                            // A duplicate id means the live dialog for this
                            // target is already queued: dismissing it here would
                            // answer the legitimate dialog, so the duplicate
                            // is dropped.
                            tracing::warn!(%error, "dropping a captured dialog that is already queued");
                            continue;
                        }
                        tracing::warn!(%error, "auto-dismissing an unqueueable captured dialog");
                        dismissals.push((Arc::clone(transport), target_id));
                    }
                    None => {
                        tracing::warn!(
                            "dropping a captured dialog from a transport that left session '{session_id}'"
                        );
                    }
                }
            }
        }
        // Dismissals run after the fenced enqueues so no transport command
        // is awaited while the sessions read lock is held, and they settle
        // before this tool claims a dialog on the same target.
        for (transport, target_id) in dismissals {
            if let Err(error) = transport.dismiss_overflow_dialog(&target_id).await {
                tracing::warn!(%error, "failed to auto-dismiss a captured dialog");
            }
        }
        transports
    }

    fn choose_transport(
        queued: Option<Arc<dyn CdpTransport>>,
        transports: &[Arc<dyn CdpTransport>],
        dialog: &PendingDialog,
    ) -> Option<Arc<dyn CdpTransport>> {
        if let Some(transport) = queued {
            return (!transport.is_closed() && transport.owns_dialog_target(&dialog.target_id))
                .then_some(transport);
        }
        transports
            .iter()
            .find(|transport| {
                !transport.is_closed() && transport.owns_dialog_target(&dialog.target_id)
            })
            .cloned()
    }

    async fn run(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        if !args.is_object() {
            return Self::failure("tool arguments must be a JSON object", ctx);
        }
        let Some(action @ ("accept" | "dismiss")) = args.get("action").and_then(Value::as_str)
        else {
            return Self::failure("action must be 'accept' or 'dismiss'", ctx);
        };
        let prompt_text = match parse_prompt_text(args) {
            Ok(prompt_text) => prompt_text,
            Err(message) => return Self::failure(message, ctx),
        };
        let dialog_id = match parse_dialog_id(args) {
            Ok(dialog_id) => dialog_id,
            Err(message) => return Self::failure(message, ctx),
        };

        let session_id = ctx.session_id.as_str();
        let transports = self.absorb_transport_dialogs(session_id).await;
        let selection = match self.dialogs.claim(session_id, dialog_id.as_deref()) {
            Ok(selection) => selection,
            Err(DialogSelectionError::Empty) if transports.is_empty() => {
                return Self::failure(
                    "No CDP supervisor is attached to this session: no browser session has been started yet.",
                    ctx,
                );
            }
            Err(DialogSelectionError::Empty) => {
                return Self::failure("no pending JavaScript dialog", ctx);
            }
            Err(DialogSelectionError::Multiple { ids }) => {
                return Self::failure(
                    format!(
                        "{} pending JavaScript dialogs; specify dialog_id. Candidates: {}",
                        ids.len(),
                        quoted_ids(&ids)
                    ),
                    ctx,
                );
            }
            Err(DialogSelectionError::Unknown { known }) => {
                let requested = dialog_id.as_deref().unwrap_or_default();
                let requested = redact_dialog_text(requested, Some(ctx.secrets.as_ref()));
                return Self::failure(
                    format!(
                        "dialog_id '{requested}' not found; known: {}",
                        quoted_ids(&known)
                    ),
                    ctx,
                );
            }
        };

        let dialog = selection.dialog.clone();
        let claim_id = selection.claim_id;
        let mut claim = ClaimGuard::new(&self.dialogs, session_id, &dialog.id, claim_id);
        let Some(transport) = Self::choose_transport(selection.transport, &transports, &dialog)
        else {
            self.dialogs.finish(session_id, &dialog.id, claim_id);
            claim.defuse();
            return Self::failure(
                "the CDP target that opened this dialog is closed or unavailable",
                ctx,
            );
        };
        let accept = action == "accept";
        let prompt = (accept && dialog.is_prompt()).then_some(prompt_text.as_str());
        if let Err(error) = transport
            .handle_dialog_for_target(&dialog.target_id, accept, prompt)
            .await
        {
            let retryable = matches!(
                &error,
                HermesError::Io(_) | HermesError::Provider(_) | HermesError::Timeout(_)
            ) && !transport.is_closed();
            if retryable {
                self.dialogs.restore(session_id, &dialog.id, claim_id);
            } else {
                self.dialogs.finish(session_id, &dialog.id, claim_id);
            }
            claim.defuse();
            return Self::failure(error.to_string(), ctx);
        }
        self.dialogs.finish(session_id, &dialog.id, claim_id);
        claim.defuse();

        let value = json!({
            "success": true,
            "action": action,
            "dialog": dialog.redacted_value(Some(ctx.secrets.as_ref())),
        });
        structured_result(value, false)
    }

    fn failure(message: impl Into<String>, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let message = redact_dialog_text(&message.into(), Some(ctx.secrets.as_ref()));
        structured_result(json!({"success": false, "error": message}), true)
    }
}

impl std::fmt::Debug for BrowserDialogTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserDialogTool")
            .field("sessions", &self.sessions)
            .field("dialogs", &self.dialogs)
            .finish()
    }
}

#[async_trait]
impl Tool for BrowserDialogTool {
    fn name(&self) -> &str {
        "browser_dialog"
    }

    fn description(&self) -> &str {
        "Accept or dismiss a native JS dialog (alert/confirm/prompt) blocking the page."
    }

    fn toolset(&self) -> &str {
        "browser-cdp"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["accept", "dismiss"],
                    "description": "'accept' clicks OK / returns the prompt text. 'dismiss' clicks Cancel / returns null from prompt(). For ``beforeunload`` dialogs: 'accept' allows the navigation, 'dismiss' keeps the page."
                },
                "prompt_text": {
                    "type": "string",
                    "description": "Response string for a ``prompt()`` dialog. Ignored for other dialog types.",
                    "default": ""
                },
                "dialog_id": {
                    "type": "string",
                    "description": "Specific dialog to respond to, from the candidate ids a previous call listed. Required only when multiple dialogs are queued."
                }
            },
            "required": ["action"]
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_real_profile_route(&ctx.hermes_home)?;
        self.run(&args, ctx).await
    }
}

fn parse_prompt_text(args: &Value) -> Result<String, String> {
    match args.get("prompt_text") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) if text.len() > MAX_DIALOG_TEXT_BYTES => Err(format!(
            "'prompt_text' exceeds {MAX_DIALOG_TEXT_BYTES} bytes"
        )),
        Some(Value::String(text)) if text.contains('\0') => {
            Err("'prompt_text' must not contain NUL".to_owned())
        }
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err("'prompt_text' must be a string".to_owned()),
    }
}

fn parse_dialog_id(args: &Value) -> Result<Option<String>, String> {
    match args.get("dialog_id") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(id)) => {
            validate_dialog_id(id)
                .map_err(|_| "'dialog_id' must be a bounded ASCII identifier".to_owned())?;
            Ok(Some(id.clone()))
        }
        Some(_) => Err("'dialog_id' must be a string".to_owned()),
    }
}

fn quoted_ids(ids: &[String]) -> String {
    let quoted = ids
        .iter()
        .map(|id| format!("\"{}\"", Redactor::redact_text(id, None)))
        .collect::<Vec<_>>();
    format!("[{}]", quoted.join(", "))
}

fn sorted_ids<'a>(ids: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut ids = ids.map(str::to_owned).collect::<Vec<_>>();
    ids.sort();
    ids
}

fn truncate_utf8(input: &str, maximum: usize) -> &str {
    if input.len() <= maximum {
        return input;
    }
    let mut end = maximum;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input.get(..end).unwrap_or("")
}

fn structured_result(value: Value, is_error: bool) -> HermesResult<ToolResult> {
    let output = serde_json::to_string(&value)?;
    Ok(ToolResult {
        output,
        is_error,
        metadata: value,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;

    use hermes_core::{ApprovalConfig, ApprovalMode, HermesHome, SecretScope, SessionId};
    use hermes_security::PathPolicy;
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Default)]
    struct MockDialogTransport {
        commands: StdMutex<Vec<(String, Value)>>,
        failure: StdMutex<Option<String>>,
        pending: StdMutex<Vec<PendingDialog>>,
        closed: AtomicBool,
        block_next: AtomicBool,
        /// Optional rendezvous that blocks the next `take_pending_dialogs`
        /// until the test releases it, so a close can be interleaved between
        /// the supervisor's transport snapshot and its fenced enqueue.
        take_gate: StdMutex<Option<std::sync::mpsc::Receiver<()>>>,
        take_gate_reached: AtomicBool,
        started: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    impl MockDialogTransport {
        fn commands(&self) -> Vec<(String, Value)> {
            self.commands.lock().unwrap().clone()
        }

        fn fail_with(&self, message: &str) {
            *self.failure.lock().unwrap() = Some(message.to_owned());
        }

        fn queue_pending(&self, dialog: PendingDialog) {
            self.pending.lock().unwrap().push(dialog);
        }

        fn block_next(&self) {
            self.block_next.store(true, Ordering::SeqCst);
        }

        fn hold_next_take(&self, gate: std::sync::mpsc::Receiver<()>) {
            *self.take_gate.lock().unwrap() = Some(gate);
        }

        fn take_gate_reached(&self) -> bool {
            self.take_gate_reached.load(Ordering::SeqCst)
        }

        fn mark_closed(&self) {
            self.closed.store(true, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl CdpTransport for MockDialogTransport {
        async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
            self.commands
                .lock()
                .unwrap()
                .push((method.to_owned(), params));
            if method == "Page.handleJavaScriptDialog"
                && self.block_next.swap(false, Ordering::SeqCst)
            {
                self.started.notify_one();
                self.release.notified().await;
            }
            if method == "Page.handleJavaScriptDialog"
                && let Some(message) = self.failure.lock().unwrap().clone()
            {
                return Err(HermesError::Protocol(message));
            }
            Ok(json!({}))
        }

        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::SeqCst)
        }

        fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
            if let Some(gate) = self.take_gate.lock().unwrap().take() {
                self.take_gate_reached.store(true, Ordering::SeqCst);
                let _ = gate.recv();
            }
            std::mem::take(&mut *self.pending.lock().unwrap())
        }

        fn dialog_target_id(&self) -> Option<&str> {
            Some("target-1")
        }

        async fn close(&self) -> HermesResult<()> {
            self.closed.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    fn context(root: &Path, session_id: &str) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: Some("dialog-test-call".to_owned()),
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId(session_id.to_owned()),
            secrets: Arc::new(SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    fn dialog(id: &str, dialog_type: &str, message: &str) -> PendingDialog {
        PendingDialog::new(
            id,
            dialog_type,
            message,
            "",
            "https://example.test/start",
            "target-1",
        )
    }

    async fn attached_tool(
        _root: &Path,
        session_id: &str,
    ) -> (Arc<MockDialogTransport>, BrowserDialogTool) {
        let transport = Arc::new(MockDialogTransport::default());
        let sessions = Arc::new(BrowserSessionManager::default());
        let transport_handle: Arc<dyn CdpTransport> = transport.clone();
        sessions
            .open_session(session_id, "main", transport_handle)
            .await
            .unwrap();
        (transport, BrowserDialogTool::new(Arc::clone(&sessions)))
    }

    async fn output(tool: &BrowserDialogTool, ctx: &ToolContext, args: Value) -> Value {
        let result = tool.execute(args, ctx).await.unwrap();
        serde_json::from_str(&result.output).unwrap()
    }

    #[tokio::test]
    async fn single_dialog_actions_forward_exactly_the_requested_response() {
        let cases = [
            ("alert", "accept", None, true, None),
            ("confirm", "dismiss", None, false, None),
            ("prompt", "accept", Some("Ada"), true, Some("Ada")),
            ("prompt", "dismiss", Some("ignored"), false, None),
            ("beforeunload", "accept", Some("ignored"), true, None),
        ];
        for (dialog_type, action, prompt_text, accept, prompt) in cases {
            let directory = TempDir::new().unwrap();
            let session_id = "dialog-session";
            let ctx = context(directory.path(), session_id);
            let (transport, tool) = attached_tool(directory.path(), session_id).await;
            tool.enqueue_dialog(session_id, dialog("d-1", dialog_type, "A dialog is open"))
                .unwrap();
            let mut args = json!({"action": action});
            if let Some(prompt_text) = prompt_text {
                args["prompt_text"] = Value::String(prompt_text.to_owned());
            }
            let value = output(&tool, &ctx, args).await;
            assert_eq!(value["success"], true, "{value}");
            assert_eq!(value["action"], action);
            assert_eq!(value["dialog"]["dialog_type"], dialog_type);
            assert_eq!(tool.pending_dialogs(session_id).len(), 0);

            let commands = transport.commands();
            assert_eq!(commands.len(), 1, "{commands:?}");
            assert_eq!(commands[0].0, "Page.handleJavaScriptDialog");
            assert_eq!(commands[0].1["accept"], accept);
            match prompt {
                Some(prompt) => assert_eq!(commands[0].1["promptText"], prompt),
                None => assert!(commands[0].1.get("promptText").is_none(), "{commands:?}"),
            }
        }
    }

    #[tokio::test]
    async fn prompt_text_is_ignored_for_non_prompts_and_rejects_nul_or_oversize() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (transport, tool) = attached_tool(directory.path(), session_id).await;

        tool.enqueue_dialog(session_id, dialog("d-1", "alert", "Notice"))
            .unwrap();
        let value = output(
            &tool,
            &ctx,
            json!({"action": "accept", "prompt_text": "ignored"}),
        )
        .await;
        assert_eq!(value["success"], true);
        let commands = transport.commands();
        assert_eq!(commands.len(), 1);
        assert!(commands[0].1.get("promptText").is_none());

        let oversized = "x".repeat(MAX_DIALOG_TEXT_BYTES + 1);
        let value = output(
            &tool,
            &ctx,
            json!({"action": "accept", "prompt_text": oversized}),
        )
        .await;
        assert_eq!(value["success"], false);
        assert!(
            value["error"]
                .as_str()
                .unwrap()
                .contains("exceeds 16384 bytes"),
            "{value}"
        );

        let value = output(
            &tool,
            &ctx,
            json!({"action": "accept", "prompt_text": "a\u{0}b"}),
        )
        .await;
        assert_eq!(value["success"], false);
        assert!(value["error"].as_str().unwrap().contains("NUL"), "{value}");
        assert_eq!(transport.commands().len(), 1);
    }

    #[tokio::test]
    async fn multiple_dialogs_require_and_resolve_an_exact_dialog_id() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (transport, tool) = attached_tool(directory.path(), session_id).await;
        tool.enqueue_dialog(session_id, dialog("d-1", "alert", "First"))
            .unwrap();
        tool.enqueue_dialog(session_id, dialog("d-2", "confirm", "Second"))
            .unwrap();

        let value = output(&tool, &ctx, json!({"action": "accept"})).await;
        assert_eq!(value["success"], false);
        let error = value["error"].as_str().unwrap();
        assert!(
            error.contains("2 pending JavaScript dialogs")
                && error.contains("\"d-1\"")
                && error.contains("\"d-2\""),
            "{error}"
        );
        assert_eq!(transport.commands().len(), 0);

        let value = output(
            &tool,
            &ctx,
            json!({"action": "dismiss", "dialog_id": "d-2"}),
        )
        .await;
        assert_eq!(value["success"], true);
        assert_eq!(value["dialog"]["id"], "d-2");
        let pending = tool.pending_dialogs(session_id);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "d-1");
        assert_eq!(transport.commands().len(), 1);

        let value = output(&tool, &ctx, json!({"action": "accept", "dialog_id": "d-9"})).await;
        assert_eq!(value["success"], false);
        assert!(
            value["error"].as_str().unwrap().contains("\"d-1\""),
            "{value}"
        );
    }

    #[tokio::test]
    async fn queue_cap_and_all_failure_modes_fail_closed() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (_transport, tool) = attached_tool(directory.path(), session_id).await;
        for index in 0..MAX_PENDING_DIALOGS {
            tool.enqueue_dialog(session_id, dialog(&format!("d-{index}"), "alert", "Queued"))
                .unwrap();
        }
        let error = tool
            .enqueue_dialog(session_id, dialog("d-overflow", "alert", "Queued"))
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(tool.pending_dialogs(session_id).len(), MAX_PENDING_DIALOGS);

        let value = output(&tool, &ctx, json!({"action": "explode"})).await;
        assert_eq!(value["success"], false);

        let empty_dir = TempDir::new().unwrap();
        let empty_session = "empty-session";
        let empty_ctx = context(empty_dir.path(), empty_session);
        let (_empty_transport, empty_tool) = attached_tool(empty_dir.path(), empty_session).await;
        let value = output(&empty_tool, &empty_ctx, json!({"action": "accept"})).await;
        assert_eq!(value["success"], false);
        assert_eq!(value["error"], "no pending JavaScript dialog");

        let unattached_dir = TempDir::new().unwrap();
        let unattached_ctx = context(unattached_dir.path(), "unattached");
        let unattached = BrowserDialogTool::new(Arc::new(BrowserSessionManager::default()));
        let value = output(&unattached, &unattached_ctx, json!({"action": "dismiss"})).await;
        assert_eq!(value["success"], false);
        assert!(
            value["error"]
                .as_str()
                .unwrap()
                .contains("No CDP supervisor is attached"),
            "{value}"
        );
    }

    #[tokio::test]
    async fn dialog_text_and_transport_errors_are_redacted_and_bounded() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (transport, tool) = attached_tool(directory.path(), session_id).await;
        tool.enqueue_dialog(
            session_id,
            PendingDialog::new(
                "d-1",
                "confirm",
                "api_key=supersecret123",
                "sk-abcdefghijklmnop",
                "https://example.test/?token=secret123456",
                "target-1",
            ),
        )
        .unwrap();
        let value = output(&tool, &ctx, json!({"action": "accept"})).await;
        assert_eq!(value["success"], true);
        let rendered = value.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("supersecret123"), "{rendered}");
        assert!(!rendered.contains("sk-abcdefghijklmnop"), "{rendered}");
        assert!(!rendered.contains("secret123456"), "{rendered}");

        tool.enqueue_dialog(session_id, dialog("d-2", "alert", "Second"))
            .unwrap();
        transport.fail_with("CDP failure sk-abcdefghijklmnop");
        let value = output(&tool, &ctx, json!({"action": "dismiss"})).await;
        assert_eq!(value["success"], false);
        let rendered = value.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("sk-abcdefghijklmnop"), "{rendered}");
    }

    #[test]
    fn pending_dialog_text_is_truncated_on_utf8_boundaries() {
        let mut queue = DialogQueue::new();
        queue
            .push(PendingDialog::new(
                "d-1",
                "alert",
                "é".repeat(MAX_DIALOG_TEXT_BYTES),
                "x".repeat(MAX_DIALOG_TEXT_BYTES + 10),
                "https://example.test/",
                "target-1",
            ))
            .unwrap();
        let dialog = queue.pop_front().unwrap();
        assert!(dialog.message.len() <= MAX_DIALOG_TEXT_BYTES);
        assert!(dialog.default_prompt.len() <= MAX_DIALOG_TEXT_BYTES);
        assert!(dialog.message.chars().all(|character| character == 'é'));
    }

    #[tokio::test]
    async fn concurrent_dialog_actions_claim_exactly_once() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let (transport, tool) = attached_tool(directory.path(), session_id).await;
        tool.enqueue_dialog(session_id, dialog("d-1", "confirm", "Only once"))
            .unwrap();
        transport.block_next();

        let first_tool = tool.clone();
        let first_context = context(directory.path(), session_id);
        let first = tokio::spawn(async move {
            let result = first_tool
                .execute(
                    json!({"action": "accept", "dialog_id": "d-1"}),
                    &first_context,
                )
                .await
                .unwrap();
            serde_json::from_str::<Value>(&result.output).unwrap()
        });
        transport.started.notified().await;

        let second_context = context(directory.path(), session_id);
        let second = output(
            &tool,
            &second_context,
            json!({"action": "dismiss", "dialog_id": "d-1"}),
        )
        .await;
        assert_eq!(second["success"], false, "{second}");
        assert_eq!(transport.commands().len(), 1);

        transport.release.notify_one();
        let first = first.await.unwrap();
        assert_eq!(first["success"], true, "{first}");
        assert_eq!(transport.commands().len(), 1);
        assert_eq!(
            tool.pending_dialogs(session_id),
            Vec::<PendingDialog>::new()
        );
    }

    #[test]
    fn dropped_claim_guard_restores_an_unfinished_dialog() {
        let registry = DialogRegistry::new();
        registry
            .enqueue("session-1", dialog("d-1", "alert", "Blocked"))
            .unwrap();
        let claimed = registry.claim("session-1", Some("d-1")).unwrap();
        assert_eq!(
            registry.pending_dialogs("session-1"),
            Vec::<PendingDialog>::new()
        );
        drop(ClaimGuard::new(
            &registry,
            "session-1",
            &claimed.dialog.id,
            claimed.claim_id,
        ));
        let pending = registry.pending_dialogs("session-1");
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].id, "d-1");

        let reclaimed = registry.claim("session-1", Some("d-1")).unwrap();
        let mut guard = ClaimGuard::new(&registry, "session-1", "d-1", reclaimed.claim_id);
        registry.finish("session-1", "d-1", reclaimed.claim_id);
        guard.defuse();
        drop(guard);
        assert_eq!(
            registry.pending_dialogs("session-1"),
            Vec::<PendingDialog>::new()
        );
        assert!(registry.is_empty("session-1"));
    }

    #[test]
    fn claim_ids_prevent_aba_across_queue_removals_and_reenqueue() {
        let registry = DialogRegistry::new();
        let transport: Arc<dyn CdpTransport> = Arc::new(MockDialogTransport::default());

        for removal in ["clear", "close-target", "remove-transport"] {
            registry
                .enqueue_with_transport(
                    "session-1",
                    dialog("d-1", "alert", "First"),
                    Some(Arc::clone(&transport)),
                )
                .unwrap();
            let stale = registry.claim("session-1", Some("d-1")).unwrap();
            match removal {
                "clear" => registry.clear("session-1"),
                "close-target" => registry.close_target("session-1", "target-1"),
                _ => registry.remove_transport("session-1", &transport),
            }
            assert!(registry.is_empty("session-1"), "{removal} drops the entry");

            // The same dialog id is re-enqueued as a new generation.
            registry
                .enqueue("session-1", dialog("d-1", "alert", "Second"))
                .unwrap();
            let fresh = registry.claim("session-1", Some("d-1")).unwrap();
            assert_ne!(stale.claim_id, fresh.claim_id, "{removal}");

            // Stale finish and guard-drop operations against the removed
            // generation must neither remove nor un-claim the fresh one.
            registry.finish("session-1", "d-1", stale.claim_id);
            drop(ClaimGuard::new(
                &registry,
                "session-1",
                "d-1",
                stale.claim_id,
            ));
            assert_eq!(
                registry.pending_dialogs("session-1").len(),
                0,
                "{removal}: a stale claim must not un-claim the fresh generation"
            );
            registry.restore("session-1", "d-1", fresh.claim_id);
            assert_eq!(
                registry.len("session-1"),
                1,
                "{removal}: a stale finish must not remove the fresh generation"
            );

            // The current generation still finishes exactly itself.
            registry.finish("session-1", "d-1", fresh.claim_id);
            assert!(registry.is_empty("session-1"), "{removal}");
        }
    }

    #[tokio::test]
    async fn cancelled_dialog_tool_future_restores_the_claimed_dialog() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let (transport, tool) = attached_tool(directory.path(), session_id).await;
        tool.enqueue_dialog(session_id, dialog("d-1", "alert", "Blocked"))
            .unwrap();
        transport.block_next();

        let cancelled_tool = tool.clone();
        let cancelled_context = context(directory.path(), session_id);
        let task = tokio::spawn(async move {
            let _ = cancelled_tool
                .execute(
                    json!({"action": "accept", "dialog_id": "d-1"}),
                    &cancelled_context,
                )
                .await;
        });
        transport.started.notified().await;
        task.abort();
        let _ = task.await;

        let pending = tool.pending_dialogs(session_id);
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].id, "d-1");
    }

    #[tokio::test]
    async fn duplicate_captured_dialogs_are_dropped_without_dismissing() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (transport, tool) = attached_tool(directory.path(), session_id).await;
        tool.enqueue_dialog(session_id, dialog("d-1", "alert", "Queued first"))
            .unwrap();
        // The transport reports a second capture with the same id as the
        // already-queued dialog: the duplicate must be dropped instead of
        // dismissed, so the legitimate queued dialog stays answerable.
        transport.queue_pending(dialog("d-1", "alert", "Captured duplicate"));

        let value = output(&tool, &ctx, json!({"action": "accept", "dialog_id": "d-1"})).await;
        assert_eq!(value["success"], true, "{value}");
        let commands = transport.commands();
        assert_eq!(commands.len(), 1, "{commands:?}");
        assert_eq!(commands[0].0, "Page.handleJavaScriptDialog");
        assert_eq!(commands[0].1["accept"], true);
        assert_eq!(
            tool.pending_dialogs(session_id),
            Vec::<PendingDialog>::new()
        );
    }

    #[tokio::test]
    async fn unqueueable_captured_dialogs_are_dismissed_before_claiming() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (transport, tool) = attached_tool(directory.path(), session_id).await;
        // Fill the per-session queue so the captured dialog cannot be enqueued.
        for index in 0..MAX_PENDING_DIALOGS {
            tool.enqueue_dialog(session_id, dialog(&format!("d-{index}"), "alert", "Queued"))
                .unwrap();
        }
        transport.queue_pending(dialog("d-overflow", "alert", "Captured late"));

        let value = output(&tool, &ctx, json!({"action": "dismiss"})).await;
        assert_eq!(value["success"], false, "{value}");
        assert!(
            value["error"]
                .as_str()
                .unwrap()
                .contains("pending JavaScript dialogs"),
            "{value}"
        );
        // The overflow dialog was dismissed inline during absorption, before
        // the claim was attempted: exactly one dismissal command was sent.
        let commands = transport.commands();
        assert_eq!(commands.len(), 1, "{commands:?}");
        assert_eq!(commands[0].0, "Page.handleJavaScriptDialog");
        assert_eq!(commands[0].1["accept"], false);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dialogs_absorbed_after_close_are_dropped_not_resurrected() {
        for closer in ["close_all", "close_session"] {
            let directory = TempDir::new().unwrap();
            let session_id = "dialog-session";
            let (transport, tool) = attached_tool(directory.path(), session_id).await;
            transport.queue_pending(dialog("d-late", "alert", "Captured before close"));
            let (release, gate) = std::sync::mpsc::channel::<()>();
            transport.hold_next_take(gate);

            let absorber = {
                let tool = tool.clone();
                tokio::spawn(async move { tool.absorb_transport_dialogs(session_id).await })
            };
            // The supervisor has snapshotted the transport and is now
            // blocked inside its pending-dialog capture.
            while !transport.take_gate_reached() {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
            // The closer runs entirely while the supervisor holds only its
            // stale snapshot, after which the fenced enqueue must drop the
            // captured dialog instead of resurrecting the cleared queue.
            match closer {
                "close_all" => {
                    tool.sessions().close_all().await.unwrap();
                }
                _ => {
                    tool.sessions()
                        .close_session(session_id, "main")
                        .await
                        .unwrap();
                }
            }
            drop(release);
            let transports = absorber.await.unwrap();
            // The snapshot is stale, yet no queue was resurrected for the
            // closed namespace and no dialog command reached the transport.
            assert_eq!(transports.len(), 1, "{closer}");
            assert_eq!(tool.dialogs().len(session_id), 0, "{closer}");
            assert_eq!(tool.pending_dialogs(session_id).len(), 0, "{closer}");
            assert_eq!(transport.commands().len(), 0, "{closer}");
        }
    }

    #[test]
    fn dialog_target_id_is_redacted_in_model_visible_output() {
        let secret = "target-session-secret";
        let mut scope = SecretScope::in_memory();
        scope.set("DIALOG_TARGET_SECRET", secret).unwrap();
        let dialog = PendingDialog::new(
            "d-1",
            "alert",
            "Message",
            "",
            "https://example.test/",
            format!("session-{secret}"),
        )
        .bounded()
        .unwrap();
        let value = dialog.redacted_value(Some(&scope));
        let rendered = value.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
    }

    #[tokio::test]
    async fn closed_origin_never_falls_back_to_a_sibling_transport() {
        let directory = TempDir::new().unwrap();
        let session_id = "dialog-session";
        let ctx = context(directory.path(), session_id);
        let (origin, tool) = attached_tool(directory.path(), session_id).await;
        let sibling = Arc::new(MockDialogTransport::default());
        tool.sessions()
            .open_session(session_id, "sibling", sibling.clone())
            .await
            .unwrap();
        tool.enqueue_dialog_with_transport(
            session_id,
            dialog("d-origin", "alert", "Origin only"),
            origin.clone(),
        )
        .unwrap();
        origin.mark_closed();

        let value = output(&tool, &ctx, json!({"action": "accept"})).await;
        assert_eq!(value["success"], false, "{value}");
        assert_eq!(sibling.commands().len(), 0);
        assert_eq!(
            tool.pending_dialogs(session_id),
            Vec::<PendingDialog>::new()
        );
    }

    #[tokio::test]
    async fn active_secrets_are_redacted_before_boundary_and_cap_checks() {
        let directory = TempDir::new().unwrap();
        let secret = "s3cr3t-active-value";
        let mut scope = SecretScope::in_memory();
        scope.set("DIALOG_ACTIVE_SECRET", secret).unwrap();
        scope.set("DIALOG_EXPANDING_SECRET", "abcdef").unwrap();
        let scope = Arc::new(scope);
        let boundary = format!(
            "{}{secret}{}",
            "x".repeat(MAX_DIALOG_TEXT_BYTES - 5),
            "tail"
        );
        let boundary_dialog = PendingDialog::new(
            "d-boundary",
            "prompt",
            boundary.clone(),
            boundary.clone(),
            boundary.clone(),
            "target-1",
        )
        .bounded()
        .unwrap();
        let value = boundary_dialog.redacted_value(Some(scope.as_ref()));
        for field in ["message", "default_prompt", "url"] {
            let text = value[field].as_str().unwrap();
            assert!(text.len() <= MAX_DIALOG_TEXT_BYTES, "{text}");
            assert!(!text.contains(&secret[..12]), "{text}");
            assert!(text.contains("[REDA"), "{text}");
        }

        let expanding = dialog("d-expand", "alert", &"abcdef".repeat(MAX_DIALOG_TEXT_BYTES))
            .bounded()
            .unwrap();
        let value = expanding.redacted_value(Some(scope.as_ref()));
        let text = value["message"].as_str().unwrap();
        assert_eq!(text.len(), MAX_DIALOG_TEXT_BYTES);
        assert!(!text.contains("abcdef"), "{text}");
        assert!(text.starts_with("[REDACTED]"), "{text}");

        let mut ctx = context(directory.path(), "dialog-session");
        ctx.secrets = scope;
        let result = BrowserDialogTool::failure(format!("CDP error: {boundary}"), &ctx).unwrap();
        let error: Value = serde_json::from_str(&result.output).unwrap();
        let error = error["error"].as_str().unwrap();
        assert!(error.len() <= MAX_DIALOG_TEXT_BYTES, "{error}");
        assert!(!error.contains(&secret[..12]), "{error}");
    }

    #[test]
    fn active_secret_redaction_precedes_baseline_pattern_redaction() {
        let suffix = ".SUFFIX_LEAK_GUARD";
        let secret = format!("sk-{}{}", "A".repeat(16), suffix);
        let mut scope = SecretScope::in_memory();
        scope.set("DIALOG_RAW_SECRET", &secret).unwrap();
        let direct = PendingDialog::new(
            "d-raw-secret",
            "prompt",
            &secret,
            &secret,
            &secret,
            "target-1",
        )
        .bounded()
        .unwrap();
        let deserialized: PendingDialog = serde_json::from_value(json!({
            "id": "d-raw-secret",
            "dialog_type": "prompt",
            "message": &secret,
            "default_prompt": &secret,
            "url": &secret,
            "target_id": "target-1"
        }))
        .unwrap();

        for dialog in [direct, deserialized] {
            assert!(dialog.original_text.is_some());
            assert!(dialog.message.ends_with(suffix), "{}", dialog.message);
            let value = dialog.redacted_value(Some(&scope));
            for field in ["message", "default_prompt", "url"] {
                let text = value[field].as_str().unwrap();
                assert!(!text.contains(suffix), "{text}");
                assert!(!text.contains(&secret), "{text}");
                assert!(text.contains("[REDACTED]"), "{text}");
            }
            assert!(!format!("{dialog:?}").contains(&secret));
            assert!(!serde_json::to_string(&dialog).unwrap().contains(&secret));
        }
    }

    #[test]
    fn direct_and_deserialized_dialog_urls_sanitize_sensitive_parts() {
        for (raw_url, expected_url) in [
            ("https://example.invalid", "https://example.invalid"),
            (
                "https://example.test/?token=secret123456",
                "https://example.test/?token=[REDACTED]",
            ),
            (
                "https://alice:pass@example.test/p?opaque=val1&k=val2#frag",
                "https://example.test/p?opaque=[REDACTED]&k=[REDACTED]",
            ),
            (
                "file:///tmp/page.html?code=SECRET#frag",
                "file:///tmp/page.html?code=[REDACTED]",
            ),
            (
                "file://alice:pass@host/p?code=SECRET#frag",
                "file://[REDACTED_URL]",
            ),
            // Opaque-path URLs cannot have their userinfo, query, or fragment
            // stripped component-wise, so any delimiter data is redacted
            // wholesale instead of leaking into the stored dialog URL.
            (
                "blob:https://user:secret@example.test/uuid",
                "blob://[REDACTED_URL]",
            ),
            ("mailto:user:secret@example.test", "mailto:[REDACTED_URL]"),
            ("about:blank?q=secret#frag", "about:[REDACTED_URL]"),
            ("data:text/html,page?token=secret", "data:[REDACTED_URL]"),
            ("data:text/plain,hello", "data:text/plain,hello"),
        ] {
            let dialog = PendingDialog::new("d-url", "alert", "Message", "", raw_url, "target-1")
                .bounded()
                .unwrap();
            assert_eq!(dialog.url, expected_url);
            assert_eq!(dialog.redacted_value(None)["url"], expected_url);
        }

        let raw_url = concat!(
            "https://user:",
            "pass@example.test/p",
            "?token=value#fragment"
        );
        let expected_url = "https://example.test/p?token=[REDACTED]";
        let deserialized: PendingDialog = serde_json::from_value(json!({
            "id": "d-url",
            "dialog_type": "alert",
            "message": "Message",
            "default_prompt": "",
            "url": raw_url,
            "target_id": "target-1"
        }))
        .unwrap();
        assert_eq!(deserialized.url, expected_url);
        assert!(deserialized.original_text.is_some());
        assert_eq!(deserialized.redacted_value(None)["url"], expected_url);

        // Opaque-path URLs redact wholesale through the deserialization path
        // as well, so untrusted JSON cannot smuggle their userinfo through.
        let deserialized_opaque: PendingDialog = serde_json::from_value(json!({
            "id": "d-url",
            "dialog_type": "alert",
            "message": "Message",
            "default_prompt": "",
            "url": "blob:https://user:secret@example.test/uuid",
            "target_id": "target-1"
        }))
        .unwrap();
        assert_eq!(deserialized_opaque.url, "blob://[REDACTED_URL]");
        assert_eq!(
            deserialized_opaque.redacted_value(None)["url"],
            "blob://[REDACTED_URL]"
        );
    }

    #[test]
    fn deserialized_dialogs_are_validated_and_bounded_like_constructed_ones() {
        // Untrusted JSON must not bypass the identifier, type, and bound
        // checks that constructed dialogs pass through.
        for (field, value) in [("id", "bad dialog id!"), ("dialog_type", "explode")] {
            let mut payload = json!({
                "id": "d-ok",
                "dialog_type": "alert",
                "message": "Message",
                "default_prompt": "",
                "url": "https://example.test/",
                "target_id": "target-1"
            });
            payload[field] = json!(value);
            assert!(
                serde_json::from_value::<PendingDialog>(payload).is_err(),
                "invalid {field} must be rejected on deserialization"
            );
        }

        let oversized_target = "t".repeat(MAX_DIALOG_TEXT_BYTES + 1);
        let dialog: PendingDialog = serde_json::from_value(json!({
            "id": "d-ok",
            "dialog_type": "alert",
            "message": "Message",
            "default_prompt": "",
            "url": "https://example.test/",
            "target_id": oversized_target
        }))
        .unwrap();
        assert!(dialog.target_id.len() <= MAX_DIALOG_TEXT_BYTES);
    }

    #[test]
    fn oversized_dialog_input_is_capped_before_registry_retention() {
        let oversized = "x".repeat(4 * 1024 * 1024 + 1);
        let dialog = PendingDialog::new(
            "d-oversized",
            "alert",
            oversized,
            "",
            "https://example.test/",
            "target-1",
        );
        assert!(dialog.message.len() <= MAX_DIALOG_TEXT_BYTES);
        let raw = dialog.original_text.as_ref().unwrap();
        assert_eq!(raw.message.len(), MAX_RAW_DIALOG_INPUT_BYTES);

        let registry = DialogRegistry::new();
        registry.enqueue("session-1", dialog).unwrap();
        let retained = registry.pending_dialogs("session-1");
        assert_eq!(retained.len(), 1);
        let dialog = retained.first().unwrap();
        assert!(dialog.message.len() <= MAX_DIALOG_TEXT_BYTES);
        let raw = dialog.original_text.as_ref().unwrap();
        assert_eq!(raw.message.len(), MAX_RAW_DIALOG_INPUT_BYTES);
        assert!(raw.default_prompt.len() <= MAX_RAW_DIALOG_INPUT_BYTES);
        assert!(raw.url.len() <= MAX_RAW_DIALOG_INPUT_BYTES);
    }

    #[test]
    fn dialog_type_is_restricted_to_the_cdp_enum() {
        let mut queue = DialogQueue::new();
        let invalid = dialog("d-bad", &"x".repeat(MAX_DIALOG_TEXT_BYTES + 1), "bad type");
        assert!(matches!(
            queue.push(invalid),
            Err(HermesError::Validation(_))
        ));
        assert!(queue.is_empty());
    }

    #[test]
    fn registry_session_cap_refuses_only_new_sessions_and_frees_slots_on_clear() {
        let registry = DialogRegistry::new();
        for index in 0..MAX_DIALOG_REGISTRY_SESSIONS {
            registry
                .enqueue(
                    &format!("session-{index}"),
                    dialog("d-1", "alert", "Queued"),
                )
                .unwrap();
        }

        // A brand-new session is refused once the registry is at capacity.
        let error = registry
            .enqueue("session-overflow", dialog("d-1", "alert", "Queued"))
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("dialog registry session limit is full"),
            "{error}"
        );

        // Existing sessions keep accepting dialogs: the cap bounds distinct
        // sessions, never the queue of a session already tracked.
        registry
            .enqueue("session-0", dialog("d-2", "confirm", "Second"))
            .unwrap();
        assert_eq!(registry.len("session-0"), 2);
        assert_eq!(registry.len("session-1"), 1);

        // Clearing one session frees exactly one slot for a new session.
        registry.clear("session-0");
        registry
            .enqueue("session-overflow", dialog("d-1", "alert", "Queued"))
            .unwrap();
        assert_eq!(registry.len("session-overflow"), 1);
        assert_eq!(registry.len("session-1"), 1);
    }
}
