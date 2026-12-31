//! Pure and durable session-runtime state fixes shared by gateway surfaces.
//!
//! This module deliberately owns no second turn state machine. It closes only
//! an open failed-to-start transcript tail, applies route-adoption decisions to
//! explicit evidence, and treats live execution ownership as the sole source of
//! `is_running` rather than inferring it from timestamps.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

use hermes_agent::error_surface::{
    AuthErrorInput, build_auth_error_surface, build_error_surface_from_result,
};
use hermes_agent::turn_policy::FAILED_TURN_DISPLAY_KIND;
use hermes_core::{ApprovalMode, HermesResult, Message, Role, SecretScope, SessionId};
use hermes_security::Redactor;
use hermes_storage::StateStore;
use serde_json::{Map, Value, json};

/// Maximum characters retained in one persisted failed-start error.
pub const MAX_FAILED_START_ERROR_CHARS: usize = 2_000;

/// Generic failed-turn notice used when no agent was built to choose one.
pub const FAILED_TO_START_NOTICE: &str =
    "Your request was not processed because the turn could not start.";

/// Build the assistant row that redraws a failed-to-start error after reload.
///
/// The human-readable error and structured error surface live in
/// `display_metadata`, not in model-bound message content. Every error string is
/// redacted forcefully with the supplied profile scope and bounded at
/// [`MAX_FAILED_START_ERROR_CHARS`]. A missing provider produces a
/// `provider_missing` surface suitable for a setup action rather than looking
/// like a rejected credential.
#[must_use]
pub fn failed_to_start_message(
    error: &str,
    provider: &str,
    model: &str,
    secrets: Option<&SecretScope>,
) -> Message {
    let error = Redactor::redact_text(error, secrets);
    let error = error
        .chars()
        .take(MAX_FAILED_START_ERROR_CHARS)
        .collect::<String>();
    let provider_missing = provider_missing(error.as_str(), provider);
    let provider = Redactor::redact_text(provider, secrets);
    let model = Redactor::redact_text(model, secrets);
    let result = json!({
        "error": error,
        "failure_reason": if provider_missing { "auth" } else { "" },
        "provider": &provider,
        "model": &model,
    });
    let mut surface = if provider_missing {
        build_auth_error_surface(
            &AuthErrorInput {
                code: "no_provider_configured".to_owned(),
                message: error.clone(),
                ..AuthErrorInput::default()
            },
            &provider,
            &model,
            None,
        )
    } else {
        build_error_surface_from_result(&result, &provider, &model).unwrap_or_else(
            || json!({"layer": "gateway", "code": "start_failed", "retryable": false}),
        )
    };
    if provider_missing && let Some(fields) = surface.as_object_mut() {
        fields.insert("provider_missing".to_owned(), Value::Bool(true));
    }
    let mut metadata = Map::new();
    metadata.insert("error".to_owned(), Value::String(error));
    metadata.insert("error_surface".to_owned(), surface);
    let mut message = Message::assistant(FAILED_TO_START_NOTICE, None, Vec::new());
    message.display_kind = Some(FAILED_TURN_DISPLAY_KIND.to_owned());
    message.display_metadata = Some(metadata);
    message
}

/// Persist a failed-to-start error card only when the durable turn tail is open.
///
/// A user or tool tail is closed once with a display-only assistant boundary;
/// an assistant tail means the core failed-turn closer already settled it and is
/// left completely unchanged. The original turn error is returned to the caller
/// independently of this best-effort persistence hook. Returns `false` without
/// writing when no session exists or its last row is already closed.
///
/// # Errors
///
/// Returns transcript read or append errors from `store` unchanged.
pub fn persist_failed_to_start_turn(
    store: &StateStore,
    session_id: &SessionId,
    error: &str,
    provider: &str,
    model: &str,
    secrets: Option<&SecretScope>,
) -> HermesResult<bool> {
    if store.get_session(session_id)?.is_none() {
        return Ok(false);
    }
    let messages = store.load_messages(session_id)?;
    let open = messages.last().is_some_and(|message| {
        matches!(message.role, Role::User | Role::Tool)
            && message.display_kind.as_deref() != Some(FAILED_TURN_DISPLAY_KIND)
    });
    if !open {
        return Ok(false);
    }
    store.append_message(
        session_id,
        &failed_to_start_message(error, provider, model, secrets),
    )?;
    Ok(true)
}

/// Whether an unconfigured session should adopt the profile's configured route.
///
/// An empty model keeps a named provider once there is positive served evidence
/// (a stored system prompt or at least one recorded provider call). This is the
/// unnamed-endpoint case: changing the profile default must not move the chat's
/// history to another provider. With no served provider and no model, the chat
/// awaits its one-time configured-route pickup so provider setup can redirect it.
#[must_use]
pub fn should_adopt_configured_route(
    provider: &str,
    model: &str,
    has_stored_prompt: bool,
    api_call_count: u64,
) -> bool {
    if !model.trim().is_empty() {
        return false;
    }
    let provider = provider.trim();
    let has_provider = !provider.is_empty() && !provider.eq_ignore_ascii_case("auto");
    !has_provider || !(has_stored_prompt || api_call_count > 0)
}

fn provider_missing(error: &str, provider: &str) -> bool {
    if !provider.trim().is_empty() && !provider.trim().eq_ignore_ascii_case("auto") {
        return false;
    }
    let lower = error.to_ascii_lowercase();
    lower.contains("no provider configured")
        || lower.contains("no provider is configured")
        || lower.contains("provider is not configured")
        || lower.contains("provider not configured")
        || lower.contains("no_provider_configured")
        || lower.contains("connect a provider")
}

/// Merge `is_running` into a single-session delta without consulting timestamps.
///
/// An explicit backend value always wins, including `false` at turn end.
/// Without a backend value, a row already known to have ended clears stale
/// `true`; every other omission retains the cached value. No recency window or
/// stored turn-start value is used to invent liveness.
#[must_use]
pub fn running_after_delta(
    reported: Option<bool>,
    cached: Option<bool>,
    ended: bool,
) -> Option<bool> {
    match reported {
        Some(running) => Some(running),
        None if ended && cached == Some(true) => Some(false),
        None => cached,
    }
}

/// Stamp one stored session JSON row with actual live execution ownership.
///
/// On failure to interpret the value as an object the original value is
/// returned unchanged. `live_is_running` must come from an active turn lease or
/// coordinator, never from `turn_started_at` or last activity.
#[must_use]
pub fn session_row_with_live_running(session: &Value, live_is_running: bool) -> Value {
    let mut session = session.clone();
    if let Some(fields) = session.as_object_mut() {
        fields.insert("is_running".to_owned(), Value::Bool(live_is_running));
    }
    session
}

/// One live clarify wait tracked for `clarify.activity`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ClarifyWait {
    timeout_seconds: Option<f64>,
    deadline_at: Option<f64>,
}

/// Live clarify waits keyed by their session and request id.
///
/// A card someone is filling in restarts its question's timeout, so a batch
/// (`srq-` id) or a single question (its prompt id) is not skipped under their
/// hands. A wait without a timeout has nothing to extend and renews as
/// expired.
#[derive(Debug, Default)]
pub struct ClarifyActivityRegistry {
    waits: Mutex<BTreeMap<(String, String), ClarifyWait>>,
}

impl ClarifyActivityRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_waits(&self) -> std::sync::MutexGuard<'_, BTreeMap<(String, String), ClarifyWait>> {
        match self.waits.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Record one open clarify wait.
    ///
    /// `timeout_seconds` is the whole timeout the wait was opened with; `None`
    /// records a wait that cannot be extended. Returns `false` for an empty id,
    /// a non-finite clock, or a timeout that is not positive.
    pub fn open(
        &self,
        session_id: &str,
        request_id: &str,
        timeout_seconds: Option<f64>,
        now: f64,
    ) -> bool {
        if session_id.trim().is_empty() || request_id.trim().is_empty() || !now.is_finite() {
            return false;
        }
        if timeout_seconds.is_some_and(|timeout| !timeout.is_finite() || timeout <= 0.0) {
            return false;
        }
        let deadline_at = timeout_seconds.map(|timeout| now + timeout);
        self.lock_waits().insert(
            (session_id.to_owned(), request_id.to_owned()),
            ClarifyWait {
                timeout_seconds,
                deadline_at,
            },
        );
        true
    }

    /// Restart an open clarify wait's whole timeout from `now`.
    ///
    /// Returns `false` when no wait is open, when it was settled, or when it
    /// has no timeout to extend.
    pub fn renew(&self, session_id: &str, request_id: &str, now: f64) -> bool {
        if !now.is_finite() {
            return false;
        }
        let mut waits = self.lock_waits();
        let Some(wait) = waits.get_mut(&(session_id.to_owned(), request_id.to_owned())) else {
            return false;
        };
        let Some(timeout) = wait.timeout_seconds else {
            return false;
        };
        wait.deadline_at = Some(now + timeout);
        true
    }

    /// Remove a settled clarify wait; `false` when nothing was open.
    pub fn settle(&self, session_id: &str, request_id: &str) -> bool {
        self.lock_waits()
            .remove(&(session_id.to_owned(), request_id.to_owned()))
            .is_some()
    }

    /// The current deadline of one wait, or `None` when it has no timeout.
    #[must_use]
    pub fn deadline(&self, session_id: &str, request_id: &str) -> Option<f64> {
        self.lock_waits()
            .get(&(session_id.to_owned(), request_id.to_owned()))
            .and_then(|wait| wait.deadline_at)
    }
}

/// Whether a profile install manages approval-mode writes.
///
/// A package-managed install pins the mode with its `.managed` marker, so a
/// client must show the mode as read-only rather than offering a write that
/// the store would refuse.
#[must_use]
pub fn approval_mode_managed(home: Option<&Path>) -> bool {
    home.is_some_and(
        |home| match std::fs::symlink_metadata(home.join(".managed")) {
            Ok(_) => true,
            Err(error) => error.kind() != std::io::ErrorKind::NotFound,
        },
    )
}

/// The config word a stored approval mode reports.
#[must_use]
pub fn approval_mode_value(mode: ApprovalMode) -> &'static str {
    match mode {
        ApprovalMode::Ask => "ask",
        ApprovalMode::Safe => "manual",
        ApprovalMode::Smart => "smart",
        ApprovalMode::Yolo => "off",
    }
}

/// Approval-mode words a client may write.
pub const APPROVAL_MODE_WORDS: &[&str] = &["manual", "smart", "off"];

/// Why an approval-mode write was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalModeWriteRefusal {
    /// The requested value is not an approval mode.
    InvalidParams,
    /// An administrator pin or a package-managed install refuses the write.
    Managed,
    /// The store could not be written.
    StorageUnavailable,
}

impl ApprovalModeWriteRefusal {
    /// The wire reason a refusal reports.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::InvalidParams => "invalid_params",
            Self::Managed => "permission_denied",
            Self::StorageUnavailable => "storage_unavailable",
        }
    }
}

/// The refusal to report when an approval-mode write failed.
///
/// An unknown word is a parameter error first, even on a managed install.
/// A valid word on a managed install names the pinned field, and every other
/// failed write is a storage error.
#[must_use]
pub fn approval_mode_write_refusal(requested: &str, managed: bool) -> ApprovalModeWriteRefusal {
    let word = requested.trim().to_ascii_lowercase();
    if !APPROVAL_MODE_WORDS.contains(&word.as_str()) {
        return ApprovalModeWriteRefusal::InvalidParams;
    }
    if managed {
        return ApprovalModeWriteRefusal::Managed;
    }
    ApprovalModeWriteRefusal::StorageUnavailable
}

/// Build the `config.get` payload for `approvals.mode` / `approval_mode`.
///
/// `managed` rides the payload only when a write here would be refused, so
/// clients that do not know the field read the mode exactly as before.
#[must_use]
pub fn approval_mode_config_payload(mode: &str, managed: bool) -> Value {
    let mut payload = Map::new();
    payload.insert("value".to_owned(), Value::String(mode.to_owned()));
    if managed {
        payload.insert("managed".to_owned(), Value::Bool(true));
    }
    Value::Object(payload)
}

/// Whether a chat's next turn bypasses approvals.
///
/// A chat's `/yolo` override wins in both directions; without one the chat
/// inherits the launch policy. The override is an in-memory per-chat value of
/// the live gateway process: it is never persisted, so a restart returns the
/// chat to the launch policy.
#[must_use]
pub fn effective_session_yolo(stored: Option<bool>, launch: bool) -> bool {
    stored.unwrap_or(launch)
}

/// The value a `/yolo` toggle writes: an explicit request wins, otherwise the
/// current state flips.
#[must_use]
pub fn next_session_yolo(current: bool, requested: Option<bool>) -> bool {
    requested.unwrap_or(!current)
}

/// The windows showing one chat's route, for an approval-mode repaint.
#[must_use]
pub fn sessions_to_repaint<'a>(sessions: &[(&'a str, &'a str)], route: &str) -> Vec<&'a str> {
    sessions
        .iter()
        .filter(|entry| entry.1 == route)
        .map(|entry| entry.0)
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn missing_provider_is_a_setup_surface_not_refused_credentials() {
        let message = failed_to_start_message(
            "No provider configured. Connect a provider to continue.",
            "",
            "",
            None,
        );
        let metadata = message.display_metadata.as_ref().unwrap();
        assert_eq!(metadata["error_surface"]["provider_missing"], true);
        assert_eq!(metadata["error_surface"]["layer"], "auth");
        assert!(!message.content.contains("No provider configured"));
    }

    #[test]
    fn served_unnamed_endpoint_is_not_moved_to_a_new_default() {
        assert!(!should_adopt_configured_route("custom", "", true, 0));
        assert!(!should_adopt_configured_route("custom", "", false, 1));
        assert!(should_adopt_configured_route("custom", "", false, 0));
        assert!(should_adopt_configured_route("auto", "", false, 0));
        assert!(!should_adopt_configured_route("openai", "gpt-5", false, 0));
    }

    #[test]
    fn delta_carries_live_truth_and_never_guesses_from_age() {
        assert_eq!(running_after_delta(None, Some(true), false), Some(true));
        assert_eq!(
            running_after_delta(Some(false), Some(true), false),
            Some(false)
        );
        assert_eq!(running_after_delta(None, Some(true), true), Some(false));
        assert_eq!(running_after_delta(None, None, false), None);
    }

    #[test]
    fn approval_mode_payload_reports_management_only_when_refused() {
        let writable = approval_mode_config_payload("smart", false);
        assert_eq!(writable["value"], "smart");
        assert!(writable.get("managed").is_none());
        let managed = approval_mode_config_payload("off", true);
        assert_eq!(managed["value"], "off");
        assert_eq!(managed["managed"], true);
        assert_eq!(approval_mode_value(ApprovalMode::Ask), "ask");
        assert_eq!(approval_mode_value(ApprovalMode::Safe), "manual");
        assert_eq!(approval_mode_value(ApprovalMode::Smart), "smart");
        assert_eq!(approval_mode_value(ApprovalMode::Yolo), "off");

        assert_eq!(
            approval_mode_write_refusal("bogus", true),
            ApprovalModeWriteRefusal::InvalidParams
        );
        assert_eq!(
            approval_mode_write_refusal(" manual ", true),
            ApprovalModeWriteRefusal::Managed
        );
        assert_eq!(
            approval_mode_write_refusal(" SMART ", false),
            ApprovalModeWriteRefusal::StorageUnavailable
        );
        assert_eq!(
            ApprovalModeWriteRefusal::Managed.reason(),
            "permission_denied"
        );
    }

    #[test]
    fn a_managed_install_marker_makes_approval_mode_read_only() {
        let directory = tempdir().unwrap();
        assert!(!approval_mode_managed(Some(directory.path())));
        std::fs::write(directory.path().join(".managed"), b"{}").unwrap();
        assert!(approval_mode_managed(Some(directory.path())));
        assert!(!approval_mode_managed(None));
    }

    #[test]
    fn session_yolo_prefers_the_live_override_over_the_launch_policy() {
        assert!(!effective_session_yolo(None, false));
        assert!(effective_session_yolo(None, true));
        assert!(effective_session_yolo(Some(true), false));
        assert!(!effective_session_yolo(Some(false), true));
        assert!(next_session_yolo(false, None));
        assert!(!next_session_yolo(true, None));
        assert!(next_session_yolo(false, Some(true)));
        assert!(!next_session_yolo(true, Some(false)));
    }

    #[test]
    #[allow(clippy::useless_vec)]
    fn a_yolo_repaint_names_only_the_windows_on_that_route() {
        let sessions = [
            ("first", "route-a"),
            ("second", "route-b"),
            ("third", "route-a"),
        ];
        assert_eq!(
            sessions_to_repaint(&sessions, "route-a"),
            vec!["first", "third"]
        );
        assert_eq!(
            sessions_to_repaint(&sessions, "route-c"),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn clarify_activity_restarts_only_an_open_wait_with_a_timeout() {
        let registry = ClarifyActivityRegistry::new();
        assert!(registry.open("chat", "srq-1", Some(30.0), 100.0));
        let deadline = registry.deadline("chat", "srq-1").unwrap();
        assert!((deadline - 130.0).abs() < f64::EPSILON);
        assert!(registry.renew("chat", "srq-1", 110.0));
        let renewed = registry.deadline("chat", "srq-1").unwrap();
        assert!((renewed - 140.0).abs() < f64::EPSILON);

        assert!(!registry.renew("chat", "missing", 110.0));
        assert!(!registry.renew("other", "srq-1", 110.0));

        assert!(registry.open("chat", "q0", None, 100.0));
        assert!(!registry.renew("chat", "q0", 110.0));
        assert!(registry.settle("chat", "q0"));
        assert!(!registry.settle("chat", "q0"));

        assert!(!registry.open(" ", "srq-2", Some(1.0), 0.0));
        assert!(!registry.open("chat", "srq-2", Some(0.0), 0.0));
        assert!(!registry.open("chat", "srq-2", Some(f64::INFINITY), 0.0));
        assert!(registry.settle("chat", "srq-1"));
        assert!(!registry.renew("chat", "srq-1", 120.0));
    }
}
