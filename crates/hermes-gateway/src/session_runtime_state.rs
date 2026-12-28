//! Pure and durable session-runtime state fixes shared by gateway surfaces.
//!
//! This module deliberately owns no second turn state machine. It closes only
//! an open failed-to-start transcript tail, applies route-adoption decisions to
//! explicit evidence, and treats live execution ownership as the sole source of
//! `is_running` rather than inferring it from timestamps.

#![forbid(unsafe_code)]

use hermes_agent::error_surface::{
    AuthErrorInput, build_auth_error_surface, build_error_surface_from_result,
};
use hermes_agent::turn_policy::FAILED_TURN_DISPLAY_KIND;
use hermes_core::{HermesResult, Message, Role, SecretScope, SessionId};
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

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
}
