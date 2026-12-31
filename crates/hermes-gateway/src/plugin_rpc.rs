//! Foreground plugin request RPC routing and abandoned-window semantics.
//!
//! Ports upstream `gateway/session_plugin_rpc.py`: one plugin request goes to
//! the fronted agent session's viewers, and an error carrying
//! [`ABANDONED_CODE`] means a window took the request and gave it up, so it is
//! unanswered and never passed on to another window.

#![forbid(unsafe_code)]

use serde_json::{Value, json};

/// The window took the request, then moved to another agent before finishing.
///
/// Mirror of the desktop client's `JSON_RPC_REQUEST_ABANDONED`.
pub const ABANDONED_CODE: i64 = 4409;

/// Error code a window answers when no window of its connection shows the
/// request's session.
pub const SESSION_NOT_SHOWN_CODE: i64 = 4404;

/// JSON-RPC method-not-found code (a client with no handler for the request).
pub const METHOD_NOT_FOUND_CODE: i64 = -32601;

/// Error frame a viewer returned for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRequestError {
    /// JSON-RPC error code.
    pub code: i64,
    /// Optional viewer-provided error message.
    pub message: Option<String>,
}

impl PluginRequestError {
    /// Construct a viewer error frame.
    #[must_use]
    pub fn new(code: i64, message: Option<String>) -> Self {
        Self { code, message }
    }
}

/// Outcome of one viewer's reply to a plugin request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginReplyDisposition {
    /// The viewer answered with a `PluginRequestResult` dict.
    Answered(Value),
    /// No window showed the session or method was unsupported: next window
    /// may take it.
    Declined,
    /// A window took the request and abandoned it: unanswered, never passed on.
    Abandoned,
    /// A window refused the request for a non-decline reason.
    Refused(Value),
}

/// Classify one viewer's raw result/error pair.
#[must_use]
pub fn classify_plugin_reply(
    result: Option<Value>,
    error: Option<&PluginRequestError>,
) -> PluginReplyDisposition {
    if let Some(result) = result {
        return PluginReplyDisposition::Answered(result);
    }
    let Some(error) = error else {
        return PluginReplyDisposition::Declined;
    };
    if error.code == ABANDONED_CODE {
        return PluginReplyDisposition::Abandoned;
    }
    if matches!(error.code, SESSION_NOT_SHOWN_CODE | METHOD_NOT_FOUND_CODE) {
        return PluginReplyDisposition::Declined;
    }
    let message = error
        .message
        .as_deref()
        .map(str::trim)
        .filter(|message| !message.is_empty())
        .unwrap_or("the window refused the request");
    PluginReplyDisposition::Refused(json!({ "ok": false, "error": message }))
}

/// Feed viewer replies to one plugin request in order.
///
/// The first answer or refusal returns immediately. An abandoned reply stops
/// the loop with `None`; the iterator is dropped before any later window can
/// see the request. Declines continue to the next window, and running out of
/// viewers answers `None`.
pub fn ask_session_client<I>(replies: I) -> Option<Value>
where
    I: IntoIterator<Item = PluginReplyDisposition>,
{
    for reply in replies {
        match reply {
            PluginReplyDisposition::Answered(value) => return Some(value),
            PluginReplyDisposition::Abandoned => return None,
            PluginReplyDisposition::Refused(refusal) => return Some(refusal),
            PluginReplyDisposition::Declined => {}
        }
    }
    None
}

/// Parse one JSON-RPC error object into a [`PluginRequestError`].
#[must_use]
pub fn plugin_request_error_from_value(value: &Value) -> Option<PluginRequestError> {
    let object = value.as_object()?;
    let code = object.get("code").and_then(Value::as_i64)?;
    let message = object
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_owned);
    Some(PluginRequestError { code, message })
}

/// Whether a viewer error code marks an abandoned request.
#[must_use]
pub const fn is_abandoned_code(code: i64) -> bool {
    code == ABANDONED_CODE
}

/// Route a plugin RPC call to the fronted agent session when one exists.
///
/// The fronted agent session is the one the desktop is showing; a request
/// naming another session still belongs to it while it is in the foreground.
/// Without a fronted session the requested session is kept verbatim.
#[must_use]
pub fn target_session_for_plugin_rpc(
    fronted_session: Option<&str>,
    requested_session: &str,
) -> String {
    fronted_session
        .map(str::trim)
        .filter(|session| !session.is_empty())
        .unwrap_or(requested_session)
        .to_owned()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn a_non_decline_error_is_a_refusal_and_declines_continue() {
        let error = PluginRequestError::new(4100, Some("not allowed".to_owned()));
        assert_eq!(
            classify_plugin_reply(None, Some(&error)),
            PluginReplyDisposition::Refused(json!({
                "ok": false,
                "error": "not allowed"
            }))
        );
        let empty = PluginRequestError::new(4101, Some("  ".to_owned()));
        assert_eq!(
            classify_plugin_reply(None, Some(&empty)),
            PluginReplyDisposition::Refused(json!({
                "ok": false,
                "error": "the window refused the request"
            }))
        );
        for decline_code in [SESSION_NOT_SHOWN_CODE, METHOD_NOT_FOUND_CODE] {
            assert_eq!(
                classify_plugin_reply(None, Some(&PluginRequestError::new(decline_code, None))),
                PluginReplyDisposition::Declined
            );
        }
        assert_eq!(
            classify_plugin_reply(None, None),
            PluginReplyDisposition::Declined
        );
        assert_eq!(
            classify_plugin_reply(Some(json!({"ok": true})), None),
            PluginReplyDisposition::Answered(json!({"ok": true}))
        );
    }

    #[test]
    fn an_abandoned_window_is_unanswered_and_never_passed_on() {
        let mut seen = 0_usize;
        let replies = (0..2).map(|index| {
            seen = seen.saturating_add(1);
            if index == 0 {
                PluginReplyDisposition::Abandoned
            } else {
                PluginReplyDisposition::Answered(json!({"ok": true, "late": true}))
            }
        });
        assert_eq!(ask_session_client(replies), None);
        assert_eq!(seen, 1, "the next window must never receive the request");

        let error =
            PluginRequestError::new(ABANDONED_CODE, Some("moved to another agent".to_owned()));
        assert_eq!(
            classify_plugin_reply(None, Some(&error)),
            PluginReplyDisposition::Abandoned
        );
        assert!(is_abandoned_code(ABANDONED_CODE));
    }

    #[test]
    fn declined_windows_fall_through_to_the_answering_window_or_none() {
        let answered = ask_session_client([
            PluginReplyDisposition::Declined,
            PluginReplyDisposition::Refused(json!({"ok": false, "error": "no"})),
            PluginReplyDisposition::Answered(json!({"ok": true})),
        ]);
        assert_eq!(answered, Some(json!({"ok": false, "error": "no"})));
        assert_eq!(
            ask_session_client([
                PluginReplyDisposition::Declined,
                PluginReplyDisposition::Declined,
            ]),
            None
        );
        assert_eq!(
            ask_session_client([PluginReplyDisposition::Answered(json!({"ok": true}))]),
            Some(json!({"ok": true}))
        );
    }

    #[test]
    fn plugin_requests_route_to_the_fronted_agent_session() {
        assert_eq!(
            target_session_for_plugin_rpc(Some("fronted-1"), "requested-2"),
            "fronted-1"
        );
        assert_eq!(
            target_session_for_plugin_rpc(Some("  "), "requested-2"),
            "requested-2"
        );
        assert_eq!(
            target_session_for_plugin_rpc(None, "requested-2"),
            "requested-2"
        );
        let parsed = plugin_request_error_from_value(&json!({
            "code": ABANDONED_CODE,
            "message": "moved"
        }))
        .unwrap();
        assert_eq!(parsed.code, ABANDONED_CODE);
        assert_eq!(parsed.message.as_deref(), Some("moved"));
        assert!(plugin_request_error_from_value(&json!({"message": "no code"})).is_none());
    }
}
