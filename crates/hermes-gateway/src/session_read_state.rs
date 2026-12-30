//! Shared session read state and read-side transcript projections.
//!
//! Live, API, and RPC session rows use one watermark rule. Maintenance
//! heartbeats may change ordering timestamps but cannot make a read chat
//! unread. Image turns display their original typed input, and cron reports
//! remain internal notifications rather than the Bot Chat owner's words.
#![forbid(unsafe_code)]
use serde_json::{Value, json};
/// Durable read-related fields available on any session-listing backend.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionReadRow {
    /// Read watermark; `None` means never tracked and therefore read.
    pub last_read_at: Option<f64>,
    /// Timestamp of the newest real message, not maintenance activity.
    pub last_message_at: f64,
    /// Activity timestamp used only for MRU ordering, never read state.
    pub last_active_at: Option<f64>,
    /// Optional SQL-computed flag carried through projection unchanged.
    pub precomputed_unread: Option<bool>,
}
/// The uniform fields exposed by live, API, and RPC session rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionReadState {
    /// Whether a new message postdates the durable read watermark.
    pub unread: bool,
    /// Durable read watermark, preserved without projection changes.
    pub last_read_at: Option<f64>,
}
/// Compute read state without consulting the activity/heartbeat timestamp.
#[must_use]
pub fn compute_read_state(row: &SessionReadRow) -> SessionReadState {
    let unread = row.last_read_at.is_some_and(|last_read| {
        if last_read == 0.0 {
            true
        } else {
            row.precomputed_unread
                .unwrap_or(row.last_message_at > last_read)
        }
    });
    SessionReadState {
        unread,
        last_read_at: row.last_read_at,
    }
}

/// A Bot Chat roster row's read state, computed from the tip's shared listing
/// unread rule.
///
/// The listing's rule is shared by every client of the profile: a newer
/// dialogue message, not a heartbeat, makes a read chat unread.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BotChatRosterReadState {
    /// Whether a newer dialogue message postdates the durable read watermark.
    pub unread: bool,
    /// The durable read watermark, preserved without projection changes.
    pub last_read_at: Option<f64>,
}

/// Compute a Bot Chat roster row's read state from the tip's shared listing
/// unread rule.
#[must_use]
pub fn compute_bot_chat_roster_read_state(row: &SessionReadRow) -> BotChatRosterReadState {
    let state = compute_read_state(row);
    BotChatRosterReadState {
        unread: state.unread,
        last_read_at: state.last_read_at,
    }
}
const TYPED_ASK_KEY: &str = "typed_ask";
const CRON_PREFIX: &str = "[Cronjob \"";
const CRON_HEADER_END: &str = "\" output -- scheduled job, not the user. Review it, act on anything that needs action, and summarize for the chat.]\n\n";
fn is_image_part(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("image" | "image_url" | "input_image")
    )
}
fn image_marker(part: &Value) -> Option<String> {
    if !is_image_part(part) {
        return None;
    }
    let detail = part.get("detail").and_then(Value::as_str);
    Some(match detail {
        Some("low" | "high" | "auto") => format!("[screenshot detail={}]", detail?),
        _ => "[screenshot]".to_owned(),
    })
}
fn is_image_marker_line(line: &str) -> bool {
    line == "[screenshot]"
        || ["low", "high", "auto"]
            .iter()
            .any(|detail| line == format!("[screenshot detail={detail}]"))
}
fn flatten_parts(parts: &[Value]) -> String {
    parts
        .iter()
        .filter_map(|part| {
            if part.get("type").and_then(Value::as_str) == Some("text") {
                part.get("text").and_then(Value::as_str).map(str::to_owned)
            } else {
                image_marker(part)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}
fn lines_through_ask(text: &str, ask: &str) -> Option<String> {
    let lines: Vec<_> = text.split('\n').collect();
    let wanted: Vec<_> = if ask.is_empty() {
        Vec::new()
    } else {
        ask.split('\n').collect()
    };
    let mut end = 0_usize;
    for wanted_line in wanted {
        while lines.get(end).is_some_and(|line| *line != wanted_line) {
            if !is_image_marker_line(lines.get(end)?) {
                return None;
            }
            end += 1;
        }
        lines.get(end)?;
        end += 1;
    }
    while lines
        .get(end)
        .is_some_and(|line| is_image_marker_line(line))
    {
        end += 1;
    }
    Some(lines.get(..end)?.join("\n"))
}
fn parts_through_ask(parts: &[Value], ask: &str) -> Option<Vec<Value>> {
    for end in 0..=parts.len() {
        if flatten_parts(parts.get(..end)?) == ask {
            let mut end = end;
            while parts.get(end).is_some_and(is_image_part) {
                end += 1;
            }
            return Some(parts.get(..end)?.to_vec());
        }
    }
    None
}
/// Project a stamped image turn as the user sent it, retaining original image
/// parts while dropping memory, plugin, and gateway context appended later.
#[must_use]
pub fn typed_image_turn_view(message: &Value) -> Option<Value> {
    if message.get("role").and_then(Value::as_str) != Some("user") {
        return None;
    }
    let ask = message
        .get("display_metadata")?
        .get(TYPED_ASK_KEY)?
        .as_str()?;
    let content = message.get("content")?;
    let shown = match content {
        Value::String(text) => lines_through_ask(text, ask).map(Value::String),
        Value::Array(parts) => parts_through_ask(parts, ask).map(Value::Array),
        _ => None,
    };
    let mut projected = message.clone();
    projected.as_object_mut()?.insert(
        "content".to_owned(),
        shown.unwrap_or_else(|| Value::String(ask.to_owned())),
    );
    Some(projected)
}
/// Wrap cron output with the model-facing declaration that it is not user input.
#[must_use]
pub fn wrap_cron_brief(job_name: &str, content: &str) -> String {
    format!("{CRON_PREFIX}{job_name}{CRON_HEADER_END}{content}")
}
fn cron_parts(message: &Value) -> Option<(String, String, Option<String>)> {
    let role = message.get("role").and_then(Value::as_str);
    let kind = message.get("display_kind").and_then(Value::as_str);
    let content = message.get("content").and_then(Value::as_str);
    if role != Some("user") || kind != Some("internal_notification") {
        return None;
    }
    let (name, body) = content?
        .strip_prefix(CRON_PREFIX)?
        .split_once(CRON_HEADER_END)?;
    if body.trim().is_empty() {
        return None;
    }
    let presentation = message
        .get("display_metadata")
        .and_then(|metadata| metadata.get("presentation"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    Some((
        format!("Cronjob \"{name}\" output"),
        body.to_owned(),
        presentation,
    ))
}
/// Project a declared cron report as an internal notification with a title.
/// Undeclared reports retain their prior rendering for compatibility.
#[must_use]
pub fn cron_notice_view(message: &Value) -> Option<Value> {
    let (title, report, presentation) = cron_parts(message)?;
    if presentation.as_deref() != Some("notice") {
        return None;
    }
    let mut projected = message.clone();
    let object = projected.as_object_mut()?;
    object.insert("content".to_owned(), Value::String(report));
    let metadata = object
        .get_mut("display_metadata")
        .and_then(Value::as_object_mut)?;
    metadata.insert("display_text".to_owned(), Value::String(title));
    Some(projected)
}
/// Project a cron report as assistant-authored for API clients, except when a
/// producer explicitly declares that the row is an actual user presentation.
#[must_use]
pub fn cron_reply_view(message: &Value) -> Value {
    let Some((_, report, presentation)) = cron_parts(message) else {
        return message.clone();
    };
    if presentation.as_deref() == Some("user") {
        return message.clone();
    }
    let mut projected = message.clone();
    if let Some(object) = projected.as_object_mut() {
        object.insert("role".to_owned(), json!("assistant"));
        object.insert("content".to_owned(), Value::String(report));
    }
    projected
}
pub use crate::ws_rpc::{is_replay_session_gone_reason, validate_kanban_gc_scratch_path};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    #[test]
    fn heartbeats_never_make_a_read_chat_unread() {
        let row = SessionReadRow {
            last_read_at: Some(100.0),
            last_message_at: 90.0,
            last_active_at: Some(1_000.0),
            precomputed_unread: None,
        };
        assert!(!compute_read_state(&row).unread);
        assert!(!compute_read_state(&SessionReadRow::default()).unread);
        assert!(
            compute_read_state(&SessionReadRow {
                last_read_at: Some(0.0),
                ..row.clone()
            })
            .unread
        );
        assert!(
            compute_read_state(&SessionReadRow {
                last_message_at: 101.0,
                ..row
            })
            .unread
        );
    }

    #[test]
    fn bot_chat_roster_read_state_uses_the_shared_listing_rule() {
        let row = SessionReadRow {
            last_read_at: Some(100.0),
            last_message_at: 90.0,
            last_active_at: Some(1_000.0),
            precomputed_unread: None,
        };
        let state = compute_bot_chat_roster_read_state(&row);
        assert_eq!(
            state,
            BotChatRosterReadState {
                unread: false,
                last_read_at: Some(100.0),
            }
        );
        let unread = compute_bot_chat_roster_read_state(&SessionReadRow {
            last_message_at: 101.0,
            ..row
        });
        assert!(unread.unread);
        assert_eq!(unread.last_read_at, Some(100.0));
        let never_read = compute_bot_chat_roster_read_state(&SessionReadRow::default());
        assert_eq!(
            never_read,
            BotChatRosterReadState {
                unread: false,
                last_read_at: None,
            }
        );
    }
    #[test]
    fn image_turn_keeps_typed_text_and_images_not_injected_context() {
        let message = json!({
            "role": "user",
            "content": "look at this",
            "display_metadata": {"typed_ask": "look at this"}
        });
        assert_eq!(
            typed_image_turn_view(&message).unwrap()["content"],
            "look at this"
        );
        let parts = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "look at this"},
                {"type": "image", "media_type": "image/png", "data": "abc"},
                {"type": "text", "text": "INJECTED MEMORY"}
            ],
            "display_metadata": {"typed_ask": "look at this\n[screenshot]"}
        });
        let shown = typed_image_turn_view(&parts).unwrap();
        assert_eq!(shown["content"].as_array().unwrap().len(), 2);
        assert!(!shown.to_string().contains("INJECTED"));
    }
    #[test]
    fn cron_report_is_notice_in_bot_chat_and_assistant_in_api() {
        let wrapped = wrap_cron_brief("nightly", "All green");
        let message = json!({
            "role": "user",
            "display_kind": "internal_notification",
            "display_metadata": {"presentation": "notice"},
            "content": wrapped
        });
        let notice = cron_notice_view(&message).unwrap();
        assert_eq!(notice["role"], "user");
        assert_eq!(notice["content"], "All green");
        assert_eq!(
            notice["display_metadata"]["display_text"],
            "Cronjob \"nightly\" output"
        );
        assert_eq!(notice["display_metadata"]["presentation"], "notice");
        assert_eq!(cron_reply_view(&message)["role"], "assistant");
        assert_eq!(cron_reply_view(&message)["content"], "All green");
    }
}
