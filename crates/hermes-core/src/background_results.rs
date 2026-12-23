//! Shared background-result admission and quiet-exit rules.

#![forbid(unsafe_code)]

use crate::display_kinds::PRODUCER_NOTICE_DISPLAY_KINDS;
use crate::types::{Message, Role};

/// Hidden assistant row used when a producer notice needs no visible answer.
pub const MACHINERY_NO_REPLY_ROW: &str = "[SILENT]";
/// Display classification for rows omitted from chat history.
pub const HIDDEN_DISPLAY_KIND: &str = "hidden";
/// Provider-only instruction appended to a producer notice with recent context.
pub const PRODUCER_NOTICE_RECAP_GUIDANCE: &str = "\n\n[Check these results against your last answer. Continue any outstanding work and report new findings, failures or corrections. If you already verified and reported every result and nothing needs action, return an empty response without tools or a recap.]";

/// Return whether a display kind marks a producer-owned background notice.
#[must_use]
pub fn is_producer_notice_display_kind(kind: Option<&str>) -> bool {
    kind.is_some_and(|kind| PRODUCER_NOTICE_DISPLAY_KINDS.contains(&kind))
}

/// Return whether every process in a process-only completion has been consumed.
///
/// Empty, subagent, and mixed batches cannot be withdrawn deterministically.
#[must_use]
pub fn should_withdraw_read_completion<F>(
    display_kind: Option<&str>,
    process_ids: &[String],
    mut is_consumed: F,
) -> bool
where
    F: FnMut(&str) -> bool,
{
    display_kind == Some("process_complete")
        && !process_ids.is_empty()
        && process_ids.iter().all(|id| is_consumed(id))
}

/// Build provider-only recap guidance for a persisted producer notice.
#[must_use]
pub fn producer_notice_input_with_guidance(
    messages: &[Message],
    persisted_input: &str,
    display_kind: Option<&str>,
) -> Option<String> {
    let last = messages.last()?;
    if last.role != Role::Assistant
        || matches!(
            last.display_kind.as_deref(),
            Some("failed_turn" | HIDDEN_DISPLAY_KIND)
        )
        || persisted_input.is_empty()
        || !is_producer_notice_display_kind(display_kind)
    {
        return None;
    }
    Some(format!("{persisted_input}{PRODUCER_NOTICE_RECAP_GUIDANCE}"))
}

/// Return whether an assistant row is the hidden quiet-exit ledger marker.
#[must_use]
pub fn is_machinery_no_reply(message: &Message) -> bool {
    message.role == Role::Assistant
        && message.display_kind.as_deref() == Some(HIDDEN_DISPLAY_KIND)
        && message.content == MACHINERY_NO_REPLY_ROW
        && message.tool_calls.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn withdrawal_requires_every_process_and_a_process_only_kind() {
        let ids = vec!["first".to_owned(), "second".to_owned()];
        let consumed = ["first"];
        assert!(!should_withdraw_read_completion(
            Some("process_complete"),
            &ids,
            |id| consumed.contains(&id)
        ));
        assert!(should_withdraw_read_completion(
            Some("process_complete"),
            &ids,
            |_| true
        ));
        assert!(!should_withdraw_read_completion(
            Some("async_delegation_complete"),
            &ids,
            |_| true
        ));
        assert!(!should_withdraw_read_completion(
            Some("process_complete"),
            &[],
            |_| true
        ));
    }

    #[test]
    fn producer_guidance_uses_a_visible_last_answer_only() {
        let history = vec![Message::assistant("Already reported", None, Vec::new())];
        for kind in PRODUCER_NOTICE_DISPLAY_KINDS {
            let guided = producer_notice_input_with_guidance(&history, "finished", Some(kind));
            assert!(guided.is_some_and(|text| {
                text.starts_with("finished\n\n[Check these results")
                    && text.contains("return an empty response")
            }));
        }
        assert_eq!(
            producer_notice_input_with_guidance(&history, "finished", None),
            None
        );
        let hidden = vec![{
            let mut message = Message::assistant("Already reported", None, Vec::new());
            message.display_kind = Some(HIDDEN_DISPLAY_KIND.to_owned());
            message
        }];
        assert_eq!(
            producer_notice_input_with_guidance(&hidden, "finished", Some("process_complete")),
            None
        );
    }

    #[test]
    fn hidden_no_reply_requires_the_complete_marker_shape() {
        let mut message = Message::assistant(MACHINERY_NO_REPLY_ROW, None, Vec::new());
        assert!(!is_machinery_no_reply(&message));
        message.display_kind = Some(HIDDEN_DISPLAY_KIND.to_owned());
        assert!(is_machinery_no_reply(&message));
        message.content = "visible".to_owned();
        assert!(!is_machinery_no_reply(&message));
    }
}
