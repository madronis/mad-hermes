//! Pure policy helpers for turn recovery, empty replies, and tool-call admission.

#![forbid(unsafe_code)]

use hermes_core::{Message, Role, STEER_DISPLAY_KIND, ToolCall};
use hermes_providers::types::{CompletionMetadata, is_normal_stop_finish};

const RETRY_NOTICE: &str = "The Hermes turn failed safely; please retry.";
pub(crate) const VERIFY_EFFECTS_NOTICE: &str = "This turn did not complete. Some actions may already have run; verify their effects before resending.";

/// Notice written when a chat turn was lost while Hermes restarted uncleanly. The request is
/// never re-run; the chat is told so and keeps accepting messages.
pub const LOST_CHAT_TURN_NOTICE: &str = "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally.";

/// Display kind of the Hermes-authored assistant row that closes a failed turn.
pub const FAILED_TURN_DISPLAY_KIND: &str = "failed_turn";

/// Return [`FAILED_TURN_DISPLAY_KIND`] for an untyped failed-turn boundary row persisted before
/// the closers tagged it, mirroring the upstream read-side helper. The notice comparison trims
/// surrounding whitespace but is otherwise exact, so a real reply quoting a notice stays a reply.
#[must_use]
pub fn untyped_failed_turn_display_kind(role: Role, content: &str) -> Option<&'static str> {
    (role == Role::Assistant
        && matches!(
            content.trim(),
            RETRY_NOTICE | VERIFY_EFFECTS_NOTICE | LOST_CHAT_TURN_NOTICE
        ))
    .then_some(FAILED_TURN_DISPLAY_KIND)
}

/// Whether provider metadata carries a value that makes an otherwise empty reply meaningful.
#[must_use]
pub fn has_meaningful_provider_data(provider_data: Option<&serde_json::Value>) -> bool {
    fn meaningful(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Null => false,
            serde_json::Value::String(text) => !text.trim().is_empty(),
            serde_json::Value::Array(items) => !items.is_empty(),
            serde_json::Value::Object(fields) => !fields.is_empty(),
            serde_json::Value::Bool(_) | serde_json::Value::Number(_) => true,
        }
    }

    match provider_data {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Object(fields)) => fields.values().any(meaningful),
        Some(value) => meaningful(value),
    }
}

/// Whether a normally stopped assistant reply (OpenAI `stop` or Anthropic
/// `end_turn`) has no content worth accepting or anchoring.
#[must_use]
pub fn is_blank_stop(
    message: &Message,
    finish_reason: &str,
    provider_data: Option<&serde_json::Value>,
) -> bool {
    message.role == Role::Assistant
        && is_normal_stop_finish(finish_reason)
        && message.content.trim().is_empty()
        && message.images.is_empty()
        && message.videos.is_empty()
        && message.tool_calls.is_empty()
        && message
            .reasoning
            .as_deref()
            .is_none_or(|reasoning| reasoning.trim().is_empty())
        && !has_meaningful_provider_data(provider_data)
}

/// Whether a clean stop is only vetoed reasoning and must take the empty ladder.
///
/// Signed thinking and Google-marked thoughts are never promoted into the
/// answer, so a reply containing only that reasoning is as blank as an empty
/// reply. Tool-call replies remain actionable even when their accompanying
/// thought is vetoed.
#[must_use]
pub fn is_vetoed_reasoning_stop(
    message: &Message,
    finish_reason: &str,
    metadata: CompletionMetadata,
) -> bool {
    message.role == Role::Assistant
        && is_normal_stop_finish(finish_reason)
        && message.content.trim().is_empty()
        && message.images.is_empty()
        && message.videos.is_empty()
        && message.tool_calls.is_empty()
        && metadata.reasoning_promotion_veto()
}

/// How a response with malformed tool arguments may proceed without partial side effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolArgumentBatchAction {
    /// Every call has an argument object and may proceed normally.
    Dispatch,
    /// Broken calls receive their own errors while well-formed read siblings run.
    DispatchReadSiblings,
    /// No call runs until the whole response has been retried or recovered.
    RetryResponse,
}

/// Per-call malformed argument assessment for one assistant response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolArgumentBatchPlan {
    /// Safe next action for the whole response.
    pub action: ToolArgumentBatchAction,
    /// Positions of calls whose arguments are not JSON objects.
    pub malformed_indices: Vec<usize>,
    /// Whether the response or one malformed argument string looks cut off.
    pub truncated: bool,
}

/// Invalid-argument result text paired with the broken call's own ID.
pub const INVALID_TOOL_ARGUMENTS_OUTPUT: &str = "Error: Invalid JSON arguments. Arguments must be a JSON object. For tools with no required parameters, use an empty object: {}. Please retry with valid JSON.";

/// Result text for a valid call deliberately not run beside a malformed sibling.
pub const SKIPPED_MALFORMED_SIBLING_OUTPUT: &str =
    "Skipped: other tool call in this response had invalid JSON.";

fn malformed_argument_looks_truncated(call: &ToolCall) -> bool {
    let Some(raw) = call.arguments.as_str() else {
        return false;
    };
    if serde_json::from_str::<serde_json::Value>(raw).is_ok() {
        return false;
    }
    let trimmed = raw.trim();
    (trimmed.starts_with('{') || trimmed.starts_with('['))
        && !trimmed.ends_with('}')
        && !trimmed.ends_with(']')
}

/// Judge malformed arguments by call position, never by a shared tool name.
#[must_use]
pub fn plan_tool_argument_batch(
    calls: &[ToolCall],
    finish_reason: &str,
    mut can_run_read: impl FnMut(&ToolCall) -> bool,
) -> ToolArgumentBatchPlan {
    let malformed_indices: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| (!call.arguments.is_object()).then_some(index))
        .collect();
    let truncated = !malformed_indices.is_empty()
        && (finish_reason == "length"
            || malformed_indices
                .iter()
                .any(|index| malformed_argument_looks_truncated(&calls[*index])));
    let action = if truncated {
        ToolArgumentBatchAction::RetryResponse
    } else if malformed_indices.is_empty() {
        ToolArgumentBatchAction::Dispatch
    } else {
        let mut runnable = calls
            .iter()
            .enumerate()
            .filter(|(index, _)| !malformed_indices.contains(index))
            .map(|(_, call)| call)
            .peekable();
        if runnable.peek().is_some() && runnable.all(&mut can_run_read) {
            ToolArgumentBatchAction::DispatchReadSiblings
        } else {
            ToolArgumentBatchAction::RetryResponse
        }
    };
    ToolArgumentBatchPlan {
        action,
        malformed_indices,
        truncated,
    }
}

/// Whether a resolved tool identity is explicitly known to perform a side-effect-free read.
#[must_use]
pub fn is_no_effect_read_name(resolved_name: &str, _arguments: &serde_json::Value) -> bool {
    if matches!(resolved_name, "skills" | "kanban") {
        return false;
    }
    matches!(
        resolved_name,
        "read_file"
            | "search_files"
            | "session_search"
            | "skill_view"
            | "web_fetch"
            | "web_search"
            | "vision_analyze"
            | "browser_snapshot"
            | "browser_get_images"
            | "browser_console"
            | "read_terminal"
            | "read_window_below"
    )
}

/// Select the message suffix relevant to failed-turn retry guidance.
///
/// A `current_turn_user_idx` that points to a non-steer user message takes precedence
/// over `storage_offset`, allowing callers to retain the correct boundary after in-place
/// compaction. An absent, non-user, steer-tagged, or out-of-range anchor is rejected and
/// uses `storage_offset` when it is in bounds. An offset beyond the message count falls
/// back to the last user message, or an empty slice when no user message exists. The
/// returned slice is also empty when the selected boundary resolves to the end of
/// `messages`.
#[must_use]
pub fn failed_turn_slice(
    messages: &[Message],
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
) -> &[Message] {
    let start = match current_turn_user_idx {
        Some(index)
            if messages.get(index).is_some_and(|message| {
                message.role == Role::User
                    && message.display_kind.as_deref() != Some(STEER_DISPLAY_KIND)
            }) =>
        {
            index
        }
        _ if storage_offset <= messages.len() => storage_offset,
        _ => messages
            .iter()
            .rposition(|message| message.role == Role::User)
            .unwrap_or(messages.len()),
    };
    &messages[start..]
}

/// Return retry guidance based only on activity in the failed turn's message suffix.
///
/// A valid current-turn user anchor takes precedence over the storage offset, as
/// described by [`failed_turn_slice`]. A tool result or structured call in the
/// selected suffix produces verify-effects guidance; no activity or an empty suffix
/// produces plain retry guidance.
#[must_use]
pub fn failed_turn_notice(
    messages: &[Message],
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
) -> &'static str {
    if failed_turn_slice(messages, current_turn_user_idx, storage_offset)
        .iter()
        .any(|message| message.role == Role::Tool || !message.tool_calls.is_empty())
    {
        VERIFY_EFFECTS_NOTICE
    } else {
        RETRY_NOTICE
    }
}

#[cfg(test)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;

    fn assistant_call(id: &str) -> Message {
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: "example".to_owned(),
                arguments: json!({}),
            }],
        )
    }

    fn quiet_history() -> Vec<Message> {
        vec![
            Message::user("earlier"),
            assistant_call("earlier"),
            Message::user("current"),
            Message::assistant("pending", None, Vec::new()),
        ]
    }

    #[test]
    fn valid_anchor_ignores_earlier_retained_calls() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, Some(2), 0), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, Some(2), 0), RETRY_NOTICE);
    }

    #[test]
    fn compaction_shifted_anchor_scopes_current_turn_activity() {
        let compacted = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::user("current"),
            assistant_call("current"),
        ];

        assert_eq!(failed_turn_slice(&compacted, Some(2), 0), &compacted[2..]);
        assert_eq!(
            failed_turn_notice(&compacted, Some(2), 0),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn missing_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, None, 2), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, None, 2), RETRY_NOTICE);
    }

    #[test]
    fn non_user_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, Some(1), 2), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, Some(1), 2), RETRY_NOTICE);
    }

    #[test]
    fn steer_anchor_falls_back_to_storage_offset() {
        let mut steer = Message::user("steer");
        steer.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        let messages = vec![
            Message::user("opening"),
            Message::assistant("working", None, Vec::new()),
            steer,
        ];

        assert_eq!(failed_turn_slice(&messages, Some(2), 1), &messages[1..]);
    }

    #[test]
    fn out_of_range_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(
            failed_turn_slice(&messages, Some(usize::MAX), 2),
            &messages[2..]
        );
        assert_eq!(
            failed_turn_notice(&messages, Some(usize::MAX), 2),
            RETRY_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_scans_backward_to_last_user() {
        let messages = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::user("current"),
            assistant_call("current"),
            Message::tool_result("current", "example", "completed"),
        ];

        assert_eq!(
            failed_turn_slice(&messages, None, messages.len() + 1),
            &messages[2..]
        );
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_without_user_returns_empty() {
        let messages = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::tool_result("retained", "example", "completed"),
        ];

        assert_eq!(failed_turn_slice(&messages, None, messages.len() + 1), []);
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            RETRY_NOTICE
        );
    }

    #[test]
    fn end_and_empty_inputs_return_empty_scope_and_plain_notice() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, None, messages.len()), []);
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len()),
            RETRY_NOTICE
        );
        assert_eq!(failed_turn_slice(&[], Some(0), usize::MAX), []);
        assert_eq!(failed_turn_notice(&[], Some(0), usize::MAX), RETRY_NOTICE);
    }

    #[test]
    fn tool_result_alone_toggles_guidance() {
        let messages = vec![
            Message::user("current"),
            Message::tool_result("current", "example", "completed"),
        ];

        assert_eq!(
            failed_turn_notice(&messages, Some(0), 0),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn scoped_call_presence_toggles_guidance() {
        let mut messages = vec![
            Message::user("current"),
            Message::assistant("pending", None, Vec::new()),
        ];

        assert_eq!(failed_turn_notice(&messages, Some(0), 0), RETRY_NOTICE);
        messages.push(assistant_call("current"));
        assert_eq!(
            failed_turn_notice(&messages, Some(0), 0),
            VERIFY_EFFECTS_NOTICE
        );
        messages.truncate(2);
        assert_eq!(failed_turn_notice(&messages, Some(0), 0), RETRY_NOTICE);
    }

    #[test]
    fn lost_chat_turn_notice_is_recognized_as_failed_turn_display_kind() {
        assert_eq!(
            LOST_CHAT_TURN_NOTICE,
            "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally."
        );
        for notice in [RETRY_NOTICE, VERIFY_EFFECTS_NOTICE, LOST_CHAT_TURN_NOTICE] {
            assert_eq!(
                untyped_failed_turn_display_kind(Role::Assistant, notice),
                Some(FAILED_TURN_DISPLAY_KIND)
            );
        }
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::Assistant,
                &format!("\n{LOST_CHAT_TURN_NOTICE}\t")
            ),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
        assert_eq!(
            untyped_failed_turn_display_kind(Role::User, LOST_CHAT_TURN_NOTICE),
            None
        );
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::Assistant,
                &format!("Quoted: {LOST_CHAT_TURN_NOTICE}")
            ),
            None
        );
    }

    #[test]
    fn blank_stop_ignores_whitespace_reasoning_and_empty_provider_data() {
        let blank = Message::assistant(" \n\t", Some(" \n".to_owned()), Vec::new());
        assert!(is_blank_stop(&blank, "stop", None));
        for data in [
            json!(null),
            json!({}),
            json!({"reasoning_content": ""}),
            json!({"reasoning": " \n"}),
            json!({"extra_content": {}}),
            json!({"items": []}),
        ] {
            assert!(is_blank_stop(&blank, "stop", Some(&data)), "{data}");
            assert!(!has_meaningful_provider_data(Some(&data)), "{data}");
        }
    }

    #[test]
    fn blank_stop_preserves_meaningful_replies_and_other_finish_reasons() {
        assert!(!is_blank_stop(
            &Message::assistant("answer", None, Vec::new()),
            "stop",
            None
        ));
        assert!(!is_blank_stop(
            &Message::assistant("", Some("reasoning".to_owned()), Vec::new()),
            "stop",
            None
        ));
        assert!(!is_blank_stop(&assistant_call("call-1"), "stop", None));
        assert!(!is_blank_stop(
            &Message::assistant("", None, Vec::new()),
            "length",
            None
        ));
        assert!(!is_blank_stop(
            &Message::assistant("", None, Vec::new()),
            "stop",
            Some(&json!({"response_id": "response-1"}))
        ));
        assert!(!is_blank_stop(&Message::user(""), "stop", None));
    }

    #[test]
    fn anthropic_end_turn_triggers_the_same_blank_and_veto_guards_as_openai_stop() {
        let blank = Message::assistant(" \n", None, Vec::new());
        for reason in ["stop", "end_turn", " END_TURN\t"] {
            assert!(is_normal_stop_finish(reason), "{reason}");
            assert!(is_blank_stop(&blank, reason, None), "{reason}");
        }

        let reasoning_only = Message::assistant("", Some("private thought".to_owned()), Vec::new());
        let google = CompletionMetadata::default().with_google_thought();
        let signed = CompletionMetadata::default()
            .with_typed_reasoning(true)
            .with_signed_thinking(true);
        for metadata in [google, signed] {
            assert!(is_vetoed_reasoning_stop(&reasoning_only, "stop", metadata));
            assert!(is_vetoed_reasoning_stop(
                &reasoning_only,
                "end_turn",
                metadata
            ));
        }

        assert!(!is_blank_stop(&blank, "length", None));
        assert!(!is_vetoed_reasoning_stop(&reasoning_only, "length", google));
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &CompletionMetadata::default(),
                "END_Turn",
                true,
            ),
            Some("private thought")
        );
    }

    #[test]
    fn vetoed_google_and_signed_reasoning_take_the_empty_ladder() {
        let reasoning_only = Message::assistant("", Some("private thought".to_owned()), Vec::new());
        for metadata in [
            CompletionMetadata::default().with_google_thought(),
            CompletionMetadata::default()
                .with_typed_reasoning(true)
                .with_signed_thinking(true),
            CompletionMetadata::default()
                .with_typed_reasoning(true)
                .with_signed_thinking(true)
                .with_separate_reasoning(true),
        ] {
            assert!(is_vetoed_reasoning_stop(&reasoning_only, "stop", metadata));
        }

        assert!(!is_vetoed_reasoning_stop(
            &reasoning_only,
            "length",
            CompletionMetadata::default().with_google_thought()
        ));
        assert!(!is_vetoed_reasoning_stop(
            &Message::assistant("answer", Some("thought".to_owned()), Vec::new()),
            "stop",
            CompletionMetadata::default().with_google_thought()
        ));
        assert!(!is_vetoed_reasoning_stop(
            &assistant_call("call-1"),
            "stop",
            CompletionMetadata::default().with_google_thought()
        ));
    }

    #[test]
    fn trusted_routes_still_never_promote_vetoed_reasoning() {
        let reasoning_only = Message::assistant("", Some("private thought".to_owned()), Vec::new());
        let signed = CompletionMetadata::default()
            .with_typed_reasoning(true)
            .with_signed_thinking(true);
        let google = CompletionMetadata::default().with_google_thought();
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &signed,
                "stop",
                true
            ),
            None
        );
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &google,
                "stop",
                true
            ),
            None
        );
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &CompletionMetadata::default(),
                "stop",
                false
            ),
            None
        );
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &CompletionMetadata::default(),
                "stop",
                true
            ),
            Some("private thought")
        );
    }

    fn argument_call(id: &str, name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments,
        }
    }

    #[test]
    fn malformed_argument_batch_is_judged_per_call_not_shared_name() {
        let calls = vec![
            argument_call("call_good", "read_file", json!({"path": "a.txt"})),
            argument_call("call_bad", "read_file", json!("{\"path\": b.txt}")),
        ];
        let plan = plan_tool_argument_batch(&calls, "tool_calls", |call| {
            is_no_effect_read_name(&call.name, &call.arguments)
        });

        assert_eq!(plan.action, ToolArgumentBatchAction::DispatchReadSiblings);
        assert_eq!(plan.malformed_indices, vec![1]);
        assert!(!plan.truncated);
    }

    #[test]
    fn complete_non_object_values_are_malformed_but_not_truncated() {
        for arguments in [
            json!("\"done\""),
            json!("done"),
            json!("42"),
            json!(42),
            json!(true),
        ] {
            let plan = plan_tool_argument_batch(
                &[argument_call("call_bad", "read_file", arguments)],
                "tool_calls",
                |_| true,
            );
            assert_eq!(plan.malformed_indices, vec![0]);
            assert!(!plan.truncated, "{plan:?}");
        }
    }

    #[test]
    fn cutoff_shape_not_finished_syntax_errors_controls_truncation() {
        let complete = argument_call("call_bad", "read_file", json!("{\"path\": b.txt}"));
        let complete_plan =
            plan_tool_argument_batch(std::slice::from_ref(&complete), "tool_calls", |_| true);
        assert!(!complete_plan.truncated);
        assert_eq!(complete_plan.action, ToolArgumentBatchAction::RetryResponse);

        for (finish_reason, raw, truncated) in [
            ("tool_calls", "{\"path\": \"b.t", true),
            ("length", "{\"path\": b.txt}", true),
        ] {
            let plan = plan_tool_argument_batch(
                &[argument_call("call_bad", "read_file", json!(raw))],
                finish_reason,
                |_| true,
            );
            assert_eq!(plan.truncated, truncated);
            assert_eq!(plan.action, ToolArgumentBatchAction::RetryResponse);
        }
    }

    #[test]
    fn effectful_or_unknown_siblings_keep_whole_response_retry() {
        for name in ["write_file", "memory", "deferred_lookup"] {
            let calls = vec![
                argument_call("call_valid", name, json!({})),
                argument_call("call_bad", "read_file", json!("{\"path\": b.txt}")),
            ];
            let plan = plan_tool_argument_batch(&calls, "tool_calls", |call| {
                is_no_effect_read_name(&call.name, &call.arguments)
            });
            assert_eq!(plan.action, ToolArgumentBatchAction::RetryResponse);
            assert!(!plan.truncated);
        }
    }
}
