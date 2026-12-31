//! Freshness checks for prepared compaction summaries.
//!
//! Durable message UIDs identify row occurrences, not their content. Every user
//! and assistant row therefore contributes a normalized semantic digest, even
//! when it has a UID. Tool-result bodies remain excluded so deterministic
//! pruning cannot invalidate an otherwise fresh summary.
#![forbid(unsafe_code)]
use crate::compaction::skills::reinject_pruned_skill_markers;
use hermes_core::{Message, Role};
use sha2::{Digest, Sha256};
/// Identity of one row at the time its prepared summary was generated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedIdentity {
    /// Role and tool-call/result identifiers, with no mutable arguments.
    pub structure: String,
    /// Durable occurrence identity, if one was assigned.
    pub uid: Option<String>,
    /// SHA-256 digest of normalized user/assistant semantic content, empty for tool rows.
    pub text_digest: String,
}
/// Why a prepared summary cannot be spliced into a live transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreshnessMiss {
    /// The candidate belongs to a different session.
    OtherSession,
    /// The immutable protected head moved after preparation.
    HeadMoved,
    /// Rewind or truncation removed rows covered by the candidate.
    TranscriptShorter,
    /// The saved identity list does not cover the complete absolute window.
    IncompleteWindow,
    /// A role or tool-call/result identifier changed at this row index.
    ShapeChanged(usize),
    /// Both rows have UIDs and they identify different occurrences.
    Rewound(usize),
    /// User or assistant semantic content changed, even under the same UID.
    TextChanged(usize),
}
/// A completed summary's immutable source-window facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedWindow {
    /// Session for which the summary was prepared.
    pub session_id: String,
    /// Absolute index of the retained head's end.
    pub compress_start: usize,
    /// Absolute index immediately after the summarized rows.
    pub compress_end: usize,
    /// One identity for every row before `compress_end`, including the head.
    pub identities: Vec<PreparedIdentity>,
}
/// Normalize a row's text as a durable store round trip does for digesting:
/// CRLF and CR become LF, and only outer whitespace is discarded.
#[must_use]
pub fn normalized_digest_text(text: &str) -> String {
    text.replace("\r\n", "\n")
        .replace('\r', "\n")
        .trim()
        .to_owned()
}
/// Compute a content-sensitive identity for one transcript message.
#[must_use]
pub fn prepared_identity(message: &Message) -> PreparedIdentity {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut structure = role.to_owned();
    if message.role == Role::Tool {
        structure.push('\u{1f}');
        structure.push_str(message.tool_call_id.as_deref().unwrap_or_default());
    }
    for call in &message.tool_calls {
        structure.push('\u{1f}');
        structure.push_str(&call.id);
        structure.push(':');
        structure.push_str(&call.name);
    }
    let text_digest = if matches!(message.role, Role::User | Role::Assistant) {
        let mut hasher = Sha256::new();
        hasher.update(normalized_digest_text(&message.content).as_bytes());
        hasher.update([0]);
        let semantic_fields = (
            &message.images,
            &message.videos,
            &message.audio,
            &message.reasoning,
            &message.tool_calls,
        );
        match serde_json::to_vec(&semantic_fields) {
            Ok(encoded) => hasher.update(encoded),
            Err(error) => hasher.update(error.to_string().as_bytes()),
        }
        format!("{:x}", hasher.finalize())
    } else {
        String::new()
    };
    PreparedIdentity {
        structure,
        uid: message.uid.clone().filter(|uid| !uid.is_empty()),
        text_digest,
    }
}
impl PreparedWindow {
    /// Capture every row in `messages` as covered by a prepared summary.
    #[must_use]
    pub fn capture(
        session_id: impl Into<String>,
        compress_start: usize,
        messages: &[Message],
    ) -> Self {
        Self {
            session_id: session_id.into(),
            compress_start,
            compress_end: messages.len(),
            identities: messages.iter().map(prepared_identity).collect(),
        }
    }
    /// Verify the candidate against a possibly longer current transcript.
    /// Appended suffix messages do not affect freshness and remain in the tail.
    pub fn check_freshness(
        &self,
        session_id: &str,
        compress_start: usize,
        messages: &[Message],
    ) -> Result<(), FreshnessMiss> {
        if self.session_id != session_id {
            return Err(FreshnessMiss::OtherSession);
        }
        if self.compress_start != compress_start {
            return Err(FreshnessMiss::HeadMoved);
        }
        if self.compress_end > messages.len() {
            return Err(FreshnessMiss::TranscriptShorter);
        }
        if self.identities.len() != self.compress_end {
            return Err(FreshnessMiss::IncompleteWindow);
        }
        for (index, (expected, message)) in self.identities.iter().zip(messages).enumerate() {
            let current = prepared_identity(message);
            if current.structure != expected.structure {
                return Err(FreshnessMiss::ShapeChanged(index));
            }
            if expected.uid.is_some() && current.uid.is_some() && expected.uid != current.uid {
                return Err(FreshnessMiss::Rewound(index));
            }
            if current.text_digest != expected.text_digest {
                return Err(FreshnessMiss::TextChanged(index));
            }
        }
        Ok(())
    }
}
/// Select turns for deterministic summary sections, excluding the final equal
/// copy of an in-flight user row that compaction restates after the summary.
#[must_use]
pub fn section_turns<'a>(
    turns: &'a [Message],
    restated_inflight: Option<&Message>,
) -> Vec<&'a Message> {
    let remove = restated_inflight.and_then(|restated| {
        turns.iter().rposition(|row| {
            row.role == Role::User && (std::ptr::eq(row, restated) || *row == *restated)
        })
    });
    turns
        .iter()
        .enumerate()
        .filter_map(|(index, row)| (Some(index) != remove).then_some(row))
        .collect()
}
/// Ground each lost skill exactly once after summary generation, omitting
/// skills already restated in the compacted tail.
#[must_use]
pub fn single_skill_restatements(
    summary: &str,
    lost_skills: &[String],
    retained_tail_skills: &[String],
) -> String {
    let missing: Vec<String> = lost_skills
        .iter()
        .filter(|name| !retained_tail_skills.contains(name))
        .cloned()
        .collect();
    reinject_pruned_skill_markers(summary, &missing, None)
}
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::compaction::skills::skill_pruned_marker;
    use hermes_core::{AudioInput, ImageInput, ToolCall, VideoInput};
    use serde_json::json;
    fn row(text: &str) -> Message {
        let mut row = Message::user(text);
        row.uid = Some("uid-1".to_owned());
        row
    }
    #[test]
    fn same_uid_text_edit_invalidates_but_suffix_does_not() {
        let messages = vec![row("original")];
        let prepared = PreparedWindow::capture("session", 0, &messages);
        let mut edited = messages.clone();
        edited[0].content = "edited under its uid".to_owned();
        assert_eq!(
            prepared.check_freshness("session", 0, &edited),
            Err(FreshnessMiss::TextChanged(0))
        );
        let mut appended = messages.clone();
        appended.push(Message::assistant("new answer", None, Vec::new()));
        assert_eq!(prepared.check_freshness("session", 0, &appended), Ok(()));
        assert_eq!(
            prepared.check_freshness("other", 0, &messages),
            Err(FreshnessMiss::OtherSession)
        );
    }
    #[test]
    fn same_uid_multimodal_reasoning_and_tool_argument_edits_invalidate() {
        let mut original = row("original");
        original.images = vec![ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "aW1hZ2UtYQ==".to_owned(),
            detail: None,
        }];
        original.videos = vec![VideoInput {
            media_type: "video/mp4".to_owned(),
            data_base64: "dmlkZW8tYQ==".to_owned(),
        }];
        original.audio = vec![AudioInput {
            media_type: "audio/mpeg".to_owned(),
            data_base64: "YXVkaW8tYQ==".to_owned(),
        }];
        original.reasoning = Some("first reasoning".to_owned());
        original.tool_calls = vec![ToolCall {
            id: "call-1".to_owned(),
            name: "read_file".to_owned(),
            arguments: json!({"path": "a"}),
        }];
        let prepared = PreparedWindow::capture("session", 0, std::slice::from_ref(&original));
        let mut image_edit = original.clone();
        image_edit.images[0].data_base64 = "aW1hZ2UtYg==".to_owned();
        let mut video_edit = original.clone();
        video_edit.videos[0].data_base64 = "dmlkZW8tYg==".to_owned();
        let mut audio_edit = original.clone();
        audio_edit.audio[0].data_base64 = "YXVkaW8tYg==".to_owned();
        let mut reasoning_edit = original.clone();
        reasoning_edit.reasoning = Some("changed reasoning".to_owned());
        let mut arguments_edit = original;
        arguments_edit.tool_calls[0].arguments = json!({"path": "b"});

        for edited in [
            image_edit,
            video_edit,
            audio_edit,
            reasoning_edit,
            arguments_edit,
        ] {
            assert_eq!(edited.uid.as_deref(), Some("uid-1"));
            assert_eq!(
                prepared.check_freshness("session", 0, &[edited]),
                Err(FreshnessMiss::TextChanged(0))
            );
        }
    }
    #[test]
    fn tool_stubbing_adopts_summary_but_shape_and_rewind_do_not() {
        let mut tool = Message::tool_result("call-1", "read_file", "a".repeat(4096));
        tool.uid = Some("tool-uid".to_owned());
        let prepared = PreparedWindow::capture("session", 0, std::slice::from_ref(&tool));
        tool.content = "[archived result]".to_owned();
        assert_eq!(
            prepared.check_freshness("session", 0, std::slice::from_ref(&tool)),
            Ok(())
        );
        let mut rewound = tool;
        rewound.uid = Some("another-occurrence".to_owned());
        assert_eq!(
            prepared.check_freshness("session", 0, &[rewound]),
            Err(FreshnessMiss::Rewound(0))
        );
        let call = Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({"path": "a"}),
            }],
        );
        assert!(
            prepared_identity(&call)
                .structure
                .contains("call-1:read_file")
        );
        assert_ne!(prepared_identity(&call).text_digest, "");
    }

    #[test]
    fn prune_then_splice_identity_survives_a_non_empty_salvage() {
        // The prune-then-splice contract: a transcript pruned between preparation and splice
        // (old tool bodies salvaged into stubs) keeps the prepared prefix fresh, because tool
        // rows carry no text digest, while the assistant call's arguments still bind identity.
        let call = Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({"path": "a"}),
            }],
        );
        let mut result = Message::tool_result("call-1", "read_file", "b".repeat(4096));
        result.uid = Some("tool-uid".to_owned());
        let original = vec![call.clone(), result];
        let prepared = PreparedWindow::capture("session", 0, &original);

        let (pruned, salvaged) =
            crate::compaction::uncertain_writes_and_codex_ctx::salvage_grown_transcript(
                &original, 0, 32,
            );
        assert_eq!(salvaged, 1, "the old tool body was salvaged into a stub");
        assert_eq!(pruned.len(), original.len(), "pruning never removes a row");
        assert_eq!(prepared.check_freshness("session", 0, &pruned), Ok(()));

        // Differing tool arguments never collide on the same prepared prefix.
        let mut edited = call.clone();
        edited.tool_calls[0].arguments = json!({"path": "b"});
        assert_eq!(
            prepared.check_freshness("session", 0, &[edited, pruned[1].clone()]),
            Err(FreshnessMiss::TextChanged(0))
        );
    }
    #[test]
    fn restated_turn_is_quoted_once_and_skills_are_not_reinjected_from_tail() {
        let active = row("finish the active task");
        let turns = vec![row("earlier"), active.clone()];
        let selected = section_turns(&turns, Some(&active));
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].content, "earlier");
        let lost = vec!["demo".to_owned(), "other".to_owned()];
        let retained = vec!["other".to_owned()];
        let summary = single_skill_restatements("Summary", &lost, &retained);
        assert_eq!(summary.matches(&skill_pruned_marker("demo")).count(), 1);
        assert!(!summary.contains(&skill_pruned_marker("other")));
        let again = single_skill_restatements(&summary, &lost, &retained);
        assert_eq!(again, summary);
    }
}
