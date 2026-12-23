//! Provider-usage context anchors.
//!
//! An anchor records provider-reported input and output tokens together with the
//! transcript position those tokens priced. The anchored reading is the provider
//! figure plus a rough estimate of only the messages appended after that point.
//!
//! A reply the turn discards for a retry is released from the anchor: its
//! completion tokens are dropped and the anchor is marked [`UsageAnchor::prompt_only`].
//! A prompt-only anchor owns no assistant row, so the delta walk keeps the first
//! appended assistant message instead of skipping it as already priced.

#![forbid(unsafe_code)]

use hermes_core::{Message, Role, TokenUsage};
use serde::{Deserialize, Serialize};

use crate::compressor::transcript_tokens;

/// Stable prefix seed for the transcript fingerprint.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime used by the transcript fingerprint.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Provider usage at one transcript position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageAnchor {
    /// Prompt tokens billed for the priced request.
    pub prompt_tokens: u64,
    /// Completion tokens billed for the reply that request produced.
    pub completion_tokens: u64,
    /// Number of transcript messages the provider reading priced.
    pub base_count: usize,
    /// Role of the last priced message, used to fail closed after splices.
    #[serde(default)]
    pub base_last_role: Option<Role>,
    /// Content fingerprint of the last priced message.
    #[serde(default)]
    pub base_last_fp: Option<u64>,
    /// Fingerprint of the whole priced prefix.
    #[serde(default)]
    pub base_prefix_fp: Option<u64>,
    /// Whether the reply this anchor priced was discarded for a retry.
    #[serde(default, skip_serializing_if = "is_false")]
    pub prompt_only: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(value: &bool) -> bool {
    !*value
}

fn feed_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn feed_separator(hash: &mut u64, tag: u8) {
    *hash ^= u64::from(tag);
    *hash = hash.wrapping_mul(FNV_PRIME);
}

fn role_tag(role: Role) -> u8 {
    match role {
        Role::System => 0,
        Role::User => 1,
        Role::Assistant => 2,
        Role::Tool => 3,
    }
}

/// Fingerprint one message's role, visible text, reasoning, and tool calls.
///
/// Attachment payloads are sized rather than hashed so a large base64 image does
/// not dominate a compaction check; the count still changes the fingerprint.
fn fingerprint_message(message: &Message) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    feed_separator(&mut hash, role_tag(message.role));
    feed_bytes(&mut hash, message.content.as_bytes());
    feed_separator(&mut hash, 0xff);
    if let Some(reasoning) = message.reasoning.as_deref() {
        feed_bytes(&mut hash, reasoning.as_bytes());
    }
    feed_separator(&mut hash, 0xfe);
    for call in &message.tool_calls {
        feed_bytes(&mut hash, call.id.as_bytes());
        feed_separator(&mut hash, 0xfd);
        feed_bytes(&mut hash, call.name.as_bytes());
        feed_separator(&mut hash, 0xfc);
        feed_bytes(&mut hash, call.arguments.to_string().as_bytes());
        feed_separator(&mut hash, 0xfb);
    }
    if let Some(tool_call_id) = message.tool_call_id.as_deref() {
        feed_bytes(&mut hash, tool_call_id.as_bytes());
    }
    feed_separator(&mut hash, 0xfa);
    if let Some(name) = message.name.as_deref() {
        feed_bytes(&mut hash, name.as_bytes());
    }
    feed_separator(&mut hash, 0xf9);
    feed_bytes(&mut hash, &(message.images.len() as u64).to_le_bytes());
    feed_bytes(&mut hash, &(message.videos.len() as u64).to_le_bytes());
    hash
}

/// Fingerprint an ordered transcript prefix.
fn fingerprint_prefix(messages: &[Message]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    feed_bytes(&mut hash, &(messages.len() as u64).to_le_bytes());
    for message in messages {
        let fingerprint = fingerprint_message(message);
        feed_bytes(&mut hash, &fingerprint.to_le_bytes());
    }
    hash
}

/// Return whether `anchor` still describes the priced prefix of `messages`.
///
/// The check fails closed when compaction, a splice, or a rewind replaced the
/// prefix: a stale anchor would otherwise suppress a needed compaction.
#[must_use]
pub fn anchor_matches(messages: &[Message], anchor: &UsageAnchor) -> bool {
    if anchor.base_count > messages.len() {
        return false;
    }
    if anchor.base_count > 0 {
        let last = &messages[anchor.base_count.saturating_sub(1)];
        if anchor.base_last_role != Some(last.role) {
            return false;
        }
        if anchor.base_last_fp != Some(fingerprint_message(last)) {
            return false;
        }
    }
    anchor.base_prefix_fp == Some(fingerprint_prefix(&messages[..anchor.base_count]))
}

/// Capture provider usage against the transcript the request priced.
///
/// Returns `None` for a usage-less reply: an anchor without prompt tokens would
/// price no input and cannot replace the estimate-based reading.
#[must_use]
pub fn capture_usage_anchor(messages: &[Message], usage: TokenUsage) -> Option<UsageAnchor> {
    if usage.input_tokens == 0 {
        return None;
    }
    let base_count = messages.len();
    let last = base_count
        .checked_sub(1)
        .and_then(|index| messages.get(index));
    Some(UsageAnchor {
        prompt_tokens: usage.input_tokens,
        completion_tokens: usage.output_tokens,
        base_count,
        base_last_role: last.map(|message| message.role),
        base_last_fp: last.map(fingerprint_message),
        base_prefix_fp: Some(fingerprint_prefix(messages)),
        prompt_only: false,
    })
}

/// Return the transcript suffix whose tokens the anchor did not price.
///
/// The first assistant row is skipped only when the anchor owns that reply.
/// A prompt-only anchor owns no reply, so nothing is skipped.
#[must_use]
pub fn unpriced_delta<'a>(messages: &'a [Message], anchor: &UsageAnchor) -> &'a [Message] {
    let start = anchor.base_count.min(messages.len());
    let delta = &messages[start..];
    if !anchor.prompt_only
        && delta
            .first()
            .is_some_and(|message| message.role == Role::Assistant)
    {
        &delta[1..]
    } else {
        delta
    }
}

/// Provider usage plus a rough estimate of the transcripts appended since.
///
/// Returns `None` when the anchor is missing or no longer matches the transcript,
/// so callers fall back to a full estimate rather than trusting a stale reading.
#[must_use]
pub fn anchored_context_tokens(messages: &[Message], anchor: &UsageAnchor) -> Option<usize> {
    if !anchor_matches(messages, anchor) {
        return None;
    }
    let mut total = anchor
        .prompt_tokens
        .saturating_add(anchor.completion_tokens);
    let delta = unpriced_delta(messages, anchor);
    if !delta.is_empty() {
        total = total.saturating_add(u64::try_from(transcript_tokens(delta)).unwrap_or(u64::MAX));
    }
    Some(usize::try_from(total).unwrap_or(usize::MAX))
}

/// Release a discarded reply from the current anchor.
///
/// Only the anchor that priced the reply is rewritten, and only while it still
/// describes the whole transcript. An earlier accepted anchor is never touched,
/// and a reply already appended to the transcript cannot be released.
#[must_use]
pub fn release_discarded_reply(anchor: &UsageAnchor, messages: &[Message]) -> Option<UsageAnchor> {
    if anchor.prompt_only
        || anchor.base_count != messages.len()
        || !anchor_matches(messages, anchor)
    {
        return None;
    }
    let mut released = anchor.clone();
    released.completion_tokens = 0;
    released.prompt_only = true;
    Some(released)
}

/// Serialize an anchor for persistence.
///
/// The prompt-only marker serializes only when set, so an ordinary anchor keeps
/// exactly the shape older readers know.
#[must_use]
pub fn persisted_value(anchor: &UsageAnchor) -> Option<serde_json::Value> {
    if anchor.prompt_tokens == 0 {
        return None;
    }
    serde_json::to_value(anchor).ok()
}

/// Restore a persisted anchor only when it still matches `messages`.
#[must_use]
pub fn restore_persisted(messages: &[Message], value: &serde_json::Value) -> Option<UsageAnchor> {
    let anchor: UsageAnchor = serde_json::from_value(value.clone()).ok()?;
    anchor_matches(messages, &anchor).then_some(anchor)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;

    fn usage(input_tokens: u64, output_tokens: u64) -> TokenUsage {
        TokenUsage {
            input_tokens,
            output_tokens,
            ..TokenUsage::default()
        }
    }

    fn transcript() -> Vec<Message> {
        vec![
            Message::system("SYSTEM"),
            Message::user("first question"),
            Message::assistant("first answer", None, Vec::new()),
            Message::user("second question"),
        ]
    }

    #[test]
    fn capture_fingerprints_the_priced_prefix() {
        let messages = transcript();
        let anchor = capture_usage_anchor(&messages, usage(120, 5)).unwrap();
        assert_eq!(anchor.prompt_tokens, 120);
        assert_eq!(anchor.completion_tokens, 5);
        assert_eq!(anchor.base_count, messages.len());
        assert_eq!(anchor.base_last_role, Some(Role::User));
        assert!(anchor.base_last_fp.is_some());
        assert!(anchor.base_prefix_fp.is_some());
        assert!(!anchor.prompt_only);
        assert!(anchor_matches(&messages, &anchor));
        assert_eq!(capture_usage_anchor(&messages, TokenUsage::default()), None);
    }

    #[test]
    fn anchored_reading_skips_the_owned_reply_then_estimates_the_rest() {
        let messages = transcript();
        let anchor = capture_usage_anchor(&messages[..2], usage(100, 0)).unwrap();
        let mut extended = messages[..2].to_vec();
        extended.push(Message::assistant("accepted reply", None, Vec::new()));
        extended.push(Message::tool_result("call-1", "read_file", "file body"));

        let reading = anchored_context_tokens(&extended, &anchor).unwrap();
        let delta = &extended[2..];
        let expected_estimate = transcript_tokens(&delta[1..]);
        assert_eq!(reading, 100 + expected_estimate);
        assert_eq!(unpriced_delta(&extended, &anchor), &delta[1..]);
    }

    #[test]
    fn released_reply_keeps_the_next_assistant_row_in_the_delta() {
        let mut messages = vec![Message::system("SYSTEM"), Message::user("question")];
        let anchor = capture_usage_anchor(&messages, usage(90, 40)).unwrap();
        let released = release_discarded_reply(&anchor, &messages).unwrap();
        assert!(released.prompt_only);
        assert_eq!(released.completion_tokens, 0);
        assert_eq!(released.prompt_tokens, 90);
        assert!(anchor_matches(&messages, &released));

        messages.push(Message::assistant(
            "accepted, usage-less reply",
            None,
            Vec::new(),
        ));
        let reading = anchored_context_tokens(&messages, &released).unwrap();
        assert_eq!(reading, 90 + transcript_tokens(&messages[2..]));
        assert_eq!(unpriced_delta(&messages, &released), &messages[2..]);
    }

    #[test]
    fn release_refuses_appended_replies_stale_prefixes_and_repeats() {
        let mut messages = transcript();
        let anchor = capture_usage_anchor(&messages, usage(90, 40)).unwrap();
        messages.push(Message::assistant("now owned", None, Vec::new()));
        assert_eq!(release_discarded_reply(&anchor, &messages), None);

        let mut mutated = transcript();
        mutated[1].content.push_str(" changed");
        assert_eq!(release_discarded_reply(&anchor, &mutated), None);

        let released = release_discarded_reply(&anchor, &transcript()).unwrap();
        assert_eq!(release_discarded_reply(&released, &transcript()), None);
    }

    #[test]
    fn stale_or_truncated_transcripts_fail_closed() {
        let messages = transcript();
        let anchor = capture_usage_anchor(&messages, usage(90, 10)).unwrap();
        let mut shorter = messages.clone();
        shorter.pop();
        assert!(!anchor_matches(&shorter, &anchor));
        assert_eq!(anchored_context_tokens(&shorter, &anchor), None);

        let mut replaced = messages.clone();
        replaced[2] = Message::assistant("different", None, Vec::new());
        assert!(!anchor_matches(&replaced, &anchor));
        assert_eq!(anchored_context_tokens(&replaced, &anchor), None);
    }

    #[test]
    fn tool_call_arguments_and_attachments_change_the_fingerprint() {
        let first = Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({"path": "a.txt"}),
            }],
        );
        let second = Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({"path": "b.txt"}),
            }],
        );
        assert_ne!(fingerprint_message(&first), fingerprint_message(&second));
        assert_ne!(fingerprint_prefix(&[first]), fingerprint_prefix(&[second]));
    }

    #[test]
    fn persisted_anchor_round_trips_prompt_only_and_keeps_old_shape() {
        let messages = transcript();
        let anchor = capture_usage_anchor(&messages, usage(90, 10)).unwrap();
        let persisted = persisted_value(&anchor).unwrap();
        assert_eq!(persisted.get("prompt_only"), None);
        let restored = restore_persisted(&messages, &persisted).unwrap();
        assert_eq!(restored, anchor);

        let released = release_discarded_reply(&anchor, &messages).unwrap();
        let persisted = persisted_value(&released).unwrap();
        assert_eq!(persisted["prompt_only"], json!(true));
        let restored = restore_persisted(&messages, &persisted).unwrap();
        assert!(restored.prompt_only);
        assert_eq!(restored.completion_tokens, 0);

        let legacy = json!({
            "prompt_tokens": 90,
            "completion_tokens": 10,
            "base_count": messages.len(),
            "base_last_role": "user",
            "base_last_fp": anchor.base_last_fp,
            "base_prefix_fp": anchor.base_prefix_fp,
        });
        let restored = restore_persisted(&messages, &legacy).unwrap();
        assert!(!restored.prompt_only);
        assert_eq!(
            persisted_value(&UsageAnchor {
                prompt_tokens: 0,
                ..anchor
            }),
            None
        );
    }
}
