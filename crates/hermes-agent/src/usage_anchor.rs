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
    /// Fingerprint of the assistant reply this anchor priced, when known.
    ///
    /// Older anchors and callers that only know the prompt prefix leave this
    /// unset. When set, the delta walk skips the first assistant row only if it
    /// is this exact reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priced_reply_fp: Option<u64>,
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

/// Bytes sampled from each end of an encoded attachment payload.
const ATTACHMENT_FINGERPRINT_SAMPLE_BYTES: usize = 64;

/// Feed a bounded content sample alongside an attachment payload length.
///
/// Hashing the whole base64 payload would make a large image dominate every
/// compaction check, so a fixed-size head and tail sample provides a content
/// signal without letting one attachment set the fingerprint cost.
fn feed_attachment_sample(hash: &mut u64, data_base64: &str) {
    let bytes = data_base64.as_bytes();
    let head_end = bytes.len().min(ATTACHMENT_FINGERPRINT_SAMPLE_BYTES);
    if let Some(head) = bytes.get(..head_end) {
        feed_bytes(hash, head);
    }
    feed_separator(hash, 0xef);
    let tail_start = bytes
        .len()
        .saturating_sub(ATTACHMENT_FINGERPRINT_SAMPLE_BYTES);
    if let Some(tail) = bytes.get(tail_start..) {
        feed_bytes(hash, tail);
    }
}

fn role_tag(role: Role) -> u8 {
    match role {
        Role::System => 0,
        Role::User => 1,
        Role::Assistant => 2,
        Role::Tool => 3,
    }
}

/// Fingerprint one message's role, visible text, reasoning, tool calls, and
/// attachments.
///
/// Attachment payloads are sized and sampled rather than fully hashed so a
/// large base64 image does not dominate a compaction check. Each attachment's
/// media type, encoded payload length, bounded content sample, and detail hint
/// still change the fingerprint, so replacing one payload with another is
/// visible without paying the full payload cost.
fn fingerprint_message(message: &Message) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    feed_separator(&mut hash, role_tag(message.role));
    feed_bytes(&mut hash, message.content.as_bytes());
    feed_separator(&mut hash, 0xff);
    match message.reasoning.as_deref() {
        Some(reasoning) => {
            feed_separator(&mut hash, 1);
            feed_bytes(&mut hash, reasoning.as_bytes());
        }
        None => feed_separator(&mut hash, 0),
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
    match message.tool_call_id.as_deref() {
        Some(tool_call_id) => {
            feed_separator(&mut hash, 1);
            feed_bytes(&mut hash, tool_call_id.as_bytes());
        }
        None => feed_separator(&mut hash, 0),
    }
    feed_separator(&mut hash, 0xfa);
    match message.name.as_deref() {
        Some(name) => {
            feed_separator(&mut hash, 1);
            feed_bytes(&mut hash, name.as_bytes());
        }
        None => feed_separator(&mut hash, 0),
    }
    feed_separator(&mut hash, 0xf9);
    feed_bytes(&mut hash, &(message.images.len() as u64).to_le_bytes());
    for image in &message.images {
        feed_bytes(&mut hash, image.media_type.as_bytes());
        feed_separator(&mut hash, 0xf8);
        feed_bytes(&mut hash, &(image.data_base64.len() as u64).to_le_bytes());
        feed_separator(&mut hash, 0xf3);
        feed_attachment_sample(&mut hash, &image.data_base64);
        feed_separator(&mut hash, 0xf7);
        match image.detail.as_deref() {
            Some(detail) => {
                feed_separator(&mut hash, 1);
                feed_bytes(&mut hash, detail.as_bytes());
            }
            None => feed_separator(&mut hash, 0),
        }
        feed_separator(&mut hash, 0xf6);
    }
    feed_bytes(&mut hash, &(message.videos.len() as u64).to_le_bytes());
    for video in &message.videos {
        feed_bytes(&mut hash, video.media_type.as_bytes());
        feed_separator(&mut hash, 0xf5);
        feed_bytes(&mut hash, &(video.data_base64.len() as u64).to_le_bytes());
        feed_separator(&mut hash, 0xf2);
        feed_attachment_sample(&mut hash, &video.data_base64);
        feed_separator(&mut hash, 0xf4);
    }
    if !message.audio.is_empty() {
        feed_separator(&mut hash, 0xec);
        feed_bytes(&mut hash, &(message.audio.len() as u64).to_le_bytes());
        for audio in &message.audio {
            feed_bytes(&mut hash, audio.media_type.as_bytes());
            feed_separator(&mut hash, 0xef);
            feed_bytes(&mut hash, &(audio.data_base64.len() as u64).to_le_bytes());
            feed_separator(&mut hash, 0xee);
            feed_attachment_sample(&mut hash, &audio.data_base64);
            feed_separator(&mut hash, 0xed);
        }
    }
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
        priced_reply_fp: None,
        prompt_only: false,
    })
}

/// Capture provider usage and record the assistant reply the request priced.
///
/// Callers that have the completed reply use this variant so the delta walk can
/// distinguish that exact row from a consecutive or retried usage-less assistant
/// message.
#[must_use]
pub fn capture_usage_anchor_with_reply(
    messages: &[Message],
    usage: TokenUsage,
    reply: &Message,
) -> Option<UsageAnchor> {
    let mut anchor = capture_usage_anchor(messages, usage)?;
    anchor.record_priced_reply(reply);
    Some(anchor)
}

impl UsageAnchor {
    /// Record the fingerprint of the assistant reply this anchor priced.
    ///
    /// Non-assistant messages are ignored because an anchor only owns a reply
    /// when the priced completion was an assistant turn.
    pub fn record_priced_reply(&mut self, reply: &Message) {
        if reply.role == Role::Assistant {
            self.priced_reply_fp = Some(fingerprint_message(reply));
        }
    }
}

/// Return the transcript suffix whose tokens the anchor did not price.
///
/// The first assistant row is skipped only when the anchor owns that reply and
/// the recorded fingerprint matches it exactly. A consecutive or retried
/// unpriced assistant message is therefore never silently dropped. A
/// prompt-only anchor owns no reply, and an anchor without a recorded reply
/// fingerprint cannot prove ownership, so neither skips anything.
#[must_use]
pub fn unpriced_delta<'a>(messages: &'a [Message], anchor: &UsageAnchor) -> &'a [Message] {
    let start = anchor.base_count.min(messages.len());
    let delta = &messages[start..];
    let owns_first = anchor.priced_reply_fp.is_some_and(|fingerprint| {
        delta.first().is_some_and(|message| {
            message.role == Role::Assistant && fingerprint_message(message) == fingerprint
        })
    });
    if !anchor.prompt_only && owns_first {
        delta.get(1..).unwrap_or(&[])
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

/// Reprice an anchor after replacing message bodies without changing row count.
///
/// Only rough savings inside the originally priced prefix reduce the provider
/// count, preserving the full provider-versus-estimate gap. Later rewritten rows
/// remain in the unpriced delta. Repricing fails closed when the original anchor
/// is stale, the prefix grows, or no positive provider count would remain.
#[must_use]
pub fn repriced_usage_anchor(
    anchor: &UsageAnchor,
    before: &[Message],
    after: &[Message],
) -> Option<UsageAnchor> {
    if before.len() != after.len()
        || anchor.base_count == 0
        || anchor.base_count > before.len()
        || !anchor_matches(before, anchor)
    {
        return None;
    }
    let base = anchor.base_count;
    let before_tokens = transcript_tokens(&before[..base]);
    let after_tokens = transcript_tokens(&after[..base]);
    let credit = before_tokens.checked_sub(after_tokens)?;
    let credit = u64::try_from(credit).ok()?;
    let prompt_tokens = anchor
        .prompt_tokens
        .checked_sub(credit)
        .filter(|tokens| *tokens > 0)?;
    let mut repriced = anchor.clone();
    repriced.prompt_tokens = prompt_tokens;
    repriced.base_last_role = after.get(base - 1).map(|message| message.role);
    repriced.base_last_fp = after.get(base - 1).map(fingerprint_message);
    repriced.base_prefix_fp = Some(fingerprint_prefix(&after[..base]));
    Some(repriced)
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
    released.priced_reply_fp = None;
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
    use hermes_core::{ImageInput, ToolCall, VideoInput};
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
    fn reprice_keeps_whole_provider_gap_and_anchor_fields() {
        let mut before = transcript();
        before[1].content = "original body ".repeat(200);
        before[3].content = "original current row ".repeat(100);
        let prompt_tokens = u64::try_from(transcript_tokens(&before)).unwrap() + 73;
        let mut anchor = capture_usage_anchor(&before, usage(prompt_tokens, 11)).unwrap();
        anchor.priced_reply_fp = Some(0x1234);
        let mut after = before.clone();
        after[1].content = "short".to_owned();
        after[3].content = "current".to_owned();
        let credit = transcript_tokens(&before) - transcript_tokens(&after);

        let repriced = repriced_usage_anchor(&anchor, &before, &after).unwrap();

        assert_eq!(
            repriced.prompt_tokens,
            anchor.prompt_tokens - u64::try_from(credit).unwrap()
        );
        assert_eq!(repriced.completion_tokens, anchor.completion_tokens);
        assert_eq!(repriced.base_count, anchor.base_count);
        assert_eq!(repriced.priced_reply_fp, anchor.priced_reply_fp);
        assert_eq!(repriced.prompt_only, anchor.prompt_only);
        assert_eq!(repriced.base_last_role, Some(Role::User));
        assert_eq!(repriced.base_last_fp, after.last().map(fingerprint_message));
        assert_eq!(repriced.base_prefix_fp, Some(fingerprint_prefix(&after)));
        assert!(anchor_matches(&after, &repriced));
        assert_eq!(
            usize::try_from(repriced.prompt_tokens).unwrap() - transcript_tokens(&after),
            usize::try_from(anchor.prompt_tokens).unwrap() - transcript_tokens(&before)
        );
    }

    #[test]
    fn reprice_credits_only_the_priced_prefix() {
        let before = vec![
            Message::system("system"),
            Message::user("request"),
            Message::assistant("call one", None, Vec::new()),
            Message::tool_result("one", "read", "priced body ".repeat(100)),
            Message::assistant("call two", None, Vec::new()),
            Message::tool_result("two", "read", "unpriced body ".repeat(100)),
            Message::user("current"),
        ];
        let base_count = 4;
        let prompt_tokens = u64::try_from(transcript_tokens(&before[..base_count])).unwrap() + 61;
        let anchor = capture_usage_anchor(&before[..base_count], usage(prompt_tokens, 7)).unwrap();
        let mut after = before.clone();
        after[3].content = "priced stub".to_owned();
        after[5].content = "unpriced stub".to_owned();

        let repriced = repriced_usage_anchor(&anchor, &before, &after).unwrap();
        let expected_credit =
            transcript_tokens(&before[..base_count]) - transcript_tokens(&after[..base_count]);
        assert_eq!(
            anchor.prompt_tokens - repriced.prompt_tokens,
            u64::try_from(expected_credit).unwrap()
        );
        assert_eq!(
            usize::try_from(repriced.prompt_tokens).unwrap()
                - transcript_tokens(&after[..base_count]),
            usize::try_from(anchor.prompt_tokens).unwrap()
                - transcript_tokens(&before[..base_count])
        );
    }

    #[test]
    fn reprice_fails_closed_for_stale_changed_growing_or_empty_inputs() {
        let before = transcript();
        let anchor = capture_usage_anchor(&before, usage(500, 0)).unwrap();
        let after = before.clone();
        let mut stale = before.clone();
        stale[1].content.push_str(" changed");
        assert_eq!(repriced_usage_anchor(&anchor, &stale, &after), None);
        assert_eq!(
            repriced_usage_anchor(&anchor, &before, &after[..after.len() - 1]),
            None
        );

        let mut growing = before.clone();
        growing[1].content.push_str(" growth");
        assert_eq!(repriced_usage_anchor(&anchor, &before, &growing), None);

        let empty = UsageAnchor {
            base_count: 0,
            ..anchor.clone()
        };
        assert_eq!(repriced_usage_anchor(&empty, &before, &after), None);
        assert_eq!(repriced_usage_anchor(&empty, &[], &[]), None);

        let mut long_before = before.clone();
        long_before[1].content = "long body ".repeat(100);
        let low = capture_usage_anchor(&long_before, usage(1, 0)).unwrap();
        assert_eq!(repriced_usage_anchor(&low, &long_before, &before), None);
    }

    #[test]
    fn repriced_anchor_round_trips_and_old_anchor_no_longer_matches() {
        let before = transcript();
        let prompt_tokens = u64::try_from(transcript_tokens(&before)).unwrap() + 31;
        let anchor = capture_usage_anchor(&before, usage(prompt_tokens, 4)).unwrap();
        let mut after = before.clone();
        after[1].content.clear();
        let repriced = repriced_usage_anchor(&anchor, &before, &after).unwrap();

        let value = persisted_value(&repriced).unwrap();
        assert_eq!(restore_persisted(&after, &value), Some(repriced));
        assert_eq!(
            restore_persisted(&after, &persisted_value(&anchor).unwrap()),
            None
        );
    }

    #[test]
    fn anchored_reading_skips_the_owned_reply_then_estimates_the_rest() {
        let messages = transcript();
        let reply = Message::assistant("accepted reply", None, Vec::new());
        let anchor =
            capture_usage_anchor_with_reply(&messages[..2], usage(100, 0), &reply).unwrap();
        let mut extended = messages[..2].to_vec();
        extended.push(reply);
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
        assert_eq!(restored.priced_reply_fp, None);
        assert_eq!(
            persisted_value(&UsageAnchor {
                prompt_tokens: 0,
                ..anchor
            }),
            None
        );
    }

    fn image(data_base64: &str) -> ImageInput {
        ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: data_base64.to_owned(),
            detail: None,
        }
    }

    fn video(data_base64: &str) -> VideoInput {
        VideoInput {
            media_type: "video/mp4".to_owned(),
            data_base64: data_base64.to_owned(),
        }
    }

    #[test]
    fn attachment_payload_lengths_change_the_fingerprint() {
        let short_image = Message::with_images("image", vec![image("aaaa")]);
        let long_image = Message::with_images("image", vec![image("aaaaaaaa")]);
        assert_ne!(
            fingerprint_message(&short_image),
            fingerprint_message(&long_image)
        );
        assert_ne!(
            fingerprint_prefix(&[short_image]),
            fingerprint_prefix(&[long_image])
        );

        let same_length_changed = Message::with_images("image", vec![image("bbbb")]);
        assert_ne!(
            fingerprint_message(&Message::with_images("image", vec![image("aaaa")])),
            fingerprint_message(&same_length_changed)
        );

        let short_video = Message::with_videos("video", vec![video("aaaa")]);
        let long_video = Message::with_videos("video", vec![video("aaaaaaaa")]);
        assert_ne!(
            fingerprint_message(&short_video),
            fingerprint_message(&long_video)
        );

        let detail_changed = Message::with_images(
            "image",
            vec![ImageInput {
                detail: Some("high".to_owned()),
                ..image("aaaa")
            }],
        );
        assert_ne!(
            fingerprint_message(&Message::with_images("image", vec![image("aaaa")])),
            fingerprint_message(&detail_changed)
        );
    }

    #[test]
    fn absent_and_empty_optional_fields_have_distinct_fingerprints() {
        let reasoning_none = Message::assistant("reply", None, Vec::new());
        let reasoning_empty = Message::assistant("reply", Some(String::new()), Vec::new());
        assert_ne!(
            fingerprint_message(&reasoning_none),
            fingerprint_message(&reasoning_empty)
        );

        let tool_with_empty_id = Message::tool_result("", "read_file", "body");
        let mut tool_without_id = tool_with_empty_id.clone();
        tool_without_id.tool_call_id = None;
        assert_ne!(
            fingerprint_message(&tool_with_empty_id),
            fingerprint_message(&tool_without_id)
        );

        let tool_with_empty_name = Message::tool_result("call-1", "", "body");
        let mut tool_without_name = tool_with_empty_name.clone();
        tool_without_name.name = None;
        assert_ne!(
            fingerprint_message(&tool_with_empty_name),
            fingerprint_message(&tool_without_name)
        );
    }

    #[test]
    fn priced_reply_fingerprint_controls_the_first_delta_skip() {
        let base = vec![Message::system("SYSTEM"), Message::user("question")];
        let priced = Message::assistant("priced reply", None, Vec::new());
        let anchor = capture_usage_anchor_with_reply(&base, usage(100, 7), &priced).unwrap();
        assert_eq!(anchor.priced_reply_fp, Some(fingerprint_message(&priced)));

        let mut matching = base.clone();
        matching.push(priced.clone());
        matching.push(Message::assistant("unpriced follow-up", None, Vec::new()));
        assert_eq!(unpriced_delta(&matching, &anchor), &matching[3..]);

        let retried = Message::assistant("retried unpriced reply", None, Vec::new());
        let mut reordered = base;
        reordered.push(retried);
        reordered.push(priced);
        assert_eq!(unpriced_delta(&reordered, &anchor), &reordered[2..]);
    }

    #[test]
    fn anchor_without_reply_fingerprint_never_skips_an_assistant_row() {
        let mut messages = vec![Message::system("SYSTEM"), Message::user("question")];
        let anchor = capture_usage_anchor(&messages, usage(100, 7)).unwrap();
        assert_eq!(anchor.priced_reply_fp, None);
        messages.push(Message::assistant("unpriced reply", None, Vec::new()));
        assert_eq!(unpriced_delta(&messages, &anchor), &messages[2..]);
    }

    #[test]
    fn released_anchor_clears_the_priced_reply_fingerprint() {
        let messages = transcript();
        let reply = Message::assistant("discarded", None, Vec::new());
        let anchor = capture_usage_anchor_with_reply(&messages, usage(90, 10), &reply).unwrap();
        assert!(anchor.priced_reply_fp.is_some());
        let released = release_discarded_reply(&anchor, &messages).unwrap();
        assert_eq!(released.priced_reply_fp, None);
        assert!(released.prompt_only);
    }
}
