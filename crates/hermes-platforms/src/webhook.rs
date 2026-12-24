//! Normalized inbound webhook records shared by adapters and HTTP servers.

use hermes_security::Redactor;
use serde_json::Value;
use time::OffsetDateTime;

use crate::adapter::InboundMessage;

/// Maximum number of messages accepted in one inbound webhook batch.
pub const MAX_WEBHOOK_BATCH_MESSAGES: usize = 64;

/// Maximum number of payload elements inspected while normalizing one
/// inbound webhook batch (`MAX_WEBHOOK_BATCH_MESSAGES * 4`).
pub const MAX_WEBHOOK_INSPECTED_ITEMS: usize = MAX_WEBHOOK_BATCH_MESSAGES * 4;

/// Maximum length of a normalized inbound webhook event identifier, in bytes.
pub(crate) const MAX_WEBHOOK_EVENT_ID_BYTES: usize = 256;

/// Maximum inbound webhook text length accepted, in bytes (64 KiB).
pub(crate) const MAX_WEBHOOK_TEXT_BYTES: usize = 64 * 1024;

/// Characters of one inbound webhook text field an agent reads whole before a
/// visible, counted cut takes over (the tool-result limit).
pub const MAX_AGENT_TEXT_CHARS: usize = hermes_core::DEFAULT_RESULT_SIZE_CHARS;

/// Text a model reads from an inbound webhook payload.
///
/// Whole up to [`MAX_AGENT_TEXT_CHARS`]; past it both ends survive around a
/// visible, counted notice. An agent-readable payload is never silently
/// dropped for its size and never cut without a marker, so a reader always
/// sees at least as much as before the limit rose.
#[must_use]
pub fn agent_readable_text(text: &str) -> String {
    hermes_core::elide_long_text(text, MAX_AGENT_TEXT_CHARS, "WEBHOOK PAYLOAD")
}

/// One parsed platform message before transport-specific dispatch.
#[derive(Debug, Clone)]
pub struct InboundWebhook {
    /// Validated sender identifier, when supplied by the platform.
    pub sender_id: Option<String>,
    /// Validated reply channel, when supplied by the platform.
    pub channel_id: Option<String>,
    /// Platform session chat kind (`dm` or `group`).
    pub chat_type: Option<String>,
    /// Platform-reported chat kind used for approval gating.
    pub reported_chat_type: Option<String>,
    /// Provider event identifier used for delivery deduplication.
    pub event_id: Option<String>,
    /// Plain inbound message text.
    pub text: String,
    /// Provider timestamp, or the current UTC time when unavailable.
    pub timestamp: OffsetDateTime,
}

impl InboundWebhook {
    /// Convert a complete record into the shared adapter message contract.
    pub fn into_inbound_message(self, platform: &str) -> Option<InboundMessage> {
        Some(InboundMessage {
            platform: platform.to_owned(),
            channel_id: self.channel_id?,
            sender_id: self.sender_id?,
            text: self.text,
            timestamp: self.timestamp,
        })
    }
}

/// Reason a normalized inbound webhook payload was rejected during parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebhookParseError {
    /// The payload exceeded the inspected-element budget
    /// ([`MAX_WEBHOOK_INSPECTED_ITEMS`]).
    TooManyItems,
}

impl WebhookParseError {
    /// Stable, bounded validation detail suitable for an HTTP error response.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::TooManyItems => "webhook payload exceeds the inspected-item limit",
        }
    }
}

/// Result of bounded normalized webhook parsing.
pub type WebhookParseResult = Result<Vec<InboundWebhook>, WebhookParseError>;

/// Constant-time verification of a shared callback token.
#[must_use]
pub fn verify_webhook_token(secret: &[u8], supplied: &str) -> bool {
    !secret.is_empty()
        && !supplied.is_empty()
        && Redactor::constant_time_eq(secret, supplied.as_bytes())
}

/// Constant-time verification of an `Authorization: Bearer` callback.
#[must_use]
pub fn verify_webhook_bearer(secret: &[u8], header: &str) -> bool {
    bearer_token(header).is_some_and(|token| verify_webhook_token(secret, token))
}

/// Trim a provider event ID and length-prefix it by its canonical conversation.
pub(crate) fn scoped_event_id(scope: &str, value: Option<&Value>) -> Option<String> {
    let provider_id = bounded_event_id_value(value)?;
    let provider_id = provider_id.trim();
    let event_id = format!("{}:{scope}:{provider_id}", scope.len());
    (event_id.len() <= MAX_WEBHOOK_EVENT_ID_BYTES && !event_id.chars().any(char::is_control))
        .then_some(event_id)
}

/// Parse a strict non-negative integer scalar into a canonical Unix timestamp.
fn strict_unix_timestamp(raw: Option<&Value>, divisor: i64) -> Option<OffsetDateTime> {
    let value = match raw? {
        Value::Number(number) => number.as_i64().filter(|value| *value >= 0)?,
        Value::String(text)
            if !text.is_empty()
                && text.len() <= 32
                && text.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            text.parse::<i64>().ok()?
        }
        _ => return None,
    };
    OffsetDateTime::from_unix_timestamp(value.checked_div(divisor)?).ok()
}

/// Parse a strict Unix-millisecond timestamp without a wall-clock fallback.
pub(crate) fn strict_unix_millis(raw: Option<&Value>) -> Option<OffsetDateTime> {
    strict_unix_timestamp(raw, 1_000)
}

/// Parse a strict Unix-second timestamp without a wall-clock fallback.
pub(crate) fn strict_unix_seconds(raw: Option<&Value>) -> Option<OffsetDateTime> {
    strict_unix_timestamp(raw, 1)
}

/// Parse strict Unix seconds or RFC3339, canonicalized to whole seconds.
pub(crate) fn strict_unix_seconds_or_rfc3339(raw: Option<&Value>) -> Option<OffsetDateTime> {
    if let Some(timestamp) = strict_unix_seconds(raw) {
        return Some(timestamp);
    }
    let parsed = OffsetDateTime::parse(
        raw?.as_str()?,
        &time::format_description::well_known::Rfc3339,
    )
    .ok()?;
    let seconds = parsed.unix_timestamp();
    if seconds < 0 {
        return None;
    }
    OffsetDateTime::from_unix_timestamp(seconds).ok()
}

/// Reason a plain-text webhook echo value is unsafe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EchoTokenError {
    /// The value is empty or contains only whitespace.
    Empty,
    /// The value exceeds the shared character limit.
    TooLong,
    /// The value contains a control character.
    Control,
    /// The value contains an HTML-significant character.
    Html,
}

impl EchoTokenError {
    /// Stable validation detail suitable for an HTTP error response.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::Empty => "must not be empty",
            Self::TooLong => "must be at most 512 characters",
            Self::Control => "must not contain control characters",
            Self::Html => "must not contain HTML-significant characters",
        }
    }
}

/// Validate a bounded token echoed as plain text by a webhook handshake.
pub fn validate_echo_token(raw: &str) -> Result<String, EchoTokenError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(EchoTokenError::Empty);
    }
    if trimmed.chars().count() > 512 {
        return Err(EchoTokenError::TooLong);
    }
    if trimmed.chars().any(char::is_control) {
        return Err(EchoTokenError::Control);
    }
    if trimmed
        .chars()
        .any(|ch| matches!(ch, '<' | '>' | '&' | '"' | '\'' | '`'))
    {
        return Err(EchoTokenError::Html);
    }
    Ok(trimmed.to_owned())
}

pub(crate) fn sender_value(value: Option<&Value>) -> Option<String> {
    scalar_string(value).filter(|id| id.len() <= 128 && !id.chars().any(char::is_control))
}

pub(crate) fn event_id_value(value: Option<&Value>) -> Option<String> {
    scalar_string(value)
}

fn scalar_string(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(id) if !id.trim().is_empty() => Some(id.clone()),
        Value::Number(id) => Some(id.to_string()),
        _ => None,
    }
}

/// Extract the credential from an `Authorization: Bearer <token>` header.
///
/// The scheme is matched case-insensitively and the header must contain
/// exactly two whitespace-separated fields; malformed headers return `None`.
pub(crate) fn bearer_token(header: &str) -> Option<&str> {
    let mut fields = header.split_whitespace();
    let (Some(scheme), Some(token), None) = (fields.next(), fields.next(), fields.next()) else {
        return None;
    };
    scheme.eq_ignore_ascii_case("bearer").then_some(token)
}

/// Validate and bound a scalar webhook event identifier.
pub(crate) fn bounded_event_id_value(value: Option<&Value>) -> Option<String> {
    event_id_value(value).filter(|id| {
        !id.trim().is_empty()
            && id.len() <= MAX_WEBHOOK_EVENT_ID_BYTES
            && !id.chars().any(char::is_control)
    })
}

/// Return the non-empty, bounded text field of an inbound webhook payload.
pub(crate) fn bounded_text(value: Option<&Value>) -> Option<&str> {
    let text = value?.as_str()?;
    (!text.trim().is_empty() && text.len() <= MAX_WEBHOOK_TEXT_BYTES).then_some(text)
}

/// Return the non-empty text field of an inbound payload an agent reads.
///
/// Unlike [`bounded_text`] the text is never skipped for its size: it arrives
/// whole up to [`MAX_AGENT_TEXT_CHARS`] and, past that, as both ends around a
/// visible, counted notice.
pub(crate) fn agent_payload_text(value: Option<&Value>) -> Option<String> {
    let text = value?.as_str()?;
    (!text.trim().is_empty()).then(|| agent_readable_text(text))
}

/// Parse a Unix timestamp expressed in milliseconds, falling back to now.
pub(crate) fn unix_millis_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let millis = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    millis
        .and_then(|millis| OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000)?).ok())
        .unwrap_or_else(OffsetDateTime::now_utc)
}

pub(crate) fn session_chat_type(raw: Option<&str>) -> Option<String> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "dm" | "private" | "im" | "direct" | "oneonone" => Some("dm".to_owned()),
        "group" | "supergroup" | "channel" | "mpim" | "guild" | "meeting" => {
            Some("group".to_owned())
        }
        _ => None,
    }
}

pub(crate) fn reported_chat_type(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty()
        || trimmed.len() > 32
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return None;
    }
    let lowered = trimmed.to_ascii_lowercase();
    Some(match lowered.as_str() {
        "dm" | "im" | "direct" | "private" | "oneonone" | "one_on_one" => "private".to_owned(),
        other => other.to_owned(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn agent_readable_text_stays_whole_under_the_tool_result_limit() {
        let text = "p".repeat(MAX_AGENT_TEXT_CHARS);
        assert_eq!(agent_readable_text(&text), text);
        // Text the old 64 KiB normalizer cap dropped now arrives whole, so a
        // reader never sees less than before the limit rose.
        let over_old_cap = "q".repeat(MAX_WEBHOOK_TEXT_BYTES + 1);
        assert_eq!(agent_readable_text(&over_old_cap), over_old_cap);
    }

    #[test]
    fn agent_readable_text_past_the_limit_keeps_both_ends_and_a_marker() {
        let total = MAX_AGENT_TEXT_CHARS + 4_096;
        let text = format!("HEAD{}TAIL", "z".repeat(total - 8));
        let rendered = agent_readable_text(&text);
        assert!(
            rendered.chars().count() <= MAX_AGENT_TEXT_CHARS,
            "{}",
            rendered.chars().count()
        );
        assert!(rendered.starts_with("HEAD"), "{rendered}");
        assert!(rendered.ends_with("TAIL"), "{rendered}");
        assert!(
            rendered.contains("[WEBHOOK PAYLOAD TRUNCATED - ")
                && rendered.contains(" chars omitted out of "),
            "{rendered}"
        );
        // The notice's own counts describe exactly what is missing: the kept
        // `z` characters (a letter absent from the notice itself) plus the
        // reported omitted amount is the whole text.
        let notice = rendered
            .lines()
            .find(|line| line.contains("TRUNCATED"))
            .unwrap_or_default();
        let omitted: usize = notice
            .split("TRUNCATED - ")
            .nth(1)
            .unwrap_or_default()
            .split(" chars omitted")
            .next()
            .unwrap_or_default()
            .chars()
            .filter(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .unwrap_or_default();
        let kept = rendered.matches('z').count();
        assert_eq!(kept.saturating_add(omitted), total - 8);
    }

    #[test]
    fn agent_payload_text_skips_blank_but_never_oversized_values() {
        assert_eq!(agent_payload_text(None), None);
        assert_eq!(agent_payload_text(Some(&json!("   "))), None);
        assert_eq!(agent_payload_text(Some(&json!(42))), None);
        let oversized = json!("z".repeat(MAX_AGENT_TEXT_CHARS + 10));
        let rendered = agent_payload_text(Some(&oversized)).unwrap_or_default();
        assert!(rendered.contains("TRUNCATED"), "{rendered}");
    }
}
