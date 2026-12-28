#![forbid(unsafe_code)]

//! Pure-Rust Slack Socket Mode envelopes, acknowledgments, and interactive actions.
//!
//! Interactive callbacks are admit-controlled by an explicit clicker allowlist.
//! Bounded, redacted parsing and envelope-ID deduplication keep retries from
//! re-executing plugin actions.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use futures_util::{Sink, SinkExt, Stream, StreamExt};
use hermes_core::{
    ApprovalAudience, ApprovalChoice, HermesError, HermesResult, SecretScope, SessionId,
};
use hermes_security::{Redactor, SsrfPolicy};
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tokio::sync::{Semaphore, watch};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{Connector, client_async_tls_with_config};
use zeroize::Zeroizing;

use crate::telegram_media::sanitize_telegram_inline_text;
use hermes_platforms::{
    capped_attachment_notice, format_bytes, sanitize_attachment_field, skipped_attachment_notice,
};

/// Default maximum accepted size of a raw Slack Socket Mode envelope.
pub const MAX_SLACK_ENVELOPE_BYTES: usize = 256 * 1024;

/// Maximum number of actions accepted in one interactive callback.
pub const MAX_SLACK_ACTIONS: usize = 16;

/// Maximum serialized size of an optional acknowledgment payload.
pub const MAX_SLACK_ACK_PAYLOAD_BYTES: usize = 16 * 1024;

/// Maximum UTF-8 byte length of a Socket Mode envelope ID.
pub const MAX_SLACK_ENVELOPE_ID_BYTES: usize = 256;

/// Default number of completed envelope acknowledgments retained for deduplication.
pub const DEFAULT_MAX_SLACK_SEEN_ENVELOPES: usize = 1_024;

/// Maximum number of native Slack turns that may execute concurrently.
pub const MAX_CONCURRENT_SLACK_TURNS: usize = 16;
/// Maximum number of Unicode characters in one Slack message.
pub const MAX_SLACK_MESSAGE_CHARS: usize = 40_000;
/// Maximum accepted response from Slack message-delivery endpoints.
pub const MAX_SLACK_DELIVERY_RESPONSE_BYTES: usize = 64 * 1024;
/// Slack Web API endpoint used for native message delivery.
pub const SLACK_CHAT_POST_MESSAGE_URL: &str = "https://slack.com/api/chat.postMessage";

const SLACK_NATIVE_BUSY_NOTICE: &str =
    "Slack is busy with other requests. Please try again shortly.";
const SLACK_NATIVE_FAILURE_NOTICE: &str = "The request could not be completed.";
/// Fixed number of per-session turn-ordering stripes.
const SLACK_TURN_ORDER_STRIPES: usize = 64;
/// Maximum native turns admitted but not yet finished on one ordering stripe.
const MAX_PENDING_SLACK_TURNS_PER_STRIPE: usize = 4;
const SLACK_NATIVE_ACK_SEND_TIMEOUT: Duration = Duration::from_millis(2_500);
const SLACK_DELIVERY_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_SLACK_RESPONSE_URL_BYTES: usize = 16 * 1024;
const MAX_SLACK_SEEN_ENVELOPES_LIMIT: usize = 4_096;
const MAX_SLACK_CALLBACK_TYPE_BYTES: usize = 64;
const MAX_SLACK_ID_BYTES: usize = 256;
const MAX_SLACK_ACTION_VALUE_BYTES: usize = 4_096;
const MAX_SLACK_TRIGGER_ID_BYTES: usize = 512;
/// Slack's bot upload cap applied to inbound documents on top of the media cap.
pub const SLACK_MAX_DOCUMENT_BYTES: u64 = 20 * 1024 * 1024;
/// Default inbound media cap for native turns, in bytes.
///
/// Zero disables the user-configured cap for non-document kinds; documents
/// always keep [`SLACK_MAX_DOCUMENT_BYTES`] through [`slack_attachment_limit`],
/// and downloads still apply [`effective_slack_attachment_limit`].
pub const DEFAULT_MAX_INBOUND_MEDIA_BYTES: u64 = 128 * 1024 * 1024;
/// Absolute engineering backstop for one inbound Slack file.
///
/// This applies even when [`slack_attachment_limit`] reports `0` because
/// `max_inbound_media_bytes` disabled the user-configured non-document cap.
/// Normal large non-documents remain usable, while an uncapped multi-gigabyte
/// upload can never be buffered in memory.
pub const HARD_MAX_SLACK_INBOUND_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Minimum aggregate inbound attachment budget for one Slack turn.
///
/// A turn never buffers more than [`slack_turn_attachment_budget`] across all
/// `MAX_SLACK_EVENT_FILES` files, so sixteen 128 MiB attachments cannot
/// commit two gigabytes to one turn.
pub const MAX_SLACK_TURN_ATTACHMENT_BYTES: u64 = 128 * 1024 * 1024;
/// Dispatcher-wide aggregate inbound attachment budget across concurrent turns.
///
/// Every native turn executing under the dispatcher's turn pool shares this
/// global budget in addition to its own [`slack_turn_attachment_budget`]: the
/// bytes a turn downloads stay reserved against the global pool until the
/// turn finishes, so `MAX_CONCURRENT_SLACK_TURNS` concurrent turns cannot
/// jointly buffer a multiple-gigabyte aggregate. A reservation is always
/// released - on completion, failure, or cancellation of the turn - through
/// the RAII guard [`GlobalAttachmentReservation`].
/// [`SlackSocketDispatcher::with_global_attachment_budget`] may lower this
/// ceiling, but never raise it.
pub const MAX_SLACK_GLOBAL_ATTACHMENT_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum number of inbound files read from one event.
const MAX_SLACK_EVENT_FILES: usize = 16;
/// Maximum UTF-8 bytes retained as a downloaded text attachment preview.
const MAX_SLACK_ATTACHMENT_PREVIEW_BYTES: usize = 16 * 1024;
/// Maximum accepted byte length of one inbound file name.
const MAX_SLACK_FILE_NAME_BYTES: usize = 512;
/// Maximum accepted byte length of one inbound file mimetype.
const MAX_SLACK_MIME_TYPE_BYTES: usize = 128;
/// Timeout for one inbound file download attempt.
const SLACK_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
/// Attempts for a download failing with a timeout, 429, or 5xx status.
const SLACK_FILE_DOWNLOAD_ATTEMPTS: u32 = 3;
/// Backoff between download attempts, scaled by the attempt number.
const SLACK_FILE_RETRY_BACKOFF_MS: u64 = 1_500;
/// Maximum redirect hops for one inbound file download.
const MAX_SLACK_FILE_REDIRECTS: u32 = 3;
/// Header of the notice block naming skipped or capped inbound files.
const SLACK_ATTACHMENT_NOTICE_HEADER: &str = "[Slack attachment notice]";
/// Hosts the bot token may be sent to for inbound file downloads
/// (`files.slack.com`, Enterprise Grid `*.slack.com`, legacy `*.slack-files.com`).
const SLACK_FILE_CDN_HOSTS: &[&str] = &["slack.com", "slack-files.com"];
/// Suffixes of hosts the bot token may be sent to for inbound file downloads.
const SLACK_FILE_CDN_HOST_SUFFIXES: &[&str] = &[".slack.com", ".slack-files.com"];
/// Path roots Slack serves inbound files from.
const SLACK_FILE_PATH_ROOTS: &[&str] = &["files-pri", "files-tmb"];

/// Slack Socket Mode envelope type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SlackEnvelopeKind {
    /// Connection initialization notification.
    #[serde(rename = "hello")]
    Hello,
    /// Connection termination notification.
    #[serde(rename = "disconnect")]
    Disconnect,
    /// Events API callback.
    #[serde(rename = "events_api")]
    EventsApi,
    /// Interactive component callback.
    #[serde(rename = "interactive")]
    Interactive,
    /// Slash-command callback.
    #[serde(rename = "slash_commands")]
    SlashCommands,
    /// A newer or otherwise unrecognized envelope type.
    #[serde(rename = "unknown")]
    Unknown,
}

impl SlackEnvelopeKind {
    /// Stable Slack wire name for this envelope kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hello => "hello",
            Self::Disconnect => "disconnect",
            Self::EventsApi => "events_api",
            Self::Interactive => "interactive",
            Self::SlashCommands => "slash_commands",
            Self::Unknown => "unknown",
        }
    }

    fn from_wire(value: &str) -> Self {
        match value {
            "hello" => Self::Hello,
            "disconnect" => Self::Disconnect,
            "events_api" => Self::EventsApi,
            "interactive" => Self::Interactive,
            "slash_commands" => Self::SlashCommands,
            _ => Self::Unknown,
        }
    }
}

/// Why a Slack Socket Mode WebSocket session ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlackSocketStopReason {
    /// Slack sent a `disconnect` envelope.
    Disconnect,
    /// The peer closed the WebSocket, or the stream reached EOF.
    Closed,
    /// The caller requested shutdown through the watch signal.
    Shutdown,
}

/// Typed Slack Socket Mode envelope with its untrusted payload retained as JSON.
#[derive(Clone, PartialEq)]
pub struct SlackSocketEnvelope {
    /// Envelope ID used for acknowledgment and retry deduplication.
    ///
    /// Slack omits this on `hello` and may omit it on `disconnect`, represented by
    /// an empty string. Every other envelope kind requires a valid non-empty ID.
    pub envelope_id: String,
    /// Parsed envelope type.
    pub envelope_type: SlackEnvelopeKind,
    /// Whether Slack accepts an optional response payload with the acknowledgment.
    pub accepts_response_payload: bool,
    /// Zero-based retry attempt supplied by Slack, when present.
    pub retry_attempt: Option<u32>,
    /// Type-specific callback payload.
    pub payload: Value,
}

impl fmt::Debug for SlackSocketEnvelope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketEnvelope")
            .field("envelope_id", &"[REDACTED]")
            .field("envelope_type", &self.envelope_type)
            .field("accepts_response_payload", &self.accepts_response_payload)
            .field("retry_attempt", &self.retry_attempt)
            .field("payload", &"[REDACTED]")
            .finish()
    }
}

/// Slack Socket Mode acknowledgment.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct SlackSocketAck {
    /// ID of the envelope being acknowledged.
    pub envelope_id: String,
    /// Optional bounded response payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
}

impl fmt::Debug for SlackSocketAck {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketAck")
            .field("envelope_id", &"[REDACTED]")
            .field("payload", &self.payload.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl SlackSocketAck {
    /// Serialize this acknowledgment after revalidating its public fields.
    pub fn to_json(&self) -> HermesResult<String> {
        validate_envelope_id(&self.envelope_id)?;
        validate_ack_payload(self.payload.as_ref())?;
        serde_json::to_string(self).map_err(|_| {
            HermesError::Serialization(
                "failed to serialize Slack Socket Mode acknowledgment".to_owned(),
            )
        })
    }
}

/// Parse and validate a bounded Slack Socket Mode envelope.
///
/// Malformed JSON errors are deliberately generic and never echo the input.
pub fn parse_slack_socket_envelope(
    raw: &str,
    max_bytes: usize,
) -> HermesResult<SlackSocketEnvelope> {
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack Socket Mode envelope exceeds the {max_bytes}-byte limit"
        )));
    }
    let value: Value = serde_json::from_str(raw).map_err(|_| {
        HermesError::Protocol("Slack Socket Mode envelope is not valid JSON".to_owned())
    })?;
    let Value::Object(object) = value else {
        return Err(HermesError::Protocol(
            "Slack Socket Mode envelope must be a JSON object".to_owned(),
        ));
    };
    let raw_kind = object
        .get("type")
        .and_then(Value::as_str)
        .filter(|kind| !kind.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Protocol(
                "Slack Socket Mode envelope requires a non-empty string type".to_owned(),
            )
        })?;
    let envelope_type = SlackEnvelopeKind::from_wire(raw_kind);
    let envelope_id = match object.get("envelope_id") {
        Some(value) => {
            let id = value.as_str().ok_or_else(|| {
                HermesError::Protocol("Slack envelope_id must be a string".to_owned())
            })?;
            validate_envelope_id(id)?;
            id.to_owned()
        }
        None if matches!(
            envelope_type,
            SlackEnvelopeKind::Hello | SlackEnvelopeKind::Disconnect
        ) =>
        {
            String::new()
        }
        None => {
            return Err(HermesError::Protocol(
                "Slack envelope_id is required for this envelope type".to_owned(),
            ));
        }
    };
    let accepts_response_payload = match object.get("accepts_response_payload") {
        Some(value) => value.as_bool().ok_or_else(|| {
            HermesError::Protocol("Slack accepts_response_payload must be a boolean".to_owned())
        })?,
        None => false,
    };
    let retry_attempt = match object.get("retry_attempt") {
        Some(Value::Null) | None => None,
        Some(value) => {
            let attempt = value.as_u64().ok_or_else(|| {
                HermesError::Protocol(
                    "Slack retry_attempt must be a non-negative integer".to_owned(),
                )
            })?;
            Some(u32::try_from(attempt).map_err(|_| {
                HermesError::Protocol("Slack retry_attempt exceeds the supported range".to_owned())
            })?)
        }
    };
    let payload = object.get("payload").cloned().unwrap_or(Value::Null);
    Ok(SlackSocketEnvelope {
        envelope_id,
        envelope_type,
        accepts_response_payload,
        retry_attempt,
        payload,
    })
}

/// Build an acknowledgment with a validated envelope ID and bounded payload.
pub fn build_slack_socket_ack(
    envelope_id: impl Into<String>,
    payload: Option<Value>,
) -> HermesResult<SlackSocketAck> {
    let envelope_id = envelope_id.into();
    validate_envelope_id(&envelope_id)?;
    validate_ack_payload(payload.as_ref())?;
    Ok(SlackSocketAck {
        envelope_id,
        payload,
    })
}

fn validate_envelope_id(envelope_id: &str) -> HermesResult<()> {
    if envelope_id.trim().is_empty()
        || envelope_id.len() > MAX_SLACK_ENVELOPE_ID_BYTES
        || envelope_id.chars().any(is_unsafe_identifier_character)
    {
        return Err(HermesError::Validation(format!(
            "Slack envelope_id must be non-empty, at most {MAX_SLACK_ENVELOPE_ID_BYTES} bytes, and contain no whitespace, control, or invisible formatting characters"
        )));
    }
    Ok(())
}

fn validate_ack_payload(payload: Option<&Value>) -> HermesResult<()> {
    let Some(payload) = payload else {
        return Ok(());
    };
    let size = serde_json::to_vec(payload).map_err(|_| {
        HermesError::Serialization("failed to measure Slack acknowledgment payload".to_owned())
    })?;
    if size.len() > MAX_SLACK_ACK_PAYLOAD_BYTES {
        return Err(HermesError::Validation(format!(
            "Slack acknowledgment payload exceeds the {MAX_SLACK_ACK_PAYLOAD_BYTES}-byte limit"
        )));
    }
    Ok(())
}

fn is_unsafe_identifier_character(character: char) -> bool {
    character.is_control()
        || character.is_whitespace()
        || matches!(
            character,
            '\u{00AD}'
                | '\u{0085}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
                | '\u{E0000}'..='\u{E007F}'
        )
}

/// One sanitized action from a Slack interactive callback.
#[derive(Clone, PartialEq, Eq)]
pub struct SlackInteractiveAction {
    /// Action identifier used to select a registered plugin handler.
    pub action_id: String,
    /// Block Kit block identifier, or an empty string when omitted by Slack.
    pub block_id: String,
    /// Action value, or an empty string when this action type has no direct value.
    pub value: String,
    /// Slack action type from the action's `type` field.
    pub action_type: String,
}

impl fmt::Debug for SlackInteractiveAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackInteractiveAction")
            .field("action_id", &"[REDACTED]")
            .field("block_id", &"[REDACTED]")
            .field("value", &"[REDACTED]")
            .field("action_type", &"[REDACTED]")
            .finish()
    }
}

/// Sanitized identity and action context from a Slack interactive callback.
#[derive(Clone, PartialEq, Eq)]
pub struct SlackInteractiveEvent {
    /// Interactive callback type, such as `block_actions`.
    pub callback_type: String,
    /// Slack workspace or team ID.
    pub team_id: String,
    /// Slack channel ID.
    pub channel_id: String,
    /// ID of the user who triggered the callback.
    pub user_id: String,
    /// Slack trigger ID, or an empty string when omitted.
    pub trigger_id: String,
    /// Originating message timestamp, or an empty string when omitted.
    pub message_ts: String,
    /// Bounded list of sanitized actions.
    pub actions: Vec<SlackInteractiveAction>,
}

impl fmt::Debug for SlackInteractiveEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackInteractiveEvent")
            .field("callback_type", &self.callback_type)
            .field("team_id", &"[REDACTED]")
            .field("channel_id", &"[REDACTED]")
            .field("user_id", &"[REDACTED]")
            .field("trigger_id", &"[REDACTED]")
            .field("message_ts", &"[REDACTED]")
            .field("action_count", &self.actions.len())
            .finish()
    }
}

/// Parse a sanitized interactive event from an `interactive` Socket Mode envelope.
pub fn parse_slack_interactive_event(
    envelope: &SlackSocketEnvelope,
) -> HermesResult<SlackInteractiveEvent> {
    if envelope.envelope_type != SlackEnvelopeKind::Interactive {
        return Err(HermesError::Validation(
            "Slack interactive parsing requires an interactive envelope".to_owned(),
        ));
    }
    let payload = envelope.payload.as_object().ok_or_else(|| {
        HermesError::Protocol("Slack interactive payload must be a JSON object".to_owned())
    })?;
    let callback_type = required_sanitized_field(payload, "type", MAX_SLACK_CALLBACK_TYPE_BYTES)?;
    let team_id = required_identity(payload, "team", "team_id")?;
    let channel_id = required_identity(payload, "channel", "channel_id")?;
    let user_id = required_identity(payload, "user", "user_id")?;
    let trigger_id = optional_sanitized_field(payload, "trigger_id", MAX_SLACK_TRIGGER_ID_BYTES)?;
    let message_ts = optional_message_timestamp(payload)?;
    let raw_actions = match payload.get("actions") {
        Some(Value::Array(actions)) => actions.as_slice(),
        Some(_) => {
            return Err(HermesError::Protocol(
                "Slack interactive actions must be an array".to_owned(),
            ));
        }
        None if callback_type == "block_actions" => {
            return Err(HermesError::Protocol(
                "Slack block_actions payload requires an actions array".to_owned(),
            ));
        }
        None => &[],
    };
    if raw_actions.len() > MAX_SLACK_ACTIONS {
        return Err(HermesError::Validation(format!(
            "Slack interactive callback has {} actions; the limit is {MAX_SLACK_ACTIONS}",
            raw_actions.len()
        )));
    }
    let mut actions = Vec::with_capacity(raw_actions.len());
    for raw_action in raw_actions {
        actions.push(parse_interactive_action(raw_action)?);
    }
    Ok(SlackInteractiveEvent {
        callback_type,
        team_id,
        channel_id,
        user_id,
        trigger_id,
        message_ts,
        actions,
    })
}

fn parse_interactive_action(value: &Value) -> HermesResult<SlackInteractiveAction> {
    let object = value.as_object().ok_or_else(|| {
        HermesError::Protocol("Each Slack interactive action must be an object".to_owned())
    })?;
    Ok(SlackInteractiveAction {
        action_id: required_sanitized_field(object, "action_id", MAX_SLACK_ID_BYTES)?,
        block_id: optional_sanitized_field(object, "block_id", MAX_SLACK_ID_BYTES)?,
        value: optional_sanitized_value(object, "value", MAX_SLACK_ACTION_VALUE_BYTES)?,
        action_type: required_sanitized_field(object, "type", MAX_SLACK_CALLBACK_TYPE_BYTES)?,
    })
}

fn required_sanitized_field(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> HermesResult<String> {
    let raw = object.get(field).and_then(Value::as_str).ok_or_else(|| {
        HermesError::Protocol(format!(
            "Slack interactive field '{field}' must be a string"
        ))
    })?;
    required_sanitized_value(raw, field, max_bytes)
}

fn required_sanitized_value(raw: &str, field: &str, max_bytes: usize) -> HermesResult<String> {
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' exceeds the {max_bytes}-byte limit"
        )));
    }
    let sanitized = sanitize_telegram_inline_text(raw, max_bytes);
    let trimmed = sanitized.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' must not be empty after sanitization"
        )));
    }
    Ok(trimmed.to_owned())
}

fn optional_sanitized_field(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> HermesResult<String> {
    let Some(value) = object.get(field) else {
        return Ok(String::new());
    };
    let raw = value.as_str().ok_or_else(|| {
        HermesError::Protocol(format!(
            "Slack interactive field '{field}' must be a string when present"
        ))
    })?;
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' exceeds the {max_bytes}-byte limit"
        )));
    }
    let sanitized = sanitize_telegram_inline_text(raw, max_bytes);
    Ok(sanitized.trim().to_owned())
}

fn optional_sanitized_value(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> HermesResult<String> {
    let raw = match object.get(field) {
        Some(value) => value.as_str().ok_or_else(|| {
            HermesError::Protocol(format!(
                "Slack interactive field '{field}' must be a string when present"
            ))
        })?,
        None => return Ok(String::new()),
    };
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' exceeds the {max_bytes}-byte limit"
        )));
    }
    Ok(sanitize_telegram_inline_text(raw, max_bytes))
}

fn required_identity(
    payload: &Map<String, Value>,
    object_field: &str,
    scalar_field: &str,
) -> HermesResult<String> {
    let raw = payload
        .get(object_field)
        .and_then(Value::as_object)
        .and_then(|object| object.get("id"))
        .and_then(Value::as_str)
        .or_else(|| payload.get(scalar_field).and_then(Value::as_str))
        .ok_or_else(|| {
            HermesError::Protocol(format!(
                "Slack interactive payload requires an identifier in '{object_field}.id' or '{scalar_field}'"
            ))
        })?;
    required_sanitized_value(raw, scalar_field, MAX_SLACK_ID_BYTES)
}

fn optional_message_timestamp(payload: &Map<String, Value>) -> HermesResult<String> {
    let timestamp = payload
        .get("message")
        .and_then(Value::as_object)
        .and_then(|message| message.get("ts"))
        .or_else(|| payload.get("message_ts"));
    let Some(timestamp) = timestamp else {
        return Ok(String::new());
    };
    let timestamp = timestamp.as_str().ok_or_else(|| {
        HermesError::Protocol("Slack interactive message timestamp must be a string".to_owned())
    })?;
    if timestamp.len() > MAX_SLACK_CALLBACK_TYPE_BYTES {
        return Err(HermesError::Validation(format!(
            "Slack interactive message timestamp exceeds the {MAX_SLACK_CALLBACK_TYPE_BYTES}-byte limit"
        )));
    }
    let sanitized = sanitize_telegram_inline_text(timestamp, MAX_SLACK_CALLBACK_TYPE_BYTES);
    Ok(sanitized.trim().to_owned())
}

/// Fail-closed allowlist for Slack interactive clickers.
///
/// An empty `allowed_users` set denies every callback. `None` for channels or
/// teams adds no restriction; `Some` requires membership, so an explicitly empty
/// optional set also denies every callback.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct SlackClickerAllowlist {
    /// Explicitly allowed Slack user IDs.
    pub allowed_users: BTreeSet<String>,
    /// Optional Slack channel restriction.
    pub allowed_channels: Option<BTreeSet<String>>,
    /// Optional Slack team restriction.
    pub allowed_teams: Option<BTreeSet<String>>,
}

impl SlackClickerAllowlist {
    /// Create an allowlist from trimmed, non-empty user IDs.
    pub fn new<I, S>(allowed_users: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self {
            allowed_users: normalized_ids(allowed_users),
            allowed_channels: None,
            allowed_teams: None,
        }
    }

    /// Restrict callbacks to trimmed, non-empty channel IDs.
    pub fn with_channels<I, S>(mut self, allowed_channels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.allowed_channels = Some(normalized_ids(allowed_channels));
        self
    }

    /// Restrict callbacks to trimmed, non-empty team IDs.
    pub fn with_teams<I, S>(mut self, allowed_teams: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.allowed_teams = Some(normalized_ids(allowed_teams));
        self
    }

    /// Add one trimmed, non-empty user ID. Blank IDs are ignored.
    pub fn allow_user(&mut self, user_id: &str) {
        let user_id = user_id.trim();
        if !user_id.is_empty() {
            self.allowed_users.insert(user_id.to_owned());
        }
    }

    /// Whether the event's user, channel, and team satisfy this allowlist.
    pub fn is_allowed(&self, event: &SlackInteractiveEvent) -> bool {
        self.allows_identity(&event.user_id, &event.channel_id, &event.team_id)
    }

    fn allows_identity(&self, user_id: &str, channel_id: &str, team_id: &str) -> bool {
        let user_id = user_id.trim();
        if user_id.is_empty() || !self.allowed_users.contains(user_id) {
            return false;
        }
        let channel_allowed = self.allowed_channels.as_ref().is_none_or(|channels| {
            let channel_id = channel_id.trim();
            !channel_id.is_empty() && channels.contains(channel_id)
        });
        let team_allowed = self.allowed_teams.as_ref().is_none_or(|teams| {
            let team_id = team_id.trim();
            !team_id.is_empty() && teams.contains(team_id)
        });
        channel_allowed && team_allowed
    }
}

impl fmt::Debug for SlackClickerAllowlist {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackClickerAllowlist")
            .field("allowed_user_count", &self.allowed_users.len())
            .field(
                "allowed_channel_count",
                &self.allowed_channels.as_ref().map(BTreeSet::len),
            )
            .field(
                "allowed_team_count",
                &self.allowed_teams.as_ref().map(BTreeSet::len),
            )
            .finish()
    }
}

fn normalized_ids<I, S>(ids: I) -> BTreeSet<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    ids.into_iter()
        .filter_map(|id| {
            let id = id.as_ref().trim();
            (!id.is_empty()).then(|| id.to_owned())
        })
        .collect()
}

/// Asynchronous plugin interface for one or more Slack interactive actions.
#[async_trait::async_trait]
pub trait SlackActionHandler: Send + Sync {
    /// Handle one authorized action and optionally return a response payload.
    async fn handle_action(
        &self,
        event: &SlackInteractiveEvent,
        action: &SlackInteractiveAction,
    ) -> HermesResult<Option<Value>>;
}

/// Authorized native Slack input prepared for an asynchronous turn.
#[derive(Clone, PartialEq, Eq)]
pub struct SlackInboundTurn {
    /// Envelope identifier, provided for observability and durable deduplication.
    pub envelope_id: String,
    /// Native callback kind that produced this turn.
    pub envelope_kind: SlackEnvelopeKind,
    /// Shared-chat-compatible session identifier.
    pub session_id: SessionId,
    /// Workspace identifier, or an empty string when Slack did not supply one.
    pub team_id: String,
    /// Conversation identifier used for delivery.
    pub channel_id: String,
    /// Authorized sender identifier.
    pub user_id: String,
    /// Message text, or the slash command followed by its arguments.
    pub text: String,
    /// Normalized chat kind, or `None` when it cannot be determined.
    pub chat_type: Option<String>,
    /// Thread timestamp to preserve during delivery.
    pub thread_ts: Option<String>,
    /// Successfully downloaded attachments, bounded to metadata and small
    /// validated text previews so the turn handler can use them.
    pub downloaded_attachments: Vec<SlackDownloadedAttachment>,
    /// Audience that must be pinned before executing this turn.
    pub approval_audience: ApprovalAudience,
}

impl fmt::Debug for SlackInboundTurn {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackInboundTurn")
            .field("envelope_id", &"[REDACTED]")
            .field("envelope_kind", &self.envelope_kind)
            .field("session_id", &self.session_id)
            .field("team_id", &"[REDACTED]")
            .field("channel_id", &"[REDACTED]")
            .field("user_id", &"[REDACTED]")
            .field("text", &"[REDACTED]")
            .field("chat_type", &self.chat_type)
            .field("thread_ts", &"[REDACTED]")
            .field("downloaded_attachments", &self.downloaded_attachments.len())
            .field("approval_audience", &self.approval_audience)
            .finish()
    }
}

/// Asynchronous interface for executing an authorized native Slack turn.
///
/// Implementations must pin [`SlackInboundTurn::approval_audience`] on
/// [`SlackInboundTurn::session_id`] before execution and clear that pin afterward.
/// The approval runtime attaches its configured approver list to the pinned audience.
#[async_trait::async_trait]
pub trait SlackTurnHandler: Send + Sync {
    /// Execute one admitted turn and return the text to deliver to Slack.
    async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String>;
}

/// Production native-turn adapter over the shared gateway runtime.
pub struct SlackGatewayTurnHandler {
    agent: Arc<dyn crate::server::GatewayAgent>,
    controls: Arc<crate::server::TurnControls>,
    approval_broker: Arc<crate::server::GatewayApprovalBroker>,
}

impl SlackGatewayTurnHandler {
    /// Construct an adapter using the shared agent, turn controls, and approval broker.
    pub fn new(
        agent: Arc<hermes_agent::AIAgent>,
        controls: Arc<crate::server::TurnControls>,
        approval_broker: Arc<crate::server::GatewayApprovalBroker>,
    ) -> Self {
        Self {
            agent,
            controls,
            approval_broker,
        }
    }
}

struct SlackApprovalAudienceGuard {
    agent: Arc<dyn crate::server::GatewayAgent>,
    session_id: SessionId,
}

impl Drop for SlackApprovalAudienceGuard {
    fn drop(&mut self) {
        self.agent.clear_approval_audience(&self.session_id);
    }
}

#[async_trait::async_trait]
impl SlackTurnHandler for SlackGatewayTurnHandler {
    async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
        let prebooked = self.controls.begin(turn.session_id.clone())?;
        self.agent.create_session(&turn.session_id, "slack").await?;
        self.agent
            .set_approval_audience(&turn.session_id, turn.approval_audience.clone());
        let _audience_guard = SlackApprovalAudienceGuard {
            agent: Arc::clone(&self.agent),
            session_id: turn.session_id.clone(),
        };
        let output = crate::server::run_controlled_turn_prebooked_with_broker(
            Arc::clone(&self.agent),
            Arc::clone(&self.controls),
            Some(Arc::clone(&self.approval_broker)),
            turn.session_id.clone(),
            slack_turn_prompt(turn),
            None,
            prebooked,
        )
        .await?;
        Ok(output.content)
    }
}

/// Inbound Slack file kind derived from the reported mimetype.
///
/// The attachment limit only distinguishes documents - Slack's 20 MB bot
/// upload cap applies to them alone - mirroring the upstream size gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlackInboundFileKind {
    /// An `image/*` file.
    Image,
    /// An `audio/*` file.
    Audio,
    /// A `video/*` file.
    Video,
    /// Anything else, including unknown mimetypes.
    Document,
}

impl SlackInboundFileKind {
    /// Stable wire name of this kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Document => "document",
        }
    }

    /// Classify a reported mimetype; unknown or missing types are documents.
    pub fn from_mimetype(mimetype: &str) -> Self {
        if mimetype.starts_with("image/") {
            Self::Image
        } else if mimetype.starts_with("audio/") {
            Self::Audio
        } else if mimetype.starts_with("video/") {
            Self::Video
        } else {
            Self::Document
        }
    }
}

/// One inbound Slack file as reported by a message event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackInboundFile {
    /// Slack file identifier, or an empty string when the event omitted it.
    pub id: String,
    /// Sanitized, bounded uploader-controlled file name (possibly empty).
    pub name: String,
    /// Sanitized reported mimetype, or `unknown` when the event omitted it.
    pub mimetype: String,
    /// Reported byte size; `None` when missing or not a JSON integer.
    pub size: Option<u64>,
    /// `url_private_download` or `url_private` download URL.
    pub url: String,
}

impl SlackInboundFile {
    /// Human label for user-facing attachment notices.
    ///
    /// Falls back to the file id, then to a generic placeholder. The label is
    /// uploader-controlled, so mentions and Slack mrkdwn angle-bracket
    /// directives are neutralized: notices join turn text, and a crafted name
    /// must not render `@everyone`, `<!channel>`, `<@U123>`, or a spoofed
    /// `<https://host|label>` link.
    pub fn attachment_label(&self) -> String {
        let label = if !self.name.is_empty() {
            self.name.as_str()
        } else if !self.id.is_empty() {
            self.id.as_str()
        } else {
            "this attachment"
        };
        sanitize_attachment_field(label)
    }
}

/// One successfully downloaded inbound Slack file, bounded in memory.
///
/// Raw bytes are intentionally not retained after the download: the turn
/// carries bounded metadata and, for small text-like files, a validated UTF-8
/// preview. This keeps downloaded attachments visible to the turn handler
/// without preserving a multi-megabyte buffer for the life of the turn.
/// Uploader-controlled `name` and `mimetype` are neutralized through
/// `sanitize_attachment_field` when the DTO is built, so a crafted
/// `<!channel>.txt`, `<@U123>`, or `<https://evil|click>` value can never
/// survive into the turn prompt or an echoed notice as a live Slack mrkdwn
/// directive; the text preview stays readable file content and is
/// JSON-quoted by the prompt builder instead.
#[derive(Clone, PartialEq, Eq)]
pub struct SlackDownloadedAttachment {
    /// Slack file identifier, or an empty string when the event omitted it.
    pub id: String,
    /// Sanitized, bounded uploader-controlled file name (possibly empty).
    pub name: String,
    /// Sanitized reported mimetype, or `unknown` when the event omitted it.
    pub mimetype: String,
    /// File kind derived from the reported mimetype.
    pub kind: SlackInboundFileKind,
    /// Downloaded byte length.
    pub size: u64,
    /// Lowercase hexadecimal SHA-256 of the downloaded bytes.
    pub sha256: String,
    /// Validated UTF-8 preview for small text-like files.
    pub text_preview: Option<String>,
}

impl SlackDownloadedAttachment {
    fn from_download(file: &SlackInboundFile, kind: SlackInboundFileKind, bytes: &[u8]) -> Self {
        Self {
            id: file.id.clone(),
            // The retained name and mimetype are uploader-controlled and are
            // echoed into the turn prompt and notices, so `@` cannot mention
            // anyone and Slack mrkdwn angle-bracket directives are defanged
            // before the DTO is built. Kind classification and preview
            // validation keep reading the raw parsed values, which never
            // reach the prompt or a notice.
            name: sanitize_attachment_field(&file.name),
            mimetype: sanitize_attachment_field(&file.mimetype),
            kind,
            size: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            sha256: hex::encode(Sha256::digest(bytes)),
            text_preview: slack_attachment_text_preview(file, bytes),
        }
    }
}

impl fmt::Debug for SlackDownloadedAttachment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackDownloadedAttachment")
            .field("id", &"[REDACTED]")
            .field("name", &"[REDACTED]")
            .field("mimetype", &self.mimetype)
            .field("kind", &self.kind)
            .field("size", &self.size)
            .field("sha256", &self.sha256)
            .field(
                "text_preview_bytes",
                &self.text_preview.as_ref().map(String::len),
            )
            .finish()
    }
}

/// Whether a small downloaded file can be surfaced as a UTF-8 text preview.
fn slack_attachment_is_textual(file: &SlackInboundFile) -> bool {
    let mimetype = file
        .mimetype
        .split(';')
        .next()
        .map_or("", str::trim)
        .to_ascii_lowercase();
    if mimetype.starts_with("text/") {
        return true;
    }
    if matches!(
        mimetype.as_str(),
        "application/json"
            | "application/x-ndjson"
            | "application/xml"
            | "application/javascript"
            | "application/yaml"
            | "application/x-yaml"
            | "application/toml"
            | "application/sql"
            | "application/csv"
    ) {
        return true;
    }
    if mimetype.starts_with("image/")
        || mimetype.starts_with("audio/")
        || mimetype.starts_with("video/")
        || matches!(
            mimetype.as_str(),
            "application/pdf" | "application/zip" | "application/gzip" | "application/x-tar"
        )
    {
        return false;
    }
    let extension = file
        .name
        .rsplit_once('.')
        .map_or("", |(_, extension)| extension)
        .to_ascii_lowercase();
    matches!(
        extension.as_str(),
        "txt"
            | "md"
            | "csv"
            | "json"
            | "yaml"
            | "yml"
            | "toml"
            | "log"
            | "xml"
            | "html"
            | "htm"
            | "rs"
            | "py"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "css"
            | "sql"
            | "sh"
    )
}

/// Return a validated UTF-8 preview for a small text-like downloaded file.
fn slack_attachment_text_preview(file: &SlackInboundFile, bytes: &[u8]) -> Option<String> {
    if bytes.is_empty()
        || bytes.len() > MAX_SLACK_ATTACHMENT_PREVIEW_BYTES
        || !slack_attachment_is_textual(file)
    {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    (!text.contains('\0')).then(|| text.to_owned())
}

/// JSON-quote one uploader-controlled prompt field, with a fixed fallback.
fn slack_prompt_json_text(value: &str, fallback: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| format!("\"{fallback}\""))
}

/// Build the agent prompt for a turn, surfacing downloaded attachment metadata.
///
/// Uploader-controlled values are JSON-quoted so a filename or preview cannot
/// spoof an attachment frame, and the name and mimetype are additionally run
/// through `sanitize_attachment_field` so a hand-built
/// [`SlackDownloadedAttachment`] cannot smuggle a live `@` mention or a
/// Slack mrkdwn angle-bracket directive into the model's context (the DTO
/// constructor already neutralizes both). The block stays bounded by the
/// per-turn byte budget plus at most one preview per file. Command captions
/// stay untouched so the leading `/` is never shifted off the command,
/// mirroring the notice rule; the typed attachments remain available on the
/// turn itself.
fn slack_turn_prompt(turn: &SlackInboundTurn) -> String {
    use std::fmt::Write as _;

    if turn.downloaded_attachments.is_empty() || turn.text.trim_start().starts_with('/') {
        return turn.text.clone();
    }
    let mut prompt = String::from("[Slack attachments downloaded]\n");
    for attachment in &turn.downloaded_attachments {
        let name =
            slack_prompt_json_text(&sanitize_attachment_field(&attachment.name), "attachment");
        let mimetype =
            slack_prompt_json_text(&sanitize_attachment_field(&attachment.mimetype), "unknown");
        let kind = attachment.kind.as_str();
        let size = attachment.size;
        let sha256 = attachment.sha256.as_str();
        let _ = writeln!(
            prompt,
            "- name={name}; mimetype={mimetype}; kind={kind}; bytes={size}; sha256={sha256}"
        );
        if let Some(preview) = attachment.text_preview.as_deref() {
            let preview = slack_prompt_json_text(preview, "[unavailable]");
            let _ = writeln!(prompt, "  text_preview={preview}");
        }
    }
    prompt.push('\n');
    prompt.push_str(&turn.text);
    prompt
}

/// Parse the bounded inbound file list of one message event.
///
/// At most `MAX_SLACK_EVENT_FILES` entries are read; malformed entries and
/// entries without a download URL are skipped, and a reported size counts
/// only when it is a JSON integer (so booleans, strings, floats, and negative
/// numbers read as unknown sizes and stay bounded by the streaming cap).
pub fn parse_slack_inbound_files(event: &Map<String, Value>) -> Vec<SlackInboundFile> {
    let Some(files) = event.get("files").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut parsed = Vec::new();
    for entry in files.iter().take(MAX_SLACK_EVENT_FILES) {
        let Some(object) = entry.as_object() else {
            continue;
        };
        let url = object
            .get("url_private_download")
            .and_then(Value::as_str)
            .filter(|url| !url.is_empty())
            .or_else(|| {
                object
                    .get("url_private")
                    .and_then(Value::as_str)
                    .filter(|url| !url.is_empty())
            });
        let Some(url) = url else {
            continue;
        };
        let id = object
            .get("id")
            .and_then(Value::as_str)
            .map_or_default(|id| {
                sanitize_telegram_inline_text(id, MAX_SLACK_ID_BYTES)
                    .trim()
                    .to_owned()
            });
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .map_or_default(|name| sanitize_telegram_inline_text(name, MAX_SLACK_FILE_NAME_BYTES));
        let mimetype = object
            .get("mimetype")
            .and_then(Value::as_str)
            .map(|mimetype| sanitize_telegram_inline_text(mimetype, MAX_SLACK_MIME_TYPE_BYTES))
            .filter(|mimetype| !mimetype.trim().is_empty())
            .unwrap_or_else(|| "unknown".to_owned());
        parsed.push(SlackInboundFile {
            id,
            name,
            mimetype,
            size: object.get("size").and_then(Value::as_u64),
            url: url.to_owned(),
        });
    }
    parsed
}

/// Configured byte limit for one inbound file of `kind`.
///
/// `max_inbound_media_bytes` of zero disables the user-configured cap for
/// non-document kinds; documents are additionally bounded by Slack's 20 MB bot
/// upload cap, so a document limit is `min(media cap, 20 MB)` when the cap is
/// enabled and exactly 20 MB when it is disabled. Download callers must use
/// [`effective_slack_attachment_limit`], which applies the absolute engineering
/// backstop to a disabled non-document cap.
pub fn slack_attachment_limit(kind: SlackInboundFileKind, max_inbound_media_bytes: u64) -> u64 {
    match kind {
        SlackInboundFileKind::Document => {
            if max_inbound_media_bytes == 0 {
                SLACK_MAX_DOCUMENT_BYTES
            } else {
                max_inbound_media_bytes.min(SLACK_MAX_DOCUMENT_BYTES)
            }
        }
        SlackInboundFileKind::Image | SlackInboundFileKind::Audio | SlackInboundFileKind::Video => {
            max_inbound_media_bytes
        }
    }
}

/// Effective streaming limit for one inbound file, including the hard backstop.
///
/// A user cap of zero leaves normal large non-documents usable, but it never
/// removes [`HARD_MAX_SLACK_INBOUND_FILE_BYTES`]; positive documents retain
/// Slack's 20 MB cap.
pub fn effective_slack_attachment_limit(
    kind: SlackInboundFileKind,
    max_inbound_media_bytes: u64,
) -> u64 {
    let configured = slack_attachment_limit(kind, max_inbound_media_bytes);
    if configured == 0 {
        HARD_MAX_SLACK_INBOUND_FILE_BYTES
    } else {
        configured.min(HARD_MAX_SLACK_INBOUND_FILE_BYTES)
    }
}

/// Aggregate inbound attachment budget for one turn.
///
/// The budget is at least [`MAX_SLACK_TURN_ATTACHMENT_BYTES`] and grows with a
/// larger configured per-file cap, but never beyond
/// [`HARD_MAX_SLACK_INBOUND_FILE_BYTES`]. It is shared by every file in one
/// event, so sixteen large attachments cannot each consume a full per-file cap.
pub fn slack_turn_attachment_budget(max_inbound_media_bytes: u64) -> u64 {
    max_inbound_media_bytes.clamp(
        MAX_SLACK_TURN_ATTACHMENT_BYTES,
        HARD_MAX_SLACK_INBOUND_FILE_BYTES,
    )
}

/// Streaming limit for one file after the remaining turn budget is applied.
fn slack_turn_file_limit(
    kind: SlackInboundFileKind,
    max_inbound_media_bytes: u64,
    remaining_turn_bytes: u64,
) -> u64 {
    effective_slack_attachment_limit(kind, max_inbound_media_bytes).min(remaining_turn_bytes)
}

/// Lock-free global inbound-attachment byte budget shared by all turns.
///
/// One [`SlackSocketDispatcher`] owns a single budget and shares it with every
/// spawned native-turn task, so the aggregate attachment bytes buffered across
/// all concurrent turns stay bounded by [`MAX_SLACK_GLOBAL_ATTACHMENT_BYTES`].
/// Reservations are granted through a compare-and-swap loop that never lets
/// the running total pass the ceiling, and are returned through a saturating
/// release that can never underflow, so a misbehaving or dropped turn can
/// never wedge the shared pool.
pub struct SlackGlobalAttachmentBudget {
    used: AtomicU64,
    limit: u64,
}

impl SlackGlobalAttachmentBudget {
    /// Construct the dispatcher-wide default budget of
    /// [`MAX_SLACK_GLOBAL_ATTACHMENT_BYTES`].
    pub fn new() -> Self {
        Self::with_limit(MAX_SLACK_GLOBAL_ATTACHMENT_BYTES)
    }

    /// Construct a budget with an explicit ceiling.
    fn with_limit(limit: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            limit,
        }
    }

    /// Total byte ceiling of this budget.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Bytes currently reserved by in-flight downloads and active turns.
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Acquire)
    }

    /// Bytes still available under the ceiling.
    pub fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.used())
    }

    /// Reserve up to `requested` bytes, returning the amount granted.
    ///
    /// The grant is capped by whatever budget remains at reservation time, so
    /// concurrent turns competing for the shared pool can never jointly
    /// reserve more than the ceiling, and a saturated budget grants nothing.
    fn acquire(&self, requested: u64) -> u64 {
        let mut current = self.used.load(Ordering::Acquire);
        loop {
            let remaining = self.limit.saturating_sub(current);
            if remaining == 0 {
                return 0;
            }
            let granted = requested.min(remaining);
            match self.used.compare_exchange_weak(
                current,
                current.saturating_add(granted),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return granted,
                Err(actual) => current = actual,
            }
        }
    }

    /// Return previously reserved bytes to the pool.
    ///
    /// The subtraction saturates at zero, so a double release or an over
    /// release can never wrap the counter past the ceiling.
    fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut current = self.used.load(Ordering::Acquire);
        loop {
            let next = current.saturating_sub(bytes);
            match self.used.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }
}

impl Default for SlackGlobalAttachmentBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for SlackGlobalAttachmentBudget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackGlobalAttachmentBudget")
            .field("used", &self.used())
            .field("limit", &self.limit)
            .finish()
    }
}

/// RAII reservation of global inbound-attachment bytes for one native turn.
///
/// The dispatcher opens one reservation per turn while it holds a global turn
/// permit. Bytes are reserved upfront, before a download opens, for at most the
/// per-file limit narrowed by the remaining turn and global budgets; once the
/// actual download size is known, the over-reservation is returned while the
/// downloaded bytes stay held - they count against the global pool until the
/// turn finishes, mirroring the per-turn budget accounting. Dropping the guard
/// always releases every held byte, so a turn that completes, fails, or is
/// cancelled mid-flight can never leak global budget.
pub struct GlobalAttachmentReservation {
    budget: Arc<SlackGlobalAttachmentBudget>,
    held: u64,
}

impl GlobalAttachmentReservation {
    /// Open an empty reservation against the shared global budget.
    fn new(budget: Arc<SlackGlobalAttachmentBudget>) -> Self {
        Self { budget, held: 0 }
    }

    /// Bytes this reservation currently holds against the global budget.
    pub fn held(&self) -> u64 {
        self.held
    }

    /// Total byte ceiling of the shared global budget.
    pub fn limit(&self) -> u64 {
        self.budget.limit()
    }

    /// Bytes still available under the shared global budget.
    pub fn remaining(&self) -> u64 {
        self.budget.remaining()
    }

    /// Reserve up to `requested` bytes for one download, returning the grant.
    fn reserve(&mut self, requested: u64) -> u64 {
        let granted = self.budget.acquire(requested);
        self.held = self.held.saturating_add(granted);
        granted
    }

    /// Return `bytes` of this reservation to the shared global budget.
    ///
    /// Releasing more than this reservation holds returns only what it holds,
    /// so one turn can never give back bytes another turn is still holding.
    fn release(&mut self, bytes: u64) {
        let returned = bytes.min(self.held);
        self.budget.release(returned);
        self.held -= returned;
    }
}

impl Drop for GlobalAttachmentReservation {
    fn drop(&mut self) {
        self.budget.release(self.held);
    }
}

impl fmt::Debug for GlobalAttachmentReservation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GlobalAttachmentReservation")
            .field("held", &self.held)
            .field("budget_limit", &self.limit())
            .finish_non_exhaustive()
    }
}

/// Pre-download size-gate decision for one inbound file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlackAttachmentSizeGate {
    /// The reported size is within the limit (or unknown and not a document),
    /// so the download may open, bounded while streaming.
    Download,
    /// The file is over the limit, or a document whose size is missing, so
    /// the download must not open.
    Skip,
}

/// Gate one inbound file on its reported size before the download opens.
///
/// A known size over a positive limit skips the file, and a document with a
/// missing or zero reported size skips too (unknown-size documents stay
/// skipped); a missing or understated size for any other file is still
/// bounded by the streaming cap while the body is read. Rust intentionally
/// fails closed when composing parsing with this gate: Slack sizes that are
/// strings (`"4096"`), booleans (`true`), negative numbers (`-5`), or floats
/// (`1.5`) deserialize as `None`, so a document with such a malformed size is
/// skipped rather than trusted.
pub fn gate_slack_inbound_file(
    kind: SlackInboundFileKind,
    size: Option<u64>,
    limit: u64,
) -> SlackAttachmentSizeGate {
    if matches!(kind, SlackInboundFileKind::Document) && size.is_none_or(|size| size == 0) {
        return SlackAttachmentSizeGate::Skip;
    }
    if let Some(size) = size.filter(|size| *size > 0)
        && limit > 0
        && size > limit
    {
        return SlackAttachmentSizeGate::Skip;
    }
    SlackAttachmentSizeGate::Download
}

/// Fail-closed outcome of one inbound Slack file download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlackFileDownloadError {
    /// The streaming cap stopped the body; `limit` is the cap that was enforced.
    TooLarge {
        /// The byte limit that rejected the body.
        limit: u64,
    },
    /// Slack answered HTML (a sign-in page) instead of file bytes.
    Html,
    /// The endpoint answered a non-successful HTTP status.
    Status(u16),
    /// The URL, or a redirect target, failed SSRF or shape validation.
    UnsafeUrl,
    /// The URL, or a redirect target, left Slack's file CDN.
    NotCdnUrl,
    /// The download followed more than three redirects.
    TooManyRedirects,
    /// A transport failure that is not a timeout.
    Transport,
    /// A transport timeout.
    Timeout,
}

impl fmt::Display for SlackFileDownloadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::TooLarge { .. } => "Slack file download exceeded the attachment limit",
            Self::Html => "Slack returned HTML instead of file bytes",
            Self::Status(_) => "Slack file download returned an HTTP error",
            Self::UnsafeUrl => "Blocked unsafe Slack file URL (SSRF protection)",
            Self::NotCdnUrl => "Blocked non-Slack-CDN file URL (token-exfiltration protection)",
            Self::TooManyRedirects => "Too many Slack file redirects (maximum 3)",
            Self::Transport => "Slack file download transport failure",
            Self::Timeout => "Slack file download timed out",
        };
        formatter.write_str(message)
    }
}

/// Verdict for a URL offered as a Slack inbound file download target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlackFileUrlVerdict {
    /// A Slack file-CDN URL the bot token may be sent to.
    FileUrl,
    /// A Slack host answering with its root path (a sign-in redirect).
    SigninRedirect,
    /// A URL outside Slack's file CDN.
    NotCdnUrl,
    /// A malformed or unsafe URL.
    Unsafe,
}

/// Classify a download URL before the bot token is attached.
///
/// Production URLs must be credential-free HTTPS on port 443 of a Slack CDN
/// host with a Slack file route (`/files-pri/...` or `/files-tmb/...` read
/// the way Slack's router reads it: percent-decoded, `\` as `/`, `;params`
/// dropped, and no dot segments). A Slack host answering its root path is a
/// sign-in redirect; everything else off the CDN would exfiltrate the token.
/// Loopback URLs are accepted only for the loopback test client.
fn classify_slack_file_url(url: &reqwest::Url, allow_loopback: bool) -> SlackFileUrlVerdict {
    if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
        return SlackFileUrlVerdict::Unsafe;
    }
    if allow_loopback {
        let loopback = url.host_str().is_some_and(|host| {
            host.trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| address.is_loopback())
        });
        if !loopback || !matches!(url.scheme(), "http" | "https") {
            return SlackFileUrlVerdict::Unsafe;
        }
        return SlackFileUrlVerdict::FileUrl;
    }
    if url.scheme() != "https" || url.port().is_some_and(|port| port != 443) {
        return SlackFileUrlVerdict::Unsafe;
    }
    let Some(host) = url.domain() else {
        return SlackFileUrlVerdict::NotCdnUrl;
    };
    let host = host.trim_end_matches('.');
    let slack_host = SLACK_FILE_CDN_HOSTS.contains(&host)
        || SLACK_FILE_CDN_HOST_SUFFIXES
            .iter()
            .any(|suffix| host.ends_with(suffix));
    if !slack_host {
        return SlackFileUrlVerdict::NotCdnUrl;
    }
    if is_slack_file_path(url.path()) {
        SlackFileUrlVerdict::FileUrl
    } else if matches!(url.path(), "" | "/") {
        SlackFileUrlVerdict::SigninRedirect
    } else {
        SlackFileUrlVerdict::NotCdnUrl
    }
}

/// Whether `path` is a Slack file route (`/files-pri/...` or `/files-tmb/...`).
///
/// The path is read the way Slack's router reads it: percent-decoded, with
/// `\` treated as `/` and `;parameters` dropped from each segment below the
/// root. Dot segments are rejected after that normalization, and the root
/// itself must match exactly.
fn is_slack_file_path(path: &str) -> bool {
    let decoded = percent_decode_lossy(path);
    let collapsed = collapse_slashes(&decoded);
    let trimmed = collapsed.trim_start_matches('/');
    let Some((root, rest)) = trimmed.split_once('/') else {
        return false;
    };
    if !SLACK_FILE_PATH_ROOTS.contains(&root) {
        return false;
    }
    let stripped = strip_semicolon_params(rest);
    let mut any_segment = false;
    for segment in stripped.split('/') {
        if segment == "." || segment == ".." {
            return false;
        }
        if !segment.is_empty() {
            any_segment = true;
        }
    }
    any_segment
}

/// Percent-decode `%XX` escapes, leaving invalid escapes as written.
fn percent_decode_lossy(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut decoded: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) = (
                hexadecimal_value(bytes[index + 1]),
                hexadecimal_value(bytes[index + 2]),
            )
        {
            decoded.push(high * 16 + low);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Value of one hexadecimal digit, or `None` for any other byte.
const fn hexadecimal_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Collapse runs of `/` and `\` into single `/` separators.
fn collapse_slashes(decoded: &str) -> String {
    let mut collapsed = String::with_capacity(decoded.len());
    let mut previous_was_separator = false;
    for character in decoded.chars() {
        if character == '/' || character == '\\' {
            if !previous_was_separator {
                collapsed.push('/');
            }
            previous_was_separator = true;
        } else {
            collapsed.push(character);
            previous_was_separator = false;
        }
    }
    collapsed
}

/// Drop `;parameters` from every segment below the file root.
fn strip_semicolon_params(rest: &str) -> String {
    let mut stripped = String::with_capacity(rest.len());
    let mut in_parameters = false;
    for character in rest.chars() {
        if in_parameters {
            if character == '/' {
                in_parameters = false;
                stripped.push('/');
            }
            continue;
        }
        if character == ';' {
            in_parameters = true;
            continue;
        }
        stripped.push(character);
    }
    stripped
}

/// Parse and validate the initial URL of an inbound file download.
fn validate_slack_file_url(
    raw: &str,
    allow_loopback: bool,
) -> Result<reqwest::Url, SlackFileDownloadError> {
    if raw.is_empty()
        || raw.len() > MAX_SLACK_RESPONSE_URL_BYTES
        || raw.trim() != raw
        || raw.contains(['\r', '\n'])
    {
        return Err(SlackFileDownloadError::UnsafeUrl);
    }
    let url = reqwest::Url::parse(raw).map_err(|_| SlackFileDownloadError::UnsafeUrl)?;
    match classify_slack_file_url(&url, allow_loopback) {
        SlackFileUrlVerdict::FileUrl => Ok(url),
        SlackFileUrlVerdict::NotCdnUrl | SlackFileUrlVerdict::SigninRedirect => {
            Err(SlackFileDownloadError::NotCdnUrl)
        }
        SlackFileUrlVerdict::Unsafe => Err(SlackFileDownloadError::UnsafeUrl),
    }
}

/// The user-facing notice for a download failure that names the file.
///
/// Streaming-cap stops are narrated by [`capped_attachment_notice`] instead;
/// failures without a notice are logged only.
fn slack_download_failure_notice(label: &str, error: &SlackFileDownloadError) -> Option<String> {
    match error {
        SlackFileDownloadError::Html => Some(format!(
            "Slack attachment access failed for {label}: Slack returned an HTML/login or \
             non-media response. This usually means a scope, auth, or file-permission problem."
        )),
        SlackFileDownloadError::Status(401) => Some(format!(
            "Slack attachment access failed for {label} with HTTP 401. The bot token is not \
             authorized for this file."
        )),
        SlackFileDownloadError::Status(403) => Some(format!(
            "Slack attachment access failed for {label} with HTTP 403. The bot likely lacks \
             permission or scope to read this file."
        )),
        SlackFileDownloadError::Status(404) => Some(format!(
            "Slack attachment {label} returned HTTP 404 and is no longer reachable."
        )),
        _ => None,
    }
}

/// Notice line for a file refused by the aggregate per-turn attachment budget.
fn turn_attachment_budget_notice(label: &str, budget: u64) -> String {
    let budget = format_bytes(budget);
    format!(
        "Slack attachment {label} was not downloaded: the {budget} per-turn inbound attachment \
         budget would be exceeded."
    )
}

/// Notice line for a file refused by the dispatcher-wide global budget.
///
/// `label` is already neutralized by [`SlackInboundFile::attachment_label`],
/// so a crafted file name cannot smuggle a mention or a Slack mrkdwn directive
/// into the notice.
fn global_attachment_budget_notice(label: &str, budget: u64) -> String {
    let budget = format_bytes(budget);
    format!(
        "Slack attachment {label} was not downloaded: the {budget} global inbound attachment \
         budget shared across concurrent turns would be exceeded."
    )
}

/// Gate, download, and narrate one event's inbound files onto the turn text.
///
/// Every file is first gated on its reported size, so an over-limit file is
/// skipped before the download opens; admitted files stream under
/// [`effective_slack_attachment_limit`] so a missing or understated size cannot
/// buffer unbounded bytes. The per-file caps are then shared through
/// [`slack_turn_attachment_budget`], so the files in one event cannot jointly
/// retain more than the turn budget, and through the dispatcher-wide
/// [`SlackGlobalAttachmentBudget`] carried by `reservation`, so the turns
/// currently executing under the dispatcher's turn pool cannot jointly buffer
/// more than [`MAX_SLACK_GLOBAL_ATTACHMENT_BYTES`]: each download reserves its
/// narrowed limit upfront against the global pool, returns the over-reservation
/// once the real byte count is known, and keeps the downloaded bytes reserved
/// until the turn's reservation is dropped. A file that would exceed either
/// budget is skipped and named in a notice instead of being downloaded.
/// Successfully downloaded files are added as bounded
/// [`SlackDownloadedAttachment`] metadata on the turn. Skipped, capped, and
/// budget-refused files are named in a notice block prepended to the turn
/// text - never overwriting it - unless the text is a `/command` caption, which
/// stays the command: the notice is dropped (the skip is still logged) rather
/// than shifting the `/` off the turn's start.
#[allow(clippy::too_many_lines)]
async fn apply_inbound_attachment_notices(
    turn: &mut SlackInboundTurn,
    files: &[SlackInboundFile],
    delivery: &SlackWebClient,
    max_inbound_media_bytes: u64,
    reservation: &mut GlobalAttachmentReservation,
) {
    turn.downloaded_attachments.clear();
    if files.is_empty() {
        return;
    }
    let is_command_text = turn.text.trim_start().starts_with('/');
    let turn_budget = slack_turn_attachment_budget(max_inbound_media_bytes);
    let global_ceiling = reservation.limit();
    let mut turn_bytes_used = 0_u64;
    let mut notices = Vec::new();
    for file in files {
        let kind = SlackInboundFileKind::from_mimetype(&file.mimetype);
        let per_file_limit = effective_slack_attachment_limit(kind, max_inbound_media_bytes);
        let remaining_turn_bytes = turn_budget.saturating_sub(turn_bytes_used);
        let label = file.attachment_label();
        if remaining_turn_bytes == 0 {
            tracing::warn!(
                file = %label,
                kind = kind.as_str(),
                turn_budget,
                "skipping Slack inbound file after the turn attachment budget was exhausted"
            );
            notices.push(turn_attachment_budget_notice(&label, turn_budget));
            continue;
        }
        let remaining_global_bytes = reservation.remaining();
        if remaining_global_bytes == 0 {
            tracing::warn!(
                file = %label,
                kind = kind.as_str(),
                global_ceiling,
                "skipping Slack inbound file after the global attachment budget was exhausted"
            );
            notices.push(global_attachment_budget_notice(&label, global_ceiling));
            continue;
        }
        let turn_limit = slack_turn_file_limit(kind, max_inbound_media_bytes, remaining_turn_bytes);
        let limit = turn_limit.min(remaining_global_bytes);
        if matches!(
            gate_slack_inbound_file(kind, file.size, per_file_limit),
            SlackAttachmentSizeGate::Skip
        ) {
            tracing::warn!(
                file = %label,
                kind = kind.as_str(),
                limit = per_file_limit,
                reported_size = ?file.size,
                "skipping Slack inbound file over the attachment limit"
            );
            notices.push(skipped_attachment_notice(
                "Slack",
                &label,
                file.size,
                per_file_limit,
                &file.mimetype,
            ));
            continue;
        }
        if file
            .size
            .is_some_and(|reported| reported > 0 && reported > remaining_turn_bytes)
        {
            tracing::warn!(
                file = %label,
                kind = kind.as_str(),
                turn_budget,
                remaining_turn_bytes,
                reported_size = ?file.size,
                "skipping Slack inbound file over the remaining turn attachment budget"
            );
            notices.push(turn_attachment_budget_notice(&label, turn_budget));
            continue;
        }
        if file
            .size
            .is_some_and(|reported| reported > 0 && reported > remaining_global_bytes)
        {
            tracing::warn!(
                file = %label,
                kind = kind.as_str(),
                global_ceiling,
                remaining_global_bytes,
                reported_size = ?file.size,
                "skipping Slack inbound file over the remaining global attachment budget"
            );
            notices.push(global_attachment_budget_notice(&label, global_ceiling));
            continue;
        }
        // Reserve the narrowed limit upfront, before the download opens, so
        // the body streams against bytes this turn actually owns in the
        // dispatcher-wide pool. A concurrent turn may have consumed part of
        // the remaining budget in between; the grant then narrows the
        // streaming cap further, and an empty grant refuses the file.
        let granted = reservation.reserve(limit);
        if granted == 0 {
            tracing::warn!(
                file = %label,
                kind = kind.as_str(),
                global_ceiling,
                "skipping Slack inbound file after the global attachment budget was exhausted"
            );
            notices.push(global_attachment_budget_notice(&label, global_ceiling));
            continue;
        }
        match delivery.download_file_bytes(&file.url, granted).await {
            Ok(bytes) => {
                let downloaded = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
                // Return the over-reservation; the downloaded bytes stay
                // held against the global pool until the turn finishes.
                reservation.release(granted.saturating_sub(downloaded));
                turn_bytes_used = turn_bytes_used.saturating_add(downloaded).min(turn_budget);
                tracing::debug!(
                    file = %label,
                    bytes = bytes.len(),
                    remaining_turn_bytes = turn_budget.saturating_sub(turn_bytes_used),
                    remaining_global_bytes = reservation.remaining(),
                    "Slack inbound file downloaded under the attachment, turn, and global byte \
                     limits"
                );
                turn.downloaded_attachments
                    .push(SlackDownloadedAttachment::from_download(file, kind, &bytes));
            }
            Err(SlackFileDownloadError::TooLarge { limit }) => {
                // Nothing was retained, so the whole grant goes back.
                reservation.release(granted);
                if limit < turn_limit {
                    notices.push(global_attachment_budget_notice(&label, global_ceiling));
                } else if limit < per_file_limit {
                    notices.push(turn_attachment_budget_notice(&label, turn_budget));
                } else {
                    notices.push(capped_attachment_notice("Slack", &label, limit));
                }
            }
            Err(error) => {
                // Nothing was retained, so the whole grant goes back.
                reservation.release(granted);
                if let Some(notice) = slack_download_failure_notice(&label, &error) {
                    notices.push(notice);
                } else {
                    tracing::warn!(%error, file = %label, "Slack inbound file download failed");
                }
            }
        }
    }
    if notices.is_empty() || is_command_text {
        return;
    }
    let block = format!(
        "{SLACK_ATTACHMENT_NOTICE_HEADER}\n{}",
        notices
            .iter()
            .map(|notice| format!("- {notice}"))
            .collect::<Vec<String>>()
            .join("\n")
    );
    turn.text = if turn.text.is_empty() {
        block
    } else {
        format!("{block}\n\n{}", turn.text)
    };
}

struct SlackNativeWork {
    turn: SlackInboundTurn,
    response_url: Option<Zeroizing<String>>,
    inbound_files: Vec<SlackInboundFile>,
    max_inbound_media_bytes: u64,
    global_attachment_budget: Arc<SlackGlobalAttachmentBudget>,
}

/// One FIFO lane: the last queued turn's completion receiver and its depth.
struct SlackTurnStripe {
    /// Receiver for the completion of the stripe's most recently admitted turn.
    tail: std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
    /// Turns admitted on this stripe that have not finished yet.
    pending: AtomicUsize,
}

/// Fixed-size per-session FIFO ordering for native turns.
///
/// A turn's `ActiveTurn` lease ends when the agent returns, before the reply is
/// posted. Without a fence a later same-session turn could complete and post its
/// answer first, leaving the older reply to overwrite the visible conversation
/// order. Admission takes a ticket synchronously on the socket loop before the
/// turn is spawned, so arrival order - not task-scheduling order - defines the
/// chain, and the admission path never awaits. Stripes bound memory: a hash
/// collision serializes two unrelated sessions and shares this stripe's
/// admission cap, but never reorders one session's turns.
struct SlackTurnOrdering {
    stripes: [SlackTurnStripe; SLACK_TURN_ORDER_STRIPES],
}

impl SlackTurnOrdering {
    fn new() -> Self {
        Self {
            stripes: std::array::from_fn(|_| SlackTurnStripe {
                tail: std::sync::Mutex::new(None),
                pending: AtomicUsize::new(0),
            }),
        }
    }

    fn stripe_index(session_id: &SessionId) -> usize {
        let digest = Sha256::digest(session_id.as_str().as_bytes());
        usize::from(digest[0]) % SLACK_TURN_ORDER_STRIPES
    }

    /// Reserve the next FIFO position for `session_id` without awaiting.
    ///
    /// Returns `None` when the stripe already holds
    /// [`MAX_PENDING_SLACK_TURNS_PER_STRIPE`] unfinished turns, so the caller
    /// answers `turn_busy` without spawning a task or consuming a global turn
    /// permit.
    fn enqueue(self: &Arc<Self>, session_id: &SessionId) -> Option<SlackTurnTicket> {
        let stripe_index = Self::stripe_index(session_id);
        let stripe = &self.stripes[stripe_index];
        let mut tail = match stripe.tail.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if stripe.pending.load(Ordering::Acquire) >= MAX_PENDING_SLACK_TURNS_PER_STRIPE {
            return None;
        }
        stripe.pending.fetch_add(1, Ordering::AcqRel);
        let (done, waiting) = tokio::sync::oneshot::channel();
        let previous = tail.replace(waiting);
        drop(tail);
        Some(SlackTurnTicket {
            ordering: Arc::clone(self),
            stripe_index,
            previous,
            done: Some(done),
        })
    }
}

/// One admitted native turn's FIFO position on its ordering stripe.
///
/// The ticket carries the previous turn's completion receiver. It is dropped
/// after this turn's reply is delivered, or when the task is cancelled; either
/// way the next waiter is woken, so a failed turn can never deadlock the chain.
struct SlackTurnTicket {
    ordering: Arc<SlackTurnOrdering>,
    stripe_index: usize,
    previous: Option<tokio::sync::oneshot::Receiver<()>>,
    done: Option<tokio::sync::oneshot::Sender<()>>,
}

impl SlackTurnTicket {
    /// Wait for the previous turn on this stripe to release its ticket.
    async fn wait_for_turn(&mut self) {
        if let Some(previous) = self.previous.take() {
            // An error means the previous ticket was dropped (panic or
            // cancellation); either way that turn will not deliver a reply.
            let _ = previous.await;
        }
    }
}

impl Drop for SlackTurnTicket {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            let _ = done.send(());
        }
        self.ordering.stripes[self.stripe_index]
            .pending
            .fetch_sub(1, Ordering::AcqRel);
    }
}

struct SlackNativeTurns {
    handler: Arc<dyn SlackTurnHandler>,
    delivery: Arc<SlackWebClient>,
    bot_user_id: String,
    permits: Arc<Semaphore>,
    ordering: Arc<SlackTurnOrdering>,
    max_inbound_media_bytes: u64,
    global_attachment_budget: Arc<SlackGlobalAttachmentBudget>,
}

/// Authenticated, redirect-disabled client for native Slack replies.
#[derive(Clone)]
pub struct SlackWebClient {
    bot_token: Zeroizing<String>,
    chat_post_message_url: reqwest::Url,
    secret_scope: Arc<SecretScope>,
    allow_loopback: bool,
}

impl SlackWebClient {
    /// Construct a client for Slack's production `chat.postMessage` endpoint.
    pub fn new(bot_token: Zeroizing<String>, secret_scope: &SecretScope) -> HermesResult<Self> {
        let url = reqwest::Url::parse(SLACK_CHAT_POST_MESSAGE_URL)
            .map_err(|_| slack_protocol_error("invalid Slack message-delivery endpoint"))?;
        Self::build(bot_token, secret_scope, url, false)
    }

    /// Construct a client whose Web API base URL targets loopback for integration tests.
    #[doc(hidden)]
    pub fn with_loopback_api_base_for_test(
        bot_token: Zeroizing<String>,
        api_base: &str,
        secret_scope: &SecretScope,
    ) -> HermesResult<Self> {
        let endpoint = format!(
            "{}/api/chat.postMessage",
            api_base.trim().trim_end_matches('/')
        );
        let url = validate_slack_loopback_url(&endpoint)?;
        Self::build(bot_token, secret_scope, url, true)
    }

    fn build(
        bot_token: Zeroizing<String>,
        secret_scope: &SecretScope,
        chat_post_message_url: reqwest::Url,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        validate_slack_bot_token(&bot_token)?;
        let mut delivery_scope = secret_scope.clone();
        delivery_scope.set("SLACK_BOT_TOKEN", bot_token.as_str())?;
        Ok(Self {
            bot_token,
            chat_post_message_url,
            secret_scope: Arc::new(delivery_scope),
            allow_loopback,
        })
    }
}

impl fmt::Debug for SlackWebClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackWebClient")
            .field("bot_token", &"[REDACTED]")
            .field("chat_post_message_url", &"[REDACTED]")
            .field("allow_loopback", &self.allow_loopback)
            .finish_non_exhaustive()
    }
}

enum SeenEnvelope {
    InFlight(tokio::sync::watch::Receiver<Option<SlackSocketAck>>),
    Completed(SlackSocketAck),
}

#[derive(Default)]
struct SeenEnvelopes {
    order: VecDeque<String>,
    entries: BTreeMap<String, SeenEnvelope>,
}

impl SeenEnvelopes {
    fn insert_in_flight(
        &mut self,
        envelope_id: String,
        receiver: tokio::sync::watch::Receiver<Option<SlackSocketAck>>,
        max_seen_envelopes: usize,
    ) {
        self.order.push_back(envelope_id.clone());
        self.entries
            .insert(envelope_id, SeenEnvelope::InFlight(receiver));
        self.evict_completed(max_seen_envelopes);
    }

    fn complete(
        &mut self,
        envelope_id: &str,
        acknowledgement: SlackSocketAck,
        max_seen_envelopes: usize,
    ) {
        if matches!(
            self.entries.get(envelope_id),
            Some(SeenEnvelope::InFlight(_))
        ) {
            self.entries.insert(
                envelope_id.to_owned(),
                SeenEnvelope::Completed(acknowledgement),
            );
        }
        self.evict_completed(max_seen_envelopes);
    }

    fn evict_completed(&mut self, max_seen_envelopes: usize) {
        while self.entries.len() > max_seen_envelopes {
            let Some(position) = self.order.iter().position(|envelope_id| {
                matches!(
                    self.entries.get(envelope_id),
                    Some(SeenEnvelope::Completed(_))
                )
            }) else {
                break;
            };
            let Some(oldest) = self.order.remove(position) else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }
}

fn lock_seen(seen: &std::sync::Mutex<SeenEnvelopes>) -> std::sync::MutexGuard<'_, SeenEnvelopes> {
    match seen.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct InFlightGuard<'a> {
    seen: &'a std::sync::Mutex<SeenEnvelopes>,
    envelope_id: String,
    completion: tokio::sync::watch::Sender<Option<SlackSocketAck>>,
    neutral_acknowledgement: SlackSocketAck,
    max_seen_envelopes: usize,
    completed: bool,
}

impl InFlightGuard<'_> {
    fn complete(mut self, acknowledgement: SlackSocketAck) {
        self.finish(acknowledgement);
    }

    fn finish(&mut self, acknowledgement: SlackSocketAck) {
        {
            let mut seen = lock_seen(self.seen);
            seen.complete(
                &self.envelope_id,
                acknowledgement.clone(),
                self.max_seen_envelopes,
            );
        }
        let _ = self.completion.send(Some(acknowledgement));
        self.completed = true;
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.finish(self.neutral_acknowledgement.clone());
        }
    }
}

async fn wait_for_acknowledgement(
    mut receiver: tokio::sync::watch::Receiver<Option<SlackSocketAck>>,
    neutral_acknowledgement: SlackSocketAck,
) -> SlackSocketAck {
    loop {
        let completed = receiver.borrow_and_update().as_ref().cloned();
        if let Some(acknowledgement) = completed {
            return acknowledgement;
        }
        if receiver.changed().await.is_err() {
            return match receiver.borrow_and_update().as_ref() {
                Some(acknowledgement) => acknowledgement.clone(),
                None => neutral_acknowledgement,
            };
        }
    }
}

/// Allowlist-guarded dispatcher with window-bounded action deduplication.
///
/// Deduplication is window-limited to `max_seen_envelopes` entries, with
/// completed entries evicted in FIFO order. Concurrent retries share the
/// in-flight result without holding a lock across handler execution. In-flight
/// entries are retained until completion, even if that temporarily exceeds the
/// configured window.
pub struct SlackSocketDispatcher {
    allowlist: SlackClickerAllowlist,
    handlers: BTreeMap<String, Arc<dyn SlackActionHandler>>,
    native_turns: Option<SlackNativeTurns>,
    native_starts: std::sync::Mutex<BTreeMap<String, tokio::sync::oneshot::Sender<()>>>,
    max_seen_envelopes: usize,
    seen: std::sync::Mutex<SeenEnvelopes>,
}

impl SlackSocketDispatcher {
    /// Construct a dispatcher with explicit handlers and a bounded dedup window.
    ///
    /// `max_seen_envelopes` is clamped to `1..=4096`; zero cannot disable dedup.
    pub fn new(
        allowlist: SlackClickerAllowlist,
        handlers: BTreeMap<String, Arc<dyn SlackActionHandler>>,
        max_seen_envelopes: usize,
    ) -> Self {
        Self {
            allowlist,
            handlers,
            native_turns: None,
            native_starts: std::sync::Mutex::new(BTreeMap::new()),
            max_seen_envelopes: max_seen_envelopes.clamp(1, MAX_SLACK_SEEN_ENVELOPES_LIMIT),
            seen: std::sync::Mutex::new(SeenEnvelopes::default()),
        }
    }

    /// Enable native Events API and Slash Commands turns with bounded delivery.
    ///
    /// Every spawned turn task shares one dispatcher-wide
    /// [`SlackGlobalAttachmentBudget`] of
    /// [`MAX_SLACK_GLOBAL_ATTACHMENT_BYTES`] in addition to its per-turn
    /// attachment budget.
    pub fn with_native_turns(
        mut self,
        handler: Arc<dyn SlackTurnHandler>,
        delivery: Arc<SlackWebClient>,
        bot_user_id: impl Into<String>,
    ) -> HermesResult<Self> {
        let bot_user_id = bot_user_id.into();
        let bot_user_id = if bot_user_id.trim().is_empty() {
            String::new()
        } else {
            required_sanitized_value(&bot_user_id, "bot_user_id", MAX_SLACK_ID_BYTES)?
        };
        self.native_turns = Some(SlackNativeTurns {
            handler,
            delivery,
            bot_user_id,
            permits: Arc::new(Semaphore::new(MAX_CONCURRENT_SLACK_TURNS)),
            ordering: Arc::new(SlackTurnOrdering::new()),
            max_inbound_media_bytes: DEFAULT_MAX_INBOUND_MEDIA_BYTES,
            global_attachment_budget: Arc::new(SlackGlobalAttachmentBudget::new()),
        });
        Ok(self)
    }

    /// Set the inbound media cap applied to native turns' files.
    ///
    /// `max_inbound_media_bytes` of zero disables the user-configured cap for
    /// non-document kinds while retaining
    /// [`HARD_MAX_SLACK_INBOUND_FILE_BYTES`]; documents always keep
    /// [`SLACK_MAX_DOCUMENT_BYTES`] through [`slack_attachment_limit`]. Every
    /// event also shares [`slack_turn_attachment_budget`]. Configures the cap
    /// only when native turns are already enabled.
    pub fn with_inbound_media_cap(mut self, max_inbound_media_bytes: u64) -> Self {
        if let Some(native) = self.native_turns.as_mut() {
            native.max_inbound_media_bytes = max_inbound_media_bytes;
        }
        self
    }

    /// Set the dispatcher-wide inbound attachment byte budget.
    ///
    /// The budget bounds the aggregate attachment bytes downloaded by all
    /// concurrently active turns: a turn's downloaded bytes stay reserved
    /// against it until the turn finishes, so sixteen concurrent turns cannot
    /// jointly buffer a multiple-gigabyte aggregate. `budget_bytes` is
    /// clamped to `1..=MAX_SLACK_GLOBAL_ATTACHMENT_BYTES`; zero cannot
    /// disable the global bound, and values above the ceiling clamp to the
    /// ceiling. Configures the budget only when native turns are already
    /// enabled.
    pub fn with_global_attachment_budget(mut self, budget_bytes: u64) -> Self {
        if let Some(native) = self.native_turns.as_mut() {
            native.global_attachment_budget = Arc::new(SlackGlobalAttachmentBudget::with_limit(
                budget_bytes.clamp(1, MAX_SLACK_GLOBAL_ATTACHMENT_BYTES),
            ));
        }
        self
    }

    /// Register or replace one action handler after sanitizing its action ID.
    pub fn register_handler(
        &mut self,
        action_id: impl Into<String>,
        handler: Arc<dyn SlackActionHandler>,
    ) -> HermesResult<()> {
        let action_id =
            required_sanitized_value(&action_id.into(), "action_id", MAX_SLACK_ID_BYTES)?;
        self.handlers.insert(action_id, handler);
        Ok(())
    }

    /// Configured maximum number of cached envelope acknowledgments.
    pub fn max_seen_envelopes(&self) -> usize {
        self.max_seen_envelopes
    }

    /// Parse, deduplicate, authorize, and dispatch one raw Socket Mode envelope.
    ///
    /// `hello` and `disconnect` need no acknowledgment. Denied callbacks,
    /// unsupported actions, handler failures, and oversized handler responses all
    /// receive static, secret-free failure notices rather than internal errors.
    pub async fn handle_envelope_json(&self, raw: &str) -> HermesResult<Option<SlackSocketAck>> {
        self.handle_envelope_json_inner(raw, false).await
    }

    async fn handle_envelope_json_inner(
        &self,
        raw: &str,
        defer_native_start: bool,
    ) -> HermesResult<Option<SlackSocketAck>> {
        enum DispatchAttempt {
            New(tokio::sync::watch::Sender<Option<SlackSocketAck>>),
            Retry(tokio::sync::watch::Receiver<Option<SlackSocketAck>>),
        }

        let envelope = parse_slack_socket_envelope(raw, MAX_SLACK_ENVELOPE_BYTES)?;
        if matches!(
            envelope.envelope_type,
            SlackEnvelopeKind::Hello | SlackEnvelopeKind::Disconnect
        ) {
            return Ok(None);
        }
        let neutral_acknowledgement =
            neutral_acknowledgement(&envelope.envelope_id, "action_failed")?;
        let attempt = {
            let mut seen = lock_seen(&self.seen);
            match seen.entries.get(&envelope.envelope_id) {
                Some(SeenEnvelope::Completed(acknowledgement)) => {
                    return Ok(Some(acknowledgement.clone()));
                }
                Some(SeenEnvelope::InFlight(receiver)) => DispatchAttempt::Retry(receiver.clone()),
                None => {
                    let (completion, receiver) = tokio::sync::watch::channel(None);
                    seen.insert_in_flight(
                        envelope.envelope_id.clone(),
                        receiver,
                        self.max_seen_envelopes,
                    );
                    DispatchAttempt::New(completion)
                }
            }
        };
        let completion = match attempt {
            DispatchAttempt::Retry(receiver) => {
                let acknowledgement =
                    wait_for_acknowledgement(receiver, neutral_acknowledgement).await;
                return Ok(Some(acknowledgement));
            }
            DispatchAttempt::New(completion) => completion,
        };
        let guard = InFlightGuard {
            seen: &self.seen,
            envelope_id: envelope.envelope_id.clone(),
            completion,
            neutral_acknowledgement,
            max_seen_envelopes: self.max_seen_envelopes,
            completed: false,
        };
        match self.dispatch_envelope(&envelope, defer_native_start).await {
            Ok(Some(acknowledgement)) => {
                guard.complete(acknowledgement.clone());
                Ok(Some(acknowledgement))
            }
            outcome => outcome,
        }
    }

    /// Run a Slack Socket Mode session over a connected WebSocket.
    ///
    /// The loop reads frames until Slack sends a `disconnect` envelope, the
    /// peer closes the connection, the stream reaches EOF, or `shutdown`
    /// becomes `true`. Oversized text frames are skipped without invoking
    /// handlers; every other valid text frame is dispatched through
    /// [`Self::handle_envelope_json`].
    ///
    /// # Errors
    ///
    /// Returns an error when an envelope is invalid or a WebSocket send or
    /// receive operation fails.
    pub async fn run_slack_socket_session<S>(
        &self,
        mut socket: S,
        mut shutdown: watch::Receiver<bool>,
    ) -> HermesResult<SlackSocketStopReason>
    where
        S: Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
            + Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
            + Unpin,
    {
        let mut shutdown_wait = std::pin::pin!(wait_for_slack_socket_shutdown(&mut shutdown));
        loop {
            let message = tokio::select! {
                biased;
                () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                message = socket.next() => message,
            };
            let Some(message) = message else {
                return Ok(SlackSocketStopReason::Closed);
            };
            let message = message.map_err(|error| slack_socket_transport_error(&error))?;
            match message {
                Message::Text(text) => {
                    if text.len() > MAX_SLACK_ENVELOPE_BYTES {
                        tracing::warn!(
                            bytes = text.len(),
                            limit = MAX_SLACK_ENVELOPE_BYTES,
                            "skipping oversized Slack Socket Mode text frame"
                        );
                        continue;
                    }
                    let envelope_type =
                        parse_slack_socket_envelope(text.as_str(), MAX_SLACK_ENVELOPE_BYTES)?
                            .envelope_type;
                    let is_disconnect = envelope_type == SlackEnvelopeKind::Disconnect;
                    let is_native = matches!(
                        envelope_type,
                        SlackEnvelopeKind::EventsApi | SlackEnvelopeKind::SlashCommands
                    );
                    let acknowledgement = tokio::select! {
                        biased;
                        () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                        acknowledgement = self.handle_envelope_json_inner(text.as_str(), is_native) => acknowledgement,
                    }?;
                    if let Some(acknowledgement) = acknowledgement {
                        let envelope_id = acknowledgement.envelope_id.clone();
                        let result = tokio::select! {
                            biased;
                            () = &mut shutdown_wait => {
                                self.discard_unacknowledged_envelope(&envelope_id);
                                return Ok(SlackSocketStopReason::Shutdown);
                            }
                            result = send_slack_socket_ack(&mut socket, acknowledgement, is_native) => result,
                        };
                        if let Err(error) = result {
                            self.discard_unacknowledged_envelope(&envelope_id);
                            return Err(error);
                        }
                        if is_native {
                            self.release_native_turn(&envelope_id, true);
                        }
                    }
                    if is_disconnect {
                        return Ok(SlackSocketStopReason::Disconnect);
                    }
                }
                Message::Ping(payload) => {
                    tokio::select! {
                        biased;
                        () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                        result = socket.send(Message::Pong(payload)) => result,
                    }
                    .map_err(|error| slack_socket_transport_error(&error))?;
                }
                Message::Close(_) => {
                    tokio::select! {
                        biased;
                        () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                        _ = tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            socket.flush(),
                        ) => {}
                    }
                    return Ok(SlackSocketStopReason::Closed);
                }
                _ => {}
            }
        }
    }

    async fn dispatch_envelope(
        &self,
        envelope: &SlackSocketEnvelope,
        defer_native_start: bool,
    ) -> HermesResult<Option<SlackSocketAck>> {
        match envelope.envelope_type {
            SlackEnvelopeKind::Interactive => self.dispatch_interactive(envelope).await,
            SlackEnvelopeKind::EventsApi | SlackEnvelopeKind::SlashCommands => {
                self.dispatch_native_turn(envelope, defer_native_start)
            }
            SlackEnvelopeKind::Unknown => {
                build_slack_socket_ack(envelope.envelope_id.clone(), None).map(Some)
            }
            SlackEnvelopeKind::Hello | SlackEnvelopeKind::Disconnect => Ok(None),
        }
    }

    fn dispatch_native_turn(
        &self,
        envelope: &SlackSocketEnvelope,
        defer_native_start: bool,
    ) -> HermesResult<Option<SlackSocketAck>> {
        let Some(native) = self.native_turns.as_ref() else {
            return build_slack_socket_ack(envelope.envelope_id.clone(), None).map(Some);
        };
        let work = match envelope.envelope_type {
            SlackEnvelopeKind::EventsApi => self.native_event_work(native, envelope),
            SlackEnvelopeKind::SlashCommands => self.native_slash_work(native, envelope),
            _ => None,
        };
        let Some(work) = work else {
            return build_slack_socket_ack(envelope.envelope_id.clone(), None).map(Some);
        };
        // Reserve the session's FIFO position synchronously, before spawning,
        // so arrival order - not task scheduling - defines the reply chain.
        // The per-stripe cap fails closed without spawning or taking a global
        // permit; unrelated sessions are unaffected.
        let Some(ticket) = native.ordering.enqueue(&work.turn.session_id) else {
            return build_slack_socket_ack(
                envelope.envelope_id.clone(),
                Some(serde_json::json!({
                    "ok": false,
                    "error": "turn_busy",
                    "text": SLACK_NATIVE_BUSY_NOTICE,
                    "response_type": "ephemeral"
                })),
            )
            .map(Some);
        };
        let start = defer_native_start.then(|| {
            let (sender, receiver) = tokio::sync::oneshot::channel();
            let mut starts = match self.native_starts.lock() {
                Ok(starts) => starts,
                Err(poisoned) => poisoned.into_inner(),
            };
            starts.insert(envelope.envelope_id.clone(), sender);
            receiver
        });
        tokio::spawn(run_native_turn(
            Arc::clone(&native.handler),
            Arc::clone(&native.delivery),
            Arc::clone(&native.permits),
            ticket,
            work,
            start,
        ));
        build_slack_socket_ack(envelope.envelope_id.clone(), None).map(Some)
    }

    fn discard_unacknowledged_envelope(&self, envelope_id: &str) {
        {
            let mut seen = lock_seen(&self.seen);
            seen.entries.remove(envelope_id);
            seen.order.retain(|seen_id| seen_id != envelope_id);
        }
        self.release_native_turn(envelope_id, false);
    }

    fn release_native_turn(&self, envelope_id: &str, start: bool) {
        let sender = {
            let mut starts = match self.native_starts.lock() {
                Ok(starts) => starts,
                Err(poisoned) => poisoned.into_inner(),
            };
            starts.remove(envelope_id)
        };
        if start && let Some(sender) = sender {
            let _ = sender.send(());
        }
    }

    fn native_event_work(
        &self,
        native: &SlackNativeTurns,
        envelope: &SlackSocketEnvelope,
    ) -> Option<SlackNativeWork> {
        let payload = envelope.payload.as_object()?;
        let event = payload.get("event")?.as_object()?;
        let event_type = event.get("type")?.as_str()?;
        if !matches!(event_type, "message" | "app_mention")
            || event.get("bot_id").is_some_and(|value| !value.is_null())
            || event
                .get("subtype")
                .and_then(Value::as_str)
                .is_some_and(|subtype| !subtype.is_empty() && subtype != "thread_broadcast")
        {
            return None;
        }
        let user_id = native_required_field(event, "user", MAX_SLACK_ID_BYTES)?;
        if !native.bot_user_id.is_empty() && user_id == native.bot_user_id {
            return None;
        }
        let channel_id = native_required_field(event, "channel", MAX_SLACK_ID_BYTES)?;
        let team_id = native_optional_field(payload, "team_id", MAX_SLACK_ID_BYTES)
            .or_else(|| native_optional_field(event, "team", MAX_SLACK_ID_BYTES))
            .unwrap_or_default();
        if !self
            .allowlist
            .allows_identity(&user_id, &channel_id, &team_id)
        {
            return None;
        }
        let text = native_required_field(event, "text", MAX_SLACK_ENVELOPE_BYTES)?;
        let thread_ts = native_optional_field(event, "thread_ts", MAX_SLACK_CALLBACK_TYPE_BYTES);
        let chat_type = native_chat_type(event.get("channel_type"), &channel_id);
        let session_anchor =
            native_session_anchor(event, thread_ts.as_deref(), chat_type.as_deref());
        let thread_ts = match thread_ts {
            Some(timestamp) => Some(timestamp),
            None if event_type == "app_mention" => Some(native_required_field(
                event,
                "ts",
                MAX_SLACK_CALLBACK_TYPE_BYTES,
            )?),
            None => None,
        };
        Some(SlackNativeWork {
            turn: native_turn(
                envelope,
                team_id,
                channel_id,
                user_id,
                text,
                chat_type,
                thread_ts,
                session_anchor.as_deref(),
            ),
            response_url: None,
            inbound_files: parse_slack_inbound_files(event),
            max_inbound_media_bytes: native.max_inbound_media_bytes,
            global_attachment_budget: Arc::clone(&native.global_attachment_budget),
        })
    }

    fn native_slash_work(
        &self,
        native: &SlackNativeTurns,
        envelope: &SlackSocketEnvelope,
    ) -> Option<SlackNativeWork> {
        let payload = envelope.payload.as_object()?;
        let user_id = native_required_field(payload, "user_id", MAX_SLACK_ID_BYTES)?;
        if !native.bot_user_id.is_empty() && user_id == native.bot_user_id {
            return None;
        }
        let channel_id = native_required_field(payload, "channel_id", MAX_SLACK_ID_BYTES)?;
        let team_id =
            native_optional_field(payload, "team_id", MAX_SLACK_ID_BYTES).unwrap_or_default();
        if !self
            .allowlist
            .allows_identity(&user_id, &channel_id, &team_id)
        {
            return None;
        }
        let command = native_command(payload)?;
        let arguments =
            native_optional_field(payload, "text", MAX_SLACK_ENVELOPE_BYTES).unwrap_or_default();
        let text = if arguments.is_empty() {
            command
        } else {
            format!("{command} {arguments}")
        };
        let chat_type = native_chat_type(payload.get("channel_type"), &channel_id);
        let response_url =
            native_required_field(payload, "response_url", MAX_SLACK_RESPONSE_URL_BYTES)?;
        validate_slack_response_url(&response_url, native.delivery.allow_loopback).ok()?;
        Some(SlackNativeWork {
            turn: native_turn(
                envelope, team_id, channel_id, user_id, text, chat_type, None, None,
            ),
            response_url: Some(Zeroizing::new(response_url)),
            inbound_files: Vec::new(),
            max_inbound_media_bytes: native.max_inbound_media_bytes,
            global_attachment_budget: Arc::clone(&native.global_attachment_budget),
        })
    }

    async fn dispatch_interactive(
        &self,
        envelope: &SlackSocketEnvelope,
    ) -> HermesResult<Option<SlackSocketAck>> {
        let event = parse_slack_interactive_event(envelope)?;
        if !self.allowlist.is_allowed(&event) {
            return neutral_acknowledgement(&envelope.envelope_id, "action_not_allowed").map(Some);
        }
        let mut matched = false;
        let mut responses = Vec::new();
        for action in &event.actions {
            let Some(handler) = self.handlers.get(&action.action_id) else {
                continue;
            };
            matched = true;
            match handler.handle_action(&event, action).await {
                Ok(Some(response)) => responses.push(response),
                Ok(None) => {}
                Err(_) => {
                    return neutral_acknowledgement(&envelope.envelope_id, "action_failed")
                        .map(Some);
                }
            }
        }
        if !matched {
            return neutral_acknowledgement(&envelope.envelope_id, "unsupported_action").map(Some);
        }
        let payload = if responses.is_empty() {
            None
        } else if responses.len() == 1 {
            responses.pop()
        } else {
            Some(Value::Array(responses))
        };
        match build_slack_socket_ack(envelope.envelope_id.clone(), payload) {
            Ok(acknowledgement) => Ok(Some(acknowledgement)),
            Err(_) => neutral_acknowledgement(&envelope.envelope_id, "action_failed").map(Some),
        }
    }
}

impl fmt::Debug for SlackSocketDispatcher {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketDispatcher")
            .field("allowlist", &self.allowlist)
            .field("handler_count", &self.handlers.len())
            .field("max_seen_envelopes", &self.max_seen_envelopes)
            .finish_non_exhaustive()
    }
}

fn neutral_acknowledgement(envelope_id: &str, notice: &str) -> HermesResult<SlackSocketAck> {
    build_slack_socket_ack(
        envelope_id,
        Some(serde_json::json!({"ok": false, "error": notice})),
    )
}

/// Map one native turn result to the reply that may be posted.
///
/// A cancelled or abandoned turn is released quietly: `/stop` and session
/// teardown already own the user-visible outcome, so posting a failure notice
/// would be a spurious error in the chat. Every other failure keeps the static,
/// secret-free notice.
fn native_turn_reply(result: HermesResult<String>) -> Option<String> {
    match result {
        Ok(reply) => Some(reply),
        Err(HermesError::Cancelled(_)) => None,
        Err(_) => Some(SLACK_NATIVE_FAILURE_NOTICE.to_owned()),
    }
}

async fn run_native_turn(
    handler: Arc<dyn SlackTurnHandler>,
    delivery: Arc<SlackWebClient>,
    permits: Arc<Semaphore>,
    mut ticket: SlackTurnTicket,
    mut work: SlackNativeWork,
    start: Option<tokio::sync::oneshot::Receiver<()>>,
) {
    if let Some(start) = start
        && start.await.is_err()
    {
        return;
    }
    // Wait for this session's earlier turn before competing for a global
    // permit. A queued turn therefore holds no permit, so one stalled session
    // cannot starve unrelated sessions out of the shared turn pool.
    ticket.wait_for_turn().await;
    let reply = {
        // The permit bounds concurrent agent execution only; it is released as
        // soon as the turn completes, before the reply is delivered. Inbound
        // files are gated, downloaded, and narrated under the same permit and
        // share the per-turn attachment budget, so their buffered bytes stay
        // bounded by both the turn pool and the aggregate turn budget. The
        // turn additionally holds one RAII reservation against the
        // dispatcher-wide global attachment budget - every byte it downloads
        // stays reserved there until this block ends, so concurrent turns
        // share that pool and a dropped task always gives the bytes back.
        let Ok(_permit) = permits.acquire_owned().await else {
            return;
        };
        let mut reservation =
            GlobalAttachmentReservation::new(Arc::clone(&work.global_attachment_budget));
        apply_inbound_attachment_notices(
            &mut work.turn,
            &work.inbound_files,
            &delivery,
            work.max_inbound_media_bytes,
            &mut reservation,
        )
        .await;
        let reply = native_turn_reply(handler.handle_turn(&work.turn).await);
        drop(reservation);
        reply
    };
    // The ticket stays alive across delivery, so a later turn on the same
    // stripe cannot post its answer before this turn's reply.
    let Some(reply) = reply else {
        return;
    };
    if delivery.deliver_native_reply(&work, &reply).await.is_err() {
        tracing::warn!("Slack native reply delivery failed");
    }
}

fn native_required_field(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> Option<String> {
    let raw = object.get(field)?.as_str()?;
    required_sanitized_value(raw, field, max_bytes).ok()
}

fn native_optional_field(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> Option<String> {
    match object.get(field) {
        None | Some(Value::Null) => None,
        Some(_) => native_required_field(object, field, max_bytes),
    }
}

fn native_command(payload: &Map<String, Value>) -> Option<String> {
    let command = native_required_field(payload, "command", MAX_SLACK_ID_BYTES)?;
    (command.starts_with('/')
        && command.len() > 1
        && command
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "/_-".contains(character)))
    .then_some(command)
}

fn normalized_native_chat_type(value: &str) -> Option<String> {
    let value = value.trim();
    if value.is_empty()
        || value.len() > 32
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return None;
    }
    let lowered = value.to_ascii_lowercase();
    Some(match lowered.as_str() {
        "dm" | "im" | "direct" | "private" | "oneonone" | "one_on_one" => "private".to_owned(),
        _ => lowered,
    })
}

fn native_chat_type(raw: Option<&Value>, channel_id: &str) -> Option<String> {
    if let Some(raw) = raw {
        return normalized_native_chat_type(raw.as_str()?);
    }
    if channel_id.starts_with('D') {
        Some("private".to_owned())
    } else if channel_id.starts_with('C') || channel_id.starts_with('G') {
        Some("channel".to_owned())
    } else {
        None
    }
}

fn native_is_direct_chat(chat_type: Option<&str>) -> bool {
    chat_type.is_some_and(|kind| {
        matches!(
            kind.trim().to_ascii_lowercase().as_str(),
            "dm" | "direct" | "private"
        )
    })
}

/// Derive the conversation anchor that scopes history and approval grants.
///
/// Threaded replies use their root's `thread_ts`. Unthreaded direct messages
/// keep the DM's single continuous conversation, while unthreaded shared-chat
/// messages use their own event timestamp as a root anchor so independent
/// top-level messages never share a transcript or approval scope.
fn native_session_anchor(
    event: &Map<String, Value>,
    thread_ts: Option<&str>,
    chat_type: Option<&str>,
) -> Option<String> {
    if let Some(thread_ts) = thread_ts {
        return Some(thread_ts.to_owned());
    }
    if native_is_direct_chat(chat_type) {
        return None;
    }
    native_optional_field(event, "ts", MAX_SLACK_CALLBACK_TYPE_BYTES)
}

/// Derive the session identifier for one Slack source conversation.
///
/// The versioned domain tag and length-prefixed fields make the tuple
/// unambiguous: adjacent fields can never be recombined by embedding the
/// delimiter in a value. Team, source, chat type, channel, user, and the
/// conversation anchor all participate for direct and shared chats alike.
fn native_session_id(
    team_id: &str,
    source: &str,
    chat_type: Option<&str>,
    channel_id: &str,
    user_id: &str,
    session_anchor: Option<&str>,
) -> SessionId {
    let mut canonical = String::from("slack-native-session-v2|");
    for value in [
        Some(team_id),
        Some(source),
        chat_type,
        Some(channel_id),
        Some(user_id),
        session_anchor,
    ] {
        match value {
            Some(value) => {
                canonical.push_str(&value.len().to_string());
                canonical.push(':');
                canonical.push_str(value);
            }
            None => canonical.push_str("-1:"),
        }
        canonical.push('|');
    }
    let digest = Sha256::digest(canonical.as_bytes());
    let encoded = hex::encode(digest);
    let session_digest = match encoded.get(..32) {
        Some(prefix) => prefix,
        None => encoded.as_str(),
    };
    SessionId(format!("webhook-{session_digest}"))
}

#[allow(clippy::too_many_arguments)]
fn native_turn(
    envelope: &SlackSocketEnvelope,
    team_id: String,
    channel_id: String,
    user_id: String,
    text: String,
    chat_type: Option<String>,
    thread_ts: Option<String>,
    session_anchor: Option<&str>,
) -> SlackInboundTurn {
    let session_id = native_session_id(
        &team_id,
        envelope.envelope_type.as_str(),
        chat_type.as_deref(),
        &channel_id,
        &user_id,
        session_anchor,
    );
    let approval_audience = chat_type
        .as_deref()
        .map_or_default(ApprovalAudience::for_chat_type)
        .with_requester(user_id.clone(), None);
    SlackInboundTurn {
        envelope_id: envelope.envelope_id.clone(),
        envelope_kind: envelope.envelope_type,
        session_id,
        team_id,
        channel_id,
        user_id,
        text,
        chat_type,
        thread_ts,
        downloaded_attachments: Vec::new(),
        approval_audience,
    }
}

impl SlackWebClient {
    async fn deliver_native_reply(
        &self,
        work: &SlackNativeWork,
        raw_reply: &str,
    ) -> HermesResult<()> {
        let redacted = Redactor::redact_text(raw_reply, Some(self.secret_scope.as_ref()));
        for chunk in chunk_slack_text(&redacted) {
            if let Some(response_url) = work.response_url.as_ref() {
                self.post_response_url(response_url.as_str(), &chunk)
                    .await?;
            } else {
                self.post_chat_message(&work.turn, &chunk).await?;
            }
        }
        Ok(())
    }

    async fn post_chat_message(&self, turn: &SlackInboundTurn, text: &str) -> HermesResult<()> {
        let mut payload = Map::new();
        payload.insert("channel".to_owned(), Value::String(turn.channel_id.clone()));
        payload.insert("text".to_owned(), Value::String(text.to_owned()));
        if let Some(thread_ts) = turn.thread_ts.as_ref() {
            payload.insert("thread_ts".to_owned(), Value::String(thread_ts.clone()));
        }
        let response = self
            .post_payload(
                self.chat_post_message_url.clone(),
                &Value::Object(payload),
                true,
            )
            .await?;
        let body = read_slack_delivery_response_body(response).await?;
        let receipt: SlackWebApiReceipt = serde_json::from_slice(&body)
            .map_err(|_| slack_protocol_error("Slack chat.postMessage returned malformed JSON"))?;
        if !receipt.ok {
            return Err(slack_provider_error(
                "Slack chat.postMessage rejected the request",
            ));
        }
        Ok(())
    }

    async fn post_response_url(&self, raw_url: &str, text: &str) -> HermesResult<()> {
        let url = validate_slack_response_url(raw_url, self.allow_loopback)?;
        let payload = serde_json::json!({
            "text": text,
            "response_type": "ephemeral"
        });
        let response = self.post_payload(url, &payload, false).await?;
        let body = read_slack_delivery_response_body(response).await?;
        if serde_json::from_slice::<SlackWebApiReceipt>(&body).is_ok_and(|receipt| !receipt.ok) {
            return Err(slack_provider_error(
                "Slack response_url rejected the request",
            ));
        }
        Ok(())
    }

    async fn post_payload(
        &self,
        url: reqwest::Url,
        payload: &Value,
        authenticate: bool,
    ) -> HermesResult<reqwest::Response> {
        let addresses = resolve_slack_addresses(&url, self.allow_loopback).await?;
        let client = build_slack_http_client(&url, &addresses, SLACK_DELIVERY_TIMEOUT)?;
        let mut request = client.post(url).json(payload);
        if authenticate {
            request = request.bearer_auth(self.bot_token.as_str());
        }
        request
            .send()
            .await
            .map_err(|_| slack_provider_error("Slack message-delivery transport failure"))
    }

    /// Download one inbound file with the bot token under a streaming cap.
    ///
    /// The URL must pass SSRF resolution and the Slack file-CDN allowlist
    /// before the token is attached (a forged URL could otherwise exfiltrate
    /// it to any host), redirect targets are re-validated, and an HTML body
    /// (a sign-in page) is rejected so bogus bytes are never delivered. The
    /// body streams under `max_bytes`: an oversized `Content-Length` is
    /// rejected before the body is read and the running total is re-checked
    /// per chunk, so a missing or understated size cannot buffer unbounded
    /// bytes. `max_bytes` of zero resolves to
    /// [`HARD_MAX_SLACK_INBOUND_FILE_BYTES`], and any larger value is clamped
    /// to that absolute backstop; callers pass
    /// [`effective_slack_attachment_limit`] so documents keep Slack's upload
    /// cap and the remaining turn budget is honored. Timeout, 429, and 5xx
    /// failures are retried up to three attempts.
    pub async fn download_file_bytes(
        &self,
        raw_url: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, SlackFileDownloadError> {
        let max_bytes = if max_bytes == 0 {
            HARD_MAX_SLACK_INBOUND_FILE_BYTES
        } else {
            max_bytes.min(HARD_MAX_SLACK_INBOUND_FILE_BYTES)
        };
        let initial_url = validate_slack_file_url(raw_url, self.allow_loopback)?;
        let mut attempt = 1_u32;
        loop {
            match self.download_file_attempt(&initial_url, max_bytes).await {
                Ok(bytes) => return Ok(bytes),
                Err(error) => {
                    let retryable = matches!(
                        error,
                        SlackFileDownloadError::Timeout
                            | SlackFileDownloadError::Status(429 | 500..=599)
                    );
                    if !retryable || attempt >= SLACK_FILE_DOWNLOAD_ATTEMPTS {
                        return Err(error);
                    }
                    tokio::time::sleep(Duration::from_millis(
                        SLACK_FILE_RETRY_BACKOFF_MS * u64::from(attempt),
                    ))
                    .await;
                    attempt += 1;
                }
            }
        }
    }

    /// One download attempt: validated redirects, then a capped stream read.
    async fn download_file_attempt(
        &self,
        initial_url: &reqwest::Url,
        max_bytes: u64,
    ) -> Result<Vec<u8>, SlackFileDownloadError> {
        let mut download_url = initial_url.clone();
        let mut redirects = 0_u32;
        loop {
            let addresses = resolve_slack_addresses(&download_url, self.allow_loopback)
                .await
                .map_err(|_| SlackFileDownloadError::UnsafeUrl)?;
            let client = build_slack_http_client(&download_url, &addresses, SLACK_DOWNLOAD_TIMEOUT)
                .map_err(|_| SlackFileDownloadError::Transport)?;
            let sent = client
                .get(download_url.clone())
                .bearer_auth(self.bot_token.as_str())
                .send()
                .await;
            let response = match sent {
                Ok(response) => response,
                Err(error) if error.is_timeout() => return Err(SlackFileDownloadError::Timeout),
                Err(_) => return Err(SlackFileDownloadError::Transport),
            };
            let status = response.status();
            if matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
                let location = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|value| value.to_str().ok())
                    .map(str::trim);
                let Some(location) = location.filter(|location| !location.is_empty()) else {
                    // A redirect without a location: the status itself fails.
                    return Err(SlackFileDownloadError::Status(status.as_u16()));
                };
                let target = download_url
                    .join(location)
                    .map_err(|_| SlackFileDownloadError::UnsafeUrl)?;
                match classify_slack_file_url(&target, self.allow_loopback) {
                    SlackFileUrlVerdict::FileUrl => {}
                    SlackFileUrlVerdict::SigninRedirect => {
                        return Err(SlackFileDownloadError::Html);
                    }
                    SlackFileUrlVerdict::NotCdnUrl => {
                        return Err(SlackFileDownloadError::NotCdnUrl);
                    }
                    SlackFileUrlVerdict::Unsafe => return Err(SlackFileDownloadError::UnsafeUrl),
                }
                if redirects >= MAX_SLACK_FILE_REDIRECTS {
                    return Err(SlackFileDownloadError::TooManyRedirects);
                }
                redirects += 1;
                download_url = target;
                continue;
            }
            if !status.is_success() {
                return Err(SlackFileDownloadError::Status(status.as_u16()));
            }
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default();
            if content_type.to_ascii_lowercase().contains("text/html") {
                return Err(SlackFileDownloadError::Html);
            }
            return read_slack_file_body(response, max_bytes).await;
        }
    }
}

/// Read a file-download body under the streaming cap.
///
/// An oversized `Content-Length` is rejected before any body byte is read and
/// the running total is re-checked per chunk. A zero cap resolves to
/// [`HARD_MAX_SLACK_INBOUND_FILE_BYTES`] here as defense in depth, so no caller
/// can reach an unbounded body path.
async fn read_slack_file_body(
    mut response: reqwest::Response,
    max_bytes: u64,
) -> Result<Vec<u8>, SlackFileDownloadError> {
    let max_bytes = if max_bytes == 0 {
        HARD_MAX_SLACK_INBOUND_FILE_BYTES
    } else {
        max_bytes.min(HARD_MAX_SLACK_INBOUND_FILE_BYTES)
    };
    if response
        .content_length()
        .is_some_and(|length| length > max_bytes)
    {
        return Err(SlackFileDownloadError::TooLarge { limit: max_bytes });
    }
    let mut body = Vec::new();
    loop {
        let chunk = match response.chunk().await {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            Err(error) if error.is_timeout() => return Err(SlackFileDownloadError::Timeout),
            Err(_) => return Err(SlackFileDownloadError::Transport),
        };
        if body.len().saturating_add(chunk.len()) as u64 > max_bytes {
            return Err(SlackFileDownloadError::TooLarge { limit: max_bytes });
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[derive(Deserialize)]
struct SlackWebApiReceipt {
    ok: bool,
}

fn validate_slack_bot_token(token: &Zeroizing<String>) -> HermesResult<()> {
    let token = token.as_str();
    let valid = token
        .strip_prefix("xoxb-")
        .is_some_and(|suffix| !suffix.is_empty())
        && token.len() <= 512
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-');
    if valid {
        Ok(())
    } else {
        Err(HermesError::Config(
            "Slack bot token must be a valid xoxb- token".to_owned(),
        ))
    }
}

fn validate_slack_loopback_url(raw: &str) -> HermesResult<reqwest::Url> {
    let malformed =
        || HermesError::Security("Slack test delivery URL must target loopback".to_owned());
    if raw.is_empty()
        || raw.len() > MAX_SLACK_RESPONSE_URL_BYTES
        || raw.trim() != raw
        || raw.contains(['\r', '\n'])
    {
        return Err(malformed());
    }
    let url = reqwest::Url::parse(raw).map_err(|_| malformed())?;
    let loopback = url.host_str().is_some_and(|host| {
        host.trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
    });
    let safe_parts = url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
        && url.query().is_none()
        && matches!(url.scheme(), "http" | "https");
    if loopback && safe_parts {
        Ok(url)
    } else {
        Err(malformed())
    }
}

fn validate_slack_response_url(raw: &str, allow_loopback: bool) -> HermesResult<reqwest::Url> {
    if allow_loopback {
        return validate_slack_loopback_url(raw);
    }
    let malformed = || {
        HermesError::Security(
            "Slack response_url failed scheme, host, credential, or fragment validation".to_owned(),
        )
    };
    if raw.len() > MAX_SLACK_RESPONSE_URL_BYTES
        || !raw.starts_with("https://hooks.slack.com/")
        || raw.trim() != raw
        || raw.contains(['\r', '\n'])
    {
        return Err(malformed());
    }
    let url = reqwest::Url::parse(raw).map_err(|_| malformed())?;
    let valid = url.scheme() == "https"
        && url.domain() == Some("hooks.slack.com")
        && url.port().is_none_or(|port| port == 443)
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
        && url.query().is_none();
    if valid { Ok(url) } else { Err(malformed()) }
}

fn chunk_slack_text(text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let remaining = &text[start..];
        if remaining.chars().count() <= MAX_SLACK_MESSAGE_CHARS {
            chunks.push(remaining.to_owned());
            break;
        }
        let Some((offset, _)) = remaining.char_indices().nth(MAX_SLACK_MESSAGE_CHARS) else {
            chunks.push(remaining.to_owned());
            break;
        };
        let mut split = start + offset;
        if let Some(offset) = remaining[..offset].rfind(char::is_whitespace) {
            let whitespace = start + offset;
            if whitespace > start && split - whitespace <= 128 {
                split = whitespace + text[whitespace..].chars().next().map_or(1, char::len_utf8);
            }
        }
        chunks.push(text[start..split].to_owned());
        start = split;
    }
    chunks
}

async fn read_slack_delivery_response_body(
    mut response: reqwest::Response,
) -> HermesResult<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_SLACK_DELIVERY_RESPONSE_BYTES as u64)
    {
        return Err(slack_protocol_error(
            "Slack message-delivery response exceeded the size limit",
        ));
    }
    let status = response.status();
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| slack_provider_error("Slack delivery response body read failed"))?
    {
        if body.len().saturating_add(chunk.len()) > MAX_SLACK_DELIVERY_RESPONSE_BYTES {
            return Err(slack_protocol_error(
                "Slack message-delivery response exceeded the size limit",
            ));
        }
        body.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        return Err(slack_provider_error(
            "Slack message delivery returned an HTTP error",
        ));
    }
    Ok(body)
}

async fn wait_for_slack_socket_shutdown(shutdown: &mut watch::Receiver<bool>) {
    loop {
        let requested = *shutdown.borrow();
        if requested {
            return;
        }
        if shutdown.changed().await.is_err() {
            return;
        }
    }
}

async fn send_slack_socket_ack<S>(
    socket: &mut S,
    acknowledgement: SlackSocketAck,
    native: bool,
) -> HermesResult<()>
where
    S: Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let message = Message::Text(acknowledgement.to_json()?.into());
    if native {
        tokio::time::timeout(SLACK_NATIVE_ACK_SEND_TIMEOUT, socket.send(message))
            .await
            .map_err(|_| HermesError::Timeout("Slack native envelope acknowledgment".to_owned()))?
            .map_err(|error| slack_socket_transport_error(&error))?;
        return Ok(());
    }
    socket
        .send(message)
        .await
        .map_err(|error| slack_socket_transport_error(&error))
}

fn slack_socket_transport_error(_error: &tokio_tungstenite::tungstenite::Error) -> HermesError {
    tracing::debug!("Slack Socket Mode WebSocket transport failure");
    HermesError::Protocol("Slack Socket Mode WebSocket transport failure".to_owned())
}

/// Slack Web API endpoint used to obtain a fresh Socket Mode URL.
pub const SLACK_APPS_CONNECTIONS_OPEN_URL: &str = "https://slack.com/api/apps.connections.open";
/// Maximum accepted response from `apps.connections.open`.
pub const MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES: usize = 64 * 1024;

const MAX_SLACK_SOCKET_URL_BYTES: usize = 16 * 1024;
const SLACK_DNS_TIMEOUT: Duration = Duration::from_secs(10);
const SLACK_OPEN_TIMEOUT: Duration = Duration::from_secs(20);
const SLACK_CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_SLACK_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const MAX_SLACK_RECONNECT_DELAY: Duration = Duration::from_secs(30);

/// Maps Socket Mode approval buttons to the shared gateway approval broker.
pub struct SlackApprovalActionHandler {
    broker: Arc<crate::server::GatewayApprovalBroker>,
}

impl SlackApprovalActionHandler {
    /// Create an approval action handler backed by `broker`.
    pub fn new(broker: Arc<crate::server::GatewayApprovalBroker>) -> Self {
        Self { broker }
    }
}

#[async_trait::async_trait]
impl SlackActionHandler for SlackApprovalActionHandler {
    async fn handle_action(
        &self,
        event: &SlackInteractiveEvent,
        action: &SlackInteractiveAction,
    ) -> HermesResult<Option<Value>> {
        // Interactive callbacks do not execute turns. Native events carry the
        // same shared-chat audience metadata as signed webhook turns. Here we
        // only settle an already parked prompt, and the broker resolves the
        // call ID only when exactly one session owns that alias.
        if event.callback_type != "block_actions"
            || event.actions.len() != 1
            || action.action_type != "button"
        {
            return Err(HermesError::Validation(
                "Slack approval requires exactly one block_actions button".to_owned(),
            ));
        }
        let choice = match action.action_id.as_str() {
            "approve" => ApprovalChoice::ApproveOnce,
            "approve_session" => ApprovalChoice::ApproveSession,
            "approve_always" => ApprovalChoice::ApproveAlways,
            "deny" => ApprovalChoice::Deny,
            _ => {
                return Err(HermesError::Validation(
                    "unsupported Slack approval action".to_owned(),
                ));
            }
        };
        let approval_id = action.value.trim();
        if approval_id.is_empty() || approval_id.eq_ignore_ascii_case("current") {
            return Err(HermesError::Validation(
                "Slack approval requires a registered call ID".to_owned(),
            ));
        }
        let response = self.broker.respond_by_call_id_for_actor(
            approval_id,
            choice,
            Some(event.user_id.as_str()),
        );
        let (accepted, actor_denied) = match response {
            crate::server::ApprovalResponse::Settled(_) => (true, false),
            crate::server::ApprovalResponse::ActorDenied => (false, true),
            crate::server::ApprovalResponse::NotFound => (false, false),
        };
        tracing::info!(
            target: "hermes::audit::approval",
            platform = "slack",
            actor_id = crate::server::sanitize_audit_identifier(&event.user_id),
            team_id = crate::server::sanitize_audit_identifier(&event.team_id),
            channel_id = crate::server::sanitize_audit_identifier(&event.channel_id),
            decision = ?choice,
            accepted,
            actor_denied,
            "Slack approval action resolved"
        );
        if actor_denied {
            return Err(HermesError::Validation(
                "Only configured approvers may answer this approval".to_owned(),
            ));
        }
        if !accepted {
            return Err(HermesError::Validation(
                "Slack approval action has no matching pending approval".to_owned(),
            ));
        }
        Ok(Some(serde_json::json!({"ok": true})))
    }
}

/// Production Slack Socket Mode reconnect runner.
pub struct SlackSocketRunner {
    app_token: SecretString,
    dispatcher: Arc<SlackSocketDispatcher>,
    connections_open_url: reqwest::Url,
    allow_private_connections: bool,
    open_timeout: Duration,
    connect_timeout: Duration,
    initial_reconnect_delay: Duration,
    max_reconnect_delay: Duration,
}

impl SlackSocketRunner {
    /// Construct a production runner with an app-level token and dispatcher.
    ///
    /// `SLACK_BOT_TOKEN` is deliberately not required: `apps.connections.open`
    /// authenticates with the `xapp-` app-level token alone.
    pub fn new(
        app_token: SecretString,
        dispatcher: Arc<SlackSocketDispatcher>,
    ) -> HermesResult<Self> {
        validate_slack_app_token(&app_token)?;
        let connections_open_url = reqwest::Url::parse(SLACK_APPS_CONNECTIONS_OPEN_URL)
            .map_err(|_| slack_protocol_error("invalid Slack connections-open endpoint"))?;
        Ok(Self {
            app_token,
            dispatcher,
            connections_open_url,
            allow_private_connections: false,
            open_timeout: SLACK_OPEN_TIMEOUT,
            connect_timeout: SLACK_CONNECT_TIMEOUT,
            initial_reconnect_delay: DEFAULT_SLACK_RECONNECT_DELAY,
            max_reconnect_delay: MAX_SLACK_RECONNECT_DELAY,
        })
    }

    /// Access the allowlist-guarded, retry-deduplicating dispatcher.
    pub fn dispatcher(&self) -> &Arc<SlackSocketDispatcher> {
        &self.dispatcher
    }

    /// Run until shutdown, refreshing the Socket Mode URL on every reconnect.
    pub async fn run(&self, mut shutdown: watch::Receiver<bool>) -> HermesResult<()> {
        let mut reconnect_delay = self.initial_reconnect_delay;
        loop {
            let attempt_shutdown = shutdown.clone();
            let outcome = {
                let attempt = async {
                    let socket_url = self.open_connection().await?;
                    self.run_connection(&socket_url, attempt_shutdown).await
                };
                let mut shutdown_wait =
                    std::pin::pin!(wait_for_slack_socket_shutdown(&mut shutdown));
                tokio::select! {
                    biased;
                    () = &mut shutdown_wait => return Ok(()),
                    outcome = attempt => outcome,
                }
            };
            match outcome {
                Ok(SlackSocketStopReason::Shutdown) => return Ok(()),
                Ok(reason) => {
                    reconnect_delay = self.initial_reconnect_delay;
                    tracing::warn!(?reason, "Slack Socket Mode session ended; reconnecting");
                }
                Err(error) => {
                    tracing::warn!(%error, "Slack Socket Mode connection failed; reconnecting");
                }
            }
            {
                let sleep = tokio::time::sleep(reconnect_delay);
                let mut shutdown_wait =
                    std::pin::pin!(wait_for_slack_socket_shutdown(&mut shutdown));
                tokio::select! {
                    biased;
                    () = &mut shutdown_wait => return Ok(()),
                    () = sleep => {}
                }
            }
            reconnect_delay = reconnect_delay
                .checked_mul(2)
                .unwrap_or(self.max_reconnect_delay)
                .min(self.max_reconnect_delay);
        }
    }

    async fn open_connection(&self) -> HermesResult<reqwest::Url> {
        let addresses =
            resolve_slack_addresses(&self.connections_open_url, self.allow_private_connections)
                .await?;
        let client =
            build_slack_http_client(&self.connections_open_url, &addresses, self.open_timeout)?;
        let response = client
            .post(self.connections_open_url.clone())
            .bearer_auth(self.app_token.expose_secret())
            .send()
            .await
            .map_err(|_| slack_provider_error("Slack apps.connections.open transport failure"))?;
        let body = read_slack_response_body(response).await?;
        parse_slack_connections_open_response(&body, self.allow_private_connections)
    }

    async fn run_connection(
        &self,
        socket_url: &reqwest::Url,
        shutdown: watch::Receiver<bool>,
    ) -> HermesResult<SlackSocketStopReason> {
        let addresses = resolve_slack_addresses(socket_url, self.allow_private_connections).await?;
        let connect = async {
            let stream = tokio::net::TcpStream::connect(addresses.as_slice())
                .await
                .map_err(|_| slack_provider_error("Slack Socket Mode TCP connection failed"))?;
            let config = WebSocketConfig::default()
                .max_message_size(Some(MAX_SLACK_ENVELOPE_BYTES))
                .max_frame_size(Some(MAX_SLACK_ENVELOPE_BYTES));
            let connector = if socket_url.scheme() == "ws" {
                Some(Connector::Plain)
            } else {
                None
            };
            let (socket, _) =
                client_async_tls_with_config(socket_url.as_str(), stream, Some(config), connector)
                    .await
                    .map_err(|_| {
                        slack_protocol_error("Slack Socket Mode WebSocket handshake failed")
                    })?;
            Ok::<_, HermesError>(socket)
        };
        let socket = tokio::time::timeout(self.connect_timeout, connect)
            .await
            .map_err(|_| HermesError::Timeout("Slack Socket Mode connection".to_owned()))??;
        self.dispatcher
            .run_slack_socket_session(socket, shutdown)
            .await
    }
}

impl fmt::Debug for SlackSocketRunner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketRunner")
            .field("app_token", &"[REDACTED]")
            .field("dispatcher", &self.dispatcher)
            .field("connections_open_url", &"[REDACTED]")
            .field("allow_private_connections", &self.allow_private_connections)
            .field("open_timeout", &self.open_timeout)
            .field("connect_timeout", &self.connect_timeout)
            .field("initial_reconnect_delay", &self.initial_reconnect_delay)
            .field("max_reconnect_delay", &self.max_reconnect_delay)
            .finish()
    }
}

fn validate_slack_app_token(token: &SecretString) -> HermesResult<()> {
    let token = token.expose_secret();
    let valid = token
        .strip_prefix("xapp-")
        .is_some_and(|suffix| !suffix.is_empty())
        && token.len() <= 512
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-');
    if valid {
        Ok(())
    } else {
        Err(HermesError::Config(
            "SLACK_APP_TOKEN must be a valid xapp- app-level token".to_owned(),
        ))
    }
}

#[derive(Deserialize)]
struct SlackConnectionsOpenResponse {
    ok: bool,
    url: Option<String>,
}

fn parse_slack_connections_open_response(
    body: &[u8],
    allow_loopback: bool,
) -> HermesResult<reqwest::Url> {
    if body.len() > MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES {
        return Err(slack_protocol_error(
            "Slack apps.connections.open response exceeded the size limit",
        ));
    }
    let response: SlackConnectionsOpenResponse = serde_json::from_slice(body)
        .map_err(|_| slack_protocol_error("Slack apps.connections.open returned malformed JSON"))?;
    if !response.ok {
        return Err(slack_provider_error(
            "Slack apps.connections.open rejected the request",
        ));
    }
    let socket_url = response
        .url
        .ok_or_else(|| slack_protocol_error("Slack apps.connections.open omitted a URL"))?;
    validate_slack_socket_url_with_policy(&socket_url, allow_loopback)
}

/// Validate a Slack-issued Socket Mode WebSocket URL for production use.
///
/// Only credential-free `wss://` URLs on a `*.slack.com` subdomain are accepted.
/// The raw URL is never echoed into errors because its query contains a ticket.
pub fn validate_slack_socket_url(raw: &str) -> HermesResult<reqwest::Url> {
    validate_slack_socket_url_with_policy(raw, false)
}

fn validate_slack_socket_url_with_policy(
    raw: &str,
    allow_loopback: bool,
) -> HermesResult<reqwest::Url> {
    let malformed = || {
        HermesError::Security(
            "Slack Socket Mode URL failed scheme, host, credential, or fragment validation"
                .to_owned(),
        )
    };
    if raw.is_empty() || raw.len() > MAX_SLACK_SOCKET_URL_BYTES || raw.trim() != raw {
        return Err(malformed());
    }
    let raw_authority_contains_at = raw.split_once("://").is_some_and(|(_, remainder)| {
        remainder
            .split(['/', '\\', '?', '#'])
            .next()
            .is_some_and(|authority| authority.contains('@'))
    });
    if raw_authority_contains_at {
        return Err(malformed());
    }
    let url = reqwest::Url::parse(raw).map_err(|_| malformed())?;
    if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
        return Err(malformed());
    }
    if allow_loopback {
        let loopback = url.host_str().is_some_and(|host| {
            host.trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| address.is_loopback())
        });
        if !loopback || !matches!(url.scheme(), "ws" | "wss") {
            return Err(malformed());
        }
        return Ok(url);
    }
    let slack_host = url
        .domain()
        .is_some_and(|domain| domain.ends_with(".slack.com"));
    if url.scheme() != "wss" || !slack_host || url.port().is_some_and(|port| port != 443) {
        return Err(malformed());
    }
    Ok(url)
}

fn slack_dns_target(url: &reqwest::Url) -> HermesResult<String> {
    let mut validation_url = url.clone();
    let scheme_valid = match url.scheme() {
        "ws" => validation_url.set_scheme("http").is_ok(),
        "wss" => validation_url.set_scheme("https").is_ok(),
        "http" | "https" => true,
        _ => false,
    };
    if !scheme_valid
        || validation_url.set_username("").is_err()
        || validation_url.set_password(None).is_err()
    {
        return Err(slack_protocol_error(
            "invalid Slack URL for address validation",
        ));
    }
    validation_url.set_path("");
    validation_url.set_query(None);
    validation_url.set_fragment(None);
    Ok(validation_url.as_str().to_owned())
}

const MAX_CONCURRENT_SLACK_DNS_LOOKUPS: usize = 16;

static SLACK_DNS_LOOKUP_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> = LazyLock::new(|| {
    Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_SLACK_DNS_LOOKUPS,
    ))
});

async fn resolve_slack_addresses(
    url: &reqwest::Url,
    allow_private: bool,
) -> HermesResult<Vec<SocketAddr>> {
    let raw = slack_dns_target(url)?;
    let deadline = tokio::time::Instant::now()
        .checked_add(SLACK_DNS_TIMEOUT)
        .ok_or_else(|| HermesError::Timeout("Slack DNS resolution clock overflow".to_owned()))?;
    let permit = tokio::time::timeout_at(
        deadline,
        Arc::clone(&SLACK_DNS_LOOKUP_SEMAPHORE).acquire_owned(),
    )
    .await
    .map_err(|_| {
        HermesError::Timeout("Slack DNS resolution timed out waiting for a lookup slot".to_owned())
    })?
    .map_err(|_| slack_protocol_error("Slack DNS semaphore closed unexpectedly"))?;
    let lookup = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&raw, allow_private)
    });
    let (_, addresses) = tokio::time::timeout_at(deadline, lookup)
        .await
        .map_err(|_| HermesError::Timeout("Slack DNS resolution".to_owned()))?
        .map_err(|_| slack_protocol_error("Slack DNS task failed"))?
        .map_err(|_| HermesError::Security("Slack endpoint failed SSRF validation".to_owned()))?;
    Ok(addresses)
}

fn build_slack_http_client(
    url: &reqwest::Url,
    addresses: &[SocketAddr],
    timeout: Duration,
) -> HermesResult<reqwest::Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(timeout);
    if let Some(domain) = url.domain() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder
        .build()
        .map_err(|_| slack_provider_error("failed to build Slack HTTP client"))
}

async fn read_slack_response_body(mut response: reqwest::Response) -> HermesResult<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES as u64)
    {
        return Err(slack_protocol_error(
            "Slack apps.connections.open response exceeded the size limit",
        ));
    }
    let status = response.status();
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| slack_provider_error("Slack response body read failed"))?
    {
        if body.len().saturating_add(chunk.len()) > MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES {
            return Err(slack_protocol_error(
                "Slack apps.connections.open response exceeded the size limit",
            ));
        }
        body.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        return Err(slack_provider_error(
            "Slack apps.connections.open returned an HTTP error",
        ));
    }
    Ok(body)
}

fn slack_protocol_error(message: &str) -> HermesError {
    HermesError::Protocol(message.to_owned())
}

fn slack_provider_error(message: &str) -> HermesError {
    HermesError::Provider(message.to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use serde_json::{Map, Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::time::timeout;
    use tokio_tungstenite::{accept_async, connect_async};

    use super::*;

    #[derive(Default)]
    struct ApprovalAudienceAgent {
        audience: Mutex<Option<ApprovalAudience>>,
        started: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    impl ApprovalAudienceAgent {
        fn pinned_audience(&self) -> Option<ApprovalAudience> {
            self.audience.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl crate::server::GatewayAgent for ApprovalAudienceAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(crate::server::TurnOutput {
                content: "turn complete".to_owned(),
                usage: hermes_core::TokenUsage::default(),
                served_model: None,
            })
        }

        fn set_approval_audience(&self, _session_id: &SessionId, audience: ApprovalAudience) {
            *self.audience.lock().unwrap() = Some(audience);
        }

        fn clear_approval_audience(&self, _session_id: &SessionId) {
            *self.audience.lock().unwrap() = None;
        }
    }

    fn slack_gateway_turn(envelope_id: &str, text: &str, requester: &str) -> SlackInboundTurn {
        SlackInboundTurn {
            envelope_id: envelope_id.to_owned(),
            envelope_kind: SlackEnvelopeKind::EventsApi,
            session_id: SessionId("slack-same-session".to_owned()),
            team_id: "T1".to_owned(),
            channel_id: "C1".to_owned(),
            user_id: requester.to_owned(),
            text: text.to_owned(),
            chat_type: Some("channel".to_owned()),
            thread_ts: None,
            downloaded_attachments: Vec::new(),
            approval_audience: ApprovalAudience::for_chat_type("channel")
                .with_requester(requester, None),
        }
    }

    #[tokio::test]
    async fn rejected_same_session_turn_preserves_active_approval_audience() {
        let agent = Arc::new(ApprovalAudienceAgent::default());
        let handler = Arc::new(SlackGatewayTurnHandler {
            agent: agent.clone(),
            controls: Arc::new(crate::server::TurnControls::default()),
            approval_broker: Arc::new(crate::server::GatewayApprovalBroker::new()),
        });
        let first = slack_gateway_turn("event-a", "first", "U-A");
        let second = slack_gateway_turn("event-b", "second", "U-B");
        let expected_audience = first.approval_audience.clone();

        let active = tokio::spawn({
            let handler = Arc::clone(&handler);
            async move { handler.handle_turn(&first).await }
        });
        timeout(Duration::from_secs(5), agent.started.notified())
            .await
            .unwrap();

        let rejection = handler.handle_turn(&second).await.unwrap_err();
        let pinned_after_rejection = agent.pinned_audience();
        agent.release.notify_one();
        let output = timeout(Duration::from_secs(5), active)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        assert_eq!(output, "turn complete");
        assert!(rejection.to_string().contains("already has a running turn"));
        assert_eq!(pinned_after_rejection, Some(expected_audience));
        assert_eq!(agent.pinned_audience(), None);
    }

    struct TestHandler {
        calls: Arc<AtomicUsize>,
        response: Option<Value>,
        fail: bool,
    }

    impl TestHandler {
        fn new(calls: Arc<AtomicUsize>, response: Option<Value>) -> Self {
            Self {
                calls,
                response,
                fail: false,
            }
        }

        fn failing(calls: Arc<AtomicUsize>) -> Self {
            Self {
                calls,
                response: None,
                fail: true,
            }
        }
    }

    #[async_trait::async_trait]
    impl SlackActionHandler for TestHandler {
        async fn handle_action(
            &self,
            _event: &SlackInteractiveEvent,
            _action: &SlackInteractiveAction,
        ) -> HermesResult<Option<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(HermesError::Provider(
                    "plugin failed with super-secret-token".to_owned(),
                ))
            } else {
                Ok(self.response.clone())
            }
        }
    }

    struct BarrierHandler {
        calls: Arc<AtomicUsize>,
        started: Arc<tokio::sync::Barrier>,
        release: Arc<tokio::sync::Barrier>,
    }

    impl BarrierHandler {
        fn new(
            calls: Arc<AtomicUsize>,
            started: Arc<tokio::sync::Barrier>,
            release: Arc<tokio::sync::Barrier>,
        ) -> Self {
            Self {
                calls,
                started,
                release,
            }
        }
    }

    #[async_trait::async_trait]
    impl SlackActionHandler for BarrierHandler {
        async fn handle_action(
            &self,
            _event: &SlackInteractiveEvent,
            _action: &SlackInteractiveAction,
        ) -> HermesResult<Option<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.wait().await;
            self.release.wait().await;
            Ok(Some(json!({"handled": true})))
        }
    }

    struct PendingHandler {
        calls: Arc<AtomicUsize>,
        started: Arc<tokio::sync::Barrier>,
    }

    impl PendingHandler {
        fn new(calls: Arc<AtomicUsize>, started: Arc<tokio::sync::Barrier>) -> Self {
            Self { calls, started }
        }
    }

    #[async_trait::async_trait]
    impl SlackActionHandler for PendingHandler {
        async fn handle_action(
            &self,
            _event: &SlackInteractiveEvent,
            _action: &SlackInteractiveAction,
        ) -> HermesResult<Option<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.wait().await;
            std::future::pending::<HermesResult<Option<Value>>>().await
        }
    }

    fn handler_map(
        action_id: &str,
        handler: Arc<TestHandler>,
    ) -> BTreeMap<String, Arc<dyn SlackActionHandler>> {
        BTreeMap::from([(action_id.to_owned(), handler as Arc<dyn SlackActionHandler>)])
    }

    fn interactive_raw(
        envelope_id: &str,
        user_id: &str,
        team_id: &str,
        channel_id: &str,
        action_id: &str,
    ) -> String {
        json!({
            "envelope_id": envelope_id,
            "type": "interactive",
            "accepts_response_payload": true,
            "retry_attempt": 0,
            "payload": {
                "type": "block_actions",
                "team": {"id": team_id},
                "channel": {"id": channel_id},
                "user": {"id": user_id},
                "trigger_id": "trigger-1",
                "message": {"ts": "1700000000.000100"},
                "actions": [{
                    "action_id": action_id,
                    "block_id": "block-1",
                    "value": "value-1",
                    "type": "button"
                }],
                "token": "unused-secret-token"
            }
        })
        .to_string()
    }

    fn parse_event(user_id: &str, team_id: &str, channel_id: &str) -> SlackInteractiveEvent {
        let envelope = parse_slack_socket_envelope(
            &interactive_raw("event-1", user_id, team_id, channel_id, "approve"),
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        parse_slack_interactive_event(&envelope).unwrap()
    }

    fn approval_action(approval_id: &str) -> (SlackInteractiveEvent, SlackInteractiveAction) {
        let mut event = parse_event("U1", "T1", "C1");
        event.actions[0].value = approval_id.to_owned();
        let action = event.actions[0].clone();
        (event, action)
    }

    #[tokio::test]
    async fn slack_approval_rejects_current_raw_session_and_unregistered_ids() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let _pending = broker.register("raw-session-key");

        for approval_id in ["current", "CURRENT", "raw-session-key", "unregistered-call"] {
            let (event, action) = approval_action(approval_id);
            assert!(
                handler.handle_action(&event, &action).await.is_err(),
                "accepted {approval_id}"
            );
        }
        assert_eq!(broker.pending_count(), 1);
    }

    #[tokio::test]
    async fn slack_approval_rejects_wrong_callback_action_type_and_multiple_actions() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let _pending = broker.register("slack-session");
        broker.associate_call_id("slack-session", "slack-call");

        let (mut event, action) = approval_action("slack-call");
        event.callback_type = "view_submission".to_owned();
        assert!(handler.handle_action(&event, &action).await.is_err());

        let (mut event, mut action) = approval_action("slack-call");
        action.action_type = "overflow".to_owned();
        event.actions[0].action_type = action.action_type.clone();
        assert!(handler.handle_action(&event, &action).await.is_err());

        let (mut event, action) = approval_action("slack-call");
        event.actions.push(action.clone());
        assert!(handler.handle_action(&event, &action).await.is_err());
        assert_eq!(broker.pending_count(), 1);
    }

    #[tokio::test]
    async fn slack_approval_approves_a_registered_call_id_once() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let pending = broker.register("slack-session");
        broker.associate_call_id("slack-session", "slack-call");
        let (event, action) = approval_action("slack-call");

        let response = handler
            .handle_action(&event, &action)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response, json!({"ok": true}));
        assert_eq!(pending.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert!(handler.handle_action(&event, &action).await.is_err());
        assert_eq!(broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn slack_approval_refuses_unlisted_actor_without_consuming_the_prompt() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let mut pending = broker.register_scoped_for_audience(
            "slack-call",
            "slack-session",
            true,
            true,
            "",
            hermes_core::ApprovalAudience::for_chat_type("channel")
                .with_approvers(vec!["12345".to_owned()], true),
        );
        broker.associate_call_id("slack-session", "slack-call");
        let (mut event, action) = approval_action("slack-call");
        event.user_id = "99999".to_owned();

        let error = handler.handle_action(&event, &action).await.unwrap_err();
        assert!(error.to_string().contains("Only configured approvers"));
        assert!(pending.try_recv().is_err());
        assert_eq!(broker.pending_count(), 1);

        event.user_id = "12345".to_owned();
        let response = handler
            .handle_action(&event, &action)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response, json!({"ok": true}));
        assert_eq!(pending.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(broker.pending_count(), 0);
    }

    #[test]
    fn parses_hello_disconnect_and_round_trips_ack_json() {
        let hello = parse_slack_socket_envelope(
            r#"{"type":"hello","connection_info":{"app_id":"A1"}}"#,
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        assert_eq!(hello.envelope_type, SlackEnvelopeKind::Hello);
        assert_eq!(hello.envelope_id, "");
        assert!(hello.payload.is_null());

        let disconnect = parse_slack_socket_envelope(
            r#"{"type":"disconnect","envelope_id":"bye-1","reason":"requested"}"#,
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        assert_eq!(disconnect.envelope_type, SlackEnvelopeKind::Disconnect);
        assert_eq!(disconnect.envelope_id, "bye-1");

        let ack = build_slack_socket_ack("event-1", Some(json!({"ok": true}))).unwrap();
        let encoded = ack.to_json().unwrap();
        let decoded: SlackSocketAck = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, ack);
        assert_eq!(
            serde_json::from_str::<Value>(&encoded).unwrap()["payload"]["ok"],
            true
        );
        assert!(!format!("{ack:?}").contains("event-1"));
    }

    #[test]
    fn parses_typed_interactive_block_actions() {
        let envelope = parse_slack_socket_envelope(
            &interactive_raw("event-1", "U1", "T1", "C1", "approve"),
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        assert_eq!(envelope.envelope_type, SlackEnvelopeKind::Interactive);
        assert!(envelope.accepts_response_payload);
        assert_eq!(envelope.retry_attempt, Some(0));
        let event = parse_slack_interactive_event(&envelope).unwrap();
        assert_eq!(event.callback_type, "block_actions");
        assert_eq!(event.team_id, "T1");
        assert_eq!(event.channel_id, "C1");
        assert_eq!(event.user_id, "U1");
        assert_eq!(event.trigger_id, "trigger-1");
        assert_eq!(event.message_ts, "1700000000.000100");
        assert_eq!(event.actions.len(), 1);
        let action = &event.actions[0];
        assert_eq!(action.action_id, "approve");
        assert_eq!(action.block_id, "block-1");
        assert_eq!(action.value, "value-1");
        assert_eq!(action.action_type, "button");
        let debug = format!("{event:?} {action:?}");
        assert!(!debug.contains("U1"));
        assert!(!debug.contains("approve"));
        assert!(!debug.contains("value-1"));
    }

    #[test]
    fn rejects_oversized_malformed_and_invalid_envelopes() {
        let oversized = " ".repeat(MAX_SLACK_ENVELOPE_BYTES + 1);
        assert!(parse_slack_socket_envelope(&oversized, MAX_SLACK_ENVELOPE_BYTES).is_err());
        assert!(parse_slack_socket_envelope("{}", 0).is_err());
        assert!(parse_slack_socket_envelope("{", MAX_SLACK_ENVELOPE_BYTES).is_err());
        assert!(parse_slack_socket_envelope("[]", MAX_SLACK_ENVELOPE_BYTES).is_err());
        for raw in [
            r#"{"type":"events_api","envelope_id":""}"#,
            r#"{"type":"events_api","envelope_id":"  "}"#,
            r#"{"type":"events_api","envelope_id":"bad\u0000id"}"#,
            r#"{"type":"events_api","envelope_id":"bad\nid"}"#,
            r#"{"type":"events_api"}"#,
            r#"{"type":"events_api","envelope_id":null}"#,
            r#"{"envelope_id":"event-1"}"#,
            r#"{"type":"events_api","envelope_id":"event-1","retry_attempt":-1}"#,
            r#"{"type":"events_api","envelope_id":"event-1","accepts_response_payload":"yes"}"#,
        ] {
            assert!(
                parse_slack_socket_envelope(raw, MAX_SLACK_ENVELOPE_BYTES).is_err(),
                "{raw}"
            );
        }
        let long_id = "x".repeat(MAX_SLACK_ENVELOPE_ID_BYTES + 1);
        let raw = json!({"type": "events_api", "envelope_id": long_id}).to_string();
        assert!(parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).is_err());
        assert!(build_slack_socket_ack("bad\u{202E}", None).is_err());
    }

    #[test]
    fn rejects_whitespace_and_invisible_envelope_ids() {
        for envelope_id in [
            " id ",
            "id with space",
            "id\u{2003}with-unicode-space",
            "bad\u{00AD}id",
            "bad\u{180E}id",
            "bad\u{FFF9}id",
            "bad\u{E0001}id",
        ] {
            let raw = json!({"type": "events_api", "envelope_id": envelope_id}).to_string();
            assert!(
                parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).is_err(),
                "{envelope_id:?}"
            );
            assert!(
                build_slack_socket_ack(envelope_id, None).is_err(),
                "{envelope_id:?}"
            );
        }
    }

    #[test]
    fn rejects_more_than_sixteen_actions() {
        let actions: Vec<Value> = (0..=MAX_SLACK_ACTIONS)
            .map(|index| {
                json!({
                    "action_id": format!("action-{index}"),
                    "block_id": "block",
                    "value": "value",
                    "type": "button"
                })
            })
            .collect();
        let raw = json!({
            "envelope_id": "event-many",
            "type": "interactive",
            "payload": {
                "type": "block_actions",
                "team": {"id": "T1"},
                "channel": {"id": "C1"},
                "user": {"id": "U1"},
                "actions": actions
            }
        })
        .to_string();
        let envelope = parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).unwrap();
        assert!(parse_slack_interactive_event(&envelope).is_err());
    }

    #[test]
    fn allowlist_is_trimmed_fail_closed_and_scoped() {
        let event = parse_event("U1", "T1", "C1");
        let empty = SlackClickerAllowlist::default();
        assert!(!empty.is_allowed(&event));

        let allowlist = SlackClickerAllowlist::new([" ", " U1 ", "U2"])
            .with_channels([" C1 "])
            .with_teams([" T1 "]);
        assert!(allowlist.is_allowed(&event));
        assert!(!allowlist.is_allowed(&parse_event("U3", "T1", "C1")));
        assert!(!allowlist.is_allowed(&parse_event("U1", "T2", "C1")));
        assert!(!allowlist.is_allowed(&parse_event("U1", "T1", "C2")));
        assert!(
            !SlackClickerAllowlist::new(["U1"])
                .with_channels(std::iter::empty::<&str>())
                .is_allowed(&event)
        );
        assert!(
            !SlackClickerAllowlist::new(["U1"])
                .with_teams(std::iter::empty::<&str>())
                .is_allowed(&event)
        );
        let debug = format!("{allowlist:?}");
        assert!(!debug.contains("U1"));
        assert!(!debug.contains("T1"));
        assert!(!debug.contains("C1"));
    }

    #[tokio::test]
    async fn empty_allowlist_denies_without_invoking_handler() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::default(),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let raw = interactive_raw(
            "event-denied",
            "U-secret",
            "T-secret",
            "C-secret",
            "approve",
        );
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let encoded = ack.to_json().unwrap();
        assert_eq!(ack.payload.as_ref().unwrap()["error"], "action_not_allowed");
        assert!(!encoded.contains("U-secret"));
        assert!(!encoded.contains("T-secret"));
        assert!(!encoded.contains("C-secret"));
        assert!(!encoded.contains("unused-secret-token"));
    }

    #[tokio::test]
    async fn wrong_team_channel_or_user_is_denied_before_dispatch() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(Arc::clone(&calls), None));
        let allowlist = SlackClickerAllowlist::new(["U1"])
            .with_teams(["T1"])
            .with_channels(["C1"]);
        let dispatcher = SlackSocketDispatcher::new(
            allowlist,
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        for (index, (user, team, channel)) in
            [("U2", "T1", "C1"), ("U1", "T2", "C1"), ("U1", "T1", "C2")]
                .into_iter()
                .enumerate()
        {
            let raw = interactive_raw(&format!("denied-{index}"), user, team, channel, "approve");
            let ack = dispatcher
                .handle_envelope_json(&raw)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(ack.payload.as_ref().unwrap()["error"], "action_not_allowed");
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let raw = interactive_raw("allowed-1", "U1", "T1", "C1", "approve");
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn duplicate_envelope_retry_reuses_ack_without_second_dispatch() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            1,
        );
        let raw = interactive_raw("event-retry", "U1", "T1", "C1", "approve");
        let first = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        let second = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(first, second);
        assert_eq!(first.payload.as_ref().unwrap()["handled"], true);
        assert_eq!(dispatcher.max_seen_envelopes(), 1);
    }

    #[tokio::test]
    async fn concurrent_retry_shares_ack_without_head_of_line_blocking() {
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Barrier::new(2));
        let release = Arc::new(tokio::sync::Barrier::new(2));
        let blocked_handler = Arc::new(BarrierHandler::new(
            Arc::clone(&calls),
            Arc::clone(&started),
            Arc::clone(&release),
        ));
        let immediate_handler = Arc::new(TestHandler::new(
            Arc::new(AtomicUsize::new(0)),
            Some(json!({"immediate": true})),
        ));
        let handlers = BTreeMap::from([
            (
                "blocked".to_owned(),
                blocked_handler as Arc<dyn SlackActionHandler>,
            ),
            (
                "immediate".to_owned(),
                immediate_handler as Arc<dyn SlackActionHandler>,
            ),
        ]);
        let dispatcher = Arc::new(SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handlers,
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        ));
        let raw = interactive_raw("event-concurrent", "U1", "T1", "C1", "blocked");
        let first = tokio::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            let raw = raw.clone();
            async move { dispatcher.handle_envelope_json(&raw).await }
        });
        started.wait().await;

        let duplicate = tokio::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            let raw = raw.clone();
            async move { dispatcher.handle_envelope_json(&raw).await }
        });
        tokio::task::yield_now().await;
        assert!(!duplicate.is_finished());

        let unrelated_raw = interactive_raw("event-unrelated", "U1", "T1", "C1", "immediate");
        let unrelated_ack = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            dispatcher.handle_envelope_json(&unrelated_raw),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(unrelated_ack.payload.as_ref().unwrap()["immediate"], true);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        release.wait().await;
        let first_ack = first.await.unwrap().unwrap().unwrap();
        let duplicate_ack = duplicate.await.unwrap().unwrap().unwrap();
        assert_eq!(first_ack, duplicate_ack);
        assert_eq!(first_ack.payload.as_ref().unwrap()["handled"], true);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancelled_handler_retry_reuses_neutral_ack_without_reexecution() {
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Barrier::new(2));
        let release = Arc::new(tokio::sync::Barrier::new(2));
        let handler = Arc::new(BarrierHandler::new(
            Arc::clone(&calls),
            Arc::clone(&started),
            release,
        ));
        let handlers =
            BTreeMap::from([("blocked".to_owned(), handler as Arc<dyn SlackActionHandler>)]);
        let dispatcher = Arc::new(SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handlers,
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        ));
        let raw = interactive_raw("event-cancelled", "U1", "T1", "C1", "blocked");
        let task = tokio::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            let raw = raw.clone();
            async move { dispatcher.handle_envelope_json(&raw).await }
        });
        started.wait().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());

        let retry_ack = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            dispatcher.handle_envelope_json(&raw),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(retry_ack.envelope_id, "event-cancelled");
        assert_eq!(retry_ack.payload.as_ref().unwrap()["ok"], false);
        assert_eq!(
            retry_ack.payload.as_ref().unwrap()["error"],
            "action_failed"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn one_entry_window_evicts_oldest_completed_envelope_first() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            1,
        );
        let raw_a = interactive_raw("event-a", "U1", "T1", "C1", "approve");
        let raw_b = interactive_raw("event-b", "U1", "T1", "C1", "approve");

        let first_a = dispatcher
            .handle_envelope_json(&raw_a)
            .await
            .unwrap()
            .unwrap();
        dispatcher
            .handle_envelope_json(&raw_b)
            .await
            .unwrap()
            .unwrap();
        let replayed_a = dispatcher
            .handle_envelope_json(&raw_a)
            .await
            .unwrap()
            .unwrap();

        assert_eq!(first_a, replayed_a);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let seen = lock_seen(&dispatcher.seen);
        assert_eq!(seen.entries.len(), 1);
        assert!(seen.entries.contains_key("event-a"));
        assert!(!seen.entries.contains_key("event-b"));
    }

    #[test]
    fn strips_bidi_control_zero_width_and_line_separator_characters() {
        let raw = json!({
            "envelope_id": "event-sanitize",
            "type": "interactive",
            "payload": {
                "type": "block_actions",
                "team": {"id": "T1"},
                "channel": {"id": "C1"},
                "user": {"id": "U1"},
                "actions": [{
                    "action_id": "app\u{202E}\u{200B}\u{0000}rove",
                    "block_id": "bl\u{2028}ock",
                    "value": "va\u{202E}l\u{2028}u\u{200B}e\u{0000}",
                    "type": "button"
                }]
            }
        })
        .to_string();
        let envelope = parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).unwrap();
        let event = parse_slack_interactive_event(&envelope).unwrap();
        let action = &event.actions[0];
        assert_eq!(action.action_id, "approve");
        assert_eq!(action.block_id, "bl ock");
        assert_eq!(action.value, "val ue");
        for field in [&action.action_id, &action.block_id, &action.value] {
            assert!(!field.contains(['\u{202E}', '\u{2028}', '\u{200B}', '\0']));
        }
    }

    #[tokio::test]
    async fn handler_error_returns_neutral_ack_without_sensitive_details() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::failing(Arc::clone(&calls)));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let raw = interactive_raw("event-error", "U1", "T1", "C1", "approve");
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(ack.payload.as_ref().unwrap()["error"], "action_failed");
        let encoded = ack.to_json().unwrap();
        assert!(!encoded.contains("super-secret-token"));
        assert!(!encoded.contains("plugin failed"));
        assert!(!encoded.contains("unused-secret-token"));
    }

    #[tokio::test]
    async fn hello_disconnect_return_none_and_ack_payloads_are_bounded() {
        let dispatcher =
            SlackSocketDispatcher::new(SlackClickerAllowlist::default(), BTreeMap::new(), 0);
        for raw in [
            r#"{"type":"hello"}"#,
            r#"{"type":"disconnect","envelope_id":"disconnect-1"}"#,
        ] {
            assert!(
                dispatcher
                    .handle_envelope_json(raw)
                    .await
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(dispatcher.max_seen_envelopes(), 1);
        let oversized = json!({"text": "x".repeat(MAX_SLACK_ACK_PAYLOAD_BYTES)});
        assert!(build_slack_socket_ack("event-1", Some(oversized)).is_err());
    }

    #[tokio::test]
    async fn ws_session_acks_interactive_envelope_and_exits_on_disconnect() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(interactive_raw(
                    "event-1", "U1", "T1", "C1", "approve",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            let request = timeout(Duration::from_secs(5), socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(request.is_text());
            let acknowledgement: Value = serde_json::from_str(request.to_text().unwrap()).unwrap();
            assert_eq!(acknowledgement["envelope_id"], "event-1");
            assert_eq!(acknowledgement["payload"]["handled"], true);
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(
                    r#"{"type":"disconnect","envelope_id":"disconnect-1"}"#,
                )),
            )
            .await
            .unwrap()
            .unwrap();
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let reason = timeout(
            Duration::from_secs(5),
            dispatcher.run_slack_socket_session(client, shutdown_rx),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Disconnect);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn ws_session_stops_cleanly_on_shutdown_signal() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            loop {
                let message = timeout(Duration::from_secs(5), socket.next())
                    .await
                    .unwrap();
                match message {
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let dispatcher =
            SlackSocketDispatcher::new(SlackClickerAllowlist::default(), BTreeMap::new(), 0);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let session = tokio::spawn(async move {
            dispatcher
                .run_slack_socket_session(client, shutdown_rx)
                .await
        });
        tokio::task::yield_now().await;
        shutdown_tx.send(true).unwrap();
        let reason = timeout(Duration::from_secs(5), session)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Shutdown);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn ws_session_skips_oversized_text_frame_and_continues() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text("x".repeat(MAX_SLACK_ENVELOPE_BYTES + 1))),
            )
            .await
            .unwrap()
            .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(interactive_raw(
                    "event-oversized",
                    "U1",
                    "T1",
                    "C1",
                    "approve",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            let request = timeout(Duration::from_secs(5), socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let acknowledgement: Value = serde_json::from_str(request.to_text().unwrap()).unwrap();
            assert_eq!(acknowledgement["envelope_id"], "event-oversized");
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(
                    r#"{"type":"disconnect","envelope_id":"disconnect-1"}"#,
                )),
            )
            .await
            .unwrap()
            .unwrap();
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let reason = timeout(
            Duration::from_secs(5),
            dispatcher.run_slack_socket_session(client, shutdown_rx),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Disconnect);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn ws_session_shutdown_interrupts_stalled_handler() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(interactive_raw(
                    "event-stalled",
                    "U1",
                    "T1",
                    "C1",
                    "blocked",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            loop {
                let message = timeout(Duration::from_secs(5), socket.next())
                    .await
                    .unwrap();
                match message {
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Barrier::new(2));
        let handler = Arc::new(PendingHandler::new(
            Arc::clone(&calls),
            Arc::clone(&started),
        ));
        let handlers =
            BTreeMap::from([("blocked".to_owned(), handler as Arc<dyn SlackActionHandler>)]);
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handlers,
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let session = tokio::spawn(async move {
            dispatcher
                .run_slack_socket_session(client, shutdown_rx)
                .await
        });
        timeout(Duration::from_secs(5), started.wait())
            .await
            .unwrap();
        shutdown_tx.send(true).unwrap();
        let reason = timeout(Duration::from_secs(5), session)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Shutdown);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[test]
    fn connections_open_response_strictly_validates_json_url_and_size() {
        let valid = json!({
            "ok": true,
            "url": "wss://wss-primary.slack.com/link?ticket=private-ticket"
        });
        let parsed =
            parse_slack_connections_open_response(&valid.to_string().into_bytes(), false).unwrap();
        assert_eq!(parsed.scheme(), "wss");
        assert_eq!(parsed.domain(), Some("wss-primary.slack.com"));

        for invalid_url in [
            "http://wss-primary.slack.com/link?ticket=private-ticket",
            "ws://wss-primary.slack.com/link?ticket=private-ticket",
            "wss://socket.example.invalid/link?ticket=private-ticket",
            "wss://user:password@wss-primary.slack.com/link?ticket=private-ticket",
            "wss://wss-primary.slack.com.evil.invalid/link?ticket=private-ticket",
            "wss://slack.com/link?ticket=private-ticket",
            "wss://wss-primary.slack.com/link?ticket=private-ticket#fragment",
        ] {
            let body = json!({"ok": true, "url": invalid_url})
                .to_string()
                .into_bytes();
            let error = parse_slack_connections_open_response(&body, false).unwrap_err();
            assert!(
                !error.to_string().contains("private-ticket"),
                "error leaked Socket Mode ticket: {error}"
            );
        }
        for body in [
            b"{".as_slice(),
            br#"{"ok":false,"error":"invalid_auth"}"#.as_slice(),
            br#"{"ok":true}"#.as_slice(),
            br"[]".as_slice(),
        ] {
            assert!(parse_slack_connections_open_response(body, false).is_err());
        }
        let oversized = vec![b' '; MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES + 1];
        assert!(parse_slack_connections_open_response(&oversized, false).is_err());
    }

    #[test]
    fn rejects_raw_at_sign_in_socket_url_authority_without_leaking_ticket() {
        let error =
            validate_slack_socket_url("wss://@wss-primary.slack.com/link?ticket=private-ticket")
                .unwrap_err();
        assert!(!error.to_string().contains("private-ticket"));
    }

    #[test]
    fn slack_dns_target_contains_only_the_sanitized_origin() {
        let url =
            reqwest::Url::parse("ws://127.0.0.1:8443/link?ticket=private-loopback-ticket#fragment")
                .unwrap();
        let target = slack_dns_target(&url).unwrap();
        assert_eq!(target, "http://127.0.0.1:8443/");
        for secret in ["private-loopback-ticket", "link", "fragment"] {
            assert!(!target.contains(secret));
        }
    }

    fn loopback_runner(
        dispatcher: Arc<SlackSocketDispatcher>,
        connections_open_url: reqwest::Url,
    ) -> SlackSocketRunner {
        SlackSocketRunner {
            app_token: SecretString::from(["xapp", "loopback", "token"].join("-")),
            dispatcher,
            connections_open_url,
            allow_private_connections: true,
            open_timeout: Duration::from_secs(2),
            connect_timeout: Duration::from_secs(2),
            initial_reconnect_delay: Duration::from_millis(1),
            max_reconnect_delay: Duration::from_millis(4),
        }
    }

    async fn read_loopback_http_request(stream: &mut tokio::net::TcpStream) -> String {
        let mut request = Vec::new();
        loop {
            let mut buffer = [0_u8; 1024];
            let read = timeout(Duration::from_secs(5), stream.read(&mut buffer))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "HTTP request closed before its headers");
            request.extend_from_slice(&buffer[..read]);
            assert!(request.len() <= 16 * 1024, "unbounded test HTTP request");
            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                return String::from_utf8(request).unwrap();
            }
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn runner_refreshes_connections_open_after_disconnect_and_stops_on_shutdown() {
        let connections_listener =
            timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
                .await
                .unwrap()
                .unwrap();
        let connections_address = connections_listener.local_addr().unwrap();
        let websocket_listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let websocket_address = websocket_listener.local_addr().unwrap();
        let connections_open_calls = Arc::new(AtomicUsize::new(0));
        let socket_url = format!("ws://{websocket_address}/link?ticket=private-loopback-ticket");
        let connections_server = tokio::spawn({
            let connections_open_calls = Arc::clone(&connections_open_calls);
            let socket_url = socket_url.clone();
            async move {
                for _ in 0..2 {
                    let (mut stream, _) =
                        timeout(Duration::from_secs(5), connections_listener.accept())
                            .await
                            .unwrap()
                            .unwrap();
                    let request = read_loopback_http_request(&mut stream).await;
                    assert!(request.starts_with("POST /api/apps.connections.open HTTP/1.1\r\n"));
                    assert!(
                        request.to_ascii_lowercase().contains(
                            format!(
                                "authorization: bearer {}\r\n",
                                ["xapp", "loopback", "token"].join("-")
                            )
                            .as_str(),
                        )
                    );
                    let body = json!({"ok": true, "url": socket_url}).to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len(),
                    );
                    timeout(
                        Duration::from_secs(5),
                        stream.write_all(response.as_bytes()),
                    )
                    .await
                    .unwrap()
                    .unwrap();
                    timeout(Duration::from_secs(5), stream.shutdown())
                        .await
                        .unwrap()
                        .unwrap();
                    connections_open_calls.fetch_add(1, Ordering::SeqCst);
                }
            }
        });
        let (second_connection_tx, second_connection_rx) = tokio::sync::oneshot::channel();
        let websocket_server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), websocket_listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut first = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                first.send(Message::text(interactive_raw(
                    "event-reconnect",
                    "U1",
                    "T1",
                    "C1",
                    "approve",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            let acknowledgement = timeout(Duration::from_secs(5), first.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let acknowledgement: Value =
                serde_json::from_str(acknowledgement.to_text().unwrap()).unwrap();
            assert_eq!(acknowledgement["envelope_id"], "event-reconnect");
            assert_eq!(acknowledgement["payload"]["handled"], true);
            timeout(
                Duration::from_secs(5),
                first.send(Message::text(
                    r#"{"type":"disconnect","envelope_id":"disconnect-reconnect"}"#,
                )),
            )
            .await
            .unwrap()
            .unwrap();

            let (stream, _) = timeout(Duration::from_secs(5), websocket_listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut second = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            second_connection_tx.send(()).unwrap();
            loop {
                let message = timeout(Duration::from_secs(5), second.next())
                    .await
                    .unwrap();
                match message {
                    Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                    Some(Ok(_)) => {}
                }
            }
        });

        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = Arc::new(SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        ));
        let runner = Arc::new(loopback_runner(
            dispatcher,
            reqwest::Url::parse(&format!(
                "http://{connections_address}/api/apps.connections.open"
            ))
            .unwrap(),
        ));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let runner_task = tokio::spawn({
            let runner = Arc::clone(&runner);
            async move { runner.run(shutdown_rx).await }
        });
        timeout(Duration::from_secs(5), second_connection_rx)
            .await
            .unwrap()
            .unwrap();
        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), runner_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), connections_server)
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), websocket_server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(connections_open_calls.load(Ordering::SeqCst), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cancelled_native_turns_are_quiet_and_failures_are_noticed() {
        assert_eq!(
            native_turn_reply(Ok("reply".to_owned())),
            Some("reply".to_owned())
        );
        assert_eq!(
            native_turn_reply(Err(HermesError::Cancelled("stopped".to_owned()))),
            None
        );
        assert_eq!(
            native_turn_reply(Err(HermesError::Protocol("transport failed".to_owned()))),
            Some(SLACK_NATIVE_FAILURE_NOTICE.to_owned())
        );
    }

    #[tokio::test]
    async fn cancelled_native_turn_posts_nothing_to_slack() {
        struct CancelledHandler;

        #[async_trait::async_trait]
        impl SlackTurnHandler for CancelledHandler {
            async fn handle_turn(&self, _turn: &SlackInboundTurn) -> HermesResult<String> {
                Err(HermesError::Cancelled("stopped".to_owned()))
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let delivery = Arc::new(
            SlackWebClient::with_loopback_api_base_for_test(
                Zeroizing::new("xoxb-test-token".to_owned()),
                &format!("http://{address}"),
                &SecretScope::in_memory(),
            )
            .unwrap(),
        );
        let work = SlackNativeWork {
            turn: SlackInboundTurn {
                envelope_id: "event-cancelled".to_owned(),
                envelope_kind: SlackEnvelopeKind::EventsApi,
                session_id: SessionId("slack-cancelled-session".to_owned()),
                team_id: "T1".to_owned(),
                channel_id: "C1".to_owned(),
                user_id: "U1".to_owned(),
                text: "hello".to_owned(),
                chat_type: Some("channel".to_owned()),
                thread_ts: None,
                downloaded_attachments: Vec::new(),
                approval_audience: ApprovalAudience::default(),
            },
            response_url: None,
            inbound_files: Vec::new(),
            max_inbound_media_bytes: DEFAULT_MAX_INBOUND_MEDIA_BYTES,
            global_attachment_budget: Arc::new(SlackGlobalAttachmentBudget::new()),
        };
        let ordering = Arc::new(SlackTurnOrdering::new());
        let ticket = ordering.enqueue(&work.turn.session_id).unwrap();
        run_native_turn(
            Arc::new(CancelledHandler),
            delivery,
            Arc::new(Semaphore::new(1)),
            ticket,
            work,
            None,
        )
        .await;

        assert!(
            timeout(Duration::from_millis(100), listener.accept())
                .await
                .is_err(),
            "a cancelled native turn must not post a failure notice"
        );
    }

    fn native_event_raw(envelope_id: &str, channel_id: &str, user_id: &str, text: &str) -> String {
        json!({
            "type": "events_api",
            "envelope_id": envelope_id,
            "accepts_response_payload": false,
            "retry_attempt": 0,
            "payload": {
                "team_id": "T1",
                "event": {
                    "type": "message",
                    "user": user_id,
                    "channel": channel_id,
                    "channel_type": "channel",
                    "text": text,
                    "ts": "1700000000.000100"
                }
            }
        })
        .to_string()
    }

    fn event_with_timestamps(ts: &str, thread_ts: Option<&str>) -> Map<String, Value> {
        let mut event = Map::new();
        event.insert("ts".to_owned(), Value::String(ts.to_owned()));
        if let Some(thread_ts) = thread_ts {
            event.insert("thread_ts".to_owned(), Value::String(thread_ts.to_owned()));
        }
        event
    }

    #[test]
    fn session_ids_include_workspace_and_channel_for_direct_and_shared_chats() {
        let source = SlackEnvelopeKind::EventsApi.as_str();
        for (chat_type, channel_id, other_channel_id) in
            [("private", "D1", "D2"), ("channel", "C1", "C2")]
        {
            let base = native_session_id(
                "T1",
                source,
                Some(chat_type),
                channel_id,
                "U1",
                Some("1700000000.000100"),
            );
            let other_workspace = native_session_id(
                "T2",
                source,
                Some(chat_type),
                channel_id,
                "U1",
                Some("1700000000.000100"),
            );
            let other_channel = native_session_id(
                "T1",
                source,
                Some(chat_type),
                other_channel_id,
                "U1",
                Some("1700000000.000100"),
            );
            assert_ne!(
                base, other_workspace,
                "{chat_type} sessions must include the team"
            );
            assert_ne!(
                base, other_channel,
                "{chat_type} sessions must include the channel"
            );
        }
    }

    #[test]
    fn different_thread_roots_produce_different_sessions() {
        let source = SlackEnvelopeKind::EventsApi.as_str();
        let first_root = event_with_timestamps("1700000000.000100", None);
        let second_root = event_with_timestamps("1700000000.000200", None);
        let first_anchor = native_session_anchor(&first_root, None, Some("channel"));
        let second_anchor = native_session_anchor(&second_root, None, Some("channel"));
        assert_ne!(first_anchor, second_anchor);
        assert_ne!(
            native_session_id(
                "T1",
                source,
                Some("channel"),
                "C1",
                "U1",
                first_anchor.as_deref(),
            ),
            native_session_id(
                "T1",
                source,
                Some("channel"),
                "C1",
                "U1",
                second_anchor.as_deref(),
            ),
        );

        let first_thread =
            native_session_anchor(&first_root, Some("1700000000.000300"), Some("channel"));
        let second_thread =
            native_session_anchor(&first_root, Some("1700000000.000400"), Some("channel"));
        assert_ne!(first_thread, second_thread);
        assert_ne!(
            native_session_id(
                "T1",
                source,
                Some("channel"),
                "C1",
                "U1",
                first_thread.as_deref(),
            ),
            native_session_id(
                "T1",
                source,
                Some("channel"),
                "C1",
                "U1",
                second_thread.as_deref(),
            ),
        );
    }

    #[test]
    fn thread_replies_share_the_root_session() {
        let source = SlackEnvelopeKind::EventsApi.as_str();
        let root = event_with_timestamps("1700000000.000100", None);
        let reply = event_with_timestamps("1700000000.000200", Some("1700000000.000100"));
        let root_anchor = native_session_anchor(&root, None, Some("channel"));
        let reply_anchor =
            native_session_anchor(&reply, Some("1700000000.000100"), Some("channel"));
        assert_eq!(root_anchor, reply_anchor);
        assert_eq!(
            native_session_id(
                "T1",
                source,
                Some("channel"),
                "C1",
                "U1",
                root_anchor.as_deref(),
            ),
            native_session_id(
                "T1",
                source,
                Some("channel"),
                "C1",
                "U1",
                reply_anchor.as_deref(),
            ),
        );
    }

    #[test]
    fn direct_messages_without_threads_share_one_conversation() {
        let source = SlackEnvelopeKind::EventsApi.as_str();
        let first = event_with_timestamps("1700000000.000100", None);
        let second = event_with_timestamps("1700000000.000200", None);
        let first_anchor = native_session_anchor(&first, None, Some("private"));
        let second_anchor = native_session_anchor(&second, None, Some("private"));
        assert_eq!(first_anchor, None);
        assert_eq!(second_anchor, None);
        assert_eq!(
            native_session_id(
                "T1",
                source,
                Some("private"),
                "D1",
                "U1",
                first_anchor.as_deref(),
            ),
            native_session_id(
                "T1",
                source,
                Some("private"),
                "D1",
                "U1",
                second_anchor.as_deref(),
            ),
        );
    }

    #[test]
    fn slash_command_sessions_never_collide_with_event_sessions() {
        let event = native_session_id(
            "T1",
            SlackEnvelopeKind::EventsApi.as_str(),
            Some("channel"),
            "C1",
            "U1",
            None,
        );
        let slash = native_session_id(
            "T1",
            SlackEnvelopeKind::SlashCommands.as_str(),
            Some("channel"),
            "C1",
            "U1",
            None,
        );
        assert_ne!(event, slash);
    }

    #[test]
    fn session_field_encoding_resists_delimiter_smuggling() {
        let source = SlackEnvelopeKind::EventsApi.as_str();
        let team_then_channel = native_session_id("a:b", source, Some("channel"), "c", "U1", None);
        let channel_then_user = native_session_id("a", source, Some("channel"), "b:c", "U1", None);
        assert_ne!(team_then_channel, channel_then_user);

        let channel_then_user = native_session_id("T1", source, Some("channel"), "a:b", "c", None);
        let user_then_anchor = native_session_id("T1", source, Some("channel"), "a", "b:c", None);
        assert_ne!(channel_then_user, user_then_anchor);

        let user_then_anchor =
            native_session_id("T1", source, Some("channel"), "C1", "a:b", Some("c"));
        let anchor_remainder =
            native_session_id("T1", source, Some("channel"), "C1", "a", Some("b:c"));
        assert_ne!(user_then_anchor, anchor_remainder);
    }

    #[tokio::test]
    async fn outbound_thread_ts_reply_routing_is_unchanged() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let body = read_loopback_http_body(&mut stream).await;
            let response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                            Content-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
            timeout(
                Duration::from_secs(5),
                stream.write_all(response.as_bytes()),
            )
            .await
            .unwrap()
            .unwrap();
            timeout(Duration::from_secs(5), stream.shutdown())
                .await
                .unwrap()
                .unwrap();
            serde_json::from_str::<Value>(&body).unwrap()
        });

        let envelope = SlackSocketEnvelope {
            envelope_id: "event-thread-reply".to_owned(),
            envelope_type: SlackEnvelopeKind::EventsApi,
            accepts_response_payload: false,
            retry_attempt: None,
            payload: json!({}),
        };
        let turn = native_turn(
            &envelope,
            "T1".to_owned(),
            "C1".to_owned(),
            "U1".to_owned(),
            "threaded reply".to_owned(),
            Some("channel".to_owned()),
            Some("1700000000.000100".to_owned()),
            Some("1700000000.000200"),
        );
        loopback_delivery(address)
            .post_chat_message(&turn, "threaded reply")
            .await
            .unwrap();
        let payload = timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(payload["channel"], "C1");
        assert_eq!(payload["text"], "threaded reply");
        assert_eq!(
            payload["thread_ts"], "1700000000.000100",
            "delivery must keep the reply thread rather than the session anchor"
        );
    }

    async fn read_loopback_http_body(stream: &mut tokio::net::TcpStream) -> String {
        let mut request = Vec::new();
        loop {
            let mut buffer = [0_u8; 1024];
            let read = timeout(Duration::from_secs(5), stream.read(&mut buffer))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "HTTP request closed before its body");
            request.extend_from_slice(&buffer[..read]);
            assert!(request.len() <= 32 * 1024, "unbounded test HTTP request");
            let Some(headers_end) = request.windows(4).position(|window| window == b"\r\n\r\n")
            else {
                continue;
            };
            let headers = String::from_utf8_lossy(&request[..headers_end]);
            let Some(content_length) = headers.lines().find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            }) else {
                panic!("test HTTP request has no Content-Length");
            };
            let body_start = headers_end + 4;
            if request.len() >= body_start + content_length {
                return String::from_utf8(
                    request[body_start..body_start + content_length].to_vec(),
                )
                .unwrap();
            }
        }
    }

    async fn accept_slack_post(
        listener: &TcpListener,
        sent: Option<&tokio::sync::mpsc::UnboundedSender<String>>,
    ) -> String {
        let (mut stream, _) = timeout(Duration::from_secs(5), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let body = read_loopback_http_body(&mut stream).await;
        let payload: Value = serde_json::from_str(&body).unwrap();
        let text = payload["text"].as_str().unwrap().to_owned();
        if let Some(sent) = sent {
            let _ = sent.send(text.clone());
        }
        let response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
        timeout(
            Duration::from_secs(5),
            stream.write_all(response.as_bytes()),
        )
        .await
        .unwrap()
        .unwrap();
        timeout(Duration::from_secs(5), stream.shutdown())
            .await
            .unwrap()
            .unwrap();
        text
    }

    async fn collect_slack_posts(listener: TcpListener, expected: usize) -> Vec<String> {
        let mut texts = Vec::with_capacity(expected);
        for _ in 0..expected {
            texts.push(accept_slack_post(&listener, None).await);
        }
        texts
    }

    fn loopback_delivery(address: std::net::SocketAddr) -> Arc<SlackWebClient> {
        Arc::new(
            SlackWebClient::with_loopback_api_base_for_test(
                Zeroizing::new("xoxb-test-token".to_owned()),
                &format!("http://{address}"),
                &SecretScope::in_memory(),
            )
            .unwrap(),
        )
    }

    fn native_dispatcher(
        handler: Arc<dyn SlackTurnHandler>,
        delivery: Arc<SlackWebClient>,
    ) -> SlackSocketDispatcher {
        SlackSocketDispatcher::new(
            // Native events use the same identity allowlist as clickers; allow
            // both users so the distinct-session test below reaches dispatch.
            SlackClickerAllowlist::new(["U1", "U2"]),
            BTreeMap::new(),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        )
        .with_native_turns(handler, delivery, "UBOT")
        .unwrap()
    }

    struct OrderedNativeHandler {
        calls: Arc<Mutex<Vec<String>>>,
        first_started: Arc<tokio::sync::Notify>,
        release_first: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl SlackTurnHandler for OrderedNativeHandler {
        async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
            self.calls.lock().unwrap().push(turn.text.clone());
            if turn.text == "first" {
                self.first_started.notify_one();
                self.release_first.notified().await;
            }
            Ok(turn.text.clone())
        }
    }

    #[tokio::test]
    async fn native_turns_admitted_in_order_deliver_in_strict_arrival_order() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(collect_slack_posts(listener, 2));

        let calls = Arc::new(Mutex::new(Vec::new()));
        let first_started = Arc::new(tokio::sync::Notify::new());
        let release_first = Arc::new(tokio::sync::Notify::new());
        let dispatcher = native_dispatcher(
            Arc::new(OrderedNativeHandler {
                calls: Arc::clone(&calls),
                first_started: Arc::clone(&first_started),
                release_first: Arc::clone(&release_first),
            }),
            loopback_delivery(address),
        );

        // Admission order is the call order; no stripe is pre-locked by the
        // test, so this exercises the synchronous arrival ticket itself.
        let first = native_event_raw("event-first", "C1", "U1", "first");
        let second = native_event_raw("event-second", "C1", "U1", "second");
        assert!(
            dispatcher
                .handle_envelope_json(&first)
                .await
                .unwrap()
                .is_some()
        );
        assert!(
            dispatcher
                .handle_envelope_json(&second)
                .await
                .unwrap()
                .is_some()
        );

        timeout(Duration::from_secs(2), first_started.notified())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["first".to_owned()],
            "the second turn must not start before the first turn finishes"
        );

        release_first.notify_one();
        let delivered = timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(delivered, vec!["first".to_owned(), "second".to_owned()]);
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["first".to_owned(), "second".to_owned()]
        );
    }

    struct StalledNativeHandler {
        first_started: Arc<tokio::sync::Notify>,
        release_first: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl SlackTurnHandler for StalledNativeHandler {
        async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
            if turn.text == "a1" {
                self.first_started.notify_one();
                self.release_first.notified().await;
            }
            Ok(turn.text.clone())
        }
    }

    #[tokio::test]
    async fn queued_same_session_turns_do_not_consume_global_turn_permits() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (sent, mut received) = tokio::sync::mpsc::unbounded_channel();
        let server = tokio::spawn(async move {
            let mut texts = Vec::new();
            for _ in 0..5 {
                texts.push(accept_slack_post(&listener, Some(&sent)).await);
            }
            texts
        });

        let first_started = Arc::new(tokio::sync::Notify::new());
        let release_first = Arc::new(tokio::sync::Notify::new());
        let mut dispatcher = native_dispatcher(
            Arc::new(StalledNativeHandler {
                first_started: Arc::clone(&first_started),
                release_first: Arc::clone(&release_first),
            }),
            loopback_delivery(address),
        );
        // Two global slots: the stalled session may hold one, while its queued
        // waiters must hold none so session B can still use the other.
        dispatcher.native_turns.as_mut().unwrap().permits = Arc::new(Semaphore::new(2));

        // Pin the precondition instead of relying on a 2s timeout: if these two
        // sessions ever share a stripe, B would queue behind stalled A1.
        let session_a = native_session_id(
            "T1",
            SlackEnvelopeKind::EventsApi.as_str(),
            Some("channel"),
            "C1",
            "U1",
            Some("1700000000.000100"),
        );
        let session_b = native_session_id(
            "T1",
            SlackEnvelopeKind::EventsApi.as_str(),
            Some("channel"),
            "C2",
            "U2",
            Some("1700000000.000100"),
        );
        assert_ne!(
            SlackTurnOrdering::stripe_index(&session_a),
            SlackTurnOrdering::stripe_index(&session_b),
            "test sessions must map to distinct ordering stripes"
        );

        for (index, text) in ["a1", "a2", "a3", "a4"].into_iter().enumerate() {
            let raw = native_event_raw(&format!("event-a{index}"), "C1", "U1", text);
            let ack = dispatcher
                .handle_envelope_json(&raw)
                .await
                .unwrap()
                .unwrap();
            assert!(
                ack.payload.is_none(),
                "queued turn {text} was refused early: {ack:?}"
            );
        }
        let raw = native_event_raw("event-a5", "C1", "U1", "a5");
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ack.payload.as_ref().unwrap()["error"], "turn_busy");

        timeout(Duration::from_secs(2), first_started.notified())
            .await
            .unwrap();

        // Session B hashes to a different stripe; it must obtain the second
        // permit and deliver while session A's first turn is still stalled.
        let raw = native_event_raw("event-b", "C2", "U2", "b");
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none(), "session B was refused: {ack:?}");
        assert_eq!(
            timeout(Duration::from_secs(2), received.recv())
                .await
                .unwrap()
                .unwrap(),
            "b",
            "session B must deliver while session A's first turn is stalled"
        );

        // Session A's queued turns still deliver in admission order.
        release_first.notify_one();
        let delivered = timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            delivered,
            vec![
                "b".to_owned(),
                "a1".to_owned(),
                "a2".to_owned(),
                "a3".to_owned(),
                "a4".to_owned()
            ]
        );
    }

    /// Serve one loopback inbound-file download and return the requested path.
    async fn serve_loopback_file(
        listener: &TcpListener,
        content_type: &str,
        body: &[u8],
    ) -> String {
        let (mut stream, _) = timeout(Duration::from_secs(5), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let mut request = Vec::new();
        loop {
            let mut buffer = [0_u8; 1024];
            let read = timeout(Duration::from_secs(5), stream.read(&mut buffer))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "file download closed before its headers");
            request.extend_from_slice(&buffer[..read]);
            assert!(request.len() <= 32 * 1024, "unbounded test file request");
            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        let head = String::from_utf8_lossy(&request).into_owned();
        let path = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or_default()
            .to_owned();
        assert!(
            head.starts_with("GET "),
            "inbound file downloads must be GETs"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        timeout(
            Duration::from_secs(5),
            stream.write_all(response.as_bytes()),
        )
        .await
        .unwrap()
        .unwrap();
        timeout(Duration::from_secs(5), stream.write_all(body))
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), stream.shutdown())
            .await
            .unwrap()
            .unwrap();
        path
    }

    fn loopback_file_url(address: std::net::SocketAddr, path: &str) -> String {
        format!("http://{address}/files-pri/T1/{path}")
    }

    fn native_file_entry(name: &str, mimetype: &str, size: u64, url: &str) -> Value {
        json!({
            "id": format!("F-{name}"),
            "name": name,
            "mimetype": mimetype,
            "size": size,
            "url_private_download": url,
        })
    }

    fn native_files_event_raw(
        envelope_id: &str,
        channel_id: &str,
        user_id: &str,
        text: &str,
        files: &Value,
    ) -> String {
        json!({
            "type": "events_api",
            "envelope_id": envelope_id,
            "accepts_response_payload": false,
            "retry_attempt": 0,
            "payload": {
                "team_id": "T1",
                "event": {
                    "type": "message",
                    "user": user_id,
                    "channel": channel_id,
                    "channel_type": "channel",
                    "text": text,
                    "ts": "1700000000.000100",
                    "files": files
                }
            }
        })
        .to_string()
    }

    struct GlobalBudgetProbeHandler {
        turns: Mutex<Vec<SlackInboundTurn>>,
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        gated_envelope: String,
    }

    #[async_trait::async_trait]
    impl SlackTurnHandler for GlobalBudgetProbeHandler {
        async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
            self.turns.lock().unwrap().push(turn.clone());
            if turn.envelope_id == self.gated_envelope {
                self.started.notify_one();
                self.release.notified().await;
            }
            Ok("ok".to_owned())
        }
    }

    async fn wait_for_recorded_turns(handler: &GlobalBudgetProbeHandler, count: usize) {
        timeout(Duration::from_secs(5), async {
            loop {
                if handler.turns.lock().unwrap().len() >= count {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_global_budget_drain(budget: &SlackGlobalAttachmentBudget) {
        timeout(Duration::from_secs(5), async {
            while budget.used() != 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn concurrent_turns_share_the_global_attachment_budget() {
        let post_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let post_address = post_listener.local_addr().unwrap();

        let files_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let files_address = files_listener.local_addr().unwrap();
        let file_body = vec![b'x'; 1536];
        let files_server = tokio::spawn(async move {
            loop {
                let _ = serve_loopback_file(&files_listener, "image/png", &file_body).await;
            }
        });

        let handler = Arc::new(GlobalBudgetProbeHandler {
            turns: Mutex::new(Vec::new()),
            started: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            gated_envelope: "event-global-a".to_owned(),
        });
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1", "U2"]),
            BTreeMap::new(),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        )
        .with_native_turns(
            Arc::clone(&handler) as Arc<dyn SlackTurnHandler>,
            loopback_delivery(post_address),
            "UBOT",
        )
        .unwrap()
        .with_global_attachment_budget(3072);
        let budget = Arc::clone(
            &dispatcher
                .native_turns
                .as_ref()
                .unwrap()
                .global_attachment_budget,
        );
        assert_eq!(budget.limit(), 3072);
        assert_eq!(budget.used(), 0);

        // Pin the precondition: the two concurrent sessions must map to
        // distinct ordering stripes, so turn B truly runs beside gated turn A.
        let session_a = native_session_id(
            "T1",
            SlackEnvelopeKind::EventsApi.as_str(),
            Some("channel"),
            "C1",
            "U1",
            Some("1700000000.000100"),
        );
        let session_b = native_session_id(
            "T1",
            SlackEnvelopeKind::EventsApi.as_str(),
            Some("channel"),
            "C2",
            "U2",
            Some("1700000000.000100"),
        );
        assert_ne!(
            SlackTurnOrdering::stripe_index(&session_a),
            SlackTurnOrdering::stripe_index(&session_b),
            "the concurrent sessions must map to distinct ordering stripes"
        );

        let max_used = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let sampler = tokio::spawn({
            let budget = Arc::clone(&budget);
            let max_used = Arc::clone(&max_used);
            async move {
                loop {
                    max_used.fetch_max(budget.used(), Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        });

        // Turn A downloads two 1536-byte files, jointly saturating the 3.0 KB
        // global budget, then holds its turn (and reservation) open.
        let files_a = json!([
            native_file_entry(
                "a1.png",
                "image/png",
                1536,
                &loopback_file_url(files_address, "a1.png")
            ),
            native_file_entry(
                "a2.png",
                "image/png",
                1536,
                &loopback_file_url(files_address, "a2.png")
            ),
        ]);
        let raw_a = native_files_event_raw("event-global-a", "C1", "U1", "first", &files_a);
        let ack = dispatcher
            .handle_envelope_json(&raw_a)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none(), "turn A must be admitted: {ack:?}");
        timeout(Duration::from_secs(5), handler.started.notified())
            .await
            .unwrap();
        assert_eq!(
            budget.used(),
            3072,
            "turn A must hold its downloaded bytes against the global budget"
        );
        {
            let turns = handler.turns.lock().unwrap();
            let turn_a = turns
                .iter()
                .find(|turn| turn.envelope_id == "event-global-a")
                .unwrap();
            assert_eq!(
                turn_a.downloaded_attachments.len(),
                2,
                "turn A must download both files under the global budget"
            );
            assert_eq!(turn_a.text, "first");
        }

        // Turn B runs concurrently on another session: the saturated global
        // budget must refuse its files with a clear notice, never a download.
        let files_b = json!([
            native_file_entry(
                "b1.png",
                "image/png",
                1536,
                &loopback_file_url(files_address, "b1.png")
            ),
            native_file_entry(
                "b2.png",
                "image/png",
                1536,
                &loopback_file_url(files_address, "b2.png")
            ),
        ]);
        let raw_b = native_files_event_raw("event-global-b", "C2", "U2", "second", &files_b);
        let ack = dispatcher
            .handle_envelope_json(&raw_b)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none(), "turn B must be admitted: {ack:?}");
        wait_for_recorded_turns(&handler, 2).await;
        {
            let turns = handler.turns.lock().unwrap();
            let turn_b = turns
                .iter()
                .find(|turn| turn.envelope_id == "event-global-b")
                .unwrap();
            assert!(
                turn_b.downloaded_attachments.is_empty(),
                "turn B must not download while turn A saturates the global budget"
            );
            assert_eq!(
                turn_b.text,
                "[Slack attachment notice]\n\
                 - Slack attachment b1.png was not downloaded: the 3.0 KB global inbound \
                 attachment budget shared across concurrent turns would be exceeded.\n\
                 - Slack attachment b2.png was not downloaded: the 3.0 KB global inbound \
                 attachment budget shared across concurrent turns would be exceeded.\n\n\
                 second",
                "turn B must name both files with the global budget notice"
            );
        }
        assert_eq!(
            budget.used(),
            3072,
            "turn B must not change the bytes held by turn A"
        );
        // Turn B delivers its reply while turn A is still gated, proving it
        // ran concurrently rather than queued behind turn A.
        let reply_b = timeout(
            Duration::from_secs(5),
            accept_slack_post(&post_listener, None),
        )
        .await
        .unwrap();
        assert_eq!(reply_b, "ok");

        // Finishing turn A releases its reservation back to the global pool.
        handler.release.notify_one();
        let reply_a = timeout(
            Duration::from_secs(5),
            accept_slack_post(&post_listener, None),
        )
        .await
        .unwrap();
        assert_eq!(reply_a, "ok");
        wait_for_global_budget_drain(&budget).await;

        // The released budget is immediately reusable by a later turn.
        let files_c = json!([native_file_entry(
            "c1.png",
            "image/png",
            1536,
            &loopback_file_url(files_address, "c1.png")
        )]);
        let raw_c = native_files_event_raw("event-global-c", "C1", "U1", "third", &files_c);
        let ack = dispatcher
            .handle_envelope_json(&raw_c)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none(), "turn C must be admitted: {ack:?}");
        wait_for_recorded_turns(&handler, 3).await;
        {
            let turns = handler.turns.lock().unwrap();
            let turn_c = turns
                .iter()
                .find(|turn| turn.envelope_id == "event-global-c")
                .unwrap();
            assert_eq!(
                turn_c.downloaded_attachments.len(),
                1,
                "the released global budget must be reusable by a later turn"
            );
            assert_eq!(
                turn_c.text, "third",
                "turn C must download without a budget notice"
            );
        }
        let reply_c = timeout(
            Duration::from_secs(5),
            accept_slack_post(&post_listener, None),
        )
        .await
        .unwrap();
        assert_eq!(reply_c, "ok");
        wait_for_global_budget_drain(&budget).await;

        sampler.abort();
        let _ = sampler.await;
        files_server.abort();
        let _ = files_server.await;
        assert!(
            max_used.load(Ordering::SeqCst) <= 3072,
            "the sampled global reservation must never exceed the ceiling"
        );
    }

    struct TurnRecorderHandler {
        turns: Mutex<Vec<SlackInboundTurn>>,
        recorded: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl SlackTurnHandler for TurnRecorderHandler {
        async fn handle_turn(&self, turn: &SlackInboundTurn) -> HermesResult<String> {
            self.turns.lock().unwrap().push(turn.clone());
            self.recorded.notify_one();
            Ok(turn.text.clone())
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn hostile_attachment_metadata_is_neutralized_through_the_download_roundtrip() {
        let post_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let post_address = post_listener.local_addr().unwrap();

        let files_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let files_address = files_listener.local_addr().unwrap();
        let body = b"readable file content".to_vec();
        let body_len = u64::try_from(body.len()).unwrap();
        let files_server = tokio::spawn(async move {
            loop {
                let _ =
                    serve_loopback_file(&files_listener, "application/octet-stream", &body).await;
            }
        });

        let handler = Arc::new(TurnRecorderHandler {
            turns: Mutex::new(Vec::new()),
            recorded: Arc::new(tokio::sync::Notify::new()),
        });
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            BTreeMap::new(),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        )
        .with_native_turns(
            Arc::clone(&handler) as Arc<dyn SlackTurnHandler>,
            loopback_delivery(post_address),
            "UBOT",
        )
        .unwrap();

        // A hostile uploader-controlled name and mimetype ride the real
        // download path; the URL stays valid so the download really opens.
        let files = json!([native_file_entry(
            "<!channel> <@U123> @everyone.txt",
            "<https://evil.invalid|click>/plain",
            body_len,
            &loopback_file_url(files_address, "hostile.txt")
        )]);
        let raw = native_files_event_raw(
            "event-hostile-meta",
            "C1",
            "U1",
            "summarize the attachment",
            &files,
        );
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none(), "the turn must be admitted: {ack:?}");
        timeout(Duration::from_secs(5), handler.recorded.notified())
            .await
            .unwrap();

        let turns = handler.turns.lock().unwrap().clone();
        let turn = turns
            .iter()
            .find(|turn| turn.envelope_id == "event-hostile-meta")
            .unwrap();
        let attachment = turn
            .downloaded_attachments
            .last()
            .expect("the hostile file must download successfully");
        assert_eq!(attachment.name, "[!channel] [_U123] _everyone.txt");
        assert_eq!(attachment.mimetype, "[https://evil.invalid|click]/plain");
        assert_eq!(
            attachment.size, body_len,
            "the neutralized metadata must not change the real byte count"
        );
        assert_eq!(
            attachment.text_preview.as_deref(),
            Some("readable file content")
        );

        // The agent prompt built from the same turn stays free of live
        // mention and mrkdwn directives while surfacing the metadata.
        let prompt = slack_turn_prompt(turn);
        for forbidden in ["<!channel>", "<@U123>", "@everyone", "<https://"] {
            assert!(
                !prompt.contains(forbidden),
                "{forbidden} must not survive the loopback roundtrip: {prompt}"
            );
        }
        assert!(prompt.contains("name=\"[!channel] [_U123] _everyone.txt\""));
        assert!(prompt.contains("mimetype=\"[https://evil.invalid|click]/plain\""));
        assert!(prompt.contains("text_preview=\"readable file content\""));
        assert!(prompt.ends_with("summarize the attachment"));

        let reply = timeout(
            Duration::from_secs(5),
            accept_slack_post(&post_listener, None),
        )
        .await
        .unwrap();
        assert_eq!(reply, "summarize the attachment");
        files_server.abort();
        let _ = files_server.await;
    }

    #[test]
    fn public_socket_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SlackSocketEnvelope>();
        assert_send_sync::<SlackSocketAck>();
        assert_send_sync::<SlackEnvelopeKind>();
        assert_send_sync::<SlackInteractiveAction>();
        assert_send_sync::<SlackInteractiveEvent>();
        assert_send_sync::<SlackClickerAllowlist>();
        assert_send_sync::<SlackSocketDispatcher>();
        assert_send_sync::<SlackSocketRunner>();
        assert_send_sync::<SlackApprovalActionHandler>();
        assert_send_sync::<Arc<dyn SlackActionHandler>>();
        assert_send_sync::<SlackInboundFile>();
        assert_send_sync::<SlackDownloadedAttachment>();
        assert_send_sync::<SlackInboundFileKind>();
        assert_send_sync::<SlackAttachmentSizeGate>();
        assert_send_sync::<SlackFileDownloadError>();
        assert_send_sync::<SlackGlobalAttachmentBudget>();
        assert_send_sync::<GlobalAttachmentReservation>();
    }

    #[test]
    fn slack_attachment_limits_keep_disabled_caps_and_the_document_cap() {
        for kind in [
            SlackInboundFileKind::Image,
            SlackInboundFileKind::Audio,
            SlackInboundFileKind::Video,
        ] {
            assert_eq!(slack_attachment_limit(kind, 0), 0);
            assert_eq!(slack_attachment_limit(kind, 1024), 1024);
            assert_eq!(
                slack_attachment_limit(kind, 128 * 1024 * 1024),
                128 * 1024 * 1024
            );
        }
        assert_eq!(
            slack_attachment_limit(SlackInboundFileKind::Document, 0),
            SLACK_MAX_DOCUMENT_BYTES
        );
        assert_eq!(
            slack_attachment_limit(SlackInboundFileKind::Document, 1024),
            1024
        );
        assert_eq!(
            slack_attachment_limit(SlackInboundFileKind::Document, SLACK_MAX_DOCUMENT_BYTES + 1),
            SLACK_MAX_DOCUMENT_BYTES
        );
        assert_eq!(DEFAULT_MAX_INBOUND_MEDIA_BYTES, 128 * 1024 * 1024);
        assert_eq!(SLACK_MAX_DOCUMENT_BYTES, 20 * 1024 * 1024);
    }

    #[test]
    fn size_gate_skips_oversized_files_before_the_download_opens() {
        use SlackAttachmentSizeGate::{Download, Skip};
        // Known sizes over a positive limit skip for every kind.
        for kind in [
            SlackInboundFileKind::Image,
            SlackInboundFileKind::Audio,
            SlackInboundFileKind::Video,
            SlackInboundFileKind::Document,
        ] {
            assert_eq!(gate_slack_inbound_file(kind, Some(4096), 1024), Skip);
            assert_eq!(gate_slack_inbound_file(kind, Some(1025), 1024), Skip);
            assert_eq!(gate_slack_inbound_file(kind, Some(1024), 1024), Download);
            assert_eq!(gate_slack_inbound_file(kind, Some(512), 1024), Download);
            // A disabled cap stays disabled for non-document kinds...
            assert_eq!(gate_slack_inbound_file(kind, Some(4096), 0), Download);
            // ...and documents keep Slack's upload cap when the media cap is off.
            assert_eq!(
                gate_slack_inbound_file(
                    kind,
                    Some(SLACK_MAX_DOCUMENT_BYTES + 1),
                    slack_attachment_limit(kind, 0)
                ),
                match kind {
                    SlackInboundFileKind::Document => Skip,
                    _ => Download,
                }
            );
        }
        // Unknown-size documents stay skipped; other kinds proceed.
        assert_eq!(
            gate_slack_inbound_file(SlackInboundFileKind::Document, None, 1024),
            Skip
        );
        assert_eq!(
            gate_slack_inbound_file(SlackInboundFileKind::Document, Some(0), 1024),
            Skip
        );
        assert_eq!(
            gate_slack_inbound_file(SlackInboundFileKind::Image, None, 1024),
            Download
        );
        assert_eq!(
            gate_slack_inbound_file(SlackInboundFileKind::Video, Some(0), 1024),
            Download
        );
        // A disabled cap keeps unknown-size documents at the document cap.
        assert_eq!(
            gate_slack_inbound_file(SlackInboundFileKind::Document, None, 0),
            Skip
        );
    }

    #[test]
    fn zero_media_cap_keeps_the_hard_per_file_backstop_while_allowing_normal_files() {
        use SlackAttachmentSizeGate::{Download, Skip};
        for kind in [
            SlackInboundFileKind::Image,
            SlackInboundFileKind::Audio,
            SlackInboundFileKind::Video,
        ] {
            // The user-facing helper reports the disabled user cap...
            assert_eq!(slack_attachment_limit(kind, 0), 0);
            // ...but the effective download cap never becomes unbounded.
            assert_eq!(
                effective_slack_attachment_limit(kind, 0),
                HARD_MAX_SLACK_INBOUND_FILE_BYTES
            );
            let limit = effective_slack_attachment_limit(kind, 0);
            assert_eq!(
                gate_slack_inbound_file(kind, Some(3 * 1024), limit),
                Download
            );
            assert_eq!(
                gate_slack_inbound_file(kind, Some(50 * 1024 * 1024), limit),
                Download
            );
            assert_eq!(
                gate_slack_inbound_file(kind, Some(HARD_MAX_SLACK_INBOUND_FILE_BYTES + 1), limit),
                Skip
            );
            assert_eq!(
                effective_slack_attachment_limit(kind, HARD_MAX_SLACK_INBOUND_FILE_BYTES + 1),
                HARD_MAX_SLACK_INBOUND_FILE_BYTES
            );
            // The remaining turn budget still narrows the per-file window.
            assert_eq!(
                slack_turn_file_limit(kind, 0, 3 * 1024),
                3 * 1024,
                "a tiny remaining budget must cap a zero-cap file"
            );
            assert_eq!(gate_slack_inbound_file(kind, Some(3 * 1024), 1024), Skip);
        }
        assert_eq!(
            DEFAULT_MAX_INBOUND_MEDIA_BYTES,
            MAX_SLACK_TURN_ATTACHMENT_BYTES
        );
    }

    #[test]
    fn turn_budget_prevents_sixteen_large_files_from_committing_two_gigabytes() {
        let budget = slack_turn_attachment_budget(0);
        assert_eq!(budget, MAX_SLACK_TURN_ATTACHMENT_BYTES);
        assert_eq!(slack_turn_attachment_budget(64 * 1024 * 1024), budget);
        assert_eq!(
            slack_turn_attachment_budget(200 * 1024 * 1024),
            200 * 1024 * 1024
        );
        assert_eq!(
            slack_turn_attachment_budget(u64::MAX),
            HARD_MAX_SLACK_INBOUND_FILE_BYTES
        );

        let mut remaining = budget;
        let mut downloaded = 0_u64;
        let mut skipped = 0_usize;
        for _ in 0..MAX_SLACK_EVENT_FILES {
            let limit = slack_turn_file_limit(SlackInboundFileKind::Image, 0, remaining);
            assert!(limit <= remaining);
            if limit == 0 {
                skipped += 1;
                continue;
            }
            let bytes = limit.min(128 * 1024 * 1024);
            downloaded = downloaded.saturating_add(bytes);
            remaining -= bytes;
        }
        assert_eq!(
            downloaded, MAX_SLACK_TURN_ATTACHMENT_BYTES,
            "one turn must retain at most its aggregate attachment budget"
        );
        assert_eq!(
            skipped,
            MAX_SLACK_EVENT_FILES - 1,
            "the remaining files must be refused once the budget is spent"
        );
        assert!(downloaded < 16 * 128 * 1024 * 1024);
        assert_eq!(
            turn_attachment_budget_notice("big.mp4", budget),
            "Slack attachment big.mp4 was not downloaded: the 128.0 MB per-turn inbound \
             attachment budget would be exceeded."
        );
        assert_eq!(
            global_attachment_budget_notice("big.mp4", MAX_SLACK_GLOBAL_ATTACHMENT_BYTES),
            "Slack attachment big.mp4 was not downloaded: the 256.0 MB global inbound attachment \
             budget shared across concurrent turns would be exceeded."
        );
    }

    #[test]
    fn global_attachment_budget_grants_release_and_never_exceed_the_ceiling() {
        let budget = SlackGlobalAttachmentBudget::with_limit(1024);
        assert_eq!(budget.limit(), 1024);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.remaining(), 1024);
        assert_eq!(budget.acquire(512), 512);
        assert_eq!(budget.remaining(), 512);
        assert_eq!(budget.acquire(512), 512);
        assert_eq!(budget.remaining(), 0);
        assert_eq!(
            budget.acquire(1),
            0,
            "a saturated budget must grant nothing"
        );
        budget.release(512);
        assert_eq!(budget.remaining(), 512);
        // An over-release saturates at zero instead of wrapping past the ceiling.
        budget.release(u64::MAX);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.remaining(), 1024);
        assert_eq!(
            SlackGlobalAttachmentBudget::new().limit(),
            MAX_SLACK_GLOBAL_ATTACHMENT_BYTES
        );
        assert_eq!(
            SlackGlobalAttachmentBudget::default().limit(),
            MAX_SLACK_GLOBAL_ATTACHMENT_BYTES
        );
        assert_eq!(MAX_SLACK_GLOBAL_ATTACHMENT_BYTES, 256 * 1024 * 1024);
    }

    #[test]
    fn global_attachment_reservations_settle_excess_and_release_on_drop() {
        let budget = Arc::new(SlackGlobalAttachmentBudget::with_limit(2048));
        let mut first = GlobalAttachmentReservation::new(Arc::clone(&budget));
        assert_eq!(first.held(), 0);
        assert_eq!(first.remaining(), 2048);
        assert_eq!(first.reserve(1536), 1536);
        assert_eq!(first.held(), 1536);
        assert_eq!(budget.used(), 1536);

        // A concurrent turn's reservation sees only the remainder of the pool.
        let mut second = GlobalAttachmentReservation::new(Arc::clone(&budget));
        assert_eq!(
            second.reserve(1024),
            512,
            "a grant must clamp to the remaining global bytes"
        );
        assert_eq!(second.held(), 512);
        assert_eq!(budget.used(), 2048);
        assert_eq!(second.remaining(), 0);

        // Settling a download that used fewer bytes returns the over-reservation.
        second.release(512);
        assert_eq!(second.held(), 0);
        assert_eq!(budget.used(), 1536);
        // An empty reservation cannot return bytes another turn still holds.
        second.release(1);
        assert_eq!(second.held(), 0);
        assert_eq!(budget.used(), 1536);

        // Dropping the guard always releases every byte it still holds.
        drop(first);
        assert_eq!(budget.used(), 0, "drop must release every held byte");
        assert_eq!(budget.remaining(), 2048);
    }

    #[test]
    fn concurrent_global_budget_reservations_never_exceed_the_ceiling() {
        let budget = Arc::new(SlackGlobalAttachmentBudget::with_limit(4096));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let budget = Arc::clone(&budget);
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        let mut reservation = GlobalAttachmentReservation::new(Arc::clone(&budget));
                        let granted = reservation.reserve(97);
                        assert!(granted <= 97);
                        assert!(
                            budget.used() <= 4096,
                            "the shared pool must never exceed its ceiling"
                        );
                        if granted.is_multiple_of(2) {
                            reservation.release(granted / 2);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .expect("reservation hammer thread must not panic");
        }
        assert_eq!(
            budget.used(),
            0,
            "every dropped reservation must return its bytes"
        );
    }

    #[test]
    fn global_budget_caps_sixteen_concurrent_turns_below_two_gigabytes() {
        let budget = Arc::new(SlackGlobalAttachmentBudget::new());
        let turn_budget = slack_turn_attachment_budget(DEFAULT_MAX_INBOUND_MEDIA_BYTES);
        let mut held_total = 0_u64;
        let mut refused = 0_usize;
        let mut reservations = Vec::new();
        for _ in 0..MAX_CONCURRENT_SLACK_TURNS {
            let mut reservation = GlobalAttachmentReservation::new(Arc::clone(&budget));
            let granted = reservation.reserve(turn_budget);
            if granted == 0 {
                refused += 1;
                continue;
            }
            held_total = held_total.saturating_add(granted);
            reservations.push(reservation);
        }
        assert_eq!(
            held_total, MAX_SLACK_GLOBAL_ATTACHMENT_BYTES,
            "concurrent turns must jointly hold at most the global ceiling"
        );
        assert!(
            refused >= 1,
            "a second 128 MiB turn must be refused against the 256 MiB global budget"
        );
        assert!(held_total < 16 * turn_budget);
        assert_eq!(budget.used(), MAX_SLACK_GLOBAL_ATTACHMENT_BYTES);
        drop(reservations);
        assert_eq!(
            budget.used(),
            0,
            "finishing every turn must drain the global budget"
        );
    }

    #[test]
    fn malformed_sizes_parse_as_unknown_and_skip_documents_fail_closed() {
        use SlackAttachmentSizeGate::{Download, Skip};
        let event = json!({
            "files": [
                {"id": "F1", "name": "string.pdf", "mimetype": "application/pdf",
                 "size": "4096",
                 "url_private_download": "https://files.slack.com/files-pri/T1/F1/doc.pdf"},
                {"id": "F2", "name": "bool.pdf", "mimetype": "application/pdf",
                 "size": true,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F2/doc.pdf"},
                {"id": "F3", "name": "negative.pdf", "mimetype": "application/pdf",
                 "size": -5,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F3/doc.pdf"},
                {"id": "F4", "name": "float.pdf", "mimetype": "application/pdf",
                 "size": 1.5,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F4/doc.pdf"},
                {"id": "F5", "name": "string.png", "mimetype": "image/png",
                 "size": "4096",
                 "url_private_download": "https://files.slack.com/files-pri/T1/F5/image.png"}
            ]
        });
        let files = parse_slack_inbound_files(
            event
                .as_object()
                .expect("test event must remain a JSON object"),
        );
        assert_eq!(files.len(), 5);
        for file in &files[..4] {
            assert_eq!(
                file.size, None,
                "malformed non-integer or negative sizes must read as unknown"
            );
            let kind = SlackInboundFileKind::Document;
            let limit = effective_slack_attachment_limit(kind, 0);
            assert_eq!(
                gate_slack_inbound_file(kind, file.size, limit),
                Skip,
                "a document with a malformed size must fail closed"
            );
        }
        assert_eq!(files[4].size, None);
        assert_eq!(
            gate_slack_inbound_file(
                SlackInboundFileKind::Image,
                files[4].size,
                effective_slack_attachment_limit(SlackInboundFileKind::Image, 0)
            ),
            Download,
            "non-document files with malformed sizes stay bounded while streaming"
        );
    }

    #[test]
    fn downloaded_attachment_metadata_is_bounded_and_previews_only_valid_text() {
        let text_file = SlackInboundFile {
            id: "F1".to_owned(),
            name: "notes.txt".to_owned(),
            mimetype: "text/plain".to_owned(),
            size: Some(5),
            url: "https://files.slack.com/files-pri/T1/F1/notes.txt".to_owned(),
        };
        let attachment = SlackDownloadedAttachment::from_download(
            &text_file,
            SlackInboundFileKind::Document,
            b"hello",
        );
        assert_eq!(attachment.size, 5);
        assert_eq!(
            attachment.sha256,
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        assert_eq!(attachment.text_preview.as_deref(), Some("hello"));

        let binary_file = SlackInboundFile {
            name: "pixel.png".to_owned(),
            mimetype: "image/png".to_owned(),
            ..text_file.clone()
        };
        let binary = SlackDownloadedAttachment::from_download(
            &binary_file,
            SlackInboundFileKind::Image,
            b"hello",
        );
        assert_eq!(binary.text_preview, None);

        let oversized = vec![b'a'; MAX_SLACK_ATTACHMENT_PREVIEW_BYTES + 1];
        let oversized_attachment = SlackDownloadedAttachment::from_download(
            &text_file,
            SlackInboundFileKind::Document,
            &oversized,
        );
        assert_eq!(oversized_attachment.text_preview, None);

        let invalid = SlackDownloadedAttachment::from_download(
            &text_file,
            SlackInboundFileKind::Document,
            b"hello\xff",
        );
        assert_eq!(invalid.text_preview, None);
    }

    #[test]
    fn turn_prompt_surfaces_downloaded_attachment_metadata_and_preview() {
        let mut turn = slack_gateway_turn("event-prompt", "summarize", "U-A");
        turn.downloaded_attachments.push(SlackDownloadedAttachment {
            id: "F1".to_owned(),
            name: "notes.txt".to_owned(),
            mimetype: "text/plain".to_owned(),
            kind: SlackInboundFileKind::Document,
            size: 5,
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824".to_owned(),
            text_preview: Some("hello".to_owned()),
        });
        let prompt = slack_turn_prompt(&turn);
        assert!(prompt.starts_with("[Slack attachments downloaded]\n"));
        assert!(prompt.contains("name=\"notes.txt\""));
        assert!(prompt.contains("mimetype=\"text/plain\""));
        assert!(prompt.contains("bytes=5"));
        assert!(prompt.contains("text_preview=\"hello\""));
        assert!(prompt.ends_with("summarize"));

        let mut command = turn.clone();
        command.text = "/goal summarize".to_owned();
        assert_eq!(
            slack_turn_prompt(&command),
            "/goal summarize",
            "a command caption must stay the first bytes of the prompt"
        );
    }

    #[test]
    fn downloaded_attachment_metadata_neutralizes_mentions_and_mrkdwn_directives() {
        let hostile = SlackInboundFile {
            id: "F1".to_owned(),
            name: "<!channel> <@U123> @everyone.txt".to_owned(),
            mimetype: "<https://evil.invalid|click>/plain".to_owned(),
            size: Some(15),
            url: "https://files.slack.com/files-pri/T1/F1/x.txt".to_owned(),
        };
        let attachment = SlackDownloadedAttachment::from_download(
            &hostile,
            SlackInboundFileKind::Document,
            b"readable content",
        );
        assert_eq!(attachment.name, "[!channel] [_U123] _everyone.txt");
        assert_eq!(attachment.mimetype, "[https://evil.invalid|click]/plain");
        // The preview stays readable file content.
        assert_eq!(attachment.text_preview.as_deref(), Some("readable content"));

        let mut turn = slack_gateway_turn("event-hostile-meta", "summarize", "U-A");
        turn.downloaded_attachments.push(attachment);
        let prompt = slack_turn_prompt(&turn);
        for forbidden in ["<!channel>", "<@U123>", "@everyone", "<https://"] {
            assert!(
                !prompt.contains(forbidden),
                "{forbidden} must not survive into the turn prompt: {prompt}"
            );
        }
        assert!(prompt.contains("name=\"[!channel] [_U123] _everyone.txt\""));
        assert!(prompt.contains("mimetype=\"[https://evil.invalid|click]/plain\""));
        assert!(prompt.contains("text_preview=\"readable content\""));

        // A hand-built DTO with hostile fields is neutralized by the prompt
        // builder too, so the DTO constructor is not the only defense.
        turn.downloaded_attachments.clear();
        turn.downloaded_attachments.push(SlackDownloadedAttachment {
            id: "F2".to_owned(),
            name: "<!everyone> @channel.bin".to_owned(),
            mimetype: "<https://evil.invalid|click>/octet-stream".to_owned(),
            kind: SlackInboundFileKind::Document,
            size: 4,
            sha256: "00".repeat(32),
            text_preview: None,
        });
        let prompt = slack_turn_prompt(&turn);
        for forbidden in ["<!everyone>", "@channel", "<https://"] {
            assert!(
                !prompt.contains(forbidden),
                "{forbidden} leaked through the prompt: {prompt}"
            );
        }
        assert!(prompt.contains("name=\"[!everyone] _channel.bin\""));
        assert!(prompt.contains("mimetype=\"[https://evil.invalid|click]/octet-stream\""));
    }

    #[test]
    fn inbound_files_parse_only_reported_integer_sizes_and_bounded_entries() {
        let event = json!({
            "files": [
                {"id": "F1", "name": "big.png", "mimetype": "image/png", "size": 4096,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F1/big.png"},
                {"id": "F2", "name": "memo.mp3", "mimetype": "audio/mpeg", "size": 512,
                 "url_private": "https://files.slack.com/files-pri/T1/F2/memo.mp3"},
                {"id": "F3", "mimetype": "application/pdf", "size": "4096",
                 "url_private_download": "https://files.slack.com/files-pri/T1/F3/doc.pdf"},
                {"id": "F4", "size": true,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F4/bool"},
                {"id": "F5", "size": 512.5,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F5/float"},
                {"id": "F6", "size": -1,
                 "url_private_download": "https://files.slack.com/files-pri/T1/F6/negative"},
                "not-an-object",
                {"id": "F7", "size": 64},
                {"id": "F8", "size": 64, "url_private_download": ""}
            ]
        });
        let object = event.as_object().unwrap();
        let files = parse_slack_inbound_files(object);
        assert_eq!(files.len(), 6);
        assert_eq!(files[0].name, "big.png");
        assert_eq!(files[0].mimetype, "image/png");
        assert_eq!(files[0].size, Some(4096));
        assert_eq!(
            files[0].url,
            "https://files.slack.com/files-pri/T1/F1/big.png"
        );
        assert_eq!(files[1].size, Some(512));
        assert_eq!(
            files[1].url,
            "https://files.slack.com/files-pri/T1/F2/memo.mp3"
        );
        for file in &files[2..6] {
            assert_eq!(file.size, None, "non-integer sizes must read as unknown");
        }
        let missing = json!({"text": "no files here"});
        assert_eq!(
            parse_slack_inbound_files(missing.as_object().unwrap()),
            Vec::<SlackInboundFile>::new()
        );

        let many = json!({"files": (0..MAX_SLACK_EVENT_FILES + 4).map(|index| {
            json!({"id": format!("F{index}"), "size": 1,
                   "url_private_download": format!("https://files.slack.com/files-pri/T/{index}")})
        }).collect::<Vec<_>>()});
        assert_eq!(
            parse_slack_inbound_files(many.as_object().unwrap()).len(),
            MAX_SLACK_EVENT_FILES
        );
    }

    #[test]
    fn attachment_labels_neutralize_mentions_and_fall_back_to_the_id() {
        let file = SlackInboundFile {
            id: "F1".to_owned(),
            name: "@everyone report.pdf".to_owned(),
            mimetype: "application/pdf".to_owned(),
            size: Some(4096),
            url: "https://files.slack.com/files-pri/T1/F1/x.pdf".to_owned(),
        };
        assert_eq!(file.attachment_label(), "_everyone report.pdf");
        for (name, expected) in [
            ("<!channel>.pdf", "[!channel].pdf"),
            ("<!everyone>.pdf", "[!everyone].pdf"),
            ("<!here>.pdf", "[!here].pdf"),
            ("<!subteam^S123>.pdf", "[!subteam^S123].pdf"),
            ("<@U123>.pdf", "[_U123].pdf"),
            (
                "<https://evil.invalid|click>.pdf",
                "[https://evil.invalid|click].pdf",
            ),
        ] {
            let broadcast = SlackInboundFile {
                name: name.to_owned(),
                ..file.clone()
            };
            assert_eq!(broadcast.attachment_label(), expected, "{name}");
        }
        let unnamed = SlackInboundFile {
            id: "@channel-ID".to_owned(),
            name: String::new(),
            mimetype: "unknown".to_owned(),
            size: None,
            url: "https://files.slack.com/files-pri/T1/F2/x".to_owned(),
        };
        assert_eq!(unnamed.attachment_label(), "_channel-ID");
        let bare = SlackInboundFile {
            id: String::new(),
            name: String::new(),
            mimetype: "unknown".to_owned(),
            size: None,
            url: "https://files.slack.com/files-pri/T1/F3/x".to_owned(),
        };
        assert_eq!(bare.attachment_label(), "this attachment");
    }

    #[test]
    fn file_urls_must_stay_on_the_slack_file_cdn() {
        use SlackFileUrlVerdict::{FileUrl, NotCdnUrl, SigninRedirect, Unsafe};
        let production = |raw: &str| {
            let url = reqwest::Url::parse(raw).unwrap();
            classify_slack_file_url(&url, false)
        };
        assert_eq!(
            production("https://files.slack.com/files-pri/T1/F1/download"),
            FileUrl
        );
        assert_eq!(
            production("https://files.slack.com/files-tmb/T1-F1/image.png"),
            FileUrl
        );
        assert_eq!(
            production("https://enterprise.slack.com/files-pri/T1/F1/x?token=t"),
            FileUrl
        );
        assert_eq!(
            production("https://slack-files.com/files-pri/T1/F1/x"),
            FileUrl
        );
        // Sign-in redirects answer the CDN host's root path.
        assert_eq!(
            production("https://team.slack.com/?redir=x"),
            SigninRedirect
        );
        assert_eq!(production("https://slack.com/"), SigninRedirect);
        // Off the CDN, wrong routes, and malformed shapes are refused.
        assert_eq!(
            production("https://evil.example.invalid/files-pri/T1/x"),
            NotCdnUrl
        );
        assert_eq!(
            production("https://files.slack.com/api/chat.postMessage"),
            NotCdnUrl
        );
        assert_eq!(production("https://files.slack.com/files-pri"), NotCdnUrl);
        assert_eq!(production("https://files.slack.com/files-pri/"), NotCdnUrl);
        assert_eq!(
            production("https://user:pass@files.slack.com/files-pri/T1/x"),
            Unsafe
        );
        assert_eq!(production("http://files.slack.com/files-pri/T1/x"), Unsafe);
        assert_eq!(
            production("https://files.slack.com:8443/files-pri/T1/x"),
            Unsafe
        );
        // Traversal is rejected after URL normalization folds dot segments.
        for path in ["/files-pri/T1/../../etc/passwd", "/files-pri/T1/.."] {
            let raw = format!("https://files.slack.com{path}");
            let url = reqwest::Url::parse(&raw).unwrap();
            assert_ne!(classify_slack_file_url(&url, false), FileUrl, "{path}");
        }
        // The raw path check rejects dot and encoded-dot segments even before
        // URL parsing would normalize them away.
        assert!(!is_slack_file_path("/files-pri/T1/."));
        assert!(!is_slack_file_path("/files-pri/T1/.."));
        assert!(!is_slack_file_path("/files-pri/../x"));
        assert!(!is_slack_file_path("/files-pri/%2e%2e/x"));
        assert!(!is_slack_file_path("/files-pri/%2E/x"));
        // Backslashes read as separators, parameters are dropped, and repeated
        // separators collapse the way Slack's router reads them.
        assert!(is_slack_file_path("/files-pri/T1//x"));
        assert!(is_slack_file_path("//files-pri//T1//x"));
        assert!(is_slack_file_path("/files-pri\\T1\\x"));
        assert!(is_slack_file_path("/files-pri/T1;x/y"));
        assert!(!is_slack_file_path("/files-pri"));
        assert!(!is_slack_file_path("/files-pri/"));
        assert!(!is_slack_file_path("/webapp-files-pri/T1/x"));

        // Loopback URLs are accepted only for the loopback test client.
        let loopback = |raw: &str| {
            let url = reqwest::Url::parse(raw).unwrap();
            classify_slack_file_url(&url, true)
        };
        assert_eq!(loopback("http://127.0.0.1:39201/files-pri/T1/x"), FileUrl);
        assert_eq!(loopback("https://[::1]:39201/files-pri/T1/x"), FileUrl);
        assert_eq!(loopback("http://example.invalid/files-pri/T1/x"), Unsafe);
        assert_eq!(loopback("ftp://127.0.0.1/files-pri/T1/x"), Unsafe);
    }

    #[test]
    fn percent_decoding_leaves_invalid_escapes_as_written() {
        assert_eq!(percent_decode_lossy("plain"), "plain");
        assert_eq!(percent_decode_lossy("%41%42"), "AB");
        assert_eq!(percent_decode_lossy("%2f%2F"), "//");
        assert_eq!(percent_decode_lossy("%zz"), "%zz");
        assert_eq!(percent_decode_lossy("100%"), "100%");
        assert_eq!(percent_decode_lossy("%e2%9c%93"), "✓");
        assert_eq!(percent_decode_lossy("%ff"), "\u{fffd}");
    }
}
