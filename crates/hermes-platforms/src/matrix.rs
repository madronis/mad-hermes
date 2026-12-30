//! Self-hosted Matrix Client-Server outbound adapter.
//!
//! [`MatrixAdapter`] publishes plain-text `m.room.message` events to a Matrix
//! homeserver through the Client-Server REST API:
//!
//! - the homeserver base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS-only, no userinfo, query, or fragment; loopback `http` requires
//!   the test-only `allow_private` flag) and re-validated on every adapter
//!   construction and send, so flipping private access back off fails
//!   closed;
//! - the access token is required, held in a [`zeroize::Zeroizing`] buffer, validated
//!   upfront as header-safe `Bearer` material, and never appears in `Debug`
//!   output or error messages;
//! - room ids are strictly validated against the Matrix identifier grammar
//!   (`!{opaque}:{server}`), so a room id can never smuggle path traversal,
//!   extra path segments, percent-encoding, or header-breaking characters
//!   into the request target;
//! - long bodies are chunked at 4096 characters (at most 32 chunks), the
//!   destination is resolved and address-pinned once per batch, and every
//!   chunk is PUT with a unique transaction id, making retries idempotent;
//!   non-2xx responses surface as static provider errors that never echo the
//!   token, the homeserver URL, or the upstream body.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::adapter::{InboundMessage, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use time::OffsetDateTime;
use tokio::sync::watch;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    pinned_http_client, resolve_and_validate, sanitize_url_error, scrub_error_preview,
    scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const MATRIX_PLATFORM: &str = "matrix";

/// Maximum Matrix room id length in bytes (per the Matrix Client-Server spec).
pub const MATRIX_MAX_ROOM_ID_BYTES: usize = 255;

/// Maximum UTF-8 characters per outbound Matrix message chunk.
pub const MATRIX_MAX_MESSAGE_CHARS: usize = 4_096;

/// Maximum homeserver base-path length in bytes.
pub const MATRIX_MAX_BASE_PATH_BYTES: usize = 256;

/// Maximum homeserver host name length in bytes.
const MATRIX_MAX_SERVER_HOST_BYTES: usize = 253;

/// Maximum length of a homeserver port suffix, in ASCII digits.
const MATRIX_MAX_PORT_DIGITS: usize = 5;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum access-token length, in characters.
const MAX_TOKEN_CHARS: usize = 1024;

/// Validate a Matrix room id of the form `!{opaque}:{server_name}`.
///
/// Room ids are the only caller-supplied URL path component, so the whole id
/// is bounded to [`MATRIX_MAX_ROOM_ID_BYTES`], must not carry leading or
/// trailing whitespace, must start with `!`, and must contain exactly one
/// `:` server-name separator. The opaque local part is restricted to ASCII
/// letters, digits, `-`, `_`, and `.` (rejecting `.`, `..`, traversal,
/// separators, percent-encoding, whitespace, and control characters), and the
/// server name must be a `host[:port]` pair of DNS-safe labels with an
/// optional decimal port.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed room
/// ids; the rejected value is never echoed.
pub fn validate_matrix_room_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "matrix room id must not be empty".to_owned(),
        ));
    }
    if trimmed.len() != raw.len() {
        return Err(HermesError::Validation(
            "matrix room id must not contain leading or trailing whitespace".to_owned(),
        ));
    }
    if raw.len() > MATRIX_MAX_ROOM_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "matrix room id must be at most {MATRIX_MAX_ROOM_ID_BYTES} bytes"
        )));
    }
    let Some(rest) = raw.strip_prefix('!') else {
        return Err(HermesError::Validation(
            "matrix room id must start with '!'".to_owned(),
        ));
    };
    let Some((opaque_id, server_name)) = rest.split_once(':') else {
        return Err(HermesError::Validation(
            "matrix room id must contain a ':' server-name separator".to_owned(),
        ));
    };
    if opaque_id.is_empty()
        || opaque_id == "."
        || opaque_id == ".."
        || !opaque_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(HermesError::Validation(
            "matrix room id local part must contain only ASCII letters, digits, '-', '_', '.'"
                .to_owned(),
        ));
    }
    validate_matrix_server_name(server_name)?;
    Ok(raw)
}

/// Validate the `host[:port]` server-name part of a Matrix room id.
///
/// The host must be non-empty DNS-style labels of ASCII letters, digits, `-`,
/// and `.` (each label 1..=63 bytes, no leading or trailing dot, at most 253
/// bytes overall); the optional port must be 1..=5 decimal digits parsing to
/// a non-zero `u16`.
///
/// # Errors
/// Returns a static validation error for malformed hosts or ports.
fn validate_matrix_server_name(server_name: &str) -> HermesResult<()> {
    let (host, port) = match server_name.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (server_name, None),
    };
    let host_valid = !host.is_empty()
        && host.len() <= MATRIX_MAX_SERVER_HOST_BYTES
        && !host.starts_with('.')
        && !host.ends_with('.')
        && host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
        && host.split('.').all(|label| (1..=63).contains(&label.len()));
    if !host_valid {
        return Err(HermesError::Validation(
            "matrix room id server name must be a valid host".to_owned(),
        ));
    }
    if let Some(port) = port {
        let port_valid = port.len() <= MATRIX_MAX_PORT_DIGITS
            && port.bytes().all(|byte| byte.is_ascii_digit())
            && port.parse::<u16>().is_ok_and(|value| value >= 1);
        if !port_valid {
            return Err(HermesError::Validation(
                "matrix room id server name must carry a valid port".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Configuration for the Matrix adapter.
///
/// The access token is required and held in a [`Zeroizing`] buffer, the
/// `Debug` implementation redacts it and scrubs the homeserver URL, and the
/// homeserver URL is validated with [`SsrfPolicy::validate_url`]; loopback
/// targets require the test-only `allow_private` flag.
#[derive(Clone)]
pub struct MatrixConfig {
    /// Validated homeserver base URL without a trailing slash.
    homeserver_url: String,
    /// Homeserver access token.
    access_token: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl MatrixConfig {
    /// Construct a configuration that refuses private destinations.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid homeserver
    /// URL or access token.
    pub fn new(
        homeserver_url: impl AsRef<str>,
        access_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(homeserver_url, access_token, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; the
    /// access token is still required and validated upfront.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid homeserver
    /// URL or access token.
    pub fn new_with_private_access(
        homeserver_url: impl AsRef<str>,
        access_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let homeserver_url = normalize_homeserver_url(homeserver_url.as_ref(), allow_private)?;
        let access_token = Zeroizing::new(validate_access_token(access_token.as_ref())?.to_owned());
        Ok(Self {
            homeserver_url,
            access_token,
            allow_private,
        })
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Toggling back to `false` fails closed: the stored homeserver URL is
    /// re-validated against the new policy before the change is kept.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the stored homeserver
    /// URL is not allowed under the new private-access policy.
    pub fn with_private_access(mut self, allow_private: bool) -> HermesResult<Self> {
        self.allow_private = allow_private;
        self.homeserver_url = normalize_homeserver_url(&self.homeserver_url, allow_private)?;
        Ok(self)
    }

    /// Validated homeserver base URL.
    pub fn homeserver_url(&self) -> &str {
        &self.homeserver_url
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Whether an access token is configured.
    pub fn has_access_token(&self) -> bool {
        !self.access_token.is_empty()
    }
}

impl fmt::Debug for MatrixConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MatrixConfig")
            .field("homeserver_url", &scrub_url_for_debug(&self.homeserver_url))
            .field("access_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Matrix homeserver base URL.
///
/// # Errors
/// Returns a validation or security refusal for empty, non-HTTPS,
/// credential-bearing, query/fragment-carrying, control-character-bearing,
/// oversized-path, or private server URLs.
fn normalize_homeserver_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "matrix homeserver URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "matrix homeserver URL must not contain control characters".to_owned(),
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "matrix homeserver URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    if url.scheme() != "https" && !(allow_private && loopback && url.scheme() == "http") {
        return Err(HermesError::Validation(
            "matrix homeserver URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    if url.path().len() > MATRIX_MAX_BASE_PATH_BYTES {
        return Err(HermesError::Validation(format!(
            "matrix homeserver base path must be at most {MATRIX_MAX_BASE_PATH_BYTES} bytes"
        )));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a required, bounded, header-safe homeserver access token in place.
///
/// The token must round-trip through [`HeaderValue::from_str`] as
/// `Bearer {token}` so it can never inject headers or fail later during
/// request construction; the token value itself is never echoed. The trimmed
/// slice is borrowed from the caller's buffer, so callers wrap it in
/// [`Zeroizing`] only when storing it and no unzeroized copy of the secret is
/// ever created.
///
/// # Errors
/// Returns a validation error for empty, oversized, control-character-bearing
/// tokens (header injection) and tokens with non-ASCII or otherwise
/// header-invalid characters.
fn validate_access_token(raw: &str) -> HermesResult<&str> {
    validate_identity_field("matrix access token", raw, MAX_TOKEN_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(
            "matrix access token must contain only valid HTTP header characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Matrix Client-Server adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct MatrixAdapter {
    /// Validated configuration.
    config: MatrixConfig,
    /// Monotonic transaction-id sequence for unique, idempotent PUTs.
    txn_counter: Arc<AtomicU64>,
}

impl MatrixAdapter {
    /// Construct an adapter, re-validating the stored homeserver URL and
    /// access token against the current private-access policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the homeserver URL or
    /// access token no longer passes validation.
    pub fn new(mut config: MatrixConfig) -> HermesResult<Self> {
        config.homeserver_url =
            normalize_homeserver_url(config.homeserver_url.as_str(), config.allow_private)?;
        config.access_token =
            Zeroizing::new(validate_access_token(config.access_token.as_str())?.to_owned());
        Ok(Self {
            config,
            txn_counter: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &MatrixConfig {
        &self.config
    }

    /// Next unique transaction id of the form `hermes-{nanos}-{seq}`.
    ///
    /// The counter makes ids unique and strictly monotonic even within the
    /// same nanosecond, and the character set is a safe URL path segment.
    fn next_txn_id(&self) -> String {
        let seq = self.txn_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!("hermes-{nanos}-{seq}")
    }

    /// Build the `rooms/{room_id}/send/m.room.message/{txn_id}` endpoint URL
    /// below a validated homeserver base URL.
    ///
    /// # Errors
    /// Returns a static validation error when the homeserver URL cannot be
    /// parsed or cannot serve as a URL base.
    fn build_message_url(homeserver: &str, room_id: &str, txn_id: &str) -> HermesResult<Url> {
        let Ok(mut url) = Url::parse(homeserver) else {
            return Err(HermesError::Validation(
                "matrix homeserver URL is invalid".to_owned(),
            ));
        };
        let Ok(mut segments) = url.path_segments_mut() else {
            return Err(HermesError::Validation(
                "matrix homeserver URL cannot be a base".to_owned(),
            ));
        };
        segments.pop_if_empty().extend([
            "_matrix",
            "client",
            "v3",
            "rooms",
            room_id,
            "send",
            "m.room.message",
            txn_id,
        ]);
        drop(segments);
        Ok(url)
    }

    /// Publish a plain-text `m.room.message` to `room_id`.
    ///
    /// Long bodies are split into chunks of at most [`MATRIX_MAX_MESSAGE_CHARS`]
    /// characters (at most 32 chunks) and every chunk is PUT with a unique
    /// transaction id, so retries are idempotent. The destination is resolved,
    /// SSRF-validated, and address-pinned once per batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed room ids or oversized text, a
    /// security refusal for unvetted destinations, and provider errors for
    /// transport failures or non-2xx responses.
    pub async fn send_text(&self, room_id: &str, text: &str) -> HermesResult<()> {
        let room_id = validate_matrix_room_id(room_id)?;
        // Fail closed before any network I/O when the stored URL no longer
        // passes the (possibly flipped-back) private-access policy.
        let base =
            normalize_homeserver_url(&self.config.homeserver_url, self.config.allow_private)?;
        validate_access_token(self.config.access_token.as_str())?;
        // The byte bound is checked before the whitespace no-op so an
        // oversized whitespace-only body fails closed with a validation
        // error instead of silently being dropped (matching the ntfy adapter).
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "matrix outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, MATRIX_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "matrix outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let (resolved, addrs) = resolve_and_validate(&base, self.config.allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let bearer = Zeroizing::new(format!("Bearer {}", self.config.access_token.as_str()));
        let mut auth_header = HeaderValue::from_str(bearer.as_str()).map_err(|_| {
            HermesError::Validation("matrix access token is not valid header text".to_owned())
        })?;
        auth_header.set_sensitive(true);
        for chunk in &chunks {
            let txn_id = self.next_txn_id();
            let url = Self::build_message_url(&base, room_id, &txn_id)?;
            let response = client
                .put(url)
                .header(AUTHORIZATION, auth_header.clone())
                .json(&serde_json::json!({ "msgtype": "m.text", "body": chunk }))
                .send()
                .await
                .map_err(|error| transport_error(error, self.config.access_token.as_str()))?;
            let status = response.status();
            if !status.is_success() {
                // Static status-only message: never echo the upstream body
                // (which may contain secrets) or the raw homeserver URL.
                return Err(HermesError::Provider(format!(
                    "matrix publish returned HTTP {status}"
                )));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for MatrixAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MatrixAdapter")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for MatrixAdapter {
    fn platform(&self) -> &str {
        MATRIX_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, MATRIX_PLATFORM)?;
        self.send_text(&msg.channel_id, &msg.text).await
    }
}

/// Constant-time verification of a Matrix webhook/appservice transaction token.
///
/// The supplied token must be non-empty and match `secret` exactly; the
/// comparison uses [`Redactor::constant_time_eq`] so mismatches do not leak
/// timing information.
#[must_use]
pub fn verify_webhook_token(secret: &[u8], supplied: &str) -> bool {
    !secret.is_empty()
        && !supplied.is_empty()
        && Redactor::constant_time_eq(supplied.as_bytes(), secret)
}

/// Constant-time verification of an `Authorization: Bearer <token>` header.
///
/// The scheme is matched case-insensitively and the credential is compared
/// against `secret` in constant time; malformed or empty headers fail closed.
#[must_use]
pub fn verify_webhook_bearer(secret: &[u8], header: &str) -> bool {
    crate::webhook::bearer_token(header).is_some_and(|token| verify_webhook_token(secret, token))
}

/// Parse Matrix appservice/webhook room message events.
///
/// Accepts an appservice transaction with an `events` array, a JSON array of
/// events, or a single event object. Only `m.room.message` events whose
/// `content.msgtype` is `m.text` and that carry a valid Matrix room id, a
/// bounded sender id, non-empty bounded body text, and a bounded `event_id`
/// are emitted. At most [`crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES`] + 1
/// messages are returned so the HTTP layer can reject oversized batches, and
/// at most [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] events are
/// inspected without an intermediate allocation.
///
/// # Errors
/// Returns [`crate::webhook::WebhookParseError::TooManyItems`] when the payload carries more
/// events than the inspected-item budget allows.
pub fn parse_webhook_events(
    payload: &Value,
) -> Result<Vec<crate::webhook::InboundWebhook>, crate::webhook::WebhookParseError> {
    let mut messages = Vec::new();
    let mut inspected = 0_usize;
    if let Some(items) = payload.get("events").and_then(Value::as_array) {
        if items.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
            return Err(crate::webhook::WebhookParseError::TooManyItems);
        }
        parse_matrix_event_slice(items.iter(), &mut inspected, &mut messages)?;
    } else if let Some(items) = payload.as_array() {
        if items.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
            return Err(crate::webhook::WebhookParseError::TooManyItems);
        }
        parse_matrix_event_slice(items.iter(), &mut inspected, &mut messages)?;
    } else {
        parse_matrix_event(payload, &mut messages);
    }
    Ok(messages)
}

/// Inspect one bounded run of Matrix events, stopping at the batch cap.
///
/// Consumes the event iterator directly, so no intermediate collection of
/// references to the full array is allocated.
///
/// # Errors
/// Returns [`crate::webhook::WebhookParseError::TooManyItems`] once the total inspected
/// element count (including this run) exceeds the shared budget.
fn parse_matrix_event_slice<'a, I>(
    items: I,
    inspected: &mut usize,
    messages: &mut Vec<crate::webhook::InboundWebhook>,
) -> Result<(), crate::webhook::WebhookParseError>
where
    I: Iterator<Item = &'a Value>,
{
    for event in items {
        *inspected = inspected
            .checked_add(1)
            .ok_or(crate::webhook::WebhookParseError::TooManyItems)?;
        if *inspected > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
            return Err(crate::webhook::WebhookParseError::TooManyItems);
        }
        parse_matrix_event(event, messages);
        if messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES {
            break;
        }
    }
    Ok(())
}

/// Classify one Matrix room event as a direct or group conversation.
///
/// Only trusted top-level event metadata is consulted: an `is_direct: true`
/// flag on the event, or a `room_type` of `dm`, `direct`, or `m.dm` on the
/// event. The sender-controlled `content` object is never consulted, so a
/// group-room participant cannot spoof `dm` classification through message
/// content; anything absent or unrecognized defaults to `group`.
fn matrix_chat_type(event: &Value) -> &'static str {
    let is_direct = event.get("is_direct").and_then(Value::as_bool) == Some(true);
    if is_direct {
        return "dm";
    }
    let room_type = event
        .get("room_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|kind| !kind.is_empty());
    if room_type.is_some_and(|kind| {
        kind.eq_ignore_ascii_case("dm")
            || kind.eq_ignore_ascii_case("direct")
            || kind.eq_ignore_ascii_case("m.dm")
    }) {
        return "dm";
    }
    "group"
}

/// Parse one Matrix room event into zero or one inbound webhook message.
fn parse_matrix_event(event: &Value, messages: &mut Vec<crate::webhook::InboundWebhook>) {
    if event.get("type").and_then(Value::as_str) != Some("m.room.message") {
        return;
    }
    let Some(content) = event.get("content").filter(|value| value.is_object()) else {
        return;
    };
    if content.get("msgtype").and_then(Value::as_str) != Some("m.text") {
        return;
    }
    let Some(text) = crate::webhook::bounded_text(content.get("body")) else {
        return;
    };
    let Some(sender_id) = crate::webhook::sender_value(event.get("sender")) else {
        return;
    };
    let Some(room_id) = event
        .get("room_id")
        .and_then(Value::as_str)
        .and_then(|raw| validate_matrix_room_id(raw).ok())
    else {
        return;
    };
    let Some(event_id) = crate::webhook::bounded_event_id_value(event.get("event_id")) else {
        return;
    };
    let chat_type = matrix_chat_type(event);
    messages.push(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id),
        channel_id: Some(room_id.to_owned()),
        chat_type: Some(chat_type.to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some(chat_type)),
        event_id: Some(event_id),
        text: text.to_owned(),
        timestamp: crate::webhook::unix_millis_timestamp(event.get("origin_server_ts")),
    });
}

/// Map a reqwest transport failure to a bounded, secret-free provider error.
///
/// The URL is stripped from the error and the access token (plus generic secret
/// patterns) is redacted by [`scrub_error_preview`] before the detail is
/// embedded, bounding the message to the shared error preview budget.
fn transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("matrix publish transport failure: {detail}"))
}

/// Maximum raw bytes read from one Matrix sync response.
pub const MATRIX_MAX_SYNC_BODY_BYTES: usize = 512 * 1024;

/// Maximum number of joined rooms inspected in one Matrix sync response.
pub const MATRIX_MAX_SYNC_ROOMS: usize = 256;

/// Maximum number of timeline events inspected in one Matrix sync response.
pub const MATRIX_MAX_SYNC_EVENTS: usize = 512;

/// Maximum number of room ids in a native Matrix room allowlist.
pub const MATRIX_MAX_ROOM_ALLOWLIST: usize = 256;

/// Maximum number of sender ids in a native Matrix sender allowlist.
pub const MATRIX_MAX_SENDER_ALLOWLIST: usize = 256;

/// Maximum number of retained Matrix event ids used for replay suppression.
pub const MATRIX_MAX_SEEN_EVENTS: usize = 2_048;

/// Initial timeline events requested in one backfill page.
pub const MATRIX_TIMELINE_PAGE_LIMIT: usize = 8;

/// Maximum timeline events requested per room in one incremental sync.
const MATRIX_MAX_SYNC_TIMELINE_LIMIT: usize = 8;

/// Maximum pages fetched while recovering one limited timeline.
pub const MATRIX_MAX_BACKFILL_PAGES: usize = 4;

/// Maximum events inspected while recovering one limited timeline.
pub const MATRIX_MAX_BACKFILL_EVENTS: usize = 200;

/// Maximum backfill page requests issued across one sync recovery.
const MATRIX_MAX_BACKFILL_PAGES_PER_SYNC: usize = 32;

/// Maximum events inspected across one sync recovery.
const MATRIX_MAX_BACKFILL_EVENTS_PER_SYNC: usize = MATRIX_MAX_SYNC_EVENTS;

/// Maximum inbound Matrix message body length in bytes.
pub const MATRIX_MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Maximum accepted `next_batch` cursor length in bytes.
const MATRIX_MAX_NEXT_BATCH_BYTES: usize = 1_024;

/// Maximum accepted sync long-poll timeout.
const MATRIX_MAX_SYNC_TIMEOUT_MS: u64 = 300_000;

/// Maximum native Matrix retry interval.
const MATRIX_MAX_RETRY_INTERVAL: Duration = Duration::from_secs(300);

/// Validate a Matrix user id of the form `@{localpart}:{server_name}`.
///
/// # Errors
/// Returns a static validation error for empty, oversized, control-bearing,
/// or malformed user ids; the rejected value is never echoed.
pub fn validate_matrix_user_id(raw: &str) -> HermesResult<&str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "matrix user id must not be empty".to_owned(),
        ));
    }
    if raw.len() != raw.trim().len() {
        return Err(HermesError::Validation(
            "matrix user id must not contain leading or trailing whitespace".to_owned(),
        ));
    }
    if raw.len() > MATRIX_MAX_ROOM_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "matrix user id must be at most {MATRIX_MAX_ROOM_ID_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "matrix user id must not contain control characters".to_owned(),
        ));
    }
    let Some(rest) = raw.strip_prefix('@') else {
        return Err(HermesError::Validation(
            "matrix user id must start with '@'".to_owned(),
        ));
    };
    let Some((local, server_name)) = rest.split_once(':') else {
        return Err(HermesError::Validation(
            "matrix user id must contain a ':' server-name separator".to_owned(),
        ));
    };
    if local.is_empty()
        || local.len() > MATRIX_MAX_ROOM_ID_BYTES
        || !local.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b'=' | b'/' | b'+')
        })
    {
        return Err(HermesError::Validation(
            "matrix user id local part contains unsupported characters".to_owned(),
        ));
    }
    validate_matrix_server_name(server_name)?;
    Ok(raw)
}

/// Validate a bounded Matrix `next_batch` cursor.
fn validate_matrix_next_batch(raw: &str) -> HermesResult<&str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "matrix next_batch cursor must not be empty".to_owned(),
        ));
    }
    if raw.len() > MATRIX_MAX_NEXT_BATCH_BYTES {
        return Err(HermesError::Validation(format!(
            "matrix next_batch cursor must be at most {MATRIX_MAX_NEXT_BATCH_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "matrix next_batch cursor must not contain control characters".to_owned(),
        ));
    }
    Ok(raw)
}

/// Validate a bounded Matrix event id.
fn validate_matrix_event_id(raw: &str) -> HermesResult<&str> {
    if !raw.starts_with('$') || raw.len() < 2 {
        return Err(HermesError::Validation(
            "matrix event id must start with '$'".to_owned(),
        ));
    }
    if raw.len() > 512 {
        return Err(HermesError::Validation(
            "matrix event id must be at most 512 bytes".to_owned(),
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "matrix event id must not contain control characters".to_owned(),
        ));
    }
    Ok(raw)
}

/// Environment variable selecting the Olm/Megolm implementation for encrypted
/// Matrix rooms.
///
/// The E2EE runtime itself lives in the upstream Python gateway (mautrix over
/// vodozemac, or the deprecated python-olm/libolm binding as a fallback); the
/// Rust port reads the same variable so a misconfigured value is diagnosed
/// fail-closed instead of silently ignored.
pub const MATRIX_E2EE_BACKEND_ENV: &str = "MATRIX_E2EE_BACKEND";

/// The Olm/Megolm implementation an encrypted Matrix room runs on.
///
/// Mirrors the upstream `MATRIX_E2EE_BACKEND` contract: `auto` (the default)
/// prefers vodozemac and falls back to libolm only when vodozemac is
/// unavailable, an explicit `vodozemac` never falls back to libolm, and an
/// unknown value selects no backend at all so an encrypted-room deployment
/// fails closed instead of silently downgrading its cryptography.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixE2eeBackend {
    /// Automatic selection: vodozemac when available, else libolm.
    Auto,
    /// Vodozemac only; never falls back to libolm.
    Vodozemac,
    /// The deprecated python-olm/libolm binding; temporary fallback only.
    Libolm,
}

impl MatrixE2eeBackend {
    /// Accepted `MATRIX_E2EE_BACKEND` values, in contract order.
    pub const CHOICES: [&'static str; 3] = ["auto", "vodozemac", "libolm"];

    /// Parse a `MATRIX_E2EE_BACKEND` value with fail-closed semantics.
    ///
    /// A missing, empty, or whitespace-only value selects
    /// [`MatrixE2eeBackend::Auto`], matching the upstream default, and values
    /// are trimmed and matched ASCII-case-insensitively. Any other value is a
    /// validation error naming the variable and the accepted choices; the
    /// rejected value itself is never echoed.
    ///
    /// # Errors
    /// Returns a validation error for a value outside
    /// [`MatrixE2eeBackend::CHOICES`].
    pub fn parse(raw: Option<&str>) -> HermesResult<Self> {
        let Some(trimmed) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(Self::Auto);
        };
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.eq_ignore_ascii_case("vodozemac") {
            return Ok(Self::Vodozemac);
        }
        if trimmed.eq_ignore_ascii_case("libolm") {
            return Ok(Self::Libolm);
        }
        Err(HermesError::Validation(format!(
            "{MATRIX_E2EE_BACKEND_ENV} must be one of {}",
            Self::CHOICES.join(", ")
        )))
    }

    /// The canonical lowercase name of this backend.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Vodozemac => "vodozemac",
            Self::Libolm => "libolm",
        }
    }

    /// The deprecation notice for this backend, or `None` when current.
    ///
    /// libolm was deprecated by the Matrix.org Foundation in July 2024 in
    /// favour of the audited Rust vodozemac implementation and no longer
    /// receives security fixes, so an explicit libolm selection is reported
    /// as a temporary fallback rather than a supported configuration.
    #[must_use]
    pub const fn deprecation_notice(self) -> Option<&'static str> {
        match self {
            Self::Auto | Self::Vodozemac => None,
            Self::Libolm => Some(
                "libolm is deprecated by the Matrix.org Foundation (July 2024) and no longer \
                 maintained; treat it only as a temporary fallback to vodozemac",
            ),
        }
    }
}

/// Configuration for [`MatrixNativeLoop`].
///
/// The loop syncs only explicitly listed rooms and admits only explicitly
/// listed sender user ids. An empty sender allowlist therefore denies every
/// inbound event, so no unapproved sender can ever reach the dispatch handler.
#[derive(Debug, Clone)]
pub struct MatrixNativeConfig {
    room_allowlist: Vec<String>,
    user_id: String,
    sender_allowlist: Vec<String>,
    sync_timeout_ms: u64,
    retry_interval: Duration,
}

impl MatrixNativeConfig {
    /// Build a fail-closed Matrix sync configuration.
    ///
    /// # Errors
    /// Returns a validation error for an empty or oversized room or sender
    /// allowlist or a malformed own or sender user id.
    pub fn new(
        room_allowlist: Vec<String>,
        user_id: impl AsRef<str>,
        sender_allowlist: Vec<String>,
    ) -> HermesResult<Self> {
        if room_allowlist.is_empty() {
            return Err(HermesError::Validation(
                "matrix native loop requires at least one room id".to_owned(),
            ));
        }
        if room_allowlist.len() > MATRIX_MAX_ROOM_ALLOWLIST {
            return Err(HermesError::Validation(format!(
                "matrix room allowlist accepts at most {MATRIX_MAX_ROOM_ALLOWLIST} ids"
            )));
        }
        let mut validated_rooms = Vec::with_capacity(room_allowlist.len());
        for raw in room_allowlist {
            let valid = validate_matrix_room_id(&raw)?.to_owned();
            if !validated_rooms.contains(&valid) {
                validated_rooms.push(valid);
            }
        }
        if sender_allowlist.len() > MATRIX_MAX_SENDER_ALLOWLIST {
            return Err(HermesError::Validation(format!(
                "matrix sender allowlist accepts at most {MATRIX_MAX_SENDER_ALLOWLIST} ids"
            )));
        }
        let mut validated_senders = Vec::with_capacity(sender_allowlist.len());
        for raw in sender_allowlist {
            let valid = validate_matrix_user_id(&raw)?.to_owned();
            if !validated_senders.contains(&valid) {
                validated_senders.push(valid);
            }
        }
        let user_id = validate_matrix_user_id(user_id.as_ref())?.to_owned();
        Ok(Self {
            room_allowlist: validated_rooms,
            user_id,
            sender_allowlist: validated_senders,
            sync_timeout_ms: 30_000,
            retry_interval: Duration::from_millis(250),
        })
    }

    /// Set the Matrix sync long-poll timeout.
    ///
    /// # Errors
    /// Returns a validation error for a zero or excessively large timeout.
    pub fn with_sync_timeout(mut self, timeout: Duration) -> HermesResult<Self> {
        let millis = u64::try_from(timeout.as_millis())
            .map_err(|_| HermesError::Validation("matrix sync timeout is too large".to_owned()))?;
        if millis == 0 {
            return Err(HermesError::Validation(
                "matrix sync timeout must be greater than zero".to_owned(),
            ));
        }
        if millis > MATRIX_MAX_SYNC_TIMEOUT_MS {
            return Err(HermesError::Validation(format!(
                "matrix sync timeout must be at most {MATRIX_MAX_SYNC_TIMEOUT_MS} ms"
            )));
        }
        self.sync_timeout_ms = millis;
        Ok(self)
    }

    /// Set the delay between completed sync passes.
    ///
    /// # Errors
    /// Returns a validation error for a zero or excessively large interval.
    pub fn with_retry_interval(mut self, interval: Duration) -> HermesResult<Self> {
        if interval.is_zero() {
            return Err(HermesError::Validation(
                "matrix retry interval must be greater than zero".to_owned(),
            ));
        }
        if interval > MATRIX_MAX_RETRY_INTERVAL {
            return Err(HermesError::Validation(format!(
                "matrix retry interval must be at most {} seconds",
                MATRIX_MAX_RETRY_INTERVAL.as_secs()
            )));
        }
        self.retry_interval = interval;
        Ok(self)
    }

    /// Allowed Matrix room ids.
    pub fn room_allowlist(&self) -> &[String] {
        &self.room_allowlist
    }

    /// Own Matrix user id ignored to prevent echo loops.
    pub fn user_id(&self) -> &str {
        &self.user_id
    }

    /// Allowed inbound sender user ids.
    pub fn sender_allowlist(&self) -> &[String] {
        &self.sender_allowlist
    }

    /// Matrix sync long-poll timeout in milliseconds.
    pub fn sync_timeout_ms(&self) -> u64 {
        self.sync_timeout_ms
    }

    /// Delay between completed sync passes.
    pub fn retry_interval(&self) -> Duration {
        self.retry_interval
    }
}

/// One Matrix timeline event admitted for dispatch.
struct MatrixPollEvent {
    message: InboundMessage,
    event_id: String,
}

/// One validated Matrix sync batch.
struct MatrixSyncBatch {
    next_batch: String,
    events: Vec<MatrixPollEvent>,
    gaps: Vec<MatrixTimelineGap>,
}

/// One allowlisted room whose incremental timeline omitted older events.
struct MatrixTimelineGap {
    room_id: String,
    prev_batch: Option<String>,
}

/// Production-grade Matrix Client-Server sync loop with in-memory cursor
/// advancement, room and sender allowlists, own-user echo suppression, bounded
/// responses, bounded limited-timeline recovery, and graceful cancellation.
#[derive(Clone)]
pub struct MatrixNativeLoop {
    adapter: MatrixAdapter,
    config: MatrixNativeConfig,
    next_batch: Arc<RwLock<Option<String>>>,
    seen: Arc<Mutex<VecDeque<String>>>,
}

impl MatrixNativeLoop {
    /// Construct a native sync loop from a validated adapter and config.
    pub fn new(adapter: MatrixAdapter, config: MatrixNativeConfig) -> Self {
        Self {
            adapter,
            config,
            next_batch: Arc::new(RwLock::new(None)),
            seen: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    /// Current in-memory `next_batch` cursor, which callers may persist.
    pub fn next_batch(&self) -> Option<String> {
        match self.next_batch.read() {
            Ok(guard) => guard.as_ref().cloned(),
            Err(poisoned) => poisoned.into_inner().as_ref().cloned(),
        }
    }

    /// Replace the in-memory `next_batch` cursor after restoring caller state.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, or control-bearing
    /// cursor.
    pub fn set_next_batch(&self, next_batch: Option<String>) -> HermesResult<()> {
        if let Some(value) = next_batch.as_deref() {
            validate_matrix_next_batch(value)?;
        }
        self.store_next_batch(next_batch);
        Ok(())
    }

    /// Run the long-poll/dispatch/reply loop until shutdown is signalled.
    ///
    /// Every inbound event must pass the room and sender allowlists and must
    /// not be sent by the configured own user id, so a reply can never feed
    /// back into the loop and unapproved senders are never dispatched.
    /// Initial sync establishes a cursor without replaying room history.
    /// Incremental limited timelines are recovered through a bounded
    /// `/messages` backfill before their new cursor may advance; every
    /// recovery room and backfill page request is raced against the shutdown
    /// channel, so a stalled backfill is cancelled promptly and the cursor
    /// is left intact.
    /// In-flight handler and outbound reply futures are raced against the
    /// shutdown channel, so a stalled handler or send is cancelled promptly.
    /// `next_batch` advances only after every admitted event has been
    /// dispatched and replied to, so a failed reply leaves the cursor intact
    /// for an at-least-once retry on restart.
    ///
    /// # Errors
    /// Returns validation, security, protocol, timeout, or provider errors.
    /// Dropping or setting the shutdown channel stops the loop with `Ok(())`.
    pub async fn run<F, Fut>(
        &self,
        mut shutdown: watch::Receiver<bool>,
        mut handler: F,
    ) -> HermesResult<()>
    where
        F: FnMut(InboundMessage) -> Fut + Send,
        Fut: std::future::Future<Output = HermesResult<Option<String>>> + Send,
    {
        if *shutdown.borrow() {
            return Ok(());
        }
        let allow_private = self.adapter.config().allow_private();
        let base = normalize_homeserver_url(self.adapter.config().homeserver_url(), allow_private)?;
        let token = validate_access_token(self.adapter.config().access_token.as_str())?;
        let (resolved, addrs) = resolve_and_validate(&base, allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let auth_header = native_bearer_header(token)?;
        loop {
            if *shutdown.borrow() {
                return Ok(());
            }
            let since = self.next_batch();
            let mut batch = tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        return Ok(());
                    }
                    continue;
                }
                batch = self.fetch_sync(&base, &client, &auth_header, since.as_deref()) => batch?,
            };
            if let Some(since) = since.as_deref() {
                let recovered = self
                    .recover_limited_timelines(
                        &base,
                        &client,
                        &auth_header,
                        since,
                        &mut shutdown,
                        &mut batch,
                    )
                    .await?;
                if !recovered {
                    return Ok(());
                }
            }
            let mut dispatched_all = true;
            for event in batch.events {
                if self.seen_contains(&event.event_id) {
                    continue;
                }
                let message = event.message;
                let reply = tokio::select! {
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            return Ok(());
                        }
                        dispatched_all = false;
                        break;
                    }
                    reply = handler(message.clone()) => reply?,
                };
                if let Some(reply) = reply
                    && !reply.trim().is_empty()
                {
                    tokio::select! {
                        changed = shutdown.changed() => {
                            if changed.is_err() || *shutdown.borrow() {
                                return Ok(());
                            }
                            dispatched_all = false;
                            break;
                        }
                        sent = self.adapter.send_text(&message.channel_id, &reply) => sent?,
                    }
                }
                self.mark_seen(&event.event_id);
            }
            if dispatched_all {
                self.store_next_batch(Some(batch.next_batch));
            }
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        return Ok(());
                    }
                }
                () = tokio::time::sleep(self.config.retry_interval()) => {}
            }
        }
    }

    /// Fetch and normalize one Matrix sync batch.
    async fn fetch_sync(
        &self,
        base: &str,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        since: Option<&str>,
    ) -> HermesResult<MatrixSyncBatch> {
        let initial = since.is_none();
        let room_count = self.config.room_allowlist().len();
        let mut timeline_limit = if initial {
            0
        } else {
            matrix_sync_timeline_limit(room_count)
        };
        loop {
            let result = self
                .fetch_sync_page(base, client, auth_header, since, initial, timeline_limit)
                .await;
            match result {
                Err(error) if matrix_capacity_error(&error) && timeline_limit > 1 => {
                    timeline_limit = halve_page_limit(timeline_limit);
                    tracing::warn!(
                        "matrix sync response exceeded its intake cap; retrying with a smaller timeline limit"
                    );
                }
                Err(error) if matrix_capacity_error(&error) => {
                    tracing::warn!(
                        "matrix sync response exceeded its intake cap at the minimum timeline limit"
                    );
                    return Err(error);
                }
                result => return result,
            }
        }
    }

    /// Fetch and normalize one Matrix sync response at a fixed timeline limit.
    async fn fetch_sync_page(
        &self,
        base: &str,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        since: Option<&str>,
        initial: bool,
        timeline_limit: usize,
    ) -> HermesResult<MatrixSyncBatch> {
        let url = build_sync_url(
            base,
            since,
            self.config.sync_timeout_ms(),
            self.config.room_allowlist(),
            since.is_none(),
            timeline_limit,
        )?;
        let response = client
            .get(url)
            .header(AUTHORIZATION, auth_header.clone())
            .send()
            .await
            .map_err(|error| {
                sync_transport_error(error, self.adapter.config().access_token.as_str())
            })?;
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(HermesError::Security(
                "matrix sync rejected the configured access token".to_owned(),
            ));
        }
        if !status.is_success() {
            return Err(HermesError::Provider(format!(
                "matrix sync returned HTTP {status}"
            )));
        }
        let body = read_sync_body(response, self.adapter.config().access_token.as_str()).await?;
        let payload = serde_json::from_slice::<Value>(&body)
            .map_err(|_| HermesError::Protocol("matrix sync returned invalid JSON".to_owned()))?;
        if initial {
            parse_initial_sync_payload(&payload)
        } else {
            parse_sync_payload(&payload, &self.config)
        }
    }

    /// Recover omitted events for every limited room before dispatching.
    ///
    /// Every limited room shares one sync-wide backfill page and event budget,
    /// so a sync response with many gaps cannot multiply the per-room limits.
    /// Budget exhaustion fails closed before the cursor can advance.
    ///
    /// Returns `Ok(false)` when the shutdown channel is set or its sender is
    /// dropped before or during recovery, so the caller stops without
    /// advancing the cursor.
    async fn recover_limited_timelines(
        &self,
        base: &str,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        since: &str,
        shutdown: &mut watch::Receiver<bool>,
        batch: &mut MatrixSyncBatch,
    ) -> HermesResult<bool> {
        let mut recovered = Vec::new();
        let mut budget = MatrixBackfillBudget::new();
        for gap in &batch.gaps {
            if *shutdown.borrow() {
                return Ok(false);
            }
            let Some(prev_batch) = gap.prev_batch.as_deref() else {
                tracing::warn!(
                    "matrix limited timeline omitted prev_batch; advancing after bounded gap"
                );
                continue;
            };
            let Some(backfill) = self
                .fetch_backfill(
                    base,
                    client,
                    auth_header,
                    (&gap.room_id, prev_batch),
                    since,
                    shutdown,
                    &mut budget,
                )
                .await?
            else {
                return Ok(false);
            };
            if backfill.truncated {
                tracing::warn!(
                    "matrix limited timeline backfill reached its bounded recovery limit"
                );
            }
            batch
                .events
                .len()
                .checked_add(recovered.len())
                .and_then(|total| total.checked_add(backfill.events.len()))
                .filter(|total| *total <= MATRIX_MAX_SYNC_EVENTS)
                .ok_or_else(|| {
                    HermesError::Validation(format!(
                        "matrix limited timeline recovery exceeds {MATRIX_MAX_SYNC_EVENTS} events per sync"
                    ))
                })?;
            recovered.extend(backfill.events);
        }
        recovered.append(&mut batch.events);
        batch.events = recovered;
        Ok(true)
    }

    /// Fetch a bounded backwards history window until a seen event overlaps.
    ///
    /// Every page request and inspected event is charged against the shared
    /// sync-wide `budget`, so one sync cannot exceed its aggregate allowance.
    ///
    /// Returns `Ok(None)` when the shutdown channel is set or its sender is
    /// dropped before or during any page request, cancelling an in-flight
    /// backfill immediately.
    async fn fetch_backfill(
        &self,
        base: &str,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        (room_id, prev_batch): (&str, &str),
        since: &str,
        shutdown: &mut watch::Receiver<bool>,
        budget: &mut MatrixBackfillBudget,
    ) -> HermesResult<Option<MatrixBackfill>> {
        let mut token = validate_matrix_next_batch(prev_batch)?.to_owned();
        let mut events = Vec::new();
        let mut event_ids = HashSet::new();
        let mut inspected = 0_usize;
        let mut exhausted = false;
        let mut overlapped = false;
        let mut page_limit = MATRIX_TIMELINE_PAGE_LIMIT;
        for _ in 0..MATRIX_MAX_BACKFILL_PAGES {
            if *shutdown.borrow() {
                return Ok(None);
            }
            let payload = loop {
                budget.charge_page()?;
                let result = tokio::select! {
                    biased;
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            return Ok(None);
                        }
                        continue;
                    }
                    result = self.fetch_backfill_page(
                        base,
                        client,
                        auth_header,
                        MatrixBackfillPage {
                            room_id,
                            from: &token,
                            to: since,
                            limit: page_limit,
                        },
                    ) => result,
                };
                match result {
                    Err(error) if matrix_capacity_error(&error) && page_limit > 1 => {
                        page_limit = halve_page_limit(page_limit);
                        tracing::warn!(
                            "matrix backfill response exceeded its intake cap; retrying with a smaller page limit"
                        );
                    }
                    Err(error) if matrix_capacity_error(&error) => {
                        tracing::warn!(
                            "matrix backfill response exceeded its intake cap at the minimum page limit"
                        );
                        return Err(error);
                    }
                    result => break result?,
                }
            };
            let Some(object) = payload.as_object() else {
                return Err(HermesError::Protocol(
                    "matrix backfill payload must be an object".to_owned(),
                ));
            };
            let Some(chunk) = object.get("chunk").and_then(Value::as_array) else {
                return Err(HermesError::Protocol(
                    "matrix backfill payload is missing a chunk array".to_owned(),
                ));
            };
            if chunk.is_empty() {
                exhausted = true;
                break;
            }
            for event in chunk {
                budget.charge_events(1)?;
                inspected = inspected.saturating_add(1);
                if inspected > MATRIX_MAX_BACKFILL_EVENTS {
                    break;
                }
                let raw_event_id = event
                    .get("event_id")
                    .and_then(Value::as_str)
                    .and_then(|raw| validate_matrix_event_id(raw).ok());
                if raw_event_id.is_some_and(|event_id| self.seen_contains(event_id)) {
                    overlapped = true;
                    break;
                }
                if let Some(parsed) = parse_sync_event(event, room_id, &self.config)
                    && event_ids.insert(parsed.event_id.clone())
                {
                    events.push(parsed);
                }
            }
            if overlapped || inspected >= MATRIX_MAX_BACKFILL_EVENTS {
                break;
            }
            let Some(end) = object.get("end").and_then(Value::as_str) else {
                exhausted = true;
                break;
            };
            validate_matrix_next_batch(end)?;
            if end == since || end == token {
                exhausted = true;
                break;
            }
            end.clone_into(&mut token);
        }
        events.reverse();
        Ok(Some(MatrixBackfill {
            events,
            truncated: !exhausted && !overlapped,
        }))
    }

    /// Fetch one Matrix backfill response at a fixed page limit.
    async fn fetch_backfill_page(
        &self,
        base: &str,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        page: MatrixBackfillPage<'_>,
    ) -> HermesResult<Value> {
        let url = build_messages_url(base, page.room_id, page.from, page.to, page.limit)?;
        let response = client
            .get(url)
            .header(AUTHORIZATION, auth_header.clone())
            .send()
            .await
            .map_err(|error| {
                backfill_transport_error(error, self.adapter.config().access_token.as_str())
            })?;
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(HermesError::Security(
                "matrix backfill rejected the configured access token".to_owned(),
            ));
        }
        if !status.is_success() {
            return Err(HermesError::Provider(format!(
                "matrix backfill returned HTTP {status}"
            )));
        }
        let body = read_sync_body(response, self.adapter.config().access_token.as_str()).await?;
        let payload = serde_json::from_slice::<Value>(&body).map_err(|_| {
            HermesError::Protocol("matrix backfill returned invalid JSON".to_owned())
        })?;
        if payload
            .get("chunk")
            .and_then(Value::as_array)
            .is_some_and(|chunk| chunk.len() > MATRIX_MAX_SYNC_EVENTS)
        {
            return Err(HermesError::Validation(format!(
                "matrix backfill response exceeds {MATRIX_MAX_SYNC_EVENTS} events"
            )));
        }
        Ok(payload)
    }

    /// Whether an event id was already dispatched.
    fn seen_contains(&self, event_id: &str) -> bool {
        let guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().any(|seen| seen.as_str() == event_id)
    }

    /// Remember a dispatched event id in a bounded replay window.
    fn mark_seen(&self, event_id: &str) {
        let mut guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push_back(event_id.to_owned());
        while guard.len() > MATRIX_MAX_SEEN_EVENTS {
            guard.pop_front();
        }
    }

    /// Persist the next cursor after a fully processed sync batch.
    fn store_next_batch(&self, next_batch: Option<String>) {
        match self.next_batch.write() {
            Ok(mut guard) => *guard = next_batch,
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                *guard = next_batch;
            }
        }
    }
}

/// Sync-wide resource budget shared by every limited-timeline recovery.
///
/// A single sync response can report many limited rooms, so per-room limits
/// alone would multiply into unbounded backfill traffic. This budget bounds
/// the aggregate page requests and inspected events for one sync response.
struct MatrixBackfillBudget {
    pages_used: usize,
    events_inspected: usize,
}

impl MatrixBackfillBudget {
    /// Start a fresh budget for one sync response.
    fn new() -> Self {
        Self {
            pages_used: 0,
            events_inspected: 0,
        }
    }

    /// Charge one backfill HTTP request, including adaptive-capacity retries.
    fn charge_page(&mut self) -> HermesResult<()> {
        let pages_used = self
            .pages_used
            .checked_add(1)
            .ok_or_else(Self::page_budget_error)?;
        self.pages_used = pages_used;
        if pages_used > MATRIX_MAX_BACKFILL_PAGES_PER_SYNC {
            return Err(Self::page_budget_error());
        }
        Ok(())
    }

    /// Charge inspected events against the sync-wide event budget.
    fn charge_events(&mut self, count: usize) -> HermesResult<()> {
        let events_inspected = self
            .events_inspected
            .checked_add(count)
            .ok_or_else(Self::event_budget_error)?;
        self.events_inspected = events_inspected;
        if events_inspected > MATRIX_MAX_BACKFILL_EVENTS_PER_SYNC {
            return Err(Self::event_budget_error());
        }
        Ok(())
    }

    /// Bounded error for page-budget exhaustion.
    fn page_budget_error() -> HermesError {
        HermesError::Validation(
            "matrix limited timeline recovery exceeded its sync-wide backfill page budget"
                .to_owned(),
        )
    }

    /// Bounded error for event-budget exhaustion.
    fn event_budget_error() -> HermesError {
        HermesError::Validation(
            "matrix limited timeline recovery exceeded its sync-wide backfill event budget"
                .to_owned(),
        )
    }
}

/// Result of one bounded Matrix room-history recovery.
struct MatrixBackfill {
    events: Vec<MatrixPollEvent>,
    truncated: bool,
}

/// One fixed-size Matrix backfill request.
struct MatrixBackfillPage<'a> {
    room_id: &'a str,
    from: &'a str,
    to: &'a str,
    limit: usize,
}

impl fmt::Debug for MatrixNativeLoop {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MatrixNativeLoop")
            .field("adapter", &self.adapter)
            .field("config", &self.config)
            .field("next_batch", &self.next_batch())
            .finish_non_exhaustive()
    }
}

/// Build a sensitive Matrix bearer header.
fn native_bearer_header(token: &str) -> HermesResult<HeaderValue> {
    let bearer = Zeroizing::new(format!("Bearer {token}"));
    let mut header = HeaderValue::from_str(bearer.as_str()).map_err(|_| {
        HermesError::Validation("matrix access token is not valid header text".to_owned())
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Map a sync transport failure to a bounded, token-free provider error.
fn sync_transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("matrix sync transport failure: {detail}"))
}

/// Map a backfill transport failure to a bounded, token-free provider error.
fn backfill_transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("matrix backfill transport failure: {detail}"))
}

/// Compute a per-room sync limit whose aggregate cannot exceed the event cap.
fn matrix_sync_timeline_limit(room_count: usize) -> usize {
    (MATRIX_MAX_SYNC_EVENTS / room_count.max(1)).clamp(1, MATRIX_MAX_SYNC_TIMELINE_LIMIT)
}

/// Halve an adaptive request limit without ever reaching zero.
fn halve_page_limit(limit: usize) -> usize {
    (limit / 2).max(1)
}

/// Whether a Matrix failure can be retried with a smaller event request.
fn matrix_capacity_error(error: &HermesError) -> bool {
    matches!(
        error,
        HermesError::Validation(message)
            if (message.starts_with("matrix sync response exceeds ")
                && (message.ends_with(" bytes") || message.ends_with(" events")))
                || (message.starts_with("matrix backfill response exceeds ")
                    && message.ends_with(" events"))
    )
}

/// Build the v3 sync endpoint with an advancing cursor and compact filter.
fn build_sync_url(
    base: &str,
    since: Option<&str>,
    timeout_ms: u64,
    room_allowlist: &[String],
    initial: bool,
    timeline_limit: usize,
) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(base) else {
        return Err(HermesError::Validation(
            "matrix homeserver URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "matrix homeserver URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["_matrix", "client", "v3", "sync"]);
    drop(segments);
    {
        let mut query = url.query_pairs_mut();
        if let Some(since) = since {
            query.append_pair("since", since);
        }
        query.append_pair("timeout", &timeout_ms.to_string());
        let mut room_filter = serde_json::json!({
            "state": { "types": [] },
            "account_data": { "types": [] },
            "ephemeral": { "types": [] },
            "timeline": {
                "limit": if initial { 0 } else { timeline_limit },
                "types": ["m.room.message"]
            }
        });
        if !room_allowlist.is_empty() {
            room_filter["rooms"] = serde_json::json!(room_allowlist);
        }
        let filter = serde_json::json!({
            "presence": { "types": [] },
            "account_data": { "types": [] },
            "room": room_filter
        });
        let filter = serde_json::to_string(&filter).map_err(|_| {
            HermesError::Protocol("matrix sync filter could not be encoded".to_owned())
        })?;
        query.append_pair("filter", &filter);
    }
    Ok(url)
}

/// Build a bounded backwards room-history endpoint.
fn build_messages_url(
    base: &str,
    room_id: &str,
    from: &str,
    to: &str,
    page_limit: usize,
) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(base) else {
        return Err(HermesError::Validation(
            "matrix homeserver URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "matrix homeserver URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["_matrix", "client", "v3", "rooms", room_id, "messages"]);
    drop(segments);
    url.query_pairs_mut()
        .append_pair("from", from)
        .append_pair("to", to)
        .append_pair("dir", "b")
        .append_pair("limit", &page_limit.to_string())
        .append_pair("filter", r#"{"types":["m.room.message"]}"#);
    Ok(url)
}

/// Read a Matrix sync response with a hard byte cap.
async fn read_sync_body(mut response: reqwest::Response, token: &str) -> HermesResult<Vec<u8>> {
    let max_bytes = MATRIX_MAX_SYNC_BODY_BYTES;
    if let Some(length) = response.content_length() {
        let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if length > limit {
            return Err(HermesError::Validation(format!(
                "matrix sync response exceeds {max_bytes} bytes"
            )));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "matrix sync read failure: {}",
            scrub_error_preview(&error.without_url().to_string(), token)
        ))
    })? {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(HermesError::Validation(format!(
                "matrix sync response exceeds {max_bytes} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Parse an initial sync only far enough to establish its starting cursor.
///
/// Room timelines are deliberately ignored, including `limited` timelines,
/// so a cold start cannot replay historical messages.
fn parse_initial_sync_payload(payload: &Value) -> HermesResult<MatrixSyncBatch> {
    let Some(object) = payload.as_object() else {
        return Err(HermesError::Protocol(
            "matrix sync payload must be an object".to_owned(),
        ));
    };
    let Some(next_batch) = object.get("next_batch").and_then(Value::as_str) else {
        return Err(HermesError::Protocol(
            "matrix sync payload is missing next_batch".to_owned(),
        ));
    };
    Ok(MatrixSyncBatch {
        next_batch: validate_matrix_next_batch(next_batch)?.to_owned(),
        events: Vec::new(),
        gaps: Vec::new(),
    })
}

/// Parse one incremental sync payload into an advancing cursor and events.
fn parse_sync_payload(
    payload: &Value,
    config: &MatrixNativeConfig,
) -> HermesResult<MatrixSyncBatch> {
    let Some(object) = payload.as_object() else {
        return Err(HermesError::Protocol(
            "matrix sync payload must be an object".to_owned(),
        ));
    };
    let Some(next_batch) = object.get("next_batch").and_then(Value::as_str) else {
        return Err(HermesError::Protocol(
            "matrix sync payload is missing next_batch".to_owned(),
        ));
    };
    let next_batch = validate_matrix_next_batch(next_batch)?.to_owned();
    let mut events = Vec::new();
    let mut gaps = Vec::new();
    let Some(rooms) = object.get("rooms") else {
        return Ok(MatrixSyncBatch {
            next_batch,
            events,
            gaps,
        });
    };
    let Some(rooms) = rooms.as_object() else {
        return Err(HermesError::Protocol(
            "matrix sync rooms must be an object".to_owned(),
        ));
    };
    let Some(join) = rooms.get("join") else {
        return Ok(MatrixSyncBatch {
            next_batch,
            events,
            gaps,
        });
    };
    let Some(join) = join.as_object() else {
        return Err(HermesError::Protocol(
            "matrix sync joined rooms must be an object".to_owned(),
        ));
    };
    if join.len() > MATRIX_MAX_SYNC_ROOMS {
        return Err(HermesError::Validation(format!(
            "matrix sync response exceeds {MATRIX_MAX_SYNC_ROOMS} joined rooms"
        )));
    }
    let mut inspected = 0_usize;
    for (room_id, room) in join {
        let Ok(room_id) = validate_matrix_room_id(room_id) else {
            continue;
        };
        if !config
            .room_allowlist()
            .iter()
            .any(|allowed| allowed.as_str() == room_id)
        {
            continue;
        }
        let Some(room) = room.as_object() else {
            continue;
        };
        let Some(timeline) = room.get("timeline") else {
            continue;
        };
        let Some(timeline) = timeline.as_object() else {
            return Err(HermesError::Protocol(
                "matrix sync timeline must be an object".to_owned(),
            ));
        };
        if timeline.get("limited").and_then(Value::as_bool) == Some(true) {
            let prev_batch = timeline
                .get("prev_batch")
                .and_then(Value::as_str)
                .map(validate_matrix_next_batch)
                .transpose()?
                .map(str::to_owned);
            gaps.push(MatrixTimelineGap {
                room_id: room_id.to_owned(),
                prev_batch,
            });
        }
        let Some(items) = timeline.get("events") else {
            continue;
        };
        let Some(items) = items.as_array() else {
            return Err(HermesError::Protocol(
                "matrix sync timeline events must be an array".to_owned(),
            ));
        };
        for event in items {
            inspected = inspected.saturating_add(1);
            if inspected > MATRIX_MAX_SYNC_EVENTS {
                return Err(HermesError::Validation(format!(
                    "matrix sync response exceeds {MATRIX_MAX_SYNC_EVENTS} events"
                )));
            }
            if let Some(parsed) = parse_sync_event(event, room_id, config) {
                events.push(parsed);
            }
        }
    }
    Ok(MatrixSyncBatch {
        next_batch,
        events,
        gaps,
    })
}

/// Parse one Matrix room event into zero or one admitted poll event.
///
/// The sender must be a structurally valid Matrix user id that is neither the
/// configured own user id nor outside the sender allowlist, so an unapproved
/// sender can never be dispatched.
fn parse_sync_event(
    event: &Value,
    room_id: &str,
    config: &MatrixNativeConfig,
) -> Option<MatrixPollEvent> {
    if event.get("type").and_then(Value::as_str) != Some("m.room.message") {
        return None;
    }
    let content = event.get("content")?.as_object()?;
    if content.get("msgtype").and_then(Value::as_str) != Some("m.text") {
        return None;
    }
    let sender_id = validate_matrix_user_id(event.get("sender")?.as_str()?).ok()?;
    if sender_id == config.user_id()
        || !config
            .sender_allowlist()
            .iter()
            .any(|allowed| allowed.as_str() == sender_id)
    {
        return None;
    }
    let body = content.get("body")?.as_str()?;
    if body.len() > MATRIX_MAX_INBOUND_TEXT_BYTES {
        return None;
    }
    let text = body.trim();
    if text.is_empty() {
        return None;
    }
    let event_id = validate_matrix_event_id(event.get("event_id")?.as_str()?).ok()?;
    let millis = event
        .get("origin_server_ts")
        .and_then(Value::as_i64)
        .filter(|value| *value >= 0)?;
    let timestamp = OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000)?).ok()?;
    Some(MatrixPollEvent {
        message: InboundMessage {
            platform: MATRIX_PLATFORM.to_owned(),
            channel_id: room_id.to_owned(),
            sender_id: sender_id.to_owned(),
            text: text.to_owned(),
            timestamp,
        },
        event_id: event_id.to_owned(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Json;
    use axum::Router;
    use axum::body::Bytes;
    use axum::extract::Path;
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::{get, put};
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;

    /// One PUT captured by the Matrix mock server.
    #[derive(Debug, Clone)]
    struct CapturedPut {
        room_id: String,
        txn_id: String,
        authorization: Option<String>,
        body: Value,
    }

    /// Spawn a loopback Axum server that records every Matrix message PUT
    /// (decoded room id and transaction id, headers, JSON body) and always
    /// answers with `status` and `body`.
    async fn spawn_matrix_mock(
        status: StatusCode,
        body: &'static str,
    ) -> (SocketAddr, Arc<Mutex<Vec<CapturedPut>>>) {
        let captured: Arc<Mutex<Vec<CapturedPut>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/_matrix/client/v3/rooms/{room_id}/send/m.room.message/{txn_id}",
            put(
                move |Path((room_id, txn_id)): Path<(String, String)>,
                      headers: HeaderMap,
                      bytes: Bytes| {
                    let log = captured_for_handler.clone();
                    async move {
                        log.lock()
                            .expect("mock request log is not poisoned")
                            .push(CapturedPut {
                                room_id,
                                txn_id,
                                authorization: headers
                                    .get("authorization")
                                    .and_then(|value| value.to_str().ok())
                                    .map(str::to_owned),
                                body: serde_json::from_slice::<Value>(&bytes)
                                    .unwrap_or(Value::Null),
                            });
                        (status, body)
                    }
                },
            ),
        );
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("mock server binds a loopback port");
        let address = listener
            .local_addr()
            .expect("mock server reports its address");
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("mock server serves until the test ends");
        });
        (address, captured)
    }

    /// Loopback config with an access token and private access enabled.
    fn loopback_config(address: &SocketAddr) -> MatrixConfig {
        MatrixConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "test-matrix-token",
            true,
        )
        .expect("loopback matrix config is valid")
    }

    /// Adapter wired to the loopback mock server.
    fn loopback_adapter(address: &SocketAddr) -> MatrixAdapter {
        MatrixAdapter::new(loopback_config(address)).expect("loopback matrix adapter is valid")
    }

    /// Spawn a loopback Axum server that answers every Matrix `/messages`
    /// request with `events_per_page` synthetic events and an advancing token.
    async fn spawn_backfill_mock(events_per_page: usize) -> (SocketAddr, Arc<Mutex<Vec<String>>>) {
        let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/_matrix/client/v3/rooms/{room_id}/messages",
            get(move |Path(room_id): Path<String>| {
                let log = captured_for_handler.clone();
                async move {
                    let index = {
                        let mut log = log.lock().expect("mock backfill log is not poisoned");
                        log.push(room_id);
                        log.len() - 1
                    };
                    let chunk: Vec<Value> = (0..events_per_page)
                        .map(|event| {
                            serde_json::json!({
                                "type": "m.room.message",
                                "event_id": format!("$backfill-{index}-{event}:example.org"),
                                "sender": "@alice:example.org",
                                "origin_server_ts": 1_700_000_000_000_i64,
                                "content": { "msgtype": "m.text", "body": "hello" }
                            })
                        })
                        .collect();
                    Json(serde_json::json!({
                        "chunk": chunk,
                        "end": format!("end-{index}")
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("mock backfill server binds a loopback port");
        let address = listener
            .local_addr()
            .expect("mock backfill server reports its address");
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("mock backfill server serves until the test ends");
        });
        (address, captured)
    }

    /// Build the native loop and pinned HTTP pieces used to drive one
    /// limited-timeline recovery against the loopback mock.
    async fn backfill_loop(
        address: &SocketAddr,
        rooms: &[String],
    ) -> (MatrixNativeLoop, String, reqwest::Client, HeaderValue) {
        let adapter = loopback_adapter(address);
        let native_config = MatrixNativeConfig::new(
            rooms.to_vec(),
            "@bot:example.org",
            vec!["@alice:example.org".to_owned()],
        )
        .expect("native matrix config is valid");
        let native = MatrixNativeLoop::new(adapter, native_config);
        let allow_private = native.adapter.config().allow_private();
        let base =
            normalize_homeserver_url(native.adapter.config().homeserver_url(), allow_private)
                .expect("loopback homeserver URL is valid");
        let token = validate_access_token(native.adapter.config().access_token.as_str())
            .expect("loopback access token is valid");
        let (resolved, addrs) = resolve_and_validate(&base, allow_private)
            .await
            .expect("loopback homeserver resolves");
        let client =
            pinned_http_client(resolved.domain(), &addrs).expect("pinned loopback client builds");
        let auth_header = native_bearer_header(token).expect("matrix bearer header builds");
        (native, base, client, auth_header)
    }

    /// Build a sync batch with one limited-timeline gap per room.
    fn limited_backfill_batch(rooms: &[String]) -> MatrixSyncBatch {
        MatrixSyncBatch {
            next_batch: "s1".to_owned(),
            events: Vec::new(),
            gaps: rooms
                .iter()
                .enumerate()
                .map(|(index, room_id)| MatrixTimelineGap {
                    room_id: room_id.clone(),
                    prev_batch: Some(format!("prev-{index}")),
                })
                .collect(),
        }
    }

    /// Run one limited-timeline recovery pass with a live shutdown channel.
    async fn recover_once(
        native: &MatrixNativeLoop,
        base: &str,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        batch: &mut MatrixSyncBatch,
    ) -> HermesResult<bool> {
        let (_shutdown_tx, mut shutdown) = tokio::sync::watch::channel(false);
        native
            .recover_limited_timelines(base, client, auth_header, "s0", &mut shutdown, batch)
            .await
    }

    #[test]
    fn e2ee_backend_parse_defaults_to_auto_and_fails_closed() {
        // Missing, empty, and whitespace-only values select the auto default.
        assert!(matches!(
            MatrixE2eeBackend::parse(None),
            Ok(MatrixE2eeBackend::Auto)
        ));
        assert!(matches!(
            MatrixE2eeBackend::parse(Some("")),
            Ok(MatrixE2eeBackend::Auto)
        ));
        assert!(matches!(
            MatrixE2eeBackend::parse(Some("   ")),
            Ok(MatrixE2eeBackend::Auto)
        ));
        // Values are trimmed and matched ASCII-case-insensitively.
        assert!(matches!(
            MatrixE2eeBackend::parse(Some("auto")),
            Ok(MatrixE2eeBackend::Auto)
        ));
        assert!(matches!(
            MatrixE2eeBackend::parse(Some(" VODOZEMAC ")),
            Ok(MatrixE2eeBackend::Vodozemac)
        ));
        assert!(matches!(
            MatrixE2eeBackend::parse(Some("LibOlm")),
            Ok(MatrixE2eeBackend::Libolm)
        ));
        // Any other value fails closed and never echoes the rejected input.
        for rejected in ["olm-please", "vodozemac-lib", "libolm=", "自动"] {
            let error = MatrixE2eeBackend::parse(Some(rejected)).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{rejected}");
            let rendered = error.to_string();
            assert!(rendered.contains(MATRIX_E2EE_BACKEND_ENV), "{rendered}");
            for choice in MatrixE2eeBackend::CHOICES {
                assert!(rendered.contains(choice), "{rendered}");
            }
            assert!(!rendered.contains(rejected), "{rendered}");
        }
    }

    #[test]
    fn e2ee_backend_names_and_deprecation_notices_match_the_contract() {
        assert_eq!(MatrixE2eeBackend::Auto.as_str(), "auto");
        assert_eq!(MatrixE2eeBackend::Vodozemac.as_str(), "vodozemac");
        assert_eq!(MatrixE2eeBackend::Libolm.as_str(), "libolm");
        assert!(MatrixE2eeBackend::Auto.deprecation_notice().is_none());
        assert!(MatrixE2eeBackend::Vodozemac.deprecation_notice().is_none());
        let notice = MatrixE2eeBackend::Libolm
            .deprecation_notice()
            .expect("libolm carries a deprecation notice");
        assert!(notice.contains("deprecated"));
        assert!(notice.contains("vodozemac"));
    }

    #[test]
    fn webhook_events_classify_direct_rooms_and_default_to_group() {
        // Direct-room indicators are only honored on the trusted top-level
        // event metadata.
        let event = |top_level: &str| {
            serde_json::from_str::<Value>(&format!(
                "{{
                    \"type\": \"m.room.message\",
                    \"event_id\": \"$e:example.org\",
                    \"sender\": \"@alice:example.org\",
                    \"room_id\": \"!room:example.org\",
                    {top_level}
                    \"content\": {{ \"msgtype\": \"m.text\", \"body\": \"hello\" }}
                }}"
            ))
            .unwrap()
        };
        let plain = parse_webhook_events(&event("")).unwrap();
        assert_eq!(plain.len(), 1);
        assert_eq!(plain[0].chat_type.as_deref(), Some("group"));

        let direct_flag = parse_webhook_events(&event("\"is_direct\": true,")).unwrap();
        assert_eq!(direct_flag.len(), 1);
        assert_eq!(direct_flag[0].chat_type.as_deref(), Some("dm"));

        let content_flag = parse_webhook_events(&event("\"is_direct\": false,")).unwrap();
        assert_eq!(content_flag.len(), 1);
        assert_eq!(content_flag[0].chat_type.as_deref(), Some("group"));

        for room_type in ["\"dm\"", "\"direct\"", "\"m.dm\"", "\"DM\""] {
            let typed =
                parse_webhook_events(&event(&format!("\"room_type\": {room_type},"))).unwrap();
            assert_eq!(typed.len(), 1);
            assert_eq!(typed[0].chat_type.as_deref(), Some("dm"));
        }

        // Sender-controlled `content` flags never upgrade a group room to a
        // direct conversation.
        let spoofed_content = |content_extra: &str| {
            serde_json::from_str::<Value>(&format!(
                "{{
                    \"type\": \"m.room.message\",
                    \"event_id\": \"$e:example.org\",
                    \"sender\": \"@alice:example.org\",
                    \"room_id\": \"!room:example.org\",
                    \"content\": {{ \"msgtype\": \"m.text\", \"body\": \"hello\", {content_extra} }}
                }}"
            ))
            .unwrap()
        };
        for content_extra in ["\"is_direct\": true", "\"room_type\": \"dm\""] {
            let spoofed = parse_webhook_events(&spoofed_content(content_extra)).unwrap();
            assert_eq!(spoofed.len(), 1);
            assert_eq!(
                spoofed[0].chat_type.as_deref(),
                Some("group"),
                "sender-controlled content upgraded the room: {content_extra}"
            );
        }
    }

    #[test]
    fn webhook_event_batches_are_bounded_and_reject_oversized_runs() {
        let event = |index: usize| {
            serde_json::json!({
                "type": "m.room.message",
                "event_id": format!("$e{index}:example.org"),
                "sender": "@alice:example.org",
                "room_id": "!room:example.org",
                "origin_server_ts": 1_700_000_000_000_i64 + i64::try_from(index).unwrap_or(0),
                "content": { "msgtype": "m.text", "body": "hello" }
            })
        };

        // A run at exactly the inspected-item budget parses cleanly.
        let at_limit: Vec<Value> = (0..crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS)
            .map(event)
            .collect();
        let parsed = parse_webhook_events(&serde_json::json!({ "events": at_limit })).unwrap();
        assert!(parsed.len() <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 1);

        // One element beyond the budget is a bounded validation error rather
        // than unbounded iteration.
        let over_limit: Vec<Value> = (0..=crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS)
            .map(event)
            .collect();
        assert!(matches!(
            parse_webhook_events(&serde_json::json!({ "events": over_limit })),
            Err(crate::webhook::WebhookParseError::TooManyItems)
        ));

        // A bare array follows the same budget.
        let bare_over: Vec<Value> = (0..crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS + 2)
            .map(event)
            .collect();
        assert!(matches!(
            parse_webhook_events(&Value::Array(bare_over)),
            Err(crate::webhook::WebhookParseError::TooManyItems)
        ));

        // A single event object needs no array and parses directly.
        let single = parse_webhook_events(&event(0)).unwrap();
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn validate_matrix_room_id_accepts_and_rejects() {
        assert_eq!(
            validate_matrix_room_id("!abc_1-2.3:matrix.example.org").unwrap(),
            "!abc_1-2.3:matrix.example.org"
        );
        assert_eq!(
            validate_matrix_room_id("!room:matrix.example.org:8448").unwrap(),
            "!room:matrix.example.org:8448"
        );
        // Uppercase and lowercase local parts are both allowed.
        assert!(validate_matrix_room_id("!RoomX:matrix.example.org").is_ok());
        for bad in [
            "",
            "   ",
            " !room:matrix.example.org",
            "!room:matrix.example.org ",
            "room:matrix.example.org",
            "!roommatrix.example.org",
            "!:matrix.example.org",
            "!.:matrix.example.org",
            "!..:matrix.example.org",
            "!a/b:matrix.example.org",
            "!a\\b:matrix.example.org",
            "!a%2fb:matrix.example.org",
            "!a?b:matrix.example.org",
            "!a#b:matrix.example.org",
            "!a b:matrix.example.org",
            "!a\nb:matrix.example.org",
            "!a\u{1}b:matrix.example.org",
            "!room:",
            "!room:.",
            "!room:..",
            "!room:matrix..example.org",
            "!room:.matrix.example.org",
            "!room:matrix.example.org.",
            "!room:matrix.example.org:",
            "!room:matrix.example.org:0",
            "!room:matrix.example.org:99999",
            "!room:matrix.example.org:abc",
            "!room:matrix.example.org:8448:extra",
        ] {
            let result = validate_matrix_room_id(bad);
            assert!(result.is_err(), "room id accepted: {bad:?}");
            if !bad.trim().is_empty() {
                let rendered = result.unwrap_err().to_string();
                assert!(!rendered.contains(bad), "room id echoed: {rendered}");
            }
        }
        // The 255-byte bound is enforced on the whole id.
        let max_local = "a".repeat(255 - "!:matrix.example.org".len());
        assert!(validate_matrix_room_id(&format!("!{max_local}:matrix.example.org")).is_ok());
        let over_local = "a".repeat(256 - "!:matrix.example.org".len());
        assert!(validate_matrix_room_id(&format!("!{over_local}:matrix.example.org")).is_err());
    }

    #[test]
    fn config_and_adapter_validation_fail_closed() {
        // Access tokens are required and must be header-safe.
        assert!(MatrixConfig::new("https://matrix.example.org", "").is_err());
        assert!(MatrixConfig::new("https://matrix.example.org", "   ").is_err());
        assert!(MatrixConfig::new("https://matrix.example.org", "bad\r\ntoken").is_err());
        assert!(MatrixConfig::new("https://matrix.example.org", "tok-é-secret").is_err());
        assert!(
            MatrixConfig::new(
                "https://matrix.example.org",
                "t".repeat(MAX_TOKEN_CHARS + 1)
            )
            .is_err()
        );
        assert!(MatrixConfig::new("https://matrix.example.org", "good-token").is_ok());

        // URLs that fail closed while private access is off.
        for bad in [
            "",
            "   ",
            "http://matrix.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://matrix.example.org",
            "https://user:secret@matrix.example.org",
            "https://matrix.example.org?token=1",
            "https://matrix.example.org#frag",
        ] {
            assert!(MatrixConfig::new(bad, "token").is_err(), "{bad}");
        }

        // Trailing slashes are stripped from valid base URLs.
        let config = MatrixConfig::new("https://matrix.example.org/", "matrix-token").unwrap();
        assert_eq!(config.homeserver_url(), "https://matrix.example.org");
        assert!(!config.allow_private());
        assert!(config.has_access_token());

        // Loopback HTTP requires the test-only private-access flag.
        let loopback =
            MatrixConfig::new_with_private_access("http://127.0.0.1:8080", "matrix-token", true)
                .unwrap();
        assert!(loopback.allow_private());
        assert!(MatrixAdapter::new(loopback.clone()).is_ok());
        // Flipping private access back off fails closed at the builder.
        assert!(loopback.with_private_access(false).is_err());

        // Control characters in the path and oversized base paths are
        // rejected (the URL parser strips CRLF, so the raw input is checked).
        assert!(MatrixConfig::new("https://matrix.example.org/a\r\nb", "t").is_err());
        let deep = format!(
            "https://matrix.example.org/{}",
            "a".repeat(MATRIX_MAX_BASE_PATH_BYTES + 1)
        );
        assert!(MatrixConfig::new(deep, "t").is_err());
        let shallow = format!(
            "https://matrix.example.org/{}",
            "a".repeat(MATRIX_MAX_BASE_PATH_BYTES - 1)
        );
        assert!(MatrixConfig::new(shallow, "t").is_ok());
    }

    #[test]
    fn debug_output_redacts_access_token_and_url() {
        let config = MatrixConfig::new(
            "https://matrix.example.org",
            "matrix-secret-token-9876543210",
        )
        .unwrap();
        let rendered = format!("{config:?}");
        assert!(
            !rendered.contains("matrix-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains("matrix.example.org"), "{rendered}");

        let adapter = MatrixAdapter::new(config).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(
            !rendered.contains("matrix-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("MatrixConfig"), "{rendered}");
    }

    #[tokio::test]
    async fn empty_body_is_a_noop_and_invalid_input_skips_network() {
        let (address, captured) = spawn_matrix_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);

        // Mismatched platforms never reach the network.
        let error = adapter
            .send(OutboundMessage::new(
                "whatsapp",
                "!abc123:example.org",
                "hi",
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Malformed room ids never reach the network.
        for room in [
            "",
            "  ",
            "abc123:example.org",
            "!abc/def:example.org",
            "!abc:exam ple.org",
            "!abc:example.org:99999",
        ] {
            let result = adapter.send_text(room, "hi").await;
            assert!(result.is_err(), "room accepted: {room:?}");
        }

        // Oversized bodies are rejected before chunking and any network I/O.
        let oversized = "\u{1F600}".repeat(MAX_OUTBOUND_BYTES / 4 + 1);
        let error = adapter
            .send_text("!abc123:example.org", &oversized)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Empty and whitespace-only bodies are no-ops.
        adapter.send_text("!abc123:example.org", "").await.unwrap();
        adapter
            .send_text("!abc123:example.org", "   ")
            .await
            .unwrap();
        // Platform sends still require non-empty text before chunking.
        let result = adapter
            .send(OutboundMessage::new("matrix", "!abc123:example.org", ""))
            .await;
        assert!(result.is_err());

        assert_eq!(captured.lock().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn send_puts_chunked_messages_with_distinct_txn_ids_and_bearer_header() {
        let (address, captured) = spawn_matrix_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new("matrix", "!abc123:example.org", &text))
            .await
            .unwrap();

        let puts = captured.lock().unwrap().clone();
        assert_eq!(puts.len(), 3);
        let mut txn_ids = Vec::new();
        for put in &puts {
            assert_eq!(put.room_id, "!abc123:example.org");
            assert_eq!(
                put.authorization.as_deref(),
                Some("Bearer test-matrix-token")
            );
            assert_eq!(put.body["msgtype"], "m.text");
            txn_ids.push(put.txn_id.as_str());
        }
        // Transaction ids are distinct and URL-safe path segments.
        let mut sorted = txn_ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), puts.len(), "txn ids must be distinct");
        for txn_id in &txn_ids {
            assert!(txn_id.starts_with("hermes-"), "unexpected shape: {txn_id}");
            assert!(
                txn_id.bytes().all(|byte| {
                    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                }),
                "txn id is not URL-safe: {txn_id}"
            );
        }
        assert_eq!(
            puts[0].body["body"].as_str().unwrap().chars().count(),
            MATRIX_MAX_MESSAGE_CHARS
        );
        assert_eq!(
            puts[1].body["body"].as_str().unwrap().chars().count(),
            MATRIX_MAX_MESSAGE_CHARS
        );
        assert_eq!(
            puts[2].body["body"].as_str().unwrap().chars().count(),
            9_000 - 2 * MATRIX_MAX_MESSAGE_CHARS
        );
        let joined: String = puts
            .iter()
            .map(|put| put.body["body"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_surfaces_http_errors_without_leaking() {
        let (address, captured) = spawn_matrix_mock(
            StatusCode::FORBIDDEN,
            "upstream echoed test-matrix-token and super-secret-matrix-body",
        )
        .await;
        let adapter = loopback_adapter(&address);

        let error = adapter
            .send_text("!abc123:example.org", "hello")
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("403"), "{rendered}");
        assert!(!rendered.contains("test-matrix-token"), "{rendered}");
        assert!(!rendered.contains("super-secret-matrix-body"), "{rendered}");
        assert_eq!(captured.lock().unwrap().len(), 1);
    }

    #[test]
    fn cloned_adapter_shares_txn_counter() {
        let adapter = MatrixAdapter::new(
            MatrixConfig::new("https://matrix.example.org", "matrix-token").unwrap(),
        )
        .unwrap();
        // Clones share the Arc-backed transaction counter, so ids issued
        // through the original and its clone never collide.
        let clone = adapter.clone();
        let first = adapter.next_txn_id();
        let second = clone.next_txn_id();
        assert_ne!(first, second);
        assert_ne!(adapter.next_txn_id(), clone.next_txn_id());
    }

    #[tokio::test]
    async fn oversized_whitespace_and_chunk_overflow_fail_before_network() {
        let (address, captured) = spawn_matrix_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);

        // An oversized whitespace-only body fails closed with a validation
        // error instead of silently becoming a no-op.
        let oversized_whitespace = " ".repeat(MAX_OUTBOUND_BYTES + 1);
        let error = adapter
            .send_text("!abc123:example.org", &oversized_whitespace)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // 32 full 4096-character chunks plus one more character stay under
        // the byte budget but exceed the chunk budget.
        let too_many_chunks = "a".repeat(MATRIX_MAX_MESSAGE_CHARS * MAX_OUTBOUND_CHUNKS + 1);
        let error = adapter
            .send_text("!abc123:example.org", &too_many_chunks)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("chunks"), "{error}");

        // Neither rejection touched the network.
        assert_eq!(captured.lock().unwrap().len(), 0);

        // Control characters beyond CR/LF/TAB in the homeserver URL are
        // rejected with a static message that never echoes the URL.
        let error = MatrixConfig::new("https://matrix.example.org/a\u{1}b", "t").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("control characters"), "{rendered}");
        assert!(!rendered.contains("example.org"), "{rendered}");
    }

    #[test]
    fn build_message_url_preserves_non_root_base_path() {
        let url = MatrixAdapter::build_message_url(
            "https://example.org/sub/matrix/",
            "!abc123:example.org",
            "hermes-1-0",
        )
        .unwrap();
        assert_eq!(url.scheme(), "https");
        assert_eq!(url.domain(), Some("example.org"));
        // The Client-Server API route is appended below the base path
        // instead of replacing it.
        assert_eq!(
            url.path(),
            "/sub/matrix/_matrix/client/v3/rooms/!abc123:example.org/send/m.room.message/hermes-1-0"
        );
    }

    #[test]
    fn sync_filter_bounds_rooms_and_drops_noisy_sections() {
        let rooms = vec!["!room:example.org".to_owned()];
        let initial = build_sync_url("https://example.org", None, 30_000, &rooms, true, 0).unwrap();
        let filter = initial
            .query_pairs()
            .find(|(key, _)| key == "filter")
            .map(|(_, value)| value.into_owned())
            .unwrap();
        let filter: Value = serde_json::from_str(&filter).unwrap();
        assert_eq!(filter["room"]["rooms"], serde_json::json!(rooms));
        assert_eq!(filter["room"]["timeline"]["limit"], 0);
        assert_eq!(
            filter["room"]["timeline"]["types"],
            serde_json::json!(["m.room.message"])
        );
        assert_eq!(filter["presence"]["types"], serde_json::json!([]));
        assert_eq!(filter["account_data"]["types"], serde_json::json!([]));
        assert_eq!(filter["room"]["state"]["types"], serde_json::json!([]));

        let incremental = build_sync_url(
            "https://example.org",
            Some("s0"),
            30_000,
            &rooms,
            false,
            matrix_sync_timeline_limit(rooms.len()),
        )
        .unwrap();
        let filter = incremental
            .query_pairs()
            .find(|(key, _)| key == "filter")
            .map(|(_, value)| value.into_owned())
            .unwrap();
        let filter: Value = serde_json::from_str(&filter).unwrap();
        assert_eq!(
            filter["room"]["timeline"]["limit"],
            MATRIX_MAX_SYNC_TIMELINE_LIMIT
        );

        let unscoped = build_sync_url(
            "https://example.org",
            Some("s0"),
            30_000,
            &[],
            false,
            matrix_sync_timeline_limit(0),
        )
        .unwrap();
        let filter = unscoped
            .query_pairs()
            .find(|(key, _)| key == "filter")
            .map(|(_, value)| value.into_owned())
            .unwrap();
        let filter: Value = serde_json::from_str(&filter).unwrap();
        assert_eq!(filter["room"].get("rooms"), None);

        assert_eq!(matrix_sync_timeline_limit(1), 8);
        assert_eq!(matrix_sync_timeline_limit(64), 8);
        assert_eq!(matrix_sync_timeline_limit(128), 4);
        assert_eq!(matrix_sync_timeline_limit(256), 2);
    }

    #[test]
    fn transport_detail_redacts_token_and_bounds_length() {
        // Transport details are bounded to the shared preview budget even
        // for oversized upstream strings, and never leak the token.
        let token = "tok-matrix-secret-9876543210";
        let raw = format!("connect failed for {token} and {}", "x".repeat(2_000));
        let detail = scrub_error_preview(&raw, token);
        assert!(
            detail.chars().count() <= crate::MAX_ERROR_BODY_CHARS,
            "detail not bounded: {}",
            detail.chars().count()
        );
        assert!(!detail.contains(token), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
    }

    #[tokio::test]
    async fn limited_timeline_page_budget_is_sync_wide_and_fails_closed() {
        let rooms: Vec<String> = (0..9)
            .map(|index| format!("!page-{index}:example.org"))
            .collect();
        let (address, captured) = spawn_backfill_mock(1).await;
        let (native, base, client, auth_header) = backfill_loop(&address, &rooms).await;
        native
            .set_next_batch(Some("s0".to_owned()))
            .expect("initial cursor is valid");
        let mut batch = limited_backfill_batch(&rooms);

        let Err(error) = recover_once(&native, &base, &client, &auth_header, &mut batch).await
        else {
            panic!("sync-wide page budget exhaustion must fail closed");
        };

        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("page budget"), "{error}");
        // Eight rooms consume four pages each; room nine is rejected before
        // issuing the request that would exceed the shared budget.
        assert_eq!(
            captured
                .lock()
                .expect("mock backfill log is not poisoned")
                .len(),
            MATRIX_MAX_BACKFILL_PAGES_PER_SYNC
        );
        assert_eq!(native.next_batch().as_deref(), Some("s0"));
        assert_eq!(batch.next_batch, "s1");
        assert!(batch.events.is_empty());
    }

    #[tokio::test]
    async fn limited_timeline_event_budget_is_sync_wide_and_fails_closed() {
        let rooms: Vec<String> = (0..3)
            .map(|index| format!("!event-{index}:example.org"))
            .collect();
        let (address, captured) = spawn_backfill_mock(MATRIX_MAX_BACKFILL_EVENTS).await;
        let (native, base, client, auth_header) = backfill_loop(&address, &rooms).await;
        native
            .set_next_batch(Some("s0".to_owned()))
            .expect("initial cursor is valid");
        let mut batch = limited_backfill_batch(&rooms);

        let Err(error) = recover_once(&native, &base, &client, &auth_header, &mut batch).await
        else {
            panic!("sync-wide event budget exhaustion must fail closed");
        };

        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("event budget"), "{error}");
        // Two rooms fit inside the shared event budget; the third is inspected
        // until the aggregate allowance is exhausted and then rejected.
        assert_eq!(
            captured
                .lock()
                .expect("mock backfill log is not poisoned")
                .len(),
            3
        );
        assert_eq!(native.next_batch().as_deref(), Some("s0"));
        assert_eq!(batch.next_batch, "s1");
        assert!(batch.events.is_empty());
    }

    #[tokio::test]
    async fn limited_timeline_recovery_enforces_the_aggregate_event_cap() {
        let rooms: Vec<String> = vec!["!aggregate:example.org".to_owned()];
        let (address, captured) = spawn_backfill_mock(1).await;
        let (native, base, client, auth_header) = backfill_loop(&address, &rooms).await;
        native
            .set_next_batch(Some("s0".to_owned()))
            .expect("initial cursor is valid");
        let mut batch = limited_backfill_batch(&rooms);
        batch.events = (0..MATRIX_MAX_SYNC_EVENTS)
            .map(|index| MatrixPollEvent {
                message: InboundMessage::new(
                    MATRIX_PLATFORM,
                    "!aggregate:example.org",
                    "@alice:example.org",
                    "existing",
                ),
                event_id: format!("$existing-{index}:example.org"),
            })
            .collect();

        let Err(error) = recover_once(&native, &base, &client, &auth_header, &mut batch).await
        else {
            panic!("aggregate event cap overflow must fail closed");
        };

        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("events per sync"), "{error}");
        // The single room yields a full per-room recovery window before the
        // aggregate cap rejects the combined event count.
        assert_eq!(
            captured
                .lock()
                .expect("mock backfill log is not poisoned")
                .len(),
            MATRIX_MAX_BACKFILL_PAGES
        );
        // The sync batch keeps every original event and gains no partial page.
        assert_eq!(native.next_batch().as_deref(), Some("s0"));
        assert_eq!(batch.events.len(), MATRIX_MAX_SYNC_EVENTS);
        assert_eq!(batch.next_batch, "s1");
    }

    #[tokio::test]
    async fn limited_timeline_recovery_preserves_order_within_budget() {
        let rooms: Vec<String> = (0..2)
            .map(|index| format!("!ordered-{index}:example.org"))
            .collect();
        let (address, captured) = spawn_backfill_mock(1).await;
        let (native, base, client, auth_header) = backfill_loop(&address, &rooms).await;
        native
            .set_next_batch(Some("s0".to_owned()))
            .expect("initial cursor is valid");
        let mut batch = limited_backfill_batch(&rooms);

        let recovered = recover_once(&native, &base, &client, &auth_header, &mut batch)
            .await
            .expect("recovery within the aggregate limits succeeds");

        assert!(recovered);
        assert_eq!(
            captured
                .lock()
                .expect("mock backfill log is not poisoned")
                .len(),
            rooms.len() * MATRIX_MAX_BACKFILL_PAGES
        );
        // Each room's pages are reversed into chronological order; rooms stay
        // in gap order and the sync batch's own events follow the recovery.
        let event_ids: Vec<&str> = batch
            .events
            .iter()
            .map(|event| event.event_id.as_str())
            .collect();
        assert_eq!(
            event_ids,
            vec![
                "$backfill-3-0:example.org",
                "$backfill-2-0:example.org",
                "$backfill-1-0:example.org",
                "$backfill-0-0:example.org",
                "$backfill-7-0:example.org",
                "$backfill-6-0:example.org",
                "$backfill-5-0:example.org",
                "$backfill-4-0:example.org",
            ]
        );
    }
}
