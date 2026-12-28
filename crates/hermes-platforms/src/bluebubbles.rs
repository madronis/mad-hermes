//! BlueBubbles Private/REST API adapter.
//!
//! [`BlueBubblesAdapter`] accepts `new-message` webhooks and sends plain text
//! through `/api/v1/message/text`:
//!
//! - the server base URL is validated with [`SsrfPolicy::validate_url`],
//!   resolved, and address-pinned; redirects are disabled by the pinned client;
//! - the server password is held in a [`zeroize::Zeroizing`] buffer, sent only in the
//!   documented query parameter, and removed from [`Debug`] output and every
//!   bounded error preview, including its percent-encoded form;
//! - webhook credentials are compared with [`Redactor::constant_time_eq`], and
//!   a callback token derived from the password is used by default so the
//!   server password is never advertised in a callback URL;
//! - chat GUIDs are validated as exactly `service;kind;identifier` with
//!   ASCII-only identifiers, rejecting traversal and control characters;
//! - inbound `new-message` events are admitted only through a [`hermes_security::PairingGate`],
//!   while outbound text is chunked at 4000 characters with a deterministic
//!   `tempGuid` per chunk.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use crate::adapter::{
    InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter,
    record_timestamp_within_future_skew,
};
use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::sync::watch;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_identity_field,
    validate_outbound,
};

/// BlueBubbles webhook HMAC hasher.
type HmacSha256 = Hmac<Sha256>;

/// Stable lowercase platform label.
pub const BLUEBUBBLES_PLATFORM: &str = "bluebubbles";

/// Maximum UTF-8 characters per outbound iMessage text chunk.
pub const BLUEBUBBLES_MAX_MESSAGE_CHARS: usize = 4_000;

/// Maximum chat-GUID length in bytes.
pub const BLUEBUBBLES_MAX_CHAT_GUID_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum sender identity length, in characters.
const MAX_SENDER_CHARS: usize = 320;

/// Maximum accepted chat service name length in bytes.
const MAX_SERVICE_BYTES: usize = 32;

/// Maximum accepted chat identifier length in bytes.
const MAX_IDENTIFIER_BYTES: usize = 160;

/// Label mixed into the derived callback credential.
const WEBHOOK_TOKEN_LABEL: &[u8] = b"bluebubbles-webhook";

/// Configuration for the BlueBubbles adapter.
///
/// The server password and callback credential are held in [`Zeroizing`]
/// buffers. [`Debug`] output redacts both and strips URL credentials/query
/// data from the displayed server origin.
#[derive(Clone)]
pub struct BlueBubblesConfig {
    /// Validated server base URL without a trailing slash.
    server_url: String,
    /// BlueBubbles server password.
    server_password: Zeroizing<String>,
    /// Constant-time webhook verification credential.
    webhook_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl BlueBubblesConfig {
    /// Construct a configuration and derive a callback credential.
    pub fn new(
        server_url: impl Into<String>,
        server_password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(server_url, server_password, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        server_url: impl Into<String>,
        server_password: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let server_url = normalize_server_url(&server_url.into(), allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            server_password.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        let server_password = Zeroizing::new(server_password.as_ref().to_owned());
        let webhook_secret = Zeroizing::new(derive_webhook_secret(server_password.as_str())?);
        Ok(Self {
            server_url,
            server_password,
            webhook_secret,
            allow_private,
        })
    }

    /// Replace the callback credential with an explicitly provisioned value.
    pub fn with_webhook_secret(mut self, secret: impl AsRef<str>) -> HermesResult<Self> {
        validate_identity_field(
            "bluebubbles webhook secret",
            secret.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.webhook_secret = Zeroizing::new(secret.as_ref().trim().to_owned());
        Ok(self)
    }

    /// Replace the server URL, preserving the current private-target policy.
    pub fn with_server_url(mut self, server_url: impl AsRef<str>) -> HermesResult<Self> {
        self.server_url = normalize_server_url(server_url.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the URL, so clearing
    /// the flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated server base URL.
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a server password is configured.
    pub fn has_password(&self) -> bool {
        !self.server_password.is_empty()
    }

    /// Whether a callback credential is configured.
    pub fn has_webhook_secret(&self) -> bool {
        !self.webhook_secret.is_empty()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("BLUEBUBBLES_SERVER_PASSWORD", self.server_password.as_str())?;
        scope.set("BLUEBUBBLES_WEBHOOK_TOKEN", self.webhook_secret.as_str())?;
        Ok(())
    }
}

impl fmt::Debug for BlueBubblesConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlueBubblesConfig")
            .field("server_url", &scrub_url_for_debug(&self.server_url))
            .field("server_password", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the BlueBubbles server base URL.
fn normalize_server_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "bluebubbles server URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "bluebubbles server URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "bluebubbles server URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    let valid_scheme =
        url.scheme() == "https" || (allow_private && loopback && url.scheme() == "http");
    if !valid_scheme {
        return Err(HermesError::Validation(
            "bluebubbles server URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Derive the callback credential without advertising the server password.
fn derive_webhook_secret(server_password: &str) -> HermesResult<String> {
    let Ok(mut mac) = HmacSha256::new_from_slice(server_password.as_bytes()) else {
        return Err(HermesError::Validation(
            "bluebubbles server password cannot key the callback credential".to_owned(),
        ));
    };
    mac.update(WEBHOOK_TOKEN_LABEL);
    Ok(hex::encode(mac.finalize().into_bytes()))
}

/// Validate and return a canonical BlueBubbles chat GUID.
///
/// The accepted shape is `service;kind;identifier`, where `service` is a short
/// ASCII name, `kind` is exactly `-` or `+`, and `identifier` uses only ASCII
/// letters, digits, `+`, `@`, `.`, `_`, and `-`. Dots are allowed inside an
/// address but a traversal segment is rejected.
pub fn validate_bluebubbles_chat_guid(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > BLUEBUBBLES_MAX_CHAT_GUID_BYTES {
        return Err(HermesError::Validation(format!(
            "bluebubbles chat GUID must be at most {BLUEBUBBLES_MAX_CHAT_GUID_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must not contain control characters".to_owned(),
        ));
    }
    let mut parts = trimmed.split(';');
    let service = parts.next();
    let kind = parts.next();
    let identifier = parts.next();
    if service.is_none() || kind.is_none() || identifier.is_none() || parts.next().is_some() {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    }
    let Some(service) = service else {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    };
    let Some(kind) = kind else {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    };
    let Some(identifier) = identifier else {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    };
    if service.is_empty()
        || service.len() > MAX_SERVICE_BYTES
        || !service
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(
            "bluebubbles chat service must be ASCII letters, digits, '-', '_'".to_owned(),
        ));
    }
    if kind != "-" && kind != "+" {
        return Err(HermesError::Validation(
            "bluebubbles chat kind must be '-' or '+'".to_owned(),
        ));
    }
    if identifier.is_empty()
        || identifier.len() > MAX_IDENTIFIER_BYTES
        || identifier == "."
        || identifier == ".."
        || identifier.contains("..")
        || !identifier.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'@' | b'.' | b'_' | b'-')
        })
    {
        return Err(HermesError::Validation(
            "bluebubbles chat identifier contains unsupported characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Alias for [`validate_bluebubbles_chat_guid`].
pub fn validate_bluebubbles_chat_id(raw: &str) -> HermesResult<&str> {
    validate_bluebubbles_chat_guid(raw)
}

/// BlueBubbles REST adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct BlueBubblesAdapter {
    /// Validated configuration.
    config: BlueBubblesConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl BlueBubblesAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: BlueBubblesConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.server_url = normalize_server_url(&config.server_url, config.allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            config.server_password.as_str(),
            MAX_SECRET_CHARS,
        )?;
        validate_identity_field(
            "bluebubbles webhook secret",
            config.webhook_secret.as_str(),
            MAX_SECRET_CHARS,
        )?;
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &BlueBubblesConfig {
        &self.config
    }

    /// Verify a callback credential in constant time.
    pub fn verify_webhook_secret(&self, supplied: &str) -> bool {
        let supplied = supplied.trim();
        !supplied.is_empty()
            && !self.config.webhook_secret.as_str().is_empty()
            && Redactor::constant_time_eq(
                supplied.as_bytes(),
                self.config.webhook_secret.as_str().as_bytes(),
            )
    }

    /// Alias for [`BlueBubblesAdapter::verify_webhook_secret`].
    pub fn verify_webhook_token(&self, supplied: &str) -> bool {
        self.verify_webhook_secret(supplied)
    }

    /// Parse BlueBubbles `new-message` webhook payloads.
    ///
    /// The parser accepts flat records and records nested under `data`, reads
    /// newer `data.chats[0].guid` shapes, skips self-sent and non-message
    /// events, and ignores attachment-only messages because this adapter does
    /// not fetch sender-selected media.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let record = payload
            .get("data")
            .filter(|value| value.is_object())
            .unwrap_or(payload);
        let event_type = payload
            .get("type")
            .or_else(|| payload.get("event"))
            .or_else(|| record.get("type"))
            .and_then(Value::as_str);
        if let Some(event_type) = event_type
            && !matches!(event_type, "new-message" | "message" | "updated-message")
        {
            return Ok(Vec::new());
        }
        if record
            .get("isFromMe")
            .or_else(|| record.get("fromMe"))
            .or_else(|| record.get("is_from_me"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            return Ok(Vec::new());
        }
        if record
            .get("associatedMessageType")
            .and_then(Value::as_i64)
            .is_some_and(|code| (2_000..=2_005).contains(&code) || (3_000..=3_005).contains(&code))
        {
            return Ok(Vec::new());
        }
        let Some(text) = ["text", "message", "body"]
            .iter()
            .find_map(|key| record.get(*key).and_then(Value::as_str))
        else {
            return Ok(Vec::new());
        };
        let text = text.trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let chat_guid = record
            .get("chatGuid")
            .or_else(|| record.get("chat_guid"))
            .or_else(|| payload.get("chatGuid"))
            .or_else(|| payload.get("chat_guid"))
            .or_else(|| {
                record
                    .get("chats")
                    .and_then(Value::as_array)
                    .and_then(|chats| chats.first())
                    .and_then(|chat| chat.get("guid").or_else(|| chat.get("chatGuid")))
            })
            .and_then(Value::as_str);
        let Some(chat_guid) = chat_guid.and_then(|raw| validate_bluebubbles_chat_guid(raw).ok())
        else {
            return Ok(Vec::new());
        };
        let sender = record
            .pointer("/handle/address")
            .and_then(Value::as_str)
            .or_else(|| record.get("sender").and_then(Value::as_str))
            .or_else(|| record.get("from").and_then(Value::as_str))
            .or_else(|| record.get("address").and_then(Value::as_str))
            .or_else(|| record.get("chatIdentifier").and_then(Value::as_str))
            .or_else(|| record.get("identifier").and_then(Value::as_str));
        let Some(sender) = sender.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(Vec::new());
        };
        if validate_identity_field("bluebubbles sender", sender, MAX_SENDER_CHARS).is_err() {
            return Ok(Vec::new());
        }
        Ok(vec![InboundMessage {
            platform: BLUEBUBBLES_PLATFORM.to_owned(),
            channel_id: chat_guid.to_owned(),
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: bluebubbles_timestamp(
                record.get("dateCreated").or_else(|| record.get("date")),
            ),
        }])
    }

    /// Alias for [`BlueBubblesAdapter::parse_webhook_events`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`BlueBubblesAdapter::parse_webhook_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`BlueBubblesAdapter::parse_webhook_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Authorize an inbound BlueBubbles message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(BLUEBUBBLES_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{BLUEBUBBLES_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(BLUEBUBBLES_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(BLUEBUBBLES_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(BLUEBUBBLES_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(BLUEBUBBLES_PLATFORM, sender_id, code)
    }

    /// Send text to a validated chat GUID.
    ///
    /// Long bodies are split at [`BLUEBUBBLES_MAX_MESSAGE_CHARS`] characters
    /// (at most 32 chunks). Each chunk carries a deterministic `tempGuid`, and
    /// the destination is resolved, SSRF-validated, and address-pinned once.
    pub async fn send_text(&self, chat_guid: &str, text: &str) -> HermesResult<()> {
        let text = crate::plain_text::strip_markdown_keeping_link_targets(text);
        let chat_guid = validate_bluebubbles_chat_guid(chat_guid)?;
        let base = normalize_server_url(&self.config.server_url, self.config.allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            self.config.server_password.as_str(),
            MAX_SECRET_CHARS,
        )?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "bluebubbles outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(&text, BLUEBUBBLES_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "bluebubbles outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_text_message_url(&base, self.config.server_password.as_str())?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for (index, chunk) in chunks.iter().enumerate() {
            let payload = serde_json::json!({
                "chatGuid": chat_guid,
                "tempGuid": deterministic_temp_guid(chat_guid, index, chunk),
                "message": chunk.as_str(),
            });
            let response = client
                .post(url.as_str())
                .json(&payload)
                .send()
                .await
                .map_err(|error| bluebubbles_transport_error(error, self))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_bluebubbles_error(&body, self.config.server_password.as_str());
                return Err(HermesError::Provider(format!(
                    "bluebubbles message POST returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`BlueBubblesAdapter::send_text`].
    pub async fn send_message(&self, chat_guid: &str, text: &str) -> HermesResult<()> {
        self.send_text(chat_guid, text).await
    }
}

impl fmt::Debug for BlueBubblesAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlueBubblesAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for BlueBubblesAdapter {
    fn platform(&self) -> &str {
        BLUEBUBBLES_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, BLUEBUBBLES_PLATFORM)?;
        validate_bluebubbles_chat_guid(&msg.channel_id)?;
        self.send_text(&msg.channel_id, &msg.text).await
    }
}

/// Build `/api/v1/message/text` with the documented password query parameter.
fn build_text_message_url(server_url: &str, server_password: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(server_url) else {
        return Err(HermesError::Validation(
            "bluebubbles server URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "bluebubbles server URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["api", "v1", "message", "text"]);
    drop(segments);
    if !server_password.is_empty() {
        url.query_pairs_mut()
            .append_pair("password", server_password);
    }
    Ok(url)
}

/// Derive a stable per-chunk temporary GUID.
fn deterministic_temp_guid(chat_guid: &str, index: usize, chunk: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(chat_guid.as_bytes());
    hasher.update([0_u8]);
    hasher.update(index.to_be_bytes());
    hasher.update([0_u8]);
    hasher.update(chunk.as_bytes());
    let digest = hasher.finalize();
    format!("temp-{}", hex::encode(&digest[..16]))
}

/// Map a transport failure to a bounded, password-free provider error.
fn bluebubbles_transport_error(error: reqwest::Error, adapter: &BlueBubblesAdapter) -> HermesError {
    let raw = error.without_url().to_string();
    let detail = scrub_bluebubbles_error(&raw, adapter.config.server_password.as_str());
    HermesError::Provider(format!("bluebubbles request transport failure: {detail}"))
}

/// Redact the raw and both query-encoded forms of the password, generic secret
/// shapes, and the preview bound.
fn scrub_bluebubbles_error(raw: &str, server_password: &str) -> String {
    let mut stripped = raw.to_owned();
    if !server_password.is_empty() {
        stripped = stripped.replace(server_password, "[REDACTED]");
        let percent_encoded: String =
            url::form_urlencoded::byte_serialize(server_password.as_bytes()).collect();
        if !percent_encoded.is_empty() {
            stripped = stripped.replace(&percent_encoded, "[REDACTED]");
        }
        let mut serializer = url::form_urlencoded::Serializer::new(String::new());
        let _ = serializer.append_pair("password", server_password);
        let form_pair = serializer.finish();
        if let Some(form_encoded) = form_pair.strip_prefix("password=")
            && !form_encoded.is_empty()
        {
            stripped = stripped.replace(form_encoded, "[REDACTED]");
        }
        stripped = stripped.replace(&form_pair, "password=[REDACTED]");
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Parse a BlueBubbles millisecond timestamp or RFC 3339 string.
fn bluebubbles_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let Some(raw) = raw else {
        return OffsetDateTime::now_utc();
    };
    if let Some(text) = raw.as_str() {
        if let Ok(parsed) = OffsetDateTime::parse(text, &Rfc3339) {
            return parsed;
        }
        if let Ok(millis) = text.parse::<i64>()
            && let Some(seconds) = millis.checked_div(1_000)
            && let Ok(parsed) = OffsetDateTime::from_unix_timestamp(seconds)
        {
            return parsed;
        }
    }
    raw.as_i64()
        .and_then(|millis| OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000)?).ok())
        .unwrap_or_else(OffsetDateTime::now_utc)
}

/// Parse one authenticated BlueBubbles callback for gateway dispatch.
///
/// # Errors
/// Returns `TooManyItems` when nested chats exceed the inspection cap.
pub fn parse_gateway_webhook(payload: &Value) -> crate::webhook::WebhookParseResult {
    if payload
        .get("data")
        .filter(|value| value.is_object())
        .unwrap_or(payload)
        .get("chats")
        .and_then(Value::as_array)
        .is_some_and(|chats| chats.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS)
    {
        return Err(crate::webhook::WebhookParseError::TooManyItems);
    }
    Ok(parse_gateway_message(payload).into_iter().collect())
}

fn parse_gateway_message(payload: &Value) -> Option<crate::webhook::InboundWebhook> {
    let record = payload
        .get("data")
        .filter(|value| value.is_object())
        .unwrap_or(payload);
    let event_type = payload
        .get("type")
        .or_else(|| payload.get("event"))
        .or_else(|| record.get("type"))
        .and_then(Value::as_str);
    if event_type.is_some_and(|kind| !matches!(kind, "new-message" | "message" | "updated-message"))
        || record
            .get("isFromMe")
            .or_else(|| record.get("fromMe"))
            .or_else(|| record.get("is_from_me"))
            .and_then(Value::as_bool)
            == Some(true)
        || record
            .get("associatedMessageType")
            .and_then(Value::as_i64)
            .is_some_and(|code| (2_000..=2_005).contains(&code) || (3_000..=3_005).contains(&code))
    {
        return None;
    }
    let text = ["text", "message", "body"]
        .iter()
        .find_map(|key| crate::webhook::bounded_text(record.get(*key)))?;
    let chat = record
        .get("chats")
        .and_then(Value::as_array)
        .and_then(|chats| chats.first())
        .and_then(|chat| chat.get("guid").or_else(|| chat.get("chatGuid")))
        .or_else(|| {
            record
                .get("chatGuid")
                .or_else(|| record.get("chat_guid"))
                .or_else(|| payload.get("chatGuid"))
                .or_else(|| payload.get("chat_guid"))
        });
    let chat_guid = validate_bluebubbles_chat_guid(chat?.as_str()?).ok()?;
    let sender_id = record
        .pointer("/handle/address")
        .or_else(|| record.get("sender"))
        .or_else(|| record.get("from"))
        .or_else(|| record.get("address"))
        .or_else(|| record.get("chatIdentifier"))
        .or_else(|| record.get("identifier"))?
        .as_str()?
        .trim();
    validate_identity_field("bluebubbles sender", sender_id, MAX_SENDER_CHARS).ok()?;
    let raw_timestamp = record.get("dateCreated").or_else(|| record.get("date"));
    let timestamp = raw_timestamp
        .and_then(Value::as_str)
        .and_then(|raw| OffsetDateTime::parse(raw, &Rfc3339).ok())
        .or_else(|| crate::webhook::strict_unix_millis(raw_timestamp))?;
    let timestamp = OffsetDateTime::from_unix_timestamp(timestamp.unix_timestamp()).ok()?;
    let event_id = crate::webhook::scoped_event_id(chat_guid, record.get("guid"))?;
    let chat_type = if chat_guid.contains(";-;") {
        "dm"
    } else {
        "group"
    };
    Some(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id.to_owned()),
        channel_id: Some(chat_guid.to_owned()),
        chat_type: Some(chat_type.to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some(chat_type)),
        event_id: Some(event_id),
        text: text.to_owned(),
        timestamp,
    })
}

/// Maximum raw bytes read from one BlueBubbles poll response.
pub const BLUEBUBBLES_MAX_INBOUND_BODY_BYTES: usize = 512 * 1024;

/// Maximum number of records accepted from one BlueBubbles poll response.
pub const BLUEBUBBLES_MAX_INBOUND_MESSAGES: usize = 64;

/// Initial record limit requested from one BlueBubbles poll.
const BLUEBUBBLES_QUERY_LIMIT: usize = 8;

/// Maximum number of offset pages fetched during one poll pass.
const BLUEBUBBLES_MAX_PAGES_PER_POLL: usize = 8;

/// Maximum number of chat GUIDs in a native BlueBubbles allowlist.
pub const BLUEBUBBLES_MAX_ALLOWED_CHATS: usize = 128;

/// Maximum number of handles in a native BlueBubbles allowlist.
pub const BLUEBUBBLES_MAX_ALLOWED_HANDLES: usize = 256;

/// Maximum number of retained message ids used for replay suppression.
pub const BLUEBUBBLES_MAX_SEEN_EVENTS: usize = 1_024;

/// Maximum inbound BlueBubbles text length in bytes.
pub const BLUEBUBBLES_MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Maximum native BlueBubbles poll interval.
const BLUEBUBBLES_MAX_POLL_INTERVAL: Duration = Duration::from_secs(300);

/// Configuration for [`BlueBubblesNativeLoop`].
///
/// Only listed chat GUIDs and sender handles are admitted. The optional own
/// handle is ignored so self-echoed events can never start a reply loop.
#[derive(Debug, Clone)]
pub struct BlueBubblesNativeConfig {
    chat_allowlist: Vec<String>,
    handle_allowlist: Vec<String>,
    own_handle: Option<String>,
    poll_interval: Duration,
}

impl BlueBubblesNativeConfig {
    /// Build a fail-closed native poll configuration.
    ///
    /// # Errors
    /// Returns a validation error for an empty or oversized chat allowlist or
    /// a malformed chat GUID or sender handle.
    pub fn new(chat_allowlist: Vec<String>, handle_allowlist: Vec<String>) -> HermesResult<Self> {
        if chat_allowlist.is_empty() {
            return Err(HermesError::Validation(
                "bluebubbles native loop requires at least one chat GUID".to_owned(),
            ));
        }
        if chat_allowlist.len() > BLUEBUBBLES_MAX_ALLOWED_CHATS {
            return Err(HermesError::Validation(format!(
                "bluebubbles chat allowlist accepts at most {BLUEBUBBLES_MAX_ALLOWED_CHATS} ids"
            )));
        }
        let mut validated_chats = Vec::with_capacity(chat_allowlist.len());
        for raw in chat_allowlist {
            let valid = validate_bluebubbles_chat_guid(&raw)?.to_owned();
            if !validated_chats.contains(&valid) {
                validated_chats.push(valid);
            }
        }
        if handle_allowlist.len() > BLUEBUBBLES_MAX_ALLOWED_HANDLES {
            return Err(HermesError::Validation(format!(
                "bluebubbles handle allowlist accepts at most \
                 {BLUEBUBBLES_MAX_ALLOWED_HANDLES} handles"
            )));
        }
        let mut validated_handles = Vec::with_capacity(handle_allowlist.len());
        for raw in handle_allowlist {
            let trimmed = raw.trim();
            validate_identity_field("bluebubbles sender", trimmed, MAX_SENDER_CHARS)?;
            let normalized = trimmed.to_ascii_lowercase();
            if !validated_handles.contains(&normalized) {
                validated_handles.push(normalized);
            }
        }
        Ok(Self {
            chat_allowlist: validated_chats,
            handle_allowlist: validated_handles,
            own_handle: None,
            poll_interval: Duration::from_secs(1),
        })
    }

    /// Set the own sender handle ignored for echo suppression.
    ///
    /// # Errors
    /// Returns a validation error for an empty or control-bearing handle.
    pub fn with_own_handle(mut self, handle: impl AsRef<str>) -> HermesResult<Self> {
        let trimmed = handle.as_ref().trim();
        validate_identity_field("bluebubbles own handle", trimmed, MAX_SENDER_CHARS)?;
        self.own_handle = Some(trimmed.to_ascii_lowercase());
        Ok(self)
    }

    /// Set the delay between completed poll passes.
    ///
    /// # Errors
    /// Returns a validation error for a zero or excessively large interval.
    pub fn with_poll_interval(mut self, interval: Duration) -> HermesResult<Self> {
        if interval.is_zero() {
            return Err(HermesError::Validation(
                "bluebubbles poll interval must be greater than zero".to_owned(),
            ));
        }
        if interval > BLUEBUBBLES_MAX_POLL_INTERVAL {
            return Err(HermesError::Validation(format!(
                "bluebubbles poll interval must be at most {} seconds",
                BLUEBUBBLES_MAX_POLL_INTERVAL.as_secs()
            )));
        }
        self.poll_interval = interval;
        Ok(self)
    }

    /// Allowed chat GUIDs.
    pub fn chat_allowlist(&self) -> &[String] {
        &self.chat_allowlist
    }

    /// Allowed normalized sender handles.
    pub fn handle_allowlist(&self) -> &[String] {
        &self.handle_allowlist
    }

    /// Optional own normalized handle ignored for echo suppression.
    pub fn own_handle(&self) -> Option<&str> {
        self.own_handle.as_deref()
    }

    /// Delay between completed poll passes.
    pub fn poll_interval(&self) -> Duration {
        self.poll_interval
    }
}

/// One BlueBubbles message admitted for dispatch.
struct BlueBubblesPollEvent {
    message: InboundMessage,
    event_id: String,
    cursor: i64,
}

/// One validated poll result.
struct BlueBubblesPollBatch {
    events: Vec<BlueBubblesPollEvent>,
    max_cursor: i64,
    record_count: usize,
    trailing_cursor_count: usize,
    next_offset: Option<usize>,
}

#[derive(Clone, Copy)]
struct BlueBubblesPollPosition {
    visible_cursor: i64,
    query_cursor: i64,
    offset: usize,
}

/// BlueBubbles REST poll loop with bounded intake, strict admission, replay
/// suppression, caller-persistable in-memory cursor state, and interruptible
/// dispatch.
#[derive(Clone)]
pub struct BlueBubblesNativeLoop {
    adapter: BlueBubblesAdapter,
    config: BlueBubblesNativeConfig,
    cursor: std::sync::Arc<RwLock<Option<i64>>>,
    seen: std::sync::Arc<Mutex<VecDeque<String>>>,
    pagination: std::sync::Arc<Mutex<Option<BlueBubblesPollPosition>>>,
}

impl BlueBubblesNativeLoop {
    /// Construct a native poll loop from a validated adapter and config.
    pub fn new(adapter: BlueBubblesAdapter, config: BlueBubblesNativeConfig) -> Self {
        Self {
            adapter,
            config,
            cursor: std::sync::Arc::new(RwLock::new(None)),
            seen: std::sync::Arc::new(Mutex::new(VecDeque::new())),
            pagination: std::sync::Arc::new(Mutex::new(None)),
        }
    }

    /// Current in-memory poll cursor in Unix milliseconds.
    ///
    /// A zero return may mean either an explicit replay cursor or an
    /// uninitialized cold start; callers can persist and restore this value
    /// with [`Self::set_cursor`].
    pub fn cursor(&self) -> i64 {
        let guard = match self.cursor.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.unwrap_or(0)
    }

    /// Replace the poll cursor after restoring caller-managed state.
    ///
    /// # Errors
    /// Returns a validation error for a negative cursor.
    pub fn set_cursor(&self, cursor_millis: i64) -> HermesResult<()> {
        if cursor_millis < 0 {
            return Err(HermesError::Validation(
                "bluebubbles poll cursor must not be negative".to_owned(),
            ));
        }
        let mut pagination = match self.pagination.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *pagination = None;
        drop(pagination);
        self.store_cursor(cursor_millis);
        Ok(())
    }

    /// Run the poll/dispatch/reply loop until shutdown is signalled.
    ///
    /// Cursors advance only from records with bounded timestamps and only
    /// after every admitted event has completed.
    /// Handler and outbound-send futures are cancelled promptly on shutdown.
    /// A loop with no restored cursor starts at local wall-clock time, while
    /// an explicit `set_cursor(0)` still enables replay.
    ///
    /// # Errors
    /// Returns validation, security, protocol, timeout, or provider errors.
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
        self.initialize_cursor();
        let allow_private = self.adapter.config().allows_private_targets();
        let base = normalize_server_url(self.adapter.config().server_url(), allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            self.adapter.config().server_password.as_str(),
            MAX_SECRET_CHARS,
        )?;
        let (resolved, addrs) = resolve_and_validate(&base, allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        loop {
            if *shutdown.borrow() {
                return Ok(());
            }
            let mut batch = tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        return Ok(());
                    }
                    continue;
                }
                batch = self.fetch_messages(&client, &base, self.cursor()) => batch?,
            };
            batch.events.sort_by_key(|event| event.cursor);
            for event in batch.events {
                if self.seen_contains(&event.event_id) {
                    continue;
                }
                let message = event.message;
                let handling = handler(message.clone());
                tokio::pin!(handling);
                let reply = loop {
                    tokio::select! {
                        changed = shutdown.changed() => {
                            if changed.is_err() || *shutdown.borrow() {
                                return Ok(());
                            }
                        }
                        reply = &mut handling => break reply?,
                    }
                };
                self.mark_seen(&event.event_id);
                if event.cursor > self.cursor() {
                    self.store_cursor(event.cursor);
                }
                if let Some(reply) = reply
                    && !reply.trim().is_empty()
                {
                    let sending = self.adapter.send_text(&message.channel_id, &reply);
                    tokio::pin!(sending);
                    loop {
                        tokio::select! {
                            changed = shutdown.changed() => {
                                if changed.is_err() || *shutdown.borrow() {
                                    return Ok(());
                                }
                            }
                            sent = &mut sending => {
                                sent?;
                                break;
                            }
                        }
                    }
                }
            }
            if batch.max_cursor > self.cursor() {
                self.store_cursor(batch.max_cursor);
            }
            self.complete_pagination(self.cursor(), batch.next_offset);
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        return Ok(());
                    }
                }
                () = tokio::time::sleep(self.config.poll_interval()) => {}
            }
        }
    }

    /// Fetch and normalize one bounded sequence of message-index responses.
    async fn fetch_messages(
        &self,
        client: &reqwest::Client,
        base: &str,
        after: i64,
    ) -> HermesResult<BlueBubblesPollBatch> {
        let position = self.prepare_pagination(after);
        let after = position.query_cursor;
        let mut batch = BlueBubblesPollBatch {
            events: Vec::new(),
            max_cursor: 0,
            record_count: 0,
            trailing_cursor_count: 0,
            next_offset: None,
        };
        let mut limit = BLUEBUBBLES_QUERY_LIMIT;
        let mut offset = position.offset;
        let mut pages = 0_usize;
        loop {
            let result = self
                .fetch_messages_page(client, base, after, limit, offset, false)
                .await;
            let mut page = match result {
                Err(error) if bluebubbles_body_capacity_error(&error) && limit > 1 => {
                    limit = (limit / 2).max(1);
                    tracing::warn!(
                        "bluebubbles poll response exceeded its intake cap; retrying with a smaller query limit"
                    );
                    continue;
                }
                Err(error) if bluebubbles_body_capacity_error(&error) => {
                    tracing::warn!(
                        "bluebubbles poll response exceeded its intake cap at the minimum query limit; retrying without message associations"
                    );
                    match self
                        .fetch_messages_page(client, base, after, limit, offset, true)
                        .await
                    {
                        Ok(page) => page,
                        Err(error) if bluebubbles_body_capacity_error(&error) => {
                            tracing::warn!(
                                "bluebubbles metadata-only poll response still exceeded its intake cap; skipping the record by offset"
                            );
                            BlueBubblesPollBatch {
                                events: Vec::new(),
                                max_cursor: after,
                                record_count: 1,
                                trailing_cursor_count: 1,
                                next_offset: None,
                            }
                        }
                        Err(error) => return Err(error),
                    }
                }
                Err(error) => return Err(error),
                Ok(page) => page,
            };
            let full_timestamp_burst = page.record_count == limit
                && (page.trailing_cursor_count >= 2
                    || (limit == 1 && page.trailing_cursor_count == 1));
            batch.events.append(&mut page.events);
            batch.max_cursor = batch.max_cursor.max(page.max_cursor);
            batch.record_count = page.record_count;
            batch.trailing_cursor_count = page.trailing_cursor_count;
            pages = pages.saturating_add(1);
            if !full_timestamp_burst || pages >= BLUEBUBBLES_MAX_PAGES_PER_POLL {
                if full_timestamp_burst {
                    batch.next_offset = Some(offset.saturating_add(page.record_count));
                }
                return Ok(batch);
            }
            offset = offset.saturating_add(page.record_count);
        }
    }

    /// Fetch and normalize one BlueBubbles response at a fixed query limit and offset.
    async fn fetch_messages_page(
        &self,
        client: &reqwest::Client,
        base: &str,
        after: i64,
        limit: usize,
        offset: usize,
        metadata_only: bool,
    ) -> HermesResult<BlueBubblesPollBatch> {
        let endpoint =
            build_message_query_url(base, self.adapter.config().server_password.as_str())?;
        let with: Vec<&str> = if metadata_only {
            Vec::new()
        } else {
            vec!["chat", "handle"]
        };
        let query = serde_json::json!({
            "limit": limit,
            "offset": offset,
            "sort": "ASC",
            "after": after,
            "with": with
        });
        let response = client
            .post(endpoint)
            .json(&query)
            .send()
            .await
            .map_err(|error| bluebubbles_transport_error(error, &self.adapter))?;
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(HermesError::Security(
                "bluebubbles poll rejected the configured server password".to_owned(),
            ));
        }
        if !status.is_success() {
            return Err(HermesError::Provider(format!(
                "bluebubbles poll returned HTTP {status}"
            )));
        }
        let body = read_poll_body(response, self.adapter.config().server_password.as_str()).await?;
        let payload = serde_json::from_slice::<Value>(&body).map_err(|_| {
            HermesError::Protocol("bluebubbles poll returned invalid JSON".to_owned())
        })?;
        parse_poll_payload(&payload, &self.config, OffsetDateTime::now_utc(), after)
    }

    /// Establish a cold-start watermark without overriding an explicit zero.
    fn initialize_cursor(&self) {
        let mut guard = match self.cursor.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_none() {
            *guard = Some(bluebubbles_now_millis(OffsetDateTime::now_utc()));
        }
    }

    /// Store the in-memory cursor for caller-managed persistence.
    fn store_cursor(&self, cursor: i64) {
        let mut guard = match self.cursor.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(cursor);
        drop(guard);
        let mut pagination = match self.pagination.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(position) = pagination.as_mut() {
            position.visible_cursor = cursor;
        }
    }

    fn prepare_pagination(&self, visible_cursor: i64) -> BlueBubblesPollPosition {
        let mut guard = match self.pagination.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(position) = *guard
            && position.visible_cursor == visible_cursor
        {
            return position;
        }
        let position = BlueBubblesPollPosition {
            visible_cursor,
            query_cursor: visible_cursor,
            offset: 0,
        };
        *guard = Some(position);
        position
    }

    fn complete_pagination(&self, visible_cursor: i64, next_offset: Option<usize>) {
        let mut guard = match self.pagination.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        match next_offset {
            Some(offset) => {
                if let Some(position) = guard.as_mut() {
                    position.visible_cursor = visible_cursor;
                    position.offset = offset;
                }
            }
            None => *guard = None,
        }
    }

    fn seen_contains(&self, event_id: &str) -> bool {
        let guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().any(|seen| seen.as_str() == event_id)
    }

    fn mark_seen(&self, event_id: &str) {
        let mut guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push_back(event_id.to_owned());
        while guard.len() > BLUEBUBBLES_MAX_SEEN_EVENTS {
            guard.pop_front();
        }
    }
}

impl fmt::Debug for BlueBubblesNativeLoop {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlueBubblesNativeLoop")
            .field("adapter", &self.adapter)
            .field("config", &self.config)
            .field("cursor", &self.cursor())
            .finish_non_exhaustive()
    }
}

fn build_message_query_url(server_url: &str, server_password: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(server_url) else {
        return Err(HermesError::Validation(
            "bluebubbles server URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "bluebubbles server URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["api", "v1", "message", "query"]);
    drop(segments);
    {
        let mut query = url.query_pairs_mut();
        if !server_password.is_empty() {
            query.append_pair("password", server_password);
        }
    }
    Ok(url)
}

/// Whether a BlueBubbles poll failed only because its body exceeded the cap.
fn bluebubbles_body_capacity_error(error: &HermesError) -> bool {
    matches!(
        error,
        HermesError::Validation(message)
            if message.starts_with("bluebubbles poll response exceeds ")
                && message.ends_with(" bytes")
    )
}

async fn read_poll_body(
    mut response: reqwest::Response,
    server_password: &str,
) -> HermesResult<Vec<u8>> {
    let max_bytes = BLUEBUBBLES_MAX_INBOUND_BODY_BYTES;
    if let Some(length) = response.content_length() {
        let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if length > limit {
            return Err(HermesError::Validation(format!(
                "bluebubbles poll response exceeds {max_bytes} bytes"
            )));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "bluebubbles poll read failure: {}",
            scrub_bluebubbles_error(&error.without_url().to_string(), server_password)
        ))
    })? {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(HermesError::Validation(format!(
                "bluebubbles poll response exceeds {max_bytes} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

fn parse_poll_payload(
    payload: &Value,
    config: &BlueBubblesNativeConfig,
    now: OffsetDateTime,
    after: i64,
) -> HermesResult<BlueBubblesPollBatch> {
    let records = if let Some(items) = payload.get("data") {
        let Some(items) = items.as_array() else {
            return Err(HermesError::Protocol(
                "bluebubbles poll data must be an array".to_owned(),
            ));
        };
        items
    } else if let Some(items) = payload.get("messages") {
        let Some(items) = items.as_array() else {
            return Err(HermesError::Protocol(
                "bluebubbles poll messages must be an array".to_owned(),
            ));
        };
        items
    } else if let Some(items) = payload.as_array() {
        items
    } else {
        return Err(HermesError::Protocol(
            "bluebubbles poll payload must contain a data array".to_owned(),
        ));
    };
    if records.len() > BLUEBUBBLES_MAX_INBOUND_MESSAGES {
        return Err(HermesError::Validation(format!(
            "bluebubbles poll response exceeds {BLUEBUBBLES_MAX_INBOUND_MESSAGES} messages"
        )));
    }
    let mut events = Vec::new();
    let mut max_cursor = 0_i64;
    let mut trailing_cursor = None;
    let mut trailing_cursor_count = 0_usize;
    for record in records {
        let Some(cursor) = bluebubbles_cursor_millis(record, now) else {
            trailing_cursor = None;
            trailing_cursor_count = 0;
            continue;
        };
        if trailing_cursor == Some(cursor) {
            trailing_cursor_count = trailing_cursor_count.saturating_add(1);
        } else {
            trailing_cursor = Some(cursor);
            trailing_cursor_count = 1;
        }
        if cursor < after {
            continue;
        }
        max_cursor = max_cursor.max(cursor);
        if !bluebubbles_poll_record_is_structurally_valid(record)
            || bluebubbles_has_attachments(record)
        {
            continue;
        }
        let Some(event) = parse_gateway_message(record) else {
            continue;
        };
        let Some(event_id) = event.event_id.clone() else {
            continue;
        };
        let Some(sender_id) = event.sender_id.clone() else {
            continue;
        };
        let Some(channel_id) = event.channel_id.clone() else {
            continue;
        };
        if !config
            .chat_allowlist()
            .iter()
            .any(|allowed| allowed == &channel_id)
        {
            continue;
        }
        let normalized_sender = sender_id.to_ascii_lowercase();
        if config
            .own_handle()
            .is_some_and(|own| own == normalized_sender.as_str())
        {
            continue;
        }
        if !config
            .handle_allowlist()
            .iter()
            .any(|allowed| allowed == &normalized_sender)
        {
            continue;
        }
        let Some(message) = event.into_inbound_message(BLUEBUBBLES_PLATFORM) else {
            continue;
        };
        if message.text.len() > BLUEBUBBLES_MAX_INBOUND_TEXT_BYTES {
            continue;
        }
        events.push(BlueBubblesPollEvent {
            message,
            event_id,
            cursor,
        });
    }
    Ok(BlueBubblesPollBatch {
        events,
        max_cursor,
        record_count: records.len(),
        trailing_cursor_count,
        next_offset: None,
    })
}

/// Validate enough of a poll record to consider it for dispatch.
fn bluebubbles_poll_record_is_structurally_valid(record: &Value) -> bool {
    if !record.is_object() {
        return false;
    }
    for key in ["isFromMe", "fromMe", "is_from_me"] {
        if record.get(key).is_some_and(|value| !value.is_boolean()) {
            return false;
        }
    }
    if record
        .get("associatedMessageType")
        .is_some_and(|value| value.as_i64().is_none())
    {
        return false;
    }
    if record
        .get("attachments")
        .is_some_and(|value| !value.is_null() && !value.is_array())
    {
        return false;
    }
    let event_type = record
        .get("type")
        .or_else(|| record.get("event"))
        .and_then(Value::as_str);
    if event_type.is_some_and(|kind| !matches!(kind, "new-message" | "message" | "updated-message"))
    {
        return false;
    }
    let chat = record
        .get("chats")
        .and_then(Value::as_array)
        .and_then(|chats| chats.first())
        .and_then(|value| value.get("guid").or_else(|| value.get("chatGuid")))
        .or_else(|| record.get("chatGuid").or_else(|| record.get("chat_guid")));
    let Some(chat_guid) = chat
        .and_then(Value::as_str)
        .and_then(|raw| validate_bluebubbles_chat_guid(raw).ok())
    else {
        return false;
    };
    if crate::webhook::scoped_event_id(chat_guid, record.get("guid")).is_none() {
        return false;
    }
    let self_authored = ["isFromMe", "fromMe", "is_from_me"]
        .iter()
        .find_map(|key| record.get(*key).and_then(Value::as_bool))
        == Some(true);
    if self_authored {
        return true;
    }
    let sender = record
        .pointer("/handle/address")
        .or_else(|| record.get("sender"))
        .or_else(|| record.get("from"))
        .or_else(|| record.get("address"))
        .or_else(|| record.get("chatIdentifier"))
        .or_else(|| record.get("identifier"))
        .and_then(Value::as_str)
        .map(str::trim);
    let Some(sender) = sender.filter(|value| !value.is_empty()) else {
        return false;
    };
    validate_identity_field("bluebubbles sender", sender, MAX_SENDER_CHARS).is_ok()
}

fn bluebubbles_has_attachments(record: &Value) -> bool {
    record.get("attachments").is_some_and(|value| match value {
        Value::Array(items) => !items.is_empty(),
        Value::Null => false,
        _ => true,
    })
}

fn bluebubbles_now_millis(now: OffsetDateTime) -> i64 {
    i64::try_from(now.unix_timestamp_nanos() / 1_000_000)
        .unwrap_or(i64::MAX)
        .max(0)
}

fn bluebubbles_cursor_millis(record: &Value, now: OffsetDateTime) -> Option<i64> {
    let raw = record.get("dateCreated").or_else(|| record.get("date"))?;
    let millis = match raw {
        Value::Number(number) => number.as_i64().filter(|value| *value >= 0),
        Value::String(text) => text
            .parse::<i64>()
            .ok()
            .filter(|value| *value >= 0)
            .or_else(|| {
                let parsed = OffsetDateTime::parse(text, &Rfc3339).ok()?;
                let millis = parsed.unix_timestamp_nanos().checked_div(1_000_000)?;
                i64::try_from(millis).ok().filter(|value| *value >= 0)
            }),
        _ => None,
    }?;
    record_timestamp_within_future_skew(millis, now).then_some(millis)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::body::Body;
    use axum::http::{StatusCode, Uri};
    use axum::response::{IntoResponse, Response};
    use axum::routing::post;
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without a production-shaped literal.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> BlueBubblesAdapter {
        let config =
            BlueBubblesConfig::new("https://bluebubbles.example.org", test_secret("password"))
                .unwrap();
        BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter wired to a local mock.
    fn loopback_adapter(server: &MockServer) -> BlueBubblesAdapter {
        let config = BlueBubblesConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("password"),
            true,
        )
        .unwrap();
        BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Spawn a mock returning a fixed error body.
    async fn spawn_error_mock(status: StatusCode, body: &'static str) -> SocketAddr {
        let app = Router::new().route(
            "/{*path}",
            post(move |_uri: Uri| async move { (status, body) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        address
    }

    #[test]
    fn chat_guid_validation_accepts_and_rejects() {
        assert_eq!(
            validate_bluebubbles_chat_guid("iMessage;-;+15551234567").unwrap(),
            "iMessage;-;+15551234567"
        );
        assert_eq!(
            validate_bluebubbles_chat_guid("SMS;+;chat123456789").unwrap(),
            "SMS;+;chat123456789"
        );
        let email_chat_id = format!("iMessage;-;{}", ["person", "example.org"].join("@"));
        assert_eq!(
            validate_bluebubbles_chat_id(&email_chat_id).unwrap(),
            email_chat_id
        );
        for bad in [
            "",
            "iMessage",
            "iMessage;-",
            "iMessage;-;",
            "iMessage;-;+1555/1234",
            "iMessage;-;../escape",
            "iMessage;-;a..b",
            "iMessage;-;a b",
            "iMessage;-;a?b",
            "iMessage;-;a#b",
            "iMessage;-;a\nb",
            "iMessage;x;+15551234567",
            "iMessage;-;+15551234567;extra",
            "/;-;+15551234567",
            "iMessage;-;é",
        ] {
            assert!(
                validate_bluebubbles_chat_guid(bad).is_err(),
                "GUID accepted: {bad:?}"
            );
        }
        let oversized = format!("iMessage;-;{}", "a".repeat(MAX_IDENTIFIER_BYTES + 1));
        assert!(validate_bluebubbles_chat_guid(&oversized).is_err());
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!(
            "https://{}",
            ["user:secret", "bluebubbles.example.org"].join("@")
        );
        for bad in [
            "",
            "   ",
            "http://bluebubbles.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://bluebubbles.example.org",
            userinfo_url.as_str(),
            "https://bluebubbles.example.org?password=1",
            "https://bluebubbles.example.org#fragment",
        ] {
            assert!(
                BlueBubblesConfig::new_with_private_access(bad, test_secret("password"), false)
                    .is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = BlueBubblesConfig::new_with_private_access(
            "https://bluebubbles.example.org/\u{1}path",
            test_secret("password"),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("bluebubbles.example.org"), "{error}");

        let config = BlueBubblesConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_secret("password"),
            true,
        )
        .unwrap();
        assert_eq!(config.server_url(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = BlueBubblesAdapter::new(config.clone(), test_secret("pairing")).unwrap();
        assert!(
            BlueBubblesAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
    }

    #[test]
    fn debug_output_and_derived_secret_redact_password() {
        let password = test_secret("password");
        let config = BlueBubblesConfig::new("https://bluebubbles.example.org", &password).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(config.has_password());
        assert!(config.has_webhook_secret());

        let derived = derive_webhook_secret(&password).unwrap();
        assert_eq!(derived.len(), 64);
        assert!(!derived.contains(&password));
        let explicit = test_secret("webhook");
        let config = config.with_webhook_secret(&explicit).unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(!rendered.contains(&explicit), "{rendered}");
        assert!(BlueBubblesConfig::new("https://bluebubbles.example.org", "").is_err());
        assert!(
            BlueBubblesConfig::new("https://bluebubbles.example.org", "bad\npassword").is_err()
        );
    }

    #[test]
    fn webhook_secret_comparison_is_constant_time_and_fail_closed() {
        let secret = test_secret("webhook");
        let config =
            BlueBubblesConfig::new("https://bluebubbles.example.org", test_secret("password"))
                .unwrap()
                .with_webhook_secret(&secret)
                .unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();
        assert!(adapter.verify_webhook_secret(&secret));
        assert!(adapter.verify_webhook_secret(&format!("  {secret}  ")));
        assert!(!adapter.verify_webhook_secret(&test_secret("different")));
        assert!(!adapter.verify_webhook_secret(""));
        assert!(!adapter.verify_webhook_secret(&secret[1..]));
    }

    #[test]
    fn inbound_parser_extracts_new_message_payload_shapes() {
        let adapter = default_adapter();
        let sender_email = ["person", "example.org"].join("@");
        let flat = serde_json::json!({
            "type": "new-message",
            "chatGuid": "iMessage;-;+15557654321",
            "text": "flat hello",
            "handle": { "address": "+15557654321" },
            "dateCreated": 1_700_000_000_123_i64
        });
        let nested = serde_json::json!({
            "type": "new-message",
            "data": {
                "guid": "message-1",
                "message": "nested hello",
                "handle": { "address": sender_email.as_str() },
                "chats": [{ "guid": "iMessage;+;chat987654321" }],
                "dateCreated": "2024-01-01T00:00:00Z"
            }
        });
        let self_sent = serde_json::json!({
            "type": "new-message",
            "chatGuid": "iMessage;-;+15557654321",
            "text": "self",
            "isFromMe": true,
            "handle": { "address": "+15557654321" }
        });
        let reaction = serde_json::json!({
            "type": "updated-message",
            "chatGuid": "iMessage;-;+15557654321",
            "text": "reaction"
        });
        let attachment_only = serde_json::json!({
            "type": "new-message",
            "data": {
                "chatGuid": "iMessage;-;+15557654321",
                "handle": { "address": "+15557654321" },
                "attachments": [{ "guid": "attachment-1" }]
            }
        });
        let malformed = serde_json::json!({
            "type": "new-message",
            "data": {
                "chatGuid": "iMessage;-;../escape",
                "text": "bad",
                "handle": { "address": "+15557654321" }
            }
        });
        let lifecycle = serde_json::json!({ "type": "typing-indicator", "data": {} });

        let flat_messages = adapter.parse_webhook_events(&flat).unwrap();
        assert_eq!(flat_messages.len(), 1);
        assert_eq!(flat_messages[0].platform, BLUEBUBBLES_PLATFORM);
        assert_eq!(flat_messages[0].channel_id, "iMessage;-;+15557654321");
        assert_eq!(flat_messages[0].sender_id, "+15557654321");
        assert_eq!(flat_messages[0].text, "flat hello");
        assert_eq!(flat_messages[0].timestamp.unix_timestamp(), 1_700_000_000);

        let nested_messages = adapter.parse_webhook_messages(&nested).unwrap();
        assert_eq!(nested_messages.len(), 1);
        assert_eq!(nested_messages[0].channel_id, "iMessage;+;chat987654321");
        assert_eq!(nested_messages[0].sender_id, sender_email);
        assert_eq!(nested_messages[0].text, "nested hello");
        assert_eq!(nested_messages[0].timestamp.unix_timestamp(), 1_704_067_200);

        for payload in [
            &self_sent,
            &reaction,
            &attachment_only,
            &malformed,
            &lifecycle,
        ] {
            assert_eq!(
                adapter.parse_inbound_messages(payload).unwrap().len(),
                0,
                "payload accepted: {payload}"
            );
        }
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(
            BLUEBUBBLES_PLATFORM,
            "iMessage;-;+15557654321",
            "+15557654321",
            "hello",
        );
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("+15557654321"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("+15557654321", &code).unwrap();
        assert!(adapter.is_authorized("+15557654321"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("+15557654322", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_guids_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        for guid in [
            "",
            "iMessage",
            "iMessage;-;",
            "iMessage;-;../escape",
            "iMessage;-;a b",
            "iMessage;-;a\nb",
        ] {
            assert!(
                adapter.send_text(guid, "hello").await.is_err(),
                "GUID accepted: {guid:?}"
            );
        }

        let mut text_and_media = OutboundMessage::new(
            BLUEBUBBLES_PLATFORM,
            "iMessage;-;+15557654321",
            "summary text",
        );
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only =
            OutboundMessage::new(BLUEBUBBLES_PLATFORM, "iMessage;-;+15557654321", "");
        media_only.media.push("/tmp/secret-chart.png".to_owned());
        for message in [text_and_media, media_only] {
            let error = adapter.send(message).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("does not support outbound media attachments"),
                "{error}"
            );
        }
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_text_with_deterministic_temp_guids() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(9_000);
        let guid = "iMessage;-;+15557654321";

        adapter
            .send(OutboundMessage::new(BLUEBUBBLES_PLATFORM, guid, &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        let mut temporary_guids = Vec::new();
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/api/v1/message/text");
            assert_eq!(call.authorization, None);
            assert_eq!(call.body["chatGuid"], guid);
            let temp = call.body["tempGuid"].as_str().unwrap();
            assert!(temp.starts_with("temp-"), "{temp}");
            temporary_guids.push(temp.to_owned());
        }
        assert_ne!(temporary_guids[0], temporary_guids[1]);
        assert_eq!(
            calls[0].body["message"].as_str().unwrap().chars().count(),
            BLUEBUBBLES_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);

        adapter.send_text(guid, "same body").await.unwrap();
        adapter.send_text(guid, "same body").await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 5);
        assert_eq!(calls[3].body["tempGuid"], calls[4].body["tempGuid"]);
        let expected_temp = deterministic_temp_guid(guid, 0, "same body");
        assert_eq!(
            calls[3].body["tempGuid"].as_str(),
            Some(expected_temp.as_str())
        );
    }

    #[tokio::test]
    async fn send_preserves_underscore_bearing_signed_link_targets() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let guid = "iMessage;-;+15557654321";
        let target = "https://example.test/_next_/x?token=abc_def";
        let text = format!("[report]({target})");

        adapter.send_text(guid, &text).await.unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        let body = calls[0].body["message"].as_str().expect("message field");
        assert!(
            body.contains(target),
            "the BlueBubbles body must keep the signed URL verbatim: {body}"
        );
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() {
        let password = format!("{} p@ss&value", test_secret("password"));
        let encoded: String = url::form_urlencoded::byte_serialize(password.as_bytes()).collect();
        assert_ne!(password, encoded);
        let form_encoded = encoded.replace("%20", "+");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {password}, {encoded}, {form_encoded}, and password={encoded} password={form_encoded} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = BlueBubblesConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            &password,
            true,
        )
        .unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_text("iMessage;-;+15557654321", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(!rendered.contains(&encoded), "{rendered}");
        assert!(!rendered.contains(&form_encoded), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn message_url_contains_only_the_documented_query_credential() {
        let password = format!("{} p@ss&value", test_secret("password"));
        let url =
            build_text_message_url("https://bluebubbles.example.org/proxy/", &password).unwrap();
        assert_eq!(url.path(), "/proxy/api/v1/message/text");
        assert_eq!(
            url.query_pairs()
                .find(|(key, _)| key == "password")
                .map(|(_, value)| value.into_owned()),
            Some(password)
        );
        assert_eq!(
            url.query_pairs()
                .filter(|(key, _)| key == "password")
                .count(),
            1
        );
    }

    #[test]
    fn message_query_url_uses_the_documented_post_endpoint() {
        let password = test_secret("password");
        let url =
            build_message_query_url("https://bluebubbles.example.org/proxy/", &password).unwrap();
        assert_eq!(url.path(), "/proxy/api/v1/message/query");
        assert_eq!(
            url.query_pairs()
                .find(|(key, _)| key == "password")
                .map(|(_, value)| value.into_owned()),
            Some(password)
        );
        assert_eq!(url.query_pairs().count(), 1);
    }

    #[test]
    fn skipped_valid_poll_records_advance_to_the_latest_timestamp() {
        let config = BlueBubblesNativeConfig::new(
            vec!["iMessage;-;+15557654321".to_owned()],
            vec!["+15557654321".to_owned()],
        )
        .unwrap();
        let now = OffsetDateTime::now_utc();
        let now_millis = now.unix_timestamp().saturating_mul(1_000);
        let payload = serde_json::json!({
            "data": [
                {
                    "guid": "empty",
                    "text": " ",
                    "handle": { "address": "+15557654321" },
                    "chats": [{ "guid": "iMessage;-;+15557654321" }],
                    "dateCreated": now_millis.saturating_sub(2)
                },
                {
                    "guid": "denied",
                    "text": "denied",
                    "handle": { "address": "+15550000000" },
                    "chats": [{ "guid": "iMessage;-;+15557654321" }],
                    "dateCreated": now_millis.saturating_sub(1)
                },
                {
                    "guid": "self",
                    "text": "self",
                    "isFromMe": true,
                    "chats": [{ "guid": "iMessage;-;+15557654321" }],
                    "dateCreated": now_millis.saturating_add(1)
                }
            ]
        });
        let parsed = parse_poll_payload(&payload, &config, now, 0).unwrap();
        assert_eq!(parsed.events.len(), 0);
        assert_eq!(parsed.max_cursor, now_millis.saturating_add(1));
    }

    #[test]
    fn self_authored_poll_page_without_handles_advances_cursor() {
        let config = BlueBubblesNativeConfig::new(
            vec!["iMessage;+;group123".to_owned()],
            vec!["+15557654321".to_owned()],
        )
        .unwrap();
        let now = OffsetDateTime::now_utc();
        let now_millis = now.unix_timestamp().saturating_mul(1_000);
        let payload = serde_json::json!({
            "data": [
                {
                    "guid": "self-1",
                    "text": "first reply",
                    "isFromMe": true,
                    "chats": [{ "guid": "iMessage;+;group123" }],
                    "dateCreated": now_millis.saturating_sub(2)
                },
                {
                    "guid": "self-2",
                    "text": "second reply",
                    "isFromMe": true,
                    "chats": [{ "guid": "iMessage;+;group123" }],
                    "dateCreated": now_millis.saturating_sub(1)
                }
            ]
        });
        let parsed = parse_poll_payload(&payload, &config, now, 0).unwrap();
        assert_eq!(parsed.events.len(), 0);
        assert_eq!(parsed.max_cursor, now_millis.saturating_sub(1));
    }

    #[test]
    fn cold_start_watermark_preserves_an_explicit_replay_cursor() {
        let build = || {
            let config = BlueBubblesNativeConfig::new(
                vec!["iMessage;-;+15557654321".to_owned()],
                vec!["+15557654321".to_owned()],
            )
            .unwrap();
            BlueBubblesNativeLoop::new(default_adapter(), config)
        };
        let cold = build();
        let before = OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_mul(1_000);
        cold.initialize_cursor();
        assert!(cold.cursor() >= before);

        let replay = build();
        replay.set_cursor(0).unwrap();
        replay.initialize_cursor();
        assert_eq!(replay.cursor(), 0);
    }

    fn native_config() -> BlueBubblesNativeConfig {
        BlueBubblesNativeConfig::new(
            vec!["iMessage;-;+15557654321".to_owned()],
            vec!["+15557654321".to_owned()],
        )
        .unwrap()
    }

    fn native_loop_at(address: SocketAddr) -> BlueBubblesNativeLoop {
        let config = BlueBubblesConfig::new_with_private_access(
            format!("http://{address}"),
            test_secret("password"),
            true,
        )
        .unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();
        BlueBubblesNativeLoop::new(adapter, native_config())
    }

    fn poll_record(index: usize, timestamp: i64) -> Value {
        serde_json::json!({
            "guid": format!("message-{index}"),
            "text": format!("body-{index}"),
            "handle": { "address": "+15557654321" },
            "chats": [{ "guid": "iMessage;-;+15557654321" }],
            "dateCreated": timestamp
        })
    }

    #[test]
    fn invalid_records_from_other_chats_still_advance_the_cursor() {
        let now = OffsetDateTime::now_utc();
        let timestamp = bluebubbles_now_millis(now).saturating_sub(1_000);
        let records: Vec<Value> = (0..8)
            .map(|index| {
                let mut record = poll_record(index, timestamp);
                record["type"] = Value::String("group-rename".to_owned());
                record["chats"] = serde_json::json!([{ "guid": "iMessage;+;other" }]);
                record
            })
            .collect();
        let parsed = parse_poll_payload(
            &serde_json::json!({ "data": records }),
            &native_config(),
            now,
            0,
        )
        .unwrap();
        assert!(parsed.events.is_empty());
        assert_eq!(parsed.max_cursor, timestamp);
    }

    #[test]
    fn millisecond_precision_and_future_skew_do_not_pin_the_cursor() {
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000)
            .unwrap()
            .replace_nanosecond(123_000_000)
            .unwrap();
        let now_millis = bluebubbles_now_millis(now);
        assert_eq!(now_millis, 1_700_000_000_123);
        let timestamp = now_millis.saturating_add(2_000);
        let parsed = parse_poll_payload(
            &serde_json::json!({ "data": [poll_record(1, timestamp)] }),
            &native_config(),
            now,
            0,
        )
        .unwrap();
        assert_eq!(parsed.events.len(), 1);
        assert_eq!(parsed.max_cursor, timestamp);
    }

    #[tokio::test]
    async fn same_millisecond_burst_walks_bounded_offset_pages() {
        let timestamp = bluebubbles_now_millis(OffsetDateTime::now_utc()).saturating_sub(1_000);
        let records: Arc<Vec<Value>> =
            Arc::new((0..10).map(|index| poll_record(index, timestamp)).collect());
        let offsets = Arc::new(Mutex::new(Vec::new()));
        let peer_records = Arc::clone(&records);
        let peer_offsets = Arc::clone(&offsets);
        let app = Router::new().route(
            "/api/v1/message/query",
            post(move |Json(query): Json<Value>| {
                let records = Arc::clone(&peer_records);
                let offsets = Arc::clone(&peer_offsets);
                async move {
                    let offset = usize::try_from(query["offset"].as_u64().unwrap_or(0)).unwrap();
                    let limit = usize::try_from(query["limit"].as_u64().unwrap_or(8)).unwrap();
                    offsets.lock().unwrap().push(offset);
                    let page: Vec<Value> =
                        records.iter().skip(offset).take(limit).cloned().collect();
                    Json(serde_json::json!({ "data": page }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let native = native_loop_at(address);
        let batch = native
            .fetch_messages(
                &reqwest::Client::new(),
                &format!("http://{address}"),
                timestamp,
            )
            .await
            .unwrap();
        assert_eq!(batch.events.len(), 10);
        assert_eq!(batch.max_cursor, timestamp);
        assert_eq!(*offsets.lock().unwrap(), [0, 8]);
    }

    #[tokio::test]
    async fn oversized_single_record_uses_metadata_to_advance_the_cursor() {
        let timestamp = bluebubbles_now_millis(OffsetDateTime::now_utc());
        let queries = Arc::new(Mutex::new(Vec::new()));
        let peer_queries = Arc::clone(&queries);
        let app = Router::new().route(
            "/api/v1/message/query",
            post(move |Json(query): Json<Value>| {
                let queries = Arc::clone(&peer_queries);
                async move {
                    queries.lock().unwrap().push(query.clone());
                    let response: Response = if query["offset"].as_u64() == Some(1) {
                        Json(serde_json::json!({ "data": [] })).into_response()
                    } else if query["with"].as_array().is_some_and(Vec::is_empty) {
                        Json(serde_json::json!({ "data": [{ "dateCreated": timestamp }] }))
                            .into_response()
                    } else {
                        Body::from("x".repeat(BLUEBUBBLES_MAX_INBOUND_BODY_BYTES + 1))
                            .into_response()
                    };
                    response
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let native = native_loop_at(address);
        let batch = native
            .fetch_messages(&reqwest::Client::new(), &format!("http://{address}"), 0)
            .await
            .unwrap();
        assert_eq!(batch.max_cursor, timestamp);
        assert!(batch.events.is_empty());
        assert!(queries.lock().unwrap().iter().any(|query| {
            query["limit"] == 1
                && query["offset"] == 0
                && query["with"].as_array().is_some_and(Vec::is_empty)
        }));
    }

    #[tokio::test]
    async fn false_watch_notification_does_not_abort_the_batch() {
        let timestamp = bluebubbles_now_millis(OffsetDateTime::now_utc()).saturating_sub(1_000);
        let requests = Arc::new(AtomicUsize::new(0));
        let peer_requests = Arc::clone(&requests);
        let app = Router::new().route(
            "/api/v1/message/query",
            post(move || {
                let requests = Arc::clone(&peer_requests);
                async move {
                    let response: Response = if requests.fetch_add(1, Ordering::SeqCst) == 0 {
                        Json(serde_json::json!({
                            "data": [poll_record(1, timestamp)]
                        }))
                        .into_response()
                    } else {
                        (StatusCode::INTERNAL_SERVER_ERROR, "stop").into_response()
                    };
                    response
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let config = native_config()
            .with_poll_interval(Duration::from_millis(1))
            .unwrap();
        let adapter = native_loop_at(address).adapter;
        let native = BlueBubblesNativeLoop::new(adapter, config);
        native.set_cursor(0).unwrap();
        let handled = Arc::new(AtomicUsize::new(0));
        let handler_calls = Arc::clone(&handled);
        let (notification, shutdown) = watch::channel(false);
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            native.run(shutdown, move |_message| {
                handler_calls.fetch_add(1, Ordering::SeqCst);
                notification.send(false).unwrap();
                async { Ok(None) }
            }),
        )
        .await
        .unwrap();
        assert!(outcome.is_err());
        assert_eq!(handled.load(Ordering::SeqCst), 1);
        assert_eq!(native.cursor(), timestamp);
        assert_eq!(native.seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn error_scrubbing_removes_raw_and_encoded_password() {
        let password = format!("{} p@ss&value", test_secret("password"));
        let encoded: String = url::form_urlencoded::byte_serialize(password.as_bytes()).collect();
        assert_ne!(password, encoded);
        let form_encoded = encoded.replace("%20", "+");
        let raw = format!(
            "request failed: password={encoded} password={form_encoded} raw={password} {}",
            "x".repeat(2_000)
        );
        let preview = scrub_bluebubbles_error(&raw, &password);
        assert!(!preview.contains(&password), "{preview}");
        assert!(!preview.contains(&encoded), "{preview}");
        assert!(!preview.contains(&form_encoded), "{preview}");
        assert!(preview.chars().count() <= crate::MAX_ERROR_BODY_CHARS);
    }
}
