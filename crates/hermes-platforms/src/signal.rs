//! Signal messenger adapter backed by the signal-cli REST API.
//!
//! [`SignalAdapter`] parses signal-cli envelopes and sends text through the
//! REST bridge's `POST /v2/send` route:
//!
//! - the bridge base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS by default; loopback HTTP only with the explicit private-target
//!   test flag), then resolved and address-pinned for every send batch;
//! - the registered account, direct recipients, and group targets are
//!   validated strictly, so malformed numbers, traversal-shaped group ids,
//!   and control characters never reach a request body;
//! - an optional bearer or basic credential is held in [`zeroize::Zeroizing`] buffers
//!   and never appears in [`Debug`] output or bounded error previews;
//! - long bodies are chunked at 8000 characters, bounded to 32 chunks, and
//!   accepted senders are admitted only through a [`hermes_security::PairingGate`].

use std::fmt;

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_error_preview, scrub_url_for_debug,
    strip_error_control_sequences, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const SIGNAL_PLATFORM: &str = "signal";

/// Maximum UTF-8 characters per outbound Signal text chunk.
pub const SIGNAL_MAX_MESSAGE_CHARS: usize = 8_000;

/// Maximum Signal group identifier length in bytes.
pub const SIGNAL_MAX_GROUP_ID_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum accepted sender-identity length, in characters.
const MAX_SENDER_CHARS: usize = 256;

/// Optional authentication for a signal-cli REST bridge.
#[derive(Clone)]
enum SignalAuth {
    /// No authentication header.
    None,
    /// `Authorization: Bearer <token>`.
    Bearer(Zeroizing<String>),
    /// `Authorization: Basic <base64(username:password)>`.
    Basic {
        /// Basic-auth username.
        username: String,
        /// Basic-auth password held in a zeroizing buffer.
        password: Zeroizing<String>,
    },
}

impl SignalAuth {
    /// Validate that the configured credential can form a safe header.
    fn validate(&self) -> HermesResult<()> {
        match self {
            Self::None => Ok(()),
            Self::Bearer(token) => {
                validate_header_secret("signal bearer token", token.as_str())?;
                Ok(())
            }
            Self::Basic { username, password } => {
                validate_basic_username(username)?;
                validate_identity_field(
                    "signal basic-auth password",
                    password.as_str(),
                    MAX_SECRET_CHARS,
                )
            }
        }
    }

    /// Build the sensitive authorization header, when one is configured.
    fn header_value(&self) -> HermesResult<Option<HeaderValue>> {
        match self {
            Self::None => Ok(None),
            Self::Bearer(token) => {
                let value = Zeroizing::new(format!("Bearer {}", token.as_str()));
                let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
                    HermesError::Validation(
                        "signal bearer token is not valid HTTP header text".to_owned(),
                    )
                })?;
                header.set_sensitive(true);
                Ok(Some(header))
            }
            Self::Basic { username, password } => {
                let joined = Zeroizing::new(format!("{username}:{}", password.as_str()));
                let encoded = Zeroizing::new(
                    base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
                );
                let value = Zeroizing::new(format!("Basic {}", encoded.as_str()));
                let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
                    HermesError::Validation(
                        "signal basic-auth credential is not valid HTTP header text".to_owned(),
                    )
                })?;
                header.set_sensitive(true);
                Ok(Some(header))
            }
        }
    }

    /// Replace every configured secret with the standard redaction marker.
    fn scrub(&self, raw: &str) -> String {
        let mut scrubbed = strip_error_control_sequences(raw);
        match self {
            Self::None => {}
            Self::Bearer(token) => {
                if !token.is_empty() {
                    scrubbed = scrubbed.replace(token.as_str(), "[REDACTED]");
                }
            }
            Self::Basic { username, password } => {
                if !password.is_empty() {
                    scrubbed = scrubbed.replace(password.as_str(), "[REDACTED]");
                }
                if !username.is_empty() && !password.is_empty() {
                    let joined = Zeroizing::new(format!("{username}:{}", password.as_str()));
                    let encoded = Zeroizing::new(
                        base64::engine::general_purpose::STANDARD
                            .encode(joined.as_str().as_bytes()),
                    );
                    scrubbed = scrubbed.replace(encoded.as_str(), "[REDACTED]");
                }
            }
        }
        scrubbed
    }
}

impl fmt::Debug for SignalAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self {
            Self::None => "none",
            Self::Bearer(_) => "bearer",
            Self::Basic { .. } => "basic",
        };
        formatter
            .debug_struct("SignalAuth")
            .field("kind", &kind)
            .finish_non_exhaustive()
    }
}

/// Configuration for the Signal REST adapter.
///
/// The account is a validated E.164 number. An optional bearer token or
/// basic-auth pair is stored in [`Zeroizing`] buffers, and [`Debug`] output
/// always redacts credentials and URL userinfo/query data.
#[derive(Clone)]
pub struct SignalConfig {
    /// Validated bridge base URL without a trailing slash.
    api_base: String,
    /// Registered E.164 account number.
    account: String,
    /// Optional bridge authentication.
    auth: SignalAuth,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl SignalConfig {
    /// Construct a configuration without bridge authentication.
    pub fn new(api_base: impl Into<String>, account: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let account = validate_signal_account(account.as_ref())?.to_owned();
        Ok(Self {
            api_base,
            account,
            auth: SignalAuth::None,
            allow_private,
        })
    }

    /// Construct a configuration with a bearer credential.
    pub fn new_with_bearer_token(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, allow_private)?.with_bearer_token(token)
    }

    /// Construct a configuration with basic-auth credentials.
    pub fn new_with_basic_auth(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, allow_private)?
            .with_basic_auth(username, password)
    }

    /// Attach or replace the bridge bearer token.
    pub fn with_bearer_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("signal bearer token", token.as_ref())?;
        self.auth = SignalAuth::Bearer(Zeroizing::new(token.to_owned()));
        Ok(self)
    }

    /// Alias for [`SignalConfig::with_bearer_token`].
    pub fn with_auth_token(self, token: impl AsRef<str>) -> HermesResult<Self> {
        self.with_bearer_token(token)
    }

    /// Attach or replace bridge basic-auth credentials.
    pub fn with_basic_auth(
        mut self,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        let username = validate_basic_username_owned(username.as_ref())?;
        validate_identity_field(
            "signal basic-auth password",
            password.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.auth = SignalAuth::Basic {
            username,
            password: Zeroizing::new(password.as_ref().to_owned()),
        };
        Ok(self)
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// The adapter re-validates the stored URL before every construction and
    /// send, so turning this back off fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated bridge base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Validated E.164 account number.
    pub fn account(&self) -> &str {
        &self.account
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether any bridge credential is configured.
    pub fn has_auth(&self) -> bool {
        !matches!(self.auth, SignalAuth::None)
    }
}

impl fmt::Debug for SignalConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignalConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("account", &self.account)
            .field("auth", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the signal-cli REST base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "signal API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "signal API base URL must not contain a query or fragment".to_owned(),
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
            "signal API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe credential.
fn validate_header_secret<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    let valid_header = HeaderValue::from_str(header.as_str()).is_ok();
    drop(header);
    if !valid_header {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only valid HTTP header characters"
        )));
    }
    Ok(trimmed)
}

/// Validate a basic-auth username.
fn validate_basic_username(raw: &str) -> HermesResult<()> {
    validate_identity_field("signal basic-auth username", raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    if trimmed.contains(':') {
        return Err(HermesError::Validation(
            "signal basic-auth username must not contain ':'".to_owned(),
        ));
    }
    if !trimmed.is_ascii() {
        return Err(HermesError::Validation(
            "signal basic-auth username must be ASCII".to_owned(),
        ));
    }
    Ok(())
}

/// Validate and return an owned basic-auth username.
fn validate_basic_username_owned(raw: &str) -> HermesResult<String> {
    validate_basic_username(raw)?;
    Ok(raw.trim().to_owned())
}

/// Validate a strict E.164 account number.
///
/// The value must begin with `+`, contain 7 through 15 digits, and start with
/// a non-zero country-code digit. The returned slice is trimmed.
pub fn validate_signal_account(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal account must not be empty".to_owned(),
        ));
    }
    let Some(digits) = trimmed.strip_prefix('+') else {
        return Err(HermesError::Validation(
            "signal account must be an E.164 number beginning with '+'".to_owned(),
        ));
    };
    if !(7..=15).contains(&digits.len()) || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Validation(
            "signal account must contain 7 to 15 digits after '+'".to_owned(),
        ));
    }
    if digits.starts_with('0') {
        return Err(HermesError::Validation(
            "signal account country code must not begin with '0'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate a Signal group identifier.
///
/// Group identifiers may be signal-cli base64 values with an optional
/// `group.` or `group:` prefix. They are bounded in size and restricted to
/// ASCII base64 characters, `-`, and `_`; whitespace, control characters,
/// dots, and traversal sequences are rejected.
pub fn validate_signal_group_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    let group = trimmed
        .strip_prefix("group.")
        .or_else(|| trimmed.strip_prefix("group:"))
        .unwrap_or(trimmed);
    if group.is_empty() {
        return Err(HermesError::Validation(
            "signal group id must not be empty".to_owned(),
        ));
    }
    if group.len() > SIGNAL_MAX_GROUP_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "signal group id must be at most {SIGNAL_MAX_GROUP_ID_BYTES} bytes"
        )));
    }
    if !group.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'-' | b'_')
    }) {
        return Err(HermesError::Validation(
            "signal group id must contain only ASCII base64 characters, '-', '_'".to_owned(),
        ));
    }
    Ok(group)
}

/// Validate a Signal service identifier (UUID or explicit service-id form).
pub fn validate_signal_service_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().count() > MAX_SENDER_CHARS {
        return Err(HermesError::Validation(
            "signal service id must be non-empty and bounded".to_owned(),
        ));
    }
    if trimmed
        .strip_prefix("PNI:")
        .or_else(|| trimmed.strip_prefix("u:"))
        .is_some_and(|value| {
            !value.is_empty()
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
    {
        return Ok(trimmed);
    }
    let uuid_like = trimmed.len() == 36
        && trimmed
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            });
    if uuid_like {
        Ok(trimmed)
    } else {
        Err(HermesError::Validation(
            "signal service id must be a UUID, PNI:<id>, or u:<id>".to_owned(),
        ))
    }
}

/// Normalize a direct E.164 recipient or a `group.<id>` target.
///
/// Direct recipients are returned exactly as trimmed E.164 values. Group
/// targets must use a `group.<id>` or `group:<id>` prefix and are normalized
/// to `group.<id>`.
pub fn validate_signal_recipient(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with("group.") || trimmed.starts_with("group:") {
        let group = validate_signal_group_id(trimmed)?;
        return Ok(format!("group.{group}"));
    }
    Ok(validate_signal_account(trimmed)?.to_owned())
}

/// Validate and normalize an inbound channel id for outbound routing.
///
/// A `group:<id>` or `group.<id>` channel becomes `group.<id>`; a direct
/// channel must be an E.164 number.
pub fn validate_signal_channel_id(raw: &str) -> HermesResult<String> {
    validate_signal_recipient(raw)
}

/// Signal REST adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct SignalAdapter {
    /// Validated configuration.
    config: SignalConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl SignalAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: SignalConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        let account = config.account.clone();
        validate_signal_account(&account)?.clone_into(&mut config.account);
        config.auth.validate()?;
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &SignalConfig {
        &self.config
    }

    /// Parse signal-cli REST envelopes into inbound text messages.
    ///
    /// The payload may be one envelope object, an array of envelopes, or an
    /// object with an `envelopes` array. Sync messages, self echoes, malformed
    /// senders or groups, empty bodies, and envelopes without a data message
    /// are skipped. Attachment-only envelopes are skipped rather than fetching
    /// sender-chosen content. Batch arrays are bounded exactly like the
    /// module-level webhook parser: at most
    /// [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] elements are inspected
    /// and at most [`crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES`] + 1
    /// messages are returned.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let mut inspected = 0_usize;
        if let Some(items) = payload.as_array() {
            self.parse_bounded_events(items, &mut inspected, &mut messages);
        } else if let Some(items) = payload.get("envelopes").and_then(Value::as_array) {
            self.parse_bounded_events(items, &mut inspected, &mut messages);
        } else {
            self.parse_one_event(payload, &mut messages);
        }
        Ok(messages)
    }

    /// Parse one bounded run of adapter payload elements.
    ///
    /// Mirrors the module-level webhook parser: traversal halts once the
    /// shared inspected-item budget is spent or the batch-message cap is
    /// exceeded, so a hostile payload cannot drive unbounded work through
    /// the adapter path.
    fn parse_bounded_events(
        &self,
        items: &[Value],
        inspected: &mut usize,
        messages: &mut Vec<InboundMessage>,
    ) {
        for item in items {
            if *inspected >= crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
                || messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES
            {
                return;
            }
            *inspected += 1;
            self.parse_one_event(item, messages);
        }
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one envelope into zero or one inbound message.
    fn parse_one_event(&self, candidate: &Value, messages: &mut Vec<InboundMessage>) {
        let envelope = candidate
            .get("envelope")
            .filter(|value| value.is_object())
            .unwrap_or(candidate);
        // Sync traffic can contain our own outbound echo; never feed it back
        // into the inbound path.
        if envelope.get("syncMessage").is_some() {
            return;
        }
        let Some(sender) = signal_envelope_sender(envelope) else {
            return;
        };
        if sender == self.config.account.as_str() {
            return;
        }
        let data_message = envelope
            .get("dataMessage")
            .or_else(|| envelope.pointer("/editMessage/dataMessage"));
        let Some(data_message) = data_message else {
            return;
        };
        let Some(text) = crate::webhook::bounded_text(data_message.get("message")) else {
            return;
        };
        let channel_id = if let Some(group_info) = data_message.get("groupInfo") {
            let Some(group_id) = group_info.get("groupId").and_then(Value::as_str) else {
                return;
            };
            let Ok(group_id) = validate_signal_group_id(group_id) else {
                return;
            };
            format!("group:{group_id}")
        } else {
            sender.clone()
        };
        let timestamp = signal_timestamp(
            envelope
                .get("timestamp")
                .or_else(|| data_message.get("timestamp")),
        );
        messages.push(InboundMessage {
            platform: SIGNAL_PLATFORM.to_owned(),
            channel_id,
            sender_id: sender,
            text: text.to_owned(),
            timestamp,
        });
    }

    /// Authorize an inbound Signal message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(SIGNAL_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{SIGNAL_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(SIGNAL_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(SIGNAL_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(SIGNAL_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(SIGNAL_PLATFORM, sender_id, code)
    }

    /// Send text to an E.164 recipient or group target.
    ///
    /// Long bodies are split at [`SIGNAL_MAX_MESSAGE_CHARS`] characters (at
    /// most 32 chunks). The destination is resolved, SSRF-validated, and
    /// address-pinned once for the entire batch.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = validate_signal_recipient(target)?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.config.auth.validate()?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "signal outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, SIGNAL_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "signal outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_send_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = self.config.auth.header_value()?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "message": chunk.as_str(),
                "number": self.config.account.as_str(),
                "recipients": [target.as_str()],
            });
            let mut request = client.post(url.as_str()).json(&payload);
            if let Some(header) = authorization.as_ref() {
                request = request.header(AUTHORIZATION, header.clone());
            }
            let response = request
                .send()
                .await
                .map_err(|error| signal_transport_error(error, &self.config.auth))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_signal_error(&body, &self.config.auth);
                return Err(HermesError::Provider(format!(
                    "signal send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`SignalAdapter::send_message`].
    pub async fn send_text(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_message(target, text).await
    }

    /// Send text to a bare Signal group identifier.
    pub async fn send_group_message(&self, group_id: &str, text: &str) -> HermesResult<()> {
        let group_id = validate_signal_group_id(group_id)?;
        let target = format!("group.{group_id}");
        self.send_message(&target, text).await
    }
}

impl fmt::Debug for SignalAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignalAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for SignalAdapter {
    fn platform(&self) -> &str {
        SIGNAL_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, SIGNAL_PLATFORM)?;
        validate_signal_channel_id(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Constant-time verification of a Signal webhook bearer token.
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

/// Parse signal-cli JSON-RPC / REST webhook envelopes into inbound messages.
///
/// Accepts a JSON-RPC notification (`params.envelope`), a REST envelope
/// wrapper (`envelope`), an `envelopes` array, a bare envelope array, or a
/// single envelope object. Sync traffic, malformed senders or groups, empty
/// bodies, envelopes with an unparsable or negative `timestamp`, and envelopes
/// without a data message are skipped. Edits must carry a parsable
/// `editMessage.targetMessageTimestamp`, and an envelope carrying both
/// `dataMessage` and `editMessage` is delivered as a plain message so a
/// varying edit target cannot mint fresh replay ids. The replay event id
/// embeds the sender, the conversation scope (`dm` or `group:<id>`), the
/// delivery kind (`msg` or `edit:<target-timestamp>`), and the canonical
/// envelope timestamp, so repeated deliveries deduplicate while a DM, a
/// group, and an edit from one sender in the same millisecond never collide.
/// At most [`crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES`] + 1 messages are
/// returned, and at most [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`]
/// payload elements are inspected.
#[must_use]
pub fn parse_webhook_events(payload: &Value) -> Vec<crate::webhook::InboundWebhook> {
    let mut messages = Vec::new();
    let mut inspected = 0_usize;
    collect_signal_envelopes(payload, 0, &mut inspected, &mut messages);
    messages
}

/// Recursively unwrap bounded Signal webhook containers into envelopes.
///
/// At most [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] array items and
/// nested nodes are inspected in total; deeper or later elements are left
/// untouched so a hostile payload cannot drive unbounded work. Container keys
/// (`envelope`, `envelopes`, `params`, `result`) are followed only when their
/// value is an object or array, so `{"envelope": null, ...}` never hides the
/// sibling fields of the object that carries it.
fn collect_signal_envelopes(
    value: &Value,
    depth: usize,
    inspected: &mut usize,
    messages: &mut Vec<crate::webhook::InboundWebhook>,
) {
    if depth > 4
        || messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES
        || *inspected >= crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
    {
        return;
    }
    *inspected += 1;
    if let Some(items) = value.as_array() {
        if depth >= 4 {
            return;
        }
        for item in items {
            if *inspected >= crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
                || messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES
            {
                return;
            }
            collect_signal_envelopes(item, depth + 1, inspected, messages);
        }
        return;
    }
    if value.is_object() {
        for key in ["envelope", "envelopes", "params", "result"] {
            if let Some(nested) = value
                .get(key)
                .filter(|nested| nested.is_object() || nested.is_array())
            {
                collect_signal_envelopes(nested, depth + 1, inspected, messages);
                return;
            }
        }
    }
    parse_signal_envelope(value, messages);
}

/// Resolve the canonical sender identity of one signal-cli envelope.
///
/// The E.164 phone number wins whenever the bridge supplies one
/// (`sourceNumber`, then `source`), because both spellings are trimmed by
/// [`validate_signal_account`] to the same canonical form. Envelopes that
/// carry only a service identifier fall back to the UUID or service-id form
/// (`sourceUuid`, then `source`), validated by
/// [`validate_signal_service_id`] and canonicalized to ASCII lowercase so
/// mixed-case spellings of one service identifier derive a single sender
/// identity, pairing record, and replay event id. An envelope reporting only
/// a UUID therefore derives a different id than one reporting the matching
/// phone number; the derived replay event id keys on whichever spelling the
/// bridge supplied, and both spellings are deterministic for a fixed
/// envelope.
fn signal_envelope_sender(envelope: &Value) -> Option<String> {
    envelope
        .get("sourceNumber")
        .and_then(Value::as_str)
        .and_then(|raw| validate_signal_account(raw).ok())
        .or_else(|| {
            envelope
                .get("source")
                .and_then(Value::as_str)
                .and_then(|raw| validate_signal_account(raw).ok())
        })
        .map(str::to_owned)
        .or_else(|| {
            envelope
                .get("sourceUuid")
                .and_then(Value::as_str)
                .and_then(|raw| validate_signal_service_id(raw).ok())
                .map(str::to_ascii_lowercase)
        })
        .or_else(|| {
            envelope
                .get("source")
                .and_then(Value::as_str)
                .and_then(|raw| validate_signal_service_id(raw).ok())
                .map(str::to_ascii_lowercase)
        })
}

/// Parse one signal-cli envelope into zero or one inbound webhook message.
///
/// The derived event id is
/// `<sender>:<scope>:<kind>:<timestamp>`, where `<scope>` is `dm` or
/// `group:<group-id>`, `<kind>` is `msg` or `edit:<target-timestamp>`, and
/// `<timestamp>` is the canonical decimal rendering of the strictly parsed
/// non-negative millisecond timestamp. Group identifiers cannot contain `:`
/// under [`validate_signal_group_id`], so the four segments stay
/// unambiguous. Edits must carry a parsable
/// `editMessage.targetMessageTimestamp`, and an envelope carrying both
/// `dataMessage` and `editMessage` is delivered as a plain `msg` so a
/// varying edit target cannot mint fresh replay ids for the same content.
fn parse_signal_envelope(envelope: &Value, messages: &mut Vec<crate::webhook::InboundWebhook>) {
    // Sync traffic can contain our own outbound echo; never feed it back into
    // the inbound path.
    if envelope.get("syncMessage").is_some() {
        return;
    }
    let Some(sender) = signal_envelope_sender(envelope) else {
        return;
    };
    // An envelope carrying both `dataMessage` and `editMessage` is ambiguous:
    // it is parsed as a plain data delivery, because keying it as an edit
    // would let a replay vary `editMessage.targetMessageTimestamp` and mint
    // fresh event ids for the same content indefinitely.
    let edit_message = envelope
        .get("editMessage")
        .filter(|value| value.is_object())
        .filter(|_| envelope.get("dataMessage").is_none());
    let data_message = envelope
        .get("dataMessage")
        .or_else(|| edit_message.and_then(|edit| edit.get("dataMessage")));
    let Some(data_message) = data_message else {
        return;
    };
    let Some(text) = crate::webhook::bounded_text(data_message.get("message")) else {
        return;
    };
    let raw_timestamp = envelope
        .get("timestamp")
        .or_else(|| data_message.get("timestamp"));
    let Some(timestamp) = raw_timestamp.and_then(signal_timestamp_millis) else {
        return;
    };
    // A parseable millisecond count that still cannot name a real instant is
    // rejected rather than silently rewritten to the current time.
    let Some(occurred_at) = signal_timestamp_datetime(timestamp) else {
        return;
    };
    let (channel_id, scope, chat_type) = if let Some(group_info) = data_message.get("groupInfo") {
        let Some(group_id) = group_info.get("groupId").and_then(Value::as_str) else {
            return;
        };
        let Ok(group_id) = validate_signal_group_id(group_id) else {
            return;
        };
        let scope = format!("group:{group_id}");
        (scope.clone(), scope, "group")
    } else {
        (sender.clone(), "dm".to_owned(), "dm")
    };
    let kind = if edit_message.is_some() {
        // An edit must name the message it replaces; without a parsable
        // `targetMessageTimestamp` the envelope is skipped rather than keyed
        // on a substituted value.
        let Some(target) = envelope
            .get("editMessage")
            .and_then(|edit| edit.get("targetMessageTimestamp"))
            .and_then(signal_timestamp_millis)
        else {
            return;
        };
        format!("edit:{target}")
    } else {
        "msg".to_owned()
    };
    let event_id = format!("{sender}:{scope}:{kind}:{timestamp}");
    if event_id.len() > crate::webhook::MAX_WEBHOOK_EVENT_ID_BYTES
        || event_id.chars().any(char::is_control)
    {
        return;
    }
    messages.push(crate::webhook::InboundWebhook {
        sender_id: Some(sender),
        channel_id: Some(channel_id),
        chat_type: Some(chat_type.to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some(chat_type)),
        event_id: Some(event_id),
        text: text.to_owned(),
        timestamp: occurred_at,
    });
}

/// Parse a signal-cli timestamp scalar into a canonical non-negative
/// millisecond count.
///
/// Numeric scalars must be integer-valued and non-negative. String scalars
/// must be non-empty, at most 32 characters, and consist solely of ASCII
/// digits, so signs, whitespace, and non-digit characters are rejected, and
/// the value is parsed as `i64` so digit strings beyond `i64::MAX` fail
/// closed instead of being preserved verbatim. Leading zeros collapse
/// through the parsed integer: `"01700000000000"` yields `1700000000000`,
/// matching the equivalent numeric scalar.
fn signal_timestamp_millis(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().filter(|millis| *millis >= 0),
        Value::String(text)
            if !text.is_empty()
                && text.len() <= 32
                && text.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            text.parse::<i64>().ok()
        }
        _ => None,
    }
}

/// Convert a canonical non-negative millisecond count into an instant.
///
/// Returns `None` when the count cannot name a real instant, so callers fail
/// closed instead of falling back to the current time.
fn signal_timestamp_datetime(millis: i64) -> Option<OffsetDateTime> {
    OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000)?).ok()
}

/// Build the `/v2/send` endpoint below a validated bridge base URL.
fn build_send_url(api_base: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "signal API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "signal API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["v2", "send"]);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn signal_transport_error(error: reqwest::Error, auth: &SignalAuth) -> HermesError {
    let raw = error.without_url().to_string();
    let detail = auth.scrub(&raw);
    let detail = scrub_error_preview(&detail, "");
    HermesError::Provider(format!("signal send transport failure: {detail}"))
}

/// Scrub every configured credential, generic secret shape, and length cap
/// from an upstream response preview.
fn scrub_signal_error(raw: &str, auth: &SignalAuth) -> String {
    let stripped = auth.scrub(raw);
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Parse a signal-cli timestamp expressed in milliseconds.
fn signal_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let millis = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    millis
        .and_then(|millis| {
            let seconds = millis.checked_div(1_000)?;
            OffsetDateTime::from_unix_timestamp(seconds).ok()
        })
        .unwrap_or_else(OffsetDateTime::now_utc)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::net::SocketAddr;

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without embedding a literal that resembles
    /// a production key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> SignalAdapter {
        let config = SignalConfig::new("https://signal.example.org", "+15551234567").unwrap();
        SignalAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a bearer credential.
    fn loopback_adapter(server: &MockServer) -> SignalAdapter {
        let config = SignalConfig::new_with_bearer_token(
            format!("http://127.0.0.1:{}", server.address.port()),
            "+15551234567",
            test_secret("bearer"),
            true,
        )
        .unwrap();
        SignalAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Spawn a loopback server with a fixed response body.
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

    /// One captured request from the local mock.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        #[allow(dead_code)]
        authorization: Option<String>,
        #[allow(dead_code)]
        body: Value,
    }

    /// Spawn a mock that records POST bodies and answers with `status`.
    async fn spawn_capture_mock(
        status: StatusCode,
    ) -> (
        SocketAddr,
        std::sync::Arc<std::sync::Mutex<Vec<CapturedPost>>>,
    ) {
        use std::sync::{Arc, Mutex};
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            post(move |headers: HeaderMap, bytes: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .expect("mock log is available")
                        .push(CapturedPost {
                            authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            body: serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                        });
                    (status, "{}")
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (address, captured)
    }

    #[test]
    fn account_group_and_recipient_validation_fail_closed() {
        assert_eq!(
            validate_signal_account(" +15551234567 ").unwrap(),
            "+15551234567"
        );
        for bad in [
            "",
            " + ",
            "15551234567",
            "+0123456",
            "+123456",
            "+1234567890123456",
            "+1555 1234567",
            "+1555\n1234567",
            "+1555abc4567",
        ] {
            assert!(
                validate_signal_account(bad).is_err(),
                "account accepted: {bad:?}"
            );
        }

        assert_eq!(
            validate_signal_group_id("group.AAAA+/==").unwrap(),
            "AAAA+/=="
        );
        let oversized_group = "A".repeat(SIGNAL_MAX_GROUP_ID_BYTES + 1);
        for bad in [
            "",
            "group.",
            "group:..",
            "group.AAAA/../x",
            "group.AAAA BBB",
            "group.AAAA\nBBBB",
            "group.é",
            oversized_group.as_str(),
        ] {
            assert!(
                validate_signal_group_id(bad).is_err(),
                "group id accepted: {bad:?}"
            );
        }

        assert_eq!(
            validate_signal_recipient("+15551234567").unwrap(),
            "+15551234567"
        );
        assert_eq!(
            validate_signal_recipient("group:AAAA+/==").unwrap(),
            "group.AAAA+/=="
        );
        assert_eq!(
            validate_signal_channel_id("group.AAAA").unwrap(),
            "group.AAAA"
        );
        assert!(validate_signal_recipient("group./../x").is_err());
        assert!(validate_signal_service_id("PNI:1234-abcd").is_ok());
        assert!(validate_signal_service_id("123e4567-e89b-12d3-a456-426614174000").is_ok());
        assert!(validate_signal_service_id("not a service id").is_err());
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!(
            "https://{}",
            ["user:secret", "signal.example.org"].join("@")
        );
        for bad in [
            "",
            "   ",
            "http://signal.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://signal.example.org",
            userinfo_url.as_str(),
            "https://signal.example.org?token=1",
            "https://signal.example.org#fragment",
        ] {
            assert!(
                SignalConfig::new(bad, "+15551234567").is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = SignalConfig::new("https://signal.example.org/\u{1}path", "+15551234567")
            .unwrap_err()
            .to_string();
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("signal.example.org"), "{error}");

        let config =
            SignalConfig::new_with_private_access("http://127.0.0.1:8080/", "+15551234567", true)
                .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = SignalAdapter::new(config.clone(), test_secret("pairing")).unwrap();
        assert!(
            SignalAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
    }

    #[test]
    fn credentials_are_validated_and_redacted_in_debug() {
        let bearer = test_secret("bearer");
        let password = test_secret("password");
        let config = SignalConfig::new("https://signal.example.org", "+15551234567")
            .unwrap()
            .with_basic_auth("bridge-user", &password)
            .unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let config = config.with_bearer_token(&bearer).unwrap();
        assert!(config.has_auth());
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");

        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")
                .unwrap()
                .with_bearer_token("bad\r\ntoken")
                .is_err()
        );
        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")
                .unwrap()
                .with_bearer_token("tok-é")
                .is_err()
        );
        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")
                .unwrap()
                .with_basic_auth("bad:user", &password)
                .is_err()
        );
    }

    #[test]
    fn inbound_parser_handles_direct_group_sync_and_malformed_envelopes() {
        let adapter = default_adapter();
        let direct = serde_json::json!({
            "envelope": {
                "sourceNumber": "+15557654321",
                "sourceUuid": "123e4567-e89b-12d3-a456-426614174000",
                "timestamp": 1_700_000_000_123_i64,
                "dataMessage": {
                    "message": "hello",
                    "timestamp": 1_700_000_000_123_i64
                }
            }
        });
        let group = serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_001_000_i64,
            "dataMessage": {
                "message": "group hello",
                "groupInfo": { "groupId": "AAAA+/==", "groupName": "Example" }
            }
        });
        let sync = serde_json::json!({
            "sourceNumber": "+15557654321",
            "syncMessage": { "sentMessage": { "message": "echo" } }
        });
        let attachment_only = serde_json::json!({
            "sourceNumber": "+15557654321",
            "dataMessage": { "attachments": [{ "id": "AAAA" }] }
        });
        let malformed_group = serde_json::json!({
            "sourceNumber": "+15557654321",
            "dataMessage": {
                "message": "bad group",
                "groupInfo": { "groupId": "../bad" }
            }
        });
        let messages = adapter
            .parse_inbound_events(&serde_json::json!([
                direct,
                group,
                sync,
                attachment_only,
                malformed_group
            ]))
            .unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].platform, SIGNAL_PLATFORM);
        assert_eq!(messages[0].sender_id, "+15557654321");
        assert_eq!(messages[0].channel_id, "+15557654321");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(messages[1].channel_id, "group:AAAA+/==");
        assert_eq!(messages[1].text, "group hello");

        assert!(
            adapter
                .parse_webhook_messages(
                    &serde_json::json!({ "envelope": { "source": "+15557654321" } })
                )
                .unwrap()
                .is_empty()
        );
        assert!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "envelopes": [] }))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn inbound_event_batches_and_message_texts_are_bounded() {
        let adapter = default_adapter();
        let envelope = |index: usize| {
            serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64 + i64::try_from(index).unwrap_or(0),
                "dataMessage": { "message": "hello" }
            })
        };
        // A hostile array (bare or under `envelopes`) far beyond the
        // inspected-item budget is clamped to the shared batch cap.
        let oversized: Vec<Value> = (0..crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS + 32)
            .map(&envelope)
            .collect();
        for payload in [
            Value::Array(oversized.clone()),
            serde_json::json!({ "envelopes": oversized }),
        ] {
            let bounded = adapter.parse_inbound_events(&payload).unwrap();
            assert!(
                bounded.len() <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 1,
                "adapter batch not bounded: {}",
                bounded.len()
            );
        }
        let messages = adapter
            .parse_inbound_events(&serde_json::json!([envelope(0), envelope(1)]))
            .unwrap();
        assert_eq!(messages.len(), 2);

        // Message text flows through the shared bounded gate: oversized and
        // non-string bodies are skipped exactly like the webhook parser.
        let oversized_text = "a".repeat(crate::webhook::MAX_WEBHOOK_TEXT_BYTES + 1);
        for message in [Value::String(oversized_text), serde_json::json!(42)] {
            let parsed = adapter
                .parse_inbound_events(&serde_json::json!({
                    "sourceNumber": "+15557654321",
                    "timestamp": 1_700_000_000_000_i64,
                    "dataMessage": { "message": message }
                }))
                .unwrap();
            assert!(parsed.is_empty(), "unbounded text accepted: {message:?}");
        }
    }

    #[test]
    fn webhook_event_ids_scope_kind_and_timestamps_canonically() {
        let base = |timestamp: Value| {
            serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": timestamp,
                "dataMessage": { "message": "hello", "timestamp": 1_700_000_000_000_i64 }
            })
        };
        let direct = parse_webhook_events(&base(serde_json::json!(1_700_000_000_000_i64)));
        assert_eq!(direct.len(), 1);
        assert_eq!(
            direct[0].event_id.as_deref(),
            Some("+15557654321:dm:msg:1700000000000")
        );
        assert_eq!(direct[0].chat_type.as_deref(), Some("dm"));
        assert_eq!(direct[0].timestamp.unix_timestamp(), 1_700_000_000_i64);

        // The same sender, the same millisecond, but a group conversation:
        // the scope segment keeps the replay ids distinct.
        let group = parse_webhook_events(&serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": {
                "message": "group hello",
                "timestamp": 1_700_000_000_000_i64,
                "groupInfo": { "groupId": "AAAA+/==" }
            }
        }));
        assert_eq!(group.len(), 1);
        assert_eq!(
            group[0].event_id.as_deref(),
            Some("+15557654321:group:AAAA+/==:msg:1700000000000")
        );
        assert_eq!(group[0].chat_type.as_deref(), Some("group"));

        // An edit of a direct message in the same millisecond stays distinct
        // through its delivery-kind segment.
        let edit = parse_webhook_events(&serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "editMessage": {
                "targetMessageTimestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "message": "edited hello",
                    "timestamp": 1_700_000_000_000_i64
                }
            }
        }));
        assert_eq!(edit.len(), 1);
        assert_eq!(
            edit[0].event_id.as_deref(),
            Some("+15557654321:dm:edit:1700000000000:1700000000000")
        );

        // Leading zeros collapse through the parsed integer, so a padded
        // string redelivery and the numeric original share one event id.
        let padded = parse_webhook_events(&base(serde_json::json!("01700000000000")));
        assert_eq!(padded.len(), 1);
        assert_eq!(padded[0].event_id.as_deref(), direct[0].event_id.as_deref());

        // Negative, signed, spaced, empty, non-numeric, fractional, and
        // overflowing timestamps all fail closed: the envelope is skipped
        // rather than rewritten to another instant.
        for bad in [
            serde_json::json!(-1_i64),
            serde_json::json!("+1700000000000"),
            serde_json::json!(" 1700000000000"),
            serde_json::json!("1700000000000 "),
            serde_json::json!(""),
            serde_json::json!("17e12"),
            serde_json::json!(1_700_000_000_000.5_f64),
            serde_json::json!("99999999999999999999"),
        ] {
            assert!(
                parse_webhook_events(&base(bad.clone())).is_empty(),
                "timestamp accepted: {bad}"
            );
        }
    }

    #[test]
    fn webhook_edits_require_targets_and_cannot_mint_replay_ids() {
        // An envelope carrying both `dataMessage` and `editMessage` is a
        // plain delivery: varying `editMessage.targetMessageTimestamp` must
        // never mint a fresh replay event id for the same content.
        let both = |target: Option<i64>| {
            let mut envelope = serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "message": "spoofed edit body",
                    "timestamp": 1_700_000_000_000_i64
                }
            });
            if let Some(target) = target {
                envelope["editMessage"] = serde_json::json!({
                    "targetMessageTimestamp": target,
                    "dataMessage": {
                        "message": "spoofed edit body",
                        "timestamp": 1_700_000_000_000_i64
                    }
                });
            }
            envelope
        };
        let plain = parse_webhook_events(&both(None));
        assert_eq!(plain.len(), 1);
        assert_eq!(
            plain[0].event_id.as_deref(),
            Some("+15557654321:dm:msg:1700000000000")
        );
        for target in [1_700_000_000_500_i64, 1_700_000_000_999_i64] {
            let replay = parse_webhook_events(&both(Some(target)));
            assert_eq!(replay.len(), 1);
            assert_eq!(
                replay[0].event_id.as_deref(),
                plain[0].event_id.as_deref(),
                "varying edit target minted a fresh replay id"
            );
        }

        // A genuine edit without a parsable `targetMessageTimestamp` is
        // skipped rather than keyed on a substituted timestamp.
        for target in [
            serde_json::Value::Null,
            serde_json::json!(-1_i64),
            serde_json::json!("not-a-timestamp"),
        ] {
            let edit = serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "editMessage": {
                    "targetMessageTimestamp": target,
                    "dataMessage": {
                        "message": "edited body",
                        "timestamp": 1_700_000_000_000_i64
                    }
                }
            });
            assert!(
                parse_webhook_events(&edit).is_empty(),
                "edit without target accepted: {target}"
            );
        }
    }

    #[test]
    fn service_id_senders_normalize_to_one_lowercase_identity() {
        // Mixed-case spellings of one service identifier derive one sender
        // identity and one replay event id.
        let envelope = |source: &str| {
            serde_json::json!({
                "sourceUuid": source,
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "message": "hello",
                    "timestamp": 1_700_000_000_000_i64
                }
            })
        };
        let upper = parse_webhook_events(&envelope("123E4567-E89B-12D3-A456-426614174000"));
        let lower = parse_webhook_events(&envelope("123e4567-e89b-12d3-a456-426614174000"));
        assert_eq!(upper.len(), 1);
        assert_eq!(lower.len(), 1);
        assert_eq!(
            upper[0].sender_id.as_deref(),
            Some("123e4567-e89b-12d3-a456-426614174000")
        );
        assert_eq!(lower[0].sender_id, upper[0].sender_id);
        assert_eq!(
            lower[0].event_id.as_deref(),
            Some("123e4567-e89b-12d3-a456-426614174000:dm:msg:1700000000000")
        );

        // Service-id spellings canonicalize the same way through the
        // adapter path, so one sender pairs under one identity.
        let adapter = default_adapter();
        let messages = adapter
            .parse_inbound_events(&serde_json::json!({
                "source": "PNI:ABCD-2345",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": { "message": "hello" }
            }))
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "pni:abcd-2345");
        assert_eq!(messages[0].channel_id, "pni:abcd-2345");
    }

    #[test]
    fn webhook_containers_are_guarded_and_bounded() {
        // A null `envelope` key is not a container, so the sibling fields of
        // the object that carries it are still parsed.
        let sibling = parse_webhook_events(&serde_json::json!({
            "envelope": null,
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": { "message": "hello" }
        }));
        assert_eq!(sibling.len(), 1);
        assert_eq!(
            sibling[0].event_id.as_deref(),
            Some("+15557654321:dm:msg:1700000000000")
        );

        // An envelope array far beyond the inspected-item budget is bounded:
        // only the first budgeted items are inspected.
        let oversized: Vec<Value> = (0..crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS + 32)
            .map(|index| {
                serde_json::json!({
                    "sourceNumber": "+15557654321",
                    "timestamp": 1_700_000_000_000_i64 + i64::try_from(index).unwrap_or(0),
                    "dataMessage": { "message": "hello" }
                })
            })
            .collect();
        let bounded = parse_webhook_events(&Value::Array(oversized.clone()));
        assert!(bounded.len() <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 1);

        // Verify the traversal actually halts once the batch cap is reached
        // rather than scanning the entire trailing suffix.
        let mut inspected = 0_usize;
        let mut collected = Vec::new();
        collect_signal_envelopes(&Value::Array(oversized), 0, &mut inspected, &mut collected);
        assert!(
            inspected <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 2,
            "traversal did not stop at batch cap: inspected={inspected}"
        );

        // Verify arrays nested past the depth cap halt without scanning children.
        let deep_array = serde_json::json!([[[[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]]]);
        let mut deep_inspected = 0_usize;
        let mut deep_collected = Vec::new();
        collect_signal_envelopes(&deep_array, 0, &mut deep_inspected, &mut deep_collected);
        assert!(
            deep_inspected <= 5,
            "traversal scanned past depth cap: inspected={deep_inspected}"
        );

        // A scalar `envelope` key is not a container either; the recursion
        // must skip it instead of returning early on the scalar.
        let scalar_wrapper = parse_webhook_events(&serde_json::json!({
            "envelope": "not-a-container",
            "params": {
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": { "message": "nested hello" }
            }
        }));
        assert_eq!(scalar_wrapper.len(), 1);
        assert_eq!(scalar_wrapper[0].text, "nested hello");
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(SIGNAL_PLATFORM, "group:AAAA", "+15557654321", "hello");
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
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await;
        let config = SignalConfig::new_with_bearer_token(
            format!("http://127.0.0.1:{}", address.port()),
            "+15551234567",
            test_secret("bearer"),
            true,
        )
        .unwrap();
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();

        for target in ["", "  ", "15551234567", "group..", "group/x"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut text_and_media =
            OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", "");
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
        assert!(captured.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn send_posts_chunked_payloads_with_bearer_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v2/send");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["number"], "+15551234567");
            assert_eq!(call.body["recipients"][0], "+15557654321");
        }
        assert_eq!(
            calls[0].body["message"].as_str().unwrap().chars().count(),
            SIGNAL_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_posts_group_targets_and_basic_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let password = test_secret("password");
        let config = SignalConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "+15551234567",
            true,
        )
        .unwrap()
        .with_basic_auth("bridge-user", &password)
        .unwrap();
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();

        adapter
            .send_message("group:AAAA+/==", "group body")
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].body["recipients"][0], "group.AAAA+/==");
        let authorization = calls[0].authorization.as_deref().unwrap();
        assert!(authorization.starts_with("Basic "), "{authorization}");
        assert!(!authorization.contains(&password), "{authorization}");
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() {
        let password = test_secret("password");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {password} and password={password} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::BAD_GATEWAY, body).await;
        let config = SignalConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "+15551234567",
            true,
        )
        .unwrap()
        .with_basic_auth("bridge-user", &password)
        .unwrap();
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message("+15557654321", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("502"), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn error_scrubbing_redacts_all_configured_credentials() {
        let bearer = test_secret("bearer");
        let password = test_secret("password");
        let auth = SignalAuth::Basic {
            username: "bridge-user".to_owned(),
            password: Zeroizing::new(password.clone()),
        };
        let raw = format!("failure for {password} {}", "x".repeat(2_000));
        let preview = scrub_signal_error(&raw, &auth);
        assert!(!preview.contains(&password), "{preview}");
        assert!(!preview.contains(&bearer), "{preview}");
        assert!(preview.chars().count() <= crate::MAX_ERROR_BODY_CHARS);
        let auth = SignalAuth::Bearer(Zeroizing::new(bearer.clone()));
        let raw = format!("failure for {bearer} {}", "x".repeat(2_000));
        let preview = scrub_signal_error(&raw, &auth);
        assert!(!preview.contains(&bearer), "{preview}");
        assert!(preview.contains("[REDACTED]"), "{preview}");
    }

    #[test]
    fn error_scrubbing_strips_ansi_before_secret_replacement() {
        let secret = "prefixSuffix";
        let auth = SignalAuth::Bearer(Zeroizing::new(secret.to_owned()));
        let preview = scrub_signal_error("prefix\u{1b}[31mSuffix\r\nterminal\u{1b}[2Jclear", &auth);
        assert!(!preview.contains(secret), "{preview}");
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert!(preview.contains("terminalclear"), "{preview}");
        assert!(!preview.chars().any(char::is_control), "{preview}");
    }

    #[test]
    fn send_url_preserves_base_path() {
        let url = build_send_url("https://example.org/bridge/").unwrap();
        assert_eq!(url.path(), "/bridge/v2/send");
        assert_eq!(url.scheme(), "https");
    }
}
