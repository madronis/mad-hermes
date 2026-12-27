//! DingTalk Open API / custom robot adapter.
//!
//! [`DingTalkAdapter`] verifies timestamped HMAC-SHA256 callbacks and delivers
//! chunked text through a custom robot webhook:
//!
//! - timestamps are bounded to `DINGTALK_MAX_CLOCK_SKEW_SECS` seconds so a
//!   captured signature cannot be replayed indefinitely, and verified
//!   callbacks are deduplicated through a bounded replay cache;
//! - signatures are compared with [`Redactor::constant_time_eq`], while the
//!   robot token and signing secret live in [`zeroize::Zeroizing`] buffers;
//! - conversation and staff identifiers are restricted to a strict ASCII
//!   grammar before they reach a request body;
//! - the API base is SSRF-validated and every request is resolved, validated,
//!   and address-pinned with redirects disabled;
//! - inbound senders are admitted only through a [`hermes_security::PairingGate`].

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use reqwest::header::HeaderValue;
use serde_json::Value;
use sha2::Sha256;
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_APPLICATION_BODY_BYTES, MAX_ERROR_BODY_BYTES, PairingAuth, application_error_code,
    pinned_http_client, read_error_body_bounded, resolve_and_validate, sanitize_url_error,
    scrub_error_preview, scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// DingTalk HMAC-SHA256 hasher.
type HmacSha256 = Hmac<Sha256>;

/// Stable lowercase platform label.
pub const DINGTALK_PLATFORM: &str = "dingtalk";

/// Default DingTalk Open API origin.
pub const DEFAULT_DINGTALK_API_BASE: &str = "https://oapi.dingtalk.com";

/// Maximum UTF-8 characters per outbound text chunk.
pub const DINGTALK_MAX_MESSAGE_CHARS: usize = 4_000;

/// Maximum accepted callback clock skew, in seconds.
pub const DINGTALK_MAX_CLOCK_SKEW_SECS: i64 = 3_600;

/// Maximum conversation or staff identifier length, in bytes.
pub const DINGTALK_MAX_ID_BYTES: usize = 128;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum signature-header length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Maximum verified callback digests retained for replay defense.
const MAX_REPLAY_CACHE_ENTRIES: usize = 4_096;

/// How long a verified callback digest blocks replays.
///
/// Timestamp freshness is inclusive at both ends of the skew window, so one
/// second beyond twice [`DINGTALK_MAX_CLOCK_SKEW_SECS`] keeps the digest cached
/// through the last instant its timestamp is still accepted.
const REPLAY_CACHE_TTL: Duration =
    Duration::from_secs(DINGTALK_MAX_CLOCK_SKEW_SECS.unsigned_abs() * 2 + 1);

/// Configuration for the DingTalk custom robot adapter.
///
/// The robot access token and request-signing secret are required and held in
/// [`Zeroizing`] buffers. [`Debug`] output never contains either credential.
#[derive(Clone)]
pub struct DingTalkConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Custom robot access token.
    access_token: Zeroizing<String>,
    /// Custom robot signing secret.
    signing_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl DingTalkConfig {
    /// Construct a production configuration with the default API origin.
    pub fn new(
        access_token: impl AsRef<str>,
        signing_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_DINGTALK_API_BASE,
            access_token,
            signing_secret,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        access_token: impl AsRef<str>,
        signing_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let access_token = Zeroizing::new(validate_header_secret(
            "dingtalk access token",
            access_token.as_ref(),
        )?);
        let signing_secret = Zeroizing::new(validate_signing_secret(signing_secret.as_ref())?);
        Ok(Self {
            api_base,
            access_token,
            signing_secret,
            allow_private,
        })
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the stored base URL, so
    /// clearing this flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether both robot credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.access_token.is_empty() && !self.signing_secret.is_empty()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("DINGTALK_ACCESS_TOKEN", self.access_token.as_str())?;
        scope.set("DINGTALK_SIGNING_SECRET", self.signing_secret.as_str())?;
        Ok(())
    }
}

impl fmt::Debug for DingTalkConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DingTalkConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("access_token", &"[REDACTED]")
            .field("signing_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the DingTalk API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "dingtalk API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "dingtalk API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "dingtalk API base URL must not contain a query or fragment".to_owned(),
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
            "dingtalk API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe access token.
fn validate_header_secret(kind: &str, raw: &str) -> HermesResult<String> {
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
    Ok(trimmed.to_owned())
}

/// Validate the HMAC signing secret.
fn validate_signing_secret(raw: &str) -> HermesResult<String> {
    validate_identity_field("dingtalk signing secret", raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a strict DingTalk conversation identifier.
pub fn validate_dingtalk_conversation_id(raw: &str) -> HermesResult<&str> {
    validate_ascii_id("dingtalk conversation id", raw)
}

/// Validate a strict DingTalk staff identifier.
pub fn validate_dingtalk_staff_id(raw: &str) -> HermesResult<&str> {
    validate_ascii_id("dingtalk staff id", raw)
}

/// Validate a bounded ASCII identifier without path or control characters.
fn validate_ascii_id<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.len() > DINGTALK_MAX_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {DINGTALK_MAX_ID_BYTES} bytes"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII letters, digits, '_' or '-'"
        )));
    }
    Ok(trimmed)
}

/// Parse a callback timestamp expressed in seconds or milliseconds.
fn parse_timestamp_secs(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 20
        || !trimmed.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let value = trimmed.parse::<i64>().ok()?;
    if trimmed.len() >= 13 {
        value.checked_div(1_000)
    } else {
        Some(value)
    }
}

/// Parse a 13-or-more-digit millisecond Unix timestamp.
fn parse_timestamp_millis(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if !(13..=20).contains(&trimmed.len()) || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    trimmed
        .parse::<i64>()
        .ok()
        .filter(|value| *value >= 1_000_000_000_000)
}

/// Current wall-clock time as milliseconds since the Unix epoch.
fn current_timestamp_millis() -> HermesResult<String> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| HermesError::Protocol("system clock is before the Unix epoch".to_owned()))?;
    Ok(elapsed.as_millis().to_string())
}

/// Whether a timestamp is inside the bounded replay window around `now`.
fn timestamp_is_fresh(raw: &str, now: OffsetDateTime) -> bool {
    let Some(seconds) = parse_timestamp_secs(raw) else {
        return false;
    };
    let difference = (seconds - now.unix_timestamp()).unsigned_abs();
    difference <= u64::try_from(DINGTALK_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
}

/// Compute the URL-safe custom-robot signature for a timestamp.
fn signature_for_timestamp(secret: &str, timestamp: &str) -> HermesResult<String> {
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).map_err(|_| {
        HermesError::Config("dingtalk signing secret is not a valid HMAC key".to_owned())
    })?;
    mac.update(timestamp.as_bytes());
    mac.update(b"\n");
    mac.update(secret.as_bytes());
    Ok(base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes()))
}

/// Bounded TTL cache of verified callback digests for replay defense.
struct ReplayCache {
    /// Verified digests with their recording time.
    seen: HashMap<[u8; 32], Instant>,
    /// Test-only clock override for exercising TTL boundaries.
    #[cfg(test)]
    clock: Option<Instant>,
}

impl ReplayCache {
    /// Current cache time, honoring the test-only clock override.
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    fn now(&self) -> Instant {
        #[cfg(test)]
        {
            if let Some(clock) = self.clock {
                return clock;
            }
        }
        Instant::now()
    }

    /// Record a digest, evicting expired and oldest entries beyond capacity.
    fn record(&mut self, digest: [u8; 32]) {
        let now = self.now();
        self.seen
            .retain(|_, recorded| now.saturating_duration_since(*recorded) < REPLAY_CACHE_TTL);
        while self.seen.len() >= MAX_REPLAY_CACHE_ENTRIES {
            let Some(oldest) = self
                .seen
                .iter()
                .min_by_key(|(_, recorded)| **recorded)
                .map(|(digest, _)| *digest)
            else {
                break;
            };
            self.seen.remove(&oldest);
        }
        self.seen.insert(digest, now);
    }

    /// Whether a digest was recorded and is still inside the TTL.
    fn contains(&self, digest: &[u8; 32]) -> bool {
        let now = self.now();
        self.seen
            .get(digest)
            .is_some_and(|recorded| now.saturating_duration_since(*recorded) < REPLAY_CACHE_TTL)
    }

    /// Release a digest reserved by [`Self::record`] when the callback it
    /// belongs to turned out not to be admissible, so a legitimate retry of
    /// the same request is still accepted.
    fn forget(&mut self, digest: &[u8; 32]) {
        self.seen.remove(digest);
    }
}

/// Largest callback body accepted for parsing, in bytes.
const MAX_WEBHOOK_BODY_BYTES: usize = 64 * 1024;

/// Replay digest of a verified callback.
///
/// The signature covers only the timestamp and the secret, so on its own it
/// cannot tell two different callbacks signed in the same millisecond apart.
/// The digest therefore also covers the body and the timestamp as whole
/// seconds. See [`crate::callback_replay_digest`].
fn replay_digest(signature: &str, body: &[u8], timestamp: &str) -> [u8; 32] {
    crate::callback_replay_digest(signature, body, parse_timestamp_secs(timestamp))
}

/// Lock the replay cache, recovering from lock poisoning.
fn lock_replay_cache(cache: &Mutex<ReplayCache>) -> std::sync::MutexGuard<'_, ReplayCache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

/// DingTalk custom robot adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct DingTalkAdapter {
    /// Validated configuration.
    config: DingTalkConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Verified callback replay digests.
    replay_cache: Arc<Mutex<ReplayCache>>,
}

impl DingTalkAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: DingTalkConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.access_token = Zeroizing::new(validate_header_secret(
            "dingtalk access token",
            config.access_token.as_str(),
        )?);
        config.signing_secret =
            Zeroizing::new(validate_signing_secret(config.signing_secret.as_str())?);
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            replay_cache: Arc::new(Mutex::new(ReplayCache {
                seen: HashMap::new(),
                #[cfg(test)]
                clock: None,
            })),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &DingTalkConfig {
        &self.config
    }

    /// Reserve a verified callback, returning `false` when it is a replay.
    ///
    /// The reservation is made before the body is parsed so that two
    /// concurrent deliveries of one callback cannot both be admitted; a
    /// reservation whose callback is then refused as malformed is released
    /// again by the caller.
    fn accept_callback(&self, digest: [u8; 32]) -> bool {
        let mut cache = lock_replay_cache(&self.replay_cache);
        if cache.contains(&digest) {
            return false;
        }
        cache.record(digest);
        true
    }

    /// Release a callback reservation whose body could not be admitted.
    fn release_callback(&self, digest: &[u8; 32]) {
        lock_replay_cache(&self.replay_cache).forget(digest);
    }

    /// Generate the request signature for an explicit millisecond timestamp.
    pub fn sign_timestamp(&self, timestamp: &str) -> HermesResult<String> {
        let timestamp = timestamp.trim();
        if parse_timestamp_millis(timestamp).is_none() {
            return Err(HermesError::Validation(
                "dingtalk timestamp must be 13-digit milliseconds since the Unix epoch".to_owned(),
            ));
        }
        signature_for_timestamp(self.config.signing_secret.as_str(), timestamp)
    }

    /// Verify a timestamped callback signature at an explicit `now`.
    ///
    /// This deterministic form is useful for clock-controlled callers and
    /// tests. Invalid Base64, a stale timestamp, an empty value, and a digest
    /// mismatch all return `false`.
    pub fn verify_signature_at(
        &self,
        timestamp: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let signature = signature.trim();
        if signature.is_empty() || signature.len() > MAX_SIGNATURE_CHARS {
            return false;
        }
        if !timestamp_is_fresh(timestamp, now) {
            return false;
        }
        let Ok(provided) = base64::engine::general_purpose::STANDARD.decode(signature) else {
            return false;
        };
        let Ok(expected_b64) =
            signature_for_timestamp(self.config.signing_secret.as_str(), timestamp.trim())
        else {
            return false;
        };
        let Ok(expected) = base64::engine::general_purpose::STANDARD.decode(expected_b64) else {
            return false;
        };
        Redactor::constant_time_eq(&expected, provided.as_slice())
    }

    /// Verify a timestamped callback signature using the current clock.
    pub fn verify_webhook_signature(&self, timestamp: &str, signature: &str) -> bool {
        self.verify_signature_at(timestamp, signature, OffsetDateTime::now_utc())
    }

    /// Alias for [`DingTalkAdapter::verify_webhook_signature`].
    pub fn verify_signature(&self, timestamp: &str, signature: &str) -> bool {
        self.verify_webhook_signature(timestamp, signature)
    }

    /// Verify a timestamped callback signature and parse its events at an
    /// explicit `now`.
    ///
    /// This is the native signed-webhook entry point: the `timestamp` and
    /// `sign` values are verified first (constant-time digest comparison
    /// bounded to [`DINGTALK_MAX_CLOCK_SKEW_SECS`]), the verified
    /// `(timestamp, signature)` tuple is recorded in a bounded replay cache,
    /// and only a verified, non-replayed payload is parsed into inbound
    /// messages.
    ///
    /// Callers that still hold the raw request body should prefer
    /// [`Self::verify_and_parse_webhook_bytes_at`], which refuses an
    /// unsigned request before reading the body at all.
    ///
    /// # Errors
    /// Returns a security refusal when the signature does not verify or the
    /// callback replays an already-verified tuple.
    pub fn verify_and_parse_webhook_at(
        &self,
        payload: &Value,
        timestamp: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<Vec<InboundMessage>> {
        let Ok(body) = serde_json::to_vec(payload) else {
            return Err(HermesError::Validation(
                "dingtalk callback body could not be encoded".to_owned(),
            ));
        };
        self.admit_signed_callback(&body, Some(payload), timestamp, signature, now)
    }

    /// Verify a timestamped callback signature and parse its raw body at an
    /// explicit `now`.
    ///
    /// The signature is verified before the body is looked at, so a request
    /// that was not signed with the configured secret is refused without any
    /// of its bytes being parsed. The body is then bounded and parsed, and
    /// the callback is admitted only once: its reservation is released again
    /// when the body turns out to be malformed, so the sender's legitimate
    /// retry is still accepted.
    ///
    /// # Errors
    /// Returns a security refusal when the signature does not verify or the
    /// callback replays an already-verified one, and a validation refusal
    /// when the body is oversized or is not valid JSON.
    pub fn verify_and_parse_webhook_bytes_at(
        &self,
        body: &[u8],
        timestamp: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<Vec<InboundMessage>> {
        self.admit_signed_callback(body, None, timestamp, signature, now)
    }

    /// Verify a timestamped callback signature and parse its raw body using
    /// the current clock.
    ///
    /// # Errors
    /// See [`Self::verify_and_parse_webhook_bytes_at`].
    pub fn verify_and_parse_webhook_bytes(
        &self,
        body: &[u8],
        timestamp: &str,
        signature: &str,
    ) -> HermesResult<Vec<InboundMessage>> {
        self.verify_and_parse_webhook_bytes_at(
            body,
            timestamp,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify, deduplicate, and parse one signed callback.
    ///
    /// `body` is what the replay key covers; `parsed` supplies the same
    /// content when the caller already decoded it.
    fn admit_signed_callback(
        &self,
        body: &[u8],
        parsed: Option<&Value>,
        timestamp: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<Vec<InboundMessage>> {
        if !self.verify_signature_at(timestamp, signature, now) {
            return Err(HermesError::Security(
                "dingtalk callback signature verification failed".to_owned(),
            ));
        }
        let digest = replay_digest(signature.trim(), body, timestamp.trim());
        if !self.accept_callback(digest) {
            return Err(HermesError::Security(
                "dingtalk callback was already verified and cannot be replayed".to_owned(),
            ));
        }
        let admitted = || -> HermesResult<Vec<InboundMessage>> {
            if body.len() > MAX_WEBHOOK_BODY_BYTES {
                return Err(HermesError::Validation(format!(
                    "dingtalk callback body must be at most {MAX_WEBHOOK_BODY_BYTES} bytes"
                )));
            }
            if let Some(payload) = parsed {
                self.parse_inbound_events(payload)
            } else {
                let payload: Value = serde_json::from_slice(body).map_err(|_| {
                    HermesError::Validation("dingtalk callback body is not valid JSON".to_owned())
                })?;
                self.parse_inbound_events(&payload)
            }
        };
        match admitted() {
            Ok(messages) => Ok(messages),
            Err(error) => {
                self.release_callback(&digest);
                Err(error)
            }
        }
    }

    /// Verify a timestamped callback signature and parse its events using the
    /// current clock.
    ///
    /// # Errors
    /// Returns a security refusal when the signature does not verify or the
    /// callback replays an already-verified tuple.
    pub fn verify_and_parse_webhook(
        &self,
        payload: &Value,
        timestamp: &str,
        signature: &str,
    ) -> HermesResult<Vec<InboundMessage>> {
        self.verify_and_parse_webhook_at(payload, timestamp, signature, OffsetDateTime::now_utc())
    }

    /// Parse DingTalk callback payloads into inbound text messages.
    ///
    /// The parser accepts a single object or an array. It requires a valid
    /// conversation id, a valid staff sender id, and nonempty text content.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if let Some(items) = payload.as_array() {
            for item in items {
                Self::parse_one_event(item, &mut messages);
            }
        } else {
            Self::parse_one_event(payload, &mut messages);
        }
        Ok(messages)
    }

    /// Alias for [`DingTalkAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`DingTalkAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one callback object, skipping malformed or unsupported events.
    fn parse_one_event(payload: &Value, messages: &mut Vec<InboundMessage>) {
        let conversation = payload
            .get("conversationId")
            .or_else(|| payload.pointer("/conversation/conversationId"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_dingtalk_conversation_id(raw).ok());
        let sender = payload
            .get("senderStaffId")
            .or_else(|| payload.get("staffId"))
            .or_else(|| payload.get("senderId"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_dingtalk_staff_id(raw).ok());
        let text = payload
            .get("text")
            .and_then(|value| value.get("content"))
            .or_else(|| payload.get("content"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let (Some(conversation), Some(sender), Some(text)) = (conversation, sender, text) else {
            return;
        };
        messages.push(InboundMessage {
            platform: DINGTALK_PLATFORM.to_owned(),
            channel_id: conversation.to_owned(),
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: dingtalk_timestamp(
                payload.get("createAt").or_else(|| payload.get("timestamp")),
            ),
        });
    }

    /// Alias for [`DingTalkAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound DingTalk message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(DINGTALK_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{DINGTALK_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(DINGTALK_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(DINGTALK_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(DINGTALK_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(DINGTALK_PLATFORM, sender_id, code)
    }

    /// Send text to a validated conversation through the custom robot webhook.
    pub async fn send_message(&self, conversation_id: &str, text: &str) -> HermesResult<()> {
        let conversation_id = validate_dingtalk_conversation_id(conversation_id)?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        validate_signing_secret(self.config.signing_secret.as_str())?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "dingtalk outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, DINGTALK_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "dingtalk outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let timestamp = current_timestamp_millis()?;
        let signature = self.sign_timestamp(&timestamp)?;
        let endpoint = build_signed_url(
            &base,
            self.config.access_token.as_str(),
            &timestamp,
            &signature,
        )?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "msgtype": "text",
                "conversationId": conversation_id,
                "text": { "content": chunk.as_str() },
            });
            let response = client
                .post(url.as_str())
                .json(&payload)
                .send()
                .await
                .map_err(|error| dingtalk_transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_dingtalk_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "dingtalk robot send returned HTTP {status}: {preview}"
                )));
            }
            let body = read_error_body_bounded(response, MAX_APPLICATION_BODY_BYTES).await;
            if let Some(code) = application_error_code(&body, "errcode") {
                return Err(HermesError::Provider(format!(
                    "dingtalk robot send returned application errcode {code}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`DingTalkAdapter::send_message`].
    pub async fn send_text(&self, conversation_id: &str, text: &str) -> HermesResult<()> {
        self.send_message(conversation_id, text).await
    }
}

impl fmt::Debug for DingTalkAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DingTalkAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for DingTalkAdapter {
    fn platform(&self) -> &str {
        DINGTALK_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, DINGTALK_PLATFORM)?;
        validate_dingtalk_conversation_id(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Build the custom robot webhook endpoint with millisecond-signed query parameters.
fn build_signed_url(
    api_base: &str,
    access_token: &str,
    timestamp: &str,
    signature: &str,
) -> HermesResult<Url> {
    if parse_timestamp_millis(timestamp).is_none() {
        return Err(HermesError::Validation(
            "dingtalk signed URL timestamp must be 13-digit milliseconds since the Unix epoch"
                .to_owned(),
        ));
    }
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "dingtalk API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "dingtalk API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["robot", "send"]);
    drop(segments);
    url.query_pairs_mut()
        .append_pair("access_token", access_token)
        .append_pair("timestamp", timestamp)
        .append_pair("sign", signature);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn dingtalk_transport_error(error: reqwest::Error, config: &DingTalkConfig) -> HermesError {
    let detail = scrub_dingtalk_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("dingtalk send transport failure: {detail}"))
}

/// Scrub both credentials and generic secret shapes from a bounded preview.
fn scrub_dingtalk_error(raw: &str, config: &DingTalkConfig) -> String {
    let mut stripped = raw.to_owned();
    if !config.access_token.is_empty() {
        stripped = stripped.replace(config.access_token.as_str(), "[REDACTED]");
    }
    if !config.signing_secret.is_empty() {
        stripped = stripped.replace(config.signing_secret.as_str(), "[REDACTED]");
    }
    scrub_error_preview(&stripped, "")
}

/// Parse a DingTalk millisecond timestamp, falling back to the current clock.
fn dingtalk_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let millis = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    millis
        .and_then(|value| {
            let seconds = if value >= 1_000_000_000_000 {
                value.checked_div(1_000)?
            } else {
                value
            };
            OffsetDateTime::from_unix_timestamp(seconds).ok()
        })
        .unwrap_or_else(OffsetDateTime::now_utc)
}

/// Parse a bounded authenticated callback batch for gateway dispatch.
///
/// Native IDs must be present and are scoped by conversation for replay
/// protection. Invalid timestamps, identities, and text are rejected.
///
/// # Errors
/// Returns `TooManyItems` when a callback batch exceeds the inspection cap.
pub fn parse_gateway_webhook(payload: &Value) -> crate::webhook::WebhookParseResult {
    let mut messages = Vec::new();
    if let Some(items) = payload.as_array() {
        if items.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
            return Err(crate::webhook::WebhookParseError::TooManyItems);
        }
        for item in items {
            if let Some(message) = parse_gateway_message(item) {
                messages.push(message);
                if messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES {
                    break;
                }
            }
        }
    } else if let Some(message) = parse_gateway_message(payload) {
        messages.push(message);
    }
    Ok(messages)
}

fn parse_gateway_message(payload: &Value) -> Option<crate::webhook::InboundWebhook> {
    let conversation = payload
        .get("conversationId")
        .or_else(|| payload.pointer("/conversation/conversationId"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_dingtalk_conversation_id(raw).ok())?;
    let sender_id = payload
        .get("senderStaffId")
        .or_else(|| payload.get("staffId"))
        .or_else(|| payload.get("senderId"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_dingtalk_staff_id(raw).ok())?;
    let text = crate::webhook::bounded_text(
        payload
            .get("text")
            .and_then(|value| value.get("content"))
            .or_else(|| payload.get("content")),
    )?;
    let timestamp = crate::webhook::strict_unix_millis(
        payload.get("createAt").or_else(|| payload.get("timestamp")),
    )?;
    let event_id = crate::webhook::scoped_event_id(
        conversation,
        payload.get("msgId").or_else(|| payload.get("messageId")),
    )?;
    let chat_type = match payload.get("conversationType").and_then(Value::as_str) {
        Some("1") => "dm",
        Some("2") | None => "group",
        Some(_) => return None,
    };
    Some(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id.to_owned()),
        channel_id: Some(conversation.to_owned()),
        chat_type: Some(chat_type.to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some(chat_type)),
        event_id: Some(event_id),
        text: text.to_owned(),
        timestamp,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use axum::http::StatusCode;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without resembling a production key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> DingTalkAdapter {
        let config = DingTalkConfig::new(test_secret("token"), test_secret("secret")).unwrap();
        DingTalkAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter used by outbound delivery tests.
    fn loopback_adapter(server: &MockServer) -> DingTalkAdapter {
        let config = DingTalkConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("token"),
            test_secret("secret"),
            true,
        )
        .unwrap();
        DingTalkAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Install a deterministic replay-cache clock for TTL-boundary tests.
    fn set_replay_cache_clock(adapter: &DingTalkAdapter, clock: Instant) {
        lock_replay_cache(&adapter.replay_cache).clock = Some(clock);
    }

    #[test]
    fn identifiers_reject_injection_and_oversize_values() {
        assert_eq!(
            validate_dingtalk_conversation_id(" cid-123_ABC ").unwrap(),
            "cid-123_ABC"
        );
        assert_eq!(validate_dingtalk_staff_id("staff_42").unwrap(), "staff_42");
        let oversized = "a".repeat(DINGTALK_MAX_ID_BYTES + 1);
        for bad in [
            "",
            "   ",
            "../staff",
            "cid/1",
            "cid 1",
            "cid\n1",
            "cid?token=1",
            "cid#fragment",
            oversized.as_str(),
        ] {
            assert!(
                validate_dingtalk_conversation_id(bad).is_err(),
                "conversation accepted: {bad:?}"
            );
            assert!(
                validate_dingtalk_staff_id(bad).is_err(),
                "staff accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_and_credential_bearing_urls() {
        let userinfo = format!("https://{}", ["user:pw", "dingtalk.example.org"].join("@"));
        for bad in [
            "",
            "http://dingtalk.example.org",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "https://127.0.0.1",
            "ftp://dingtalk.example.org",
            "https://dingtalk.example.org?token=1",
            "https://dingtalk.example.org#fragment",
            userinfo.as_str(),
        ] {
            assert!(
                DingTalkConfig::new_with_private_access(
                    bad,
                    test_secret("token"),
                    test_secret("secret"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let config = DingTalkConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_secret("token"),
            test_secret("secret"),
            true,
        )
        .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        assert!(config.has_credentials());
        assert!(
            DingTalkAdapter::new(config.with_private_access(false), test_secret("pairing"))
                .is_err()
        );
    }

    #[test]
    fn credentials_are_validated_and_redacted_from_debug() {
        let token = test_secret("token");
        let secret = test_secret("secret");
        let config = DingTalkConfig::new(&token, &secret).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&secret), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = DingTalkAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&secret), "{rendered}");
        assert!(DingTalkConfig::new(format!("bad\n{}", test_secret("token")), &secret).is_err());
        assert!(DingTalkConfig::new(&token, format!("bad\r\n{}", test_secret("secret"))).is_err());
    }

    #[test]
    fn signatures_accept_fresh_values_and_reject_tampering_and_replay() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let secret = test_secret("secret");
        let signature = signature_for_timestamp(&secret, &timestamp).unwrap();
        assert!(adapter.verify_signature_at(&timestamp, &signature, now));
        assert!(adapter.verify_signature_at(&timestamp, &format!("  {signature} "), now));
        assert!(!adapter.verify_signature_at(&timestamp, "not-base64", now));
        assert!(!adapter.verify_signature_at(&timestamp, "", now));
        assert!(!adapter.verify_signature_at(&timestamp, &signature.repeat(8), now));
        assert!(!adapter.verify_signature_at("1700000001", &signature, now));
        let stale = (now.unix_timestamp() - DINGTALK_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = signature_for_timestamp(&secret, &stale).unwrap();
        assert!(!adapter.verify_signature_at(&stale, &stale_signature, now));
        let future = (now.unix_timestamp() + DINGTALK_MAX_CLOCK_SKEW_SECS + 1).to_string();
        let future_signature = signature_for_timestamp(&secret, &future).unwrap();
        assert!(!adapter.verify_signature_at(&future, &future_signature, now));
        let millis = format!("{}000", now.unix_timestamp());
        let millis_signature = adapter.sign_timestamp(&millis).unwrap();
        assert!(adapter.verify_signature_at(&millis, &millis_signature, now));
        assert!(adapter.sign_timestamp(&timestamp).is_err());
        assert!(adapter.sign_timestamp("170000000000").is_err());
    }

    #[test]
    fn verified_webhooks_parse_once_and_reject_replays() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let secret = test_secret("secret");
        let signature = signature_for_timestamp(&secret, &timestamp).unwrap();
        let payload = serde_json::json!({
            "conversationId": "cid-1",
            "senderStaffId": "staff-1",
            "text": { "content": "hello" },
        });
        let messages = adapter
            .verify_and_parse_webhook_at(&payload, &timestamp, &signature, now)
            .unwrap();
        assert_eq!(messages.len(), 1);
        let replay = adapter
            .verify_and_parse_webhook_at(&payload, &timestamp, &signature, now)
            .unwrap_err();
        assert!(matches!(replay, HermesError::Security(_)), "{replay}");
        // A signature minted for a different timestamp is not a replay.
        let later = (now.unix_timestamp() + 1).to_string();
        let later_signature = signature_for_timestamp(&secret, &later).unwrap();
        let messages = adapter
            .verify_and_parse_webhook_at(&payload, &later, &later_signature, now)
            .unwrap();
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn raw_webhook_signature_is_verified_before_the_body_is_parsed() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let secret = test_secret("secret");
        let signature = signature_for_timestamp(&secret, &timestamp).unwrap();
        let valid =
            br#"{"conversationId":"cid-1","senderStaffId":"staff-1","text":{"content":"hello"}}"#;

        // A request signed with another secret is refused as a signature
        // failure although its body is not JSON: the signature is checked
        // before any of the body is read.
        let mis_signed = signature_for_timestamp("another-secret", &timestamp).unwrap();
        let error = adapter
            .verify_and_parse_webhook_bytes_at(b"not json at all", &timestamp, &mis_signed, now)
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("signature")),
            "{error}"
        );

        // An oversized body is refused without being parsed.
        let oversized = vec![b'x'; MAX_WEBHOOK_BODY_BYTES + 1];
        let error = adapter
            .verify_and_parse_webhook_bytes_at(&oversized, &timestamp, &signature, now)
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // A signed body that is not JSON is a validation refusal, and it does
        // not consume the callback: the sender's corrected retry is accepted.
        let error = adapter
            .verify_and_parse_webhook_bytes_at(b"{not json", &timestamp, &signature, now)
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let messages = adapter
            .verify_and_parse_webhook_bytes_at(valid, &timestamp, &signature, now)
            .unwrap();
        assert_eq!(messages.len(), 1);
        // Delivering that callback again is a replay.
        assert!(matches!(
            adapter.verify_and_parse_webhook_bytes_at(valid, &timestamp, &signature, now),
            Err(HermesError::Security(_))
        ));

        // The signature covers no part of the body, so another body under the
        // same signature is another callback rather than a replay.
        let other =
            br#"{"conversationId":"cid-1","senderStaffId":"staff-1","text":{"content":"second"}}"#;
        let messages = adapter
            .verify_and_parse_webhook_bytes_at(other, &timestamp, &signature, now)
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_ne!(messages[0].text, "hello");
    }

    #[test]
    fn replay_ttl_covers_the_full_inclusive_timestamp_window() {
        let adapter = default_adapter();
        let timestamp_secs = 1_700_000_000_i64;
        let timestamp = timestamp_secs.to_string();
        let secret = test_secret("secret");
        let signature = signature_for_timestamp(&secret, &timestamp).unwrap();
        let payload = serde_json::json!({
            "conversationId": "cid-1",
            "senderStaffId": "staff-1",
            "text": { "content": "hello" },
        });
        let first_seen = Instant::now();
        set_replay_cache_clock(&adapter, first_seen);

        let earliest =
            OffsetDateTime::from_unix_timestamp(timestamp_secs - DINGTALK_MAX_CLOCK_SKEW_SECS)
                .unwrap();
        let accepted = adapter
            .verify_and_parse_webhook_at(&payload, &timestamp, &signature, earliest)
            .unwrap();
        assert_eq!(accepted.len(), 1);

        // At the latest still-fresh instant the cache must retain the digest.
        let last_fresh =
            OffsetDateTime::from_unix_timestamp(timestamp_secs + DINGTALK_MAX_CLOCK_SKEW_SECS)
                .unwrap();
        set_replay_cache_clock(
            &adapter,
            first_seen
                + Duration::from_secs(u64::try_from(DINGTALK_MAX_CLOCK_SKEW_SECS).unwrap() * 2),
        );
        let replay = adapter
            .verify_and_parse_webhook_at(&payload, &timestamp, &signature, last_fresh)
            .unwrap_err();
        assert!(
            matches!(&replay, HermesError::Security(message) if message.contains("already verified")),
            "{replay}"
        );

        let stale =
            OffsetDateTime::from_unix_timestamp(timestamp_secs + DINGTALK_MAX_CLOCK_SKEW_SECS + 1)
                .unwrap();
        let stale_replay = adapter
            .verify_and_parse_webhook_at(&payload, &timestamp, &signature, stale)
            .unwrap_err();
        assert!(
            matches!(
                &stale_replay,
                HermesError::Security(message) if message.contains("signature verification failed")
            ),
            "{stale_replay}"
        );
    }

    #[test]
    fn inbound_parser_skips_malformed_and_injected_events() {
        let adapter = default_adapter();
        let payload = serde_json::json!([
            {
                "conversationId": "cid-1",
                "senderStaffId": "staff-1",
                "createAt": 1_700_000_000_000_i64,
                "text": { "content": "hello" }
            },
            {
                "conversationId": "../bad",
                "senderStaffId": "staff-1",
                "text": { "content": "bad" }
            },
            {
                "conversationId": "cid-2",
                "senderStaffId": "staff 2",
                "text": { "content": "bad" }
            },
            { "conversationId": "cid-3", "senderStaffId": "staff-3", "text": {} }
        ]);
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, DINGTALK_PLATFORM);
        assert_eq!(messages[0].channel_id, "cid-1");
        assert_eq!(messages[0].sender_id, "staff-1");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "events": [] }))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(DINGTALK_PLATFORM, "cid-1", "staff-1", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("staff-1"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("staff-1", &code).unwrap();
        assert!(adapter.is_authorized("staff-1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("staff-2", &code).is_err());
        let foreign = InboundMessage::new("other", "cid-1", "staff-1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in ["", " ", "../chat", "chat/1", "chat?x=1"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message = OutboundMessage::new(DINGTALK_PLATFORM, "cid-1", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_utf8_text_and_signs_each_batch() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!(
            "{}{}",
            "a".repeat(DINGTALK_MAX_MESSAGE_CHARS - 1),
            "é".repeat(2)
        );
        adapter.send_message("cid-1", &text).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/robot/send");
            assert_eq!(call.body["msgtype"], "text");
            assert_eq!(call.body["conversationId"], "cid-1");
        }
        let joined: String = calls
            .iter()
            .map(|call| call.body["text"]["content"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
        assert_eq!(
            calls[0].body["text"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            DINGTALK_MAX_MESSAGE_CHARS
        );
    }

    #[tokio::test]
    async fn signed_robot_request_timestamp_is_milliseconds() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        adapter.send_message("cid-1", "hello").await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        let query = calls[0].query.as_deref().unwrap();
        let pairs: std::collections::HashMap<String, String> =
            url::form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect();
        let timestamp = pairs.get("timestamp").unwrap();
        assert!(
            timestamp.len() >= 13,
            "timestamp is not millisecond precision: {timestamp}"
        );
        let millis = timestamp.parse::<u128>().unwrap();
        assert!(
            millis >= 1_000_000_000_000,
            "timestamp is not milliseconds since the Unix epoch: {millis}"
        );
        let signature = adapter.sign_timestamp(timestamp).unwrap();
        assert_eq!(pairs.get("sign"), Some(&signature));
    }

    #[tokio::test]
    async fn send_fails_closed_on_nonzero_errcode_and_accepts_zero() {
        let server = MockServer::spawn_with_body(
            StatusCode::OK,
            r#"{"errcode":310000,"errmsg":"invalid sign"}"#,
        )
        .await;
        let adapter = loopback_adapter(&server);
        let error = adapter.send_message("cid-1", "hello").await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("310000"), "{error}");
        assert_eq!(server.captured().len(), 1);

        let server =
            MockServer::spawn_with_body(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
        let adapter = loopback_adapter(&server);
        adapter.send_message("cid-1", "hello").await.unwrap();
        assert_eq!(server.captured().len(), 1);
    }

    #[tokio::test]
    async fn send_trims_empty_text_and_rejects_oversize_batches() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        adapter.send_text("cid-1", "   ").await.unwrap();
        assert_eq!(server.captured().len(), 0);
        let oversized = "a".repeat(MAX_OUTBOUND_BYTES + 1);
        assert!(adapter.send_message("cid-1", &oversized).await.is_err());
        let too_many = format!("{} ", "a".repeat(DINGTALK_MAX_MESSAGE_CHARS).repeat(33));
        assert!(adapter.send_message("cid-1", &too_many).await.is_err());
        assert_eq!(server.captured().len(), 0);
    }

    #[test]
    fn signed_url_preserves_path_and_escapes_query_values() {
        let url = build_signed_url(
            "https://example.org/bridge/",
            "tok+/=",
            "1700000000000",
            "sig+/=",
        )
        .unwrap();
        assert_eq!(url.path(), "/bridge/robot/send");
        assert_eq!(url.scheme(), "https");
        let pairs: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("access_token").map(String::as_str),
            Some("tok+/=")
        );
        assert_eq!(pairs.get("sign").map(String::as_str), Some("sig+/="));
        assert_eq!(
            pairs.get("timestamp").map(String::as_str),
            Some("1700000000000")
        );
        assert!(
            build_signed_url(
                "https://example.org/bridge/",
                test_secret("token").as_str(),
                "1700000000",
                "sig",
            )
            .is_err()
        );
    }
}
