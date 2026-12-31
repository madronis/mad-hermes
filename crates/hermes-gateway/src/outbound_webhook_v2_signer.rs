//! Outbound webhook V2 signatures for Hermes-to-Hermes delivery.
//!
//! Inbound routes accept the timestamp-bound generic V2 scheme: a hex
//! HMAC-SHA256 over `"<timestamp>.<body>"`. A receiver identifies a delivery
//! by that signed timestamp and body, so a retry must carry the exact same
//! signature. This module signs a delivery once when sending starts, keeps the
//! delivery id stable across attempts, and verifies with a constant-time MAC
//! comparison. The body-only GitHub-style signature remains available for
//! existing third-party receivers.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use hermes_security::redact::{WebhookSecret as RedactWebhookSecret, redact_webhook_body};
use hmac::{Hmac, Mac};
use sha2::Sha256;
use time::OffsetDateTime;
use zeroize::Zeroizing;

type HmacSha256 = Hmac<Sha256>;

/// Header carrying the Unix timestamp used in the V2 signature.
pub const HEADER_TIMESTAMP: &str = "X-Webhook-Timestamp";
/// Header carrying the generic V2 HMAC.
pub const HEADER_SIGNATURE_V2: &str = "X-Webhook-Signature-V2";
/// Header carrying the body-only GitHub-style HMAC.
pub const HEADER_BODY_SIGNATURE: &str = "X-Hermes-Signature-256";
/// Header carrying the event name.
pub const HEADER_EVENT: &str = "X-Hermes-Event";
/// Header carrying the sender's delivery id.
pub const HEADER_DELIVERY: &str = "X-Hermes-Delivery";
/// Header receivers may use to deduplicate requests by delivery id.
pub const HEADER_REQUEST_ID: &str = "X-Request-ID";
/// Maximum accepted distance between the signed timestamp and verifier clock.
pub const MAX_TIMESTAMP_SKEW_SECS: i64 = 300;
/// Outbound user agent.
pub const OUTBOUND_USER_AGENT: &str = "Hermes-Agent-Outbound-Webhook";
/// Maximum UTF-8 byte length of an event or delivery identifier.
pub const MAX_IDENTIFIER_BYTES: usize = 256;

/// A signer configuration error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignerError {
    /// The secret was empty.
    EmptySecret,
    /// The timestamp was not a canonical nonnegative Unix second value.
    InvalidTimestamp,
    /// The event name was empty, oversized, or control-bearing.
    InvalidEvent,
    /// The delivery id was empty, oversized, or control-bearing.
    InvalidDeliveryId,
}

impl fmt::Display for SignerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::EmptySecret => "webhook signing secret must not be empty",
            Self::InvalidTimestamp => "webhook timestamp must be a nonnegative Unix second value",
            Self::InvalidEvent => "webhook event name is invalid",
            Self::InvalidDeliveryId => "webhook delivery id is invalid",
        })
    }
}

impl std::error::Error for SignerError {}

/// A webhook signing secret with redacted diagnostics and zeroizing storage.
#[derive(Clone)]
pub struct WebhookSecret(Zeroizing<String>);

impl WebhookSecret {
    /// Construct a nonempty secret.
    pub fn new(secret: impl Into<String>) -> Result<Self, SignerError> {
        let secret = secret.into();
        if secret.is_empty() {
            return Err(SignerError::EmptySecret);
        }
        Ok(Self(Zeroizing::new(secret)))
    }

    fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl fmt::Debug for WebhookSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("WebhookSecret([REDACTED])")
    }
}

/// One outbound webhook signer.
#[derive(Clone)]
pub struct OutboundWebhookSigner {
    secret: WebhookSecret,
}

impl fmt::Debug for OutboundWebhookSigner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OutboundWebhookSigner")
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl OutboundWebhookSigner {
    /// Construct a signer from a nonempty secret.
    pub fn new(secret: impl Into<String>) -> Result<Self, SignerError> {
        Ok(Self {
            secret: WebhookSecret::new(secret)?,
        })
    }

    /// Sign one delivery at a caller-supplied Unix timestamp.
    ///
    /// This is the point at which a delivery gets its V2 timestamp and
    /// signature. The body is masked with the built-in webhook credential
    /// rules before either signature is computed. Retries send the returned
    /// delivery unchanged.
    pub fn sign_delivery_at(
        &self,
        event: impl Into<String>,
        delivery_id: impl Into<String>,
        body: Vec<u8>,
        timestamp_secs: i64,
    ) -> Result<SignedWebhookDelivery, SignerError> {
        self.sign_delivery_with_secrets_at(event, delivery_id, body, &[], timestamp_secs)
    }

    /// Sign one delivery at a caller-supplied Unix timestamp after masking
    /// `secrets` and the built-in credential rules out of `body`.
    ///
    /// Masking runs before both signatures are computed and before the body is
    /// stored, so a receiver verifies exactly the bytes that were sent.
    pub fn sign_delivery_with_secrets_at(
        &self,
        event: impl Into<String>,
        delivery_id: impl Into<String>,
        body: Vec<u8>,
        secrets: &[RedactWebhookSecret],
        timestamp_secs: i64,
    ) -> Result<SignedWebhookDelivery, SignerError> {
        let event = event.into();
        let delivery_id = delivery_id.into();
        if !valid_identifier(&event) {
            return Err(SignerError::InvalidEvent);
        }
        if !valid_identifier(&delivery_id) {
            return Err(SignerError::InvalidDeliveryId);
        }
        if timestamp_secs < 0 {
            return Err(SignerError::InvalidTimestamp);
        }
        let body = redact_for_signing(body, secrets);
        let timestamp = timestamp_secs.to_string();
        let signature_v2 = sign_v2_hex(self.secret.as_bytes(), &timestamp, &body)
            .ok_or(SignerError::InvalidTimestamp)?;
        let body_signature =
            sign_body_sha256_hex(self.secret.as_bytes(), &body).ok_or(SignerError::EmptySecret)?;
        let mut headers = BTreeMap::new();
        headers.insert("Content-Type".to_owned(), "application/json".to_owned());
        headers.insert("User-Agent".to_owned(), OUTBOUND_USER_AGENT.to_owned());
        headers.insert(HEADER_EVENT.to_owned(), event.clone());
        headers.insert(HEADER_DELIVERY.to_owned(), delivery_id.clone());
        headers.insert(HEADER_REQUEST_ID.to_owned(), delivery_id.clone());
        headers.insert(
            HEADER_BODY_SIGNATURE.to_owned(),
            format!("sha256={body_signature}"),
        );
        headers.insert(HEADER_TIMESTAMP.to_owned(), timestamp.clone());
        headers.insert(HEADER_SIGNATURE_V2.to_owned(), signature_v2);
        Ok(SignedWebhookDelivery {
            event,
            delivery_id,
            body,
            timestamp_secs,
            headers,
        })
    }

    /// Sign one delivery with the current wall clock.
    pub fn sign_delivery_now(
        &self,
        event: impl Into<String>,
        delivery_id: impl Into<String>,
        body: Vec<u8>,
    ) -> Result<SignedWebhookDelivery, SignerError> {
        self.sign_delivery_at(
            event,
            delivery_id,
            body,
            OffsetDateTime::now_utc().unix_timestamp(),
        )
    }

    /// Sign one delivery with the current wall clock after masking `secrets`
    /// and the built-in credential rules out of `body`.
    pub fn sign_delivery_with_secrets_now(
        &self,
        event: impl Into<String>,
        delivery_id: impl Into<String>,
        body: Vec<u8>,
        secrets: &[RedactWebhookSecret],
    ) -> Result<SignedWebhookDelivery, SignerError> {
        self.sign_delivery_with_secrets_at(
            event,
            delivery_id,
            body,
            secrets,
            OffsetDateTime::now_utc().unix_timestamp(),
        )
    }

    /// Verify this signer's secret against one signed delivery at `now_unix`.
    #[must_use]
    pub fn verify_delivery_at(&self, delivery: &SignedWebhookDelivery, now_unix: i64) -> bool {
        verify_headers_at(
            self.secret.as_bytes(),
            &delivery.body,
            &delivery.headers,
            now_unix,
        )
    }
}

/// One signed delivery, immutable across retry attempts.
#[derive(Clone)]
pub struct SignedWebhookDelivery {
    event: String,
    delivery_id: String,
    body: Vec<u8>,
    timestamp_secs: i64,
    headers: BTreeMap<String, String>,
}

impl fmt::Debug for SignedWebhookDelivery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignedWebhookDelivery")
            .field("event", &self.event)
            .field("delivery_id", &self.delivery_id)
            .field("timestamp_secs", &self.timestamp_secs)
            .field("body_len", &self.body.len())
            .field("headers", &"[REDACTED]")
            .finish()
    }
}

impl SignedWebhookDelivery {
    /// Event name.
    #[must_use]
    pub fn event(&self) -> &str {
        &self.event
    }

    /// Stable delivery id, also sent as `X-Request-ID`.
    #[must_use]
    pub fn delivery_id(&self) -> &str {
        &self.delivery_id
    }

    /// Raw request body.
    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// Unix timestamp covered by the V2 signature.
    #[must_use]
    pub const fn timestamp_secs(&self) -> i64 {
        self.timestamp_secs
    }

    /// Headers for this attempt and every retry of the same delivery.
    #[must_use]
    pub fn headers(&self) -> &BTreeMap<String, String> {
        &self.headers
    }

    /// Explicit retry spelling: the same immutable headers.
    #[must_use]
    pub fn headers_for_retry(&self) -> &BTreeMap<String, String> {
        &self.headers
    }
}

/// Build the canonical V2 signing input, `"<timestamp>.<body>"`.
#[must_use]
pub fn canonical_v2_signing_bytes(timestamp: &str, body: &[u8]) -> Vec<u8> {
    let mut signed =
        Vec::with_capacity(timestamp.len().saturating_add(1).saturating_add(body.len()));
    signed.extend_from_slice(timestamp.as_bytes());
    signed.push(b'.');
    signed.extend_from_slice(body);
    signed
}

/// Sign a caller-supplied V2 timestamp and body.
///
/// Returns `None` for an empty secret or a noncanonical timestamp.
#[must_use]
pub fn sign_v2_hex(secret: &[u8], timestamp: &str, body: &[u8]) -> Option<String> {
    if secret.is_empty() || !valid_timestamp(timestamp) {
        return None;
    }
    let mut mac = HmacSha256::new_from_slice(secret).ok()?;
    mac.update(&canonical_v2_signing_bytes(timestamp, body));
    Some(hex::encode(mac.finalize().into_bytes()))
}

/// Sign the raw body for the legacy GitHub-style header.
#[must_use]
pub fn sign_body_sha256_hex(secret: &[u8], body: &[u8]) -> Option<String> {
    if secret.is_empty() {
        return None;
    }
    let mut mac = HmacSha256::new_from_slice(secret).ok()?;
    mac.update(body);
    Some(hex::encode(mac.finalize().into_bytes()))
}

/// Verify a V2 signature with a constant-time MAC comparison.
///
/// The timestamp shape is checked before decoding; a malformed or
/// wrong-length signature fails without indexing into it.
#[must_use]
pub fn verify_v2_hex(secret: &[u8], timestamp: &str, body: &[u8], supplied: &str) -> bool {
    if secret.is_empty() || !valid_timestamp(timestamp) {
        return false;
    }
    let Ok(decoded) = hex::decode(supplied.trim()) else {
        return false;
    };
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return false;
    };
    mac.update(&canonical_v2_signing_bytes(timestamp, body));
    mac.verify_slice(&decoded).is_ok()
}

/// Verify V2 headers at a caller-supplied clock value.
///
/// Missing, malformed, expired, or future-dated timestamps fail closed. The
/// signature itself is compared through [`verify_v2_hex`].
#[must_use]
pub fn verify_headers_at(
    secret: &[u8],
    body: &[u8],
    headers: &BTreeMap<String, String>,
    now_unix: i64,
) -> bool {
    let Some(timestamp) = headers.get(HEADER_TIMESTAMP) else {
        return false;
    };
    let Some(signature) = headers.get(HEADER_SIGNATURE_V2) else {
        return false;
    };
    if !valid_timestamp(timestamp) {
        return false;
    }
    let Ok(signed_secs) = timestamp.parse::<i64>() else {
        return false;
    };
    if now_unix.abs_diff(signed_secs) > MAX_TIMESTAMP_SKEW_SECS.unsigned_abs() {
        return false;
    }
    verify_v2_hex(secret, timestamp, body, signature)
}

/// Verify V2 headers with the current wall clock.
#[must_use]
pub fn verify_headers_now(secret: &[u8], body: &[u8], headers: &BTreeMap<String, String>) -> bool {
    verify_headers_at(
        secret,
        body,
        headers,
        OffsetDateTime::now_utc().unix_timestamp(),
    )
}

fn valid_timestamp(timestamp: &str) -> bool {
    !timestamp.is_empty()
        && timestamp.len() <= 20
        && timestamp.bytes().all(|byte| byte.is_ascii_digit())
        && timestamp.parse::<i64>().is_ok()
}

fn valid_identifier(value: &str) -> bool {
    !value.trim().is_empty()
        && value.len() <= MAX_IDENTIFIER_BYTES
        && !value.chars().any(char::is_control)
}

/// Whether `body` is a JSON object carrying a field the webhook redactor masks.
fn carries_maskable_fields(body: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    value
        .as_object()
        .is_some_and(|map| map.contains_key("tool_input") || map.contains_key("extra"))
}

/// `body` with registered and built-in webhook credentials masked.
///
/// `redact_webhook_body` reserializes a JSON object, so a body without
/// `tool_input` or `extra` keeps its exact bytes and therefore its signature:
/// those are the only fields the redactor masks. A body that does carry them
/// is redacted before either signature is computed.
fn redact_for_signing(body: Vec<u8>, secrets: &[RedactWebhookSecret]) -> Vec<u8> {
    if !carries_maskable_fields(&body) {
        return body;
    }
    redact_webhook_body(&body, secrets).unwrap_or(body)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const SECRET: &str = "peer-secret";
    const TIMESTAMP: i64 = 1_700_000_000;
    const BODY: &[u8] = br#"{"event":"kanban_task_blocked","delivery_id":"delivery-1"}"#;
    const V2_VECTOR: &str = "c26cebcb4cd1464693110dd0d51972830f90b3737bafb1e494b796b550e120ec";
    const BODY_VECTOR: &str = "f2d952b8a8050470602058b491fe8f3b9f0515199300f9a3eabfe86d5fbae524";

    fn delivery() -> SignedWebhookDelivery {
        OutboundWebhookSigner::new(SECRET)
            .expect("signer")
            .sign_delivery_at(
                "kanban_task_blocked",
                "delivery-1",
                BODY.to_vec(),
                TIMESTAMP,
            )
            .expect("signed delivery")
    }

    #[test]
    fn signatures_match_fixed_vectors_and_headers() {
        let delivery = delivery();
        assert_eq!(
            sign_v2_hex(SECRET.as_bytes(), "1700000000", BODY).as_deref(),
            Some(V2_VECTOR)
        );
        assert_eq!(
            sign_body_sha256_hex(SECRET.as_bytes(), BODY).as_deref(),
            Some(BODY_VECTOR)
        );
        let headers = delivery.headers();
        assert_eq!(
            headers.get(HEADER_SIGNATURE_V2).map(String::as_str),
            Some(V2_VECTOR)
        );
        let expected_body_signature = format!("sha256={BODY_VECTOR}");
        assert_eq!(
            headers.get(HEADER_BODY_SIGNATURE).map(String::as_str),
            Some(expected_body_signature.as_str())
        );
        assert_eq!(
            headers.get(HEADER_TIMESTAMP).map(String::as_str),
            Some("1700000000")
        );
        assert_eq!(
            headers.get(HEADER_EVENT).map(String::as_str),
            Some("kanban_task_blocked")
        );
        assert_eq!(
            headers.get(HEADER_DELIVERY).map(String::as_str),
            Some("delivery-1")
        );
        assert_eq!(
            headers.get(HEADER_REQUEST_ID).map(String::as_str),
            Some("delivery-1")
        );
        assert_eq!(
            headers.get("Content-Type").map(String::as_str),
            Some("application/json")
        );
        assert_eq!(
            headers.get("User-Agent").map(String::as_str),
            Some(OUTBOUND_USER_AGENT)
        );
    }

    #[test]
    fn a_retried_delivery_keeps_its_signature_and_delivery_id() {
        let delivery = delivery();
        let first = delivery.headers_for_retry().clone();
        let second = delivery.headers_for_retry().clone();
        assert_eq!(first, second);
        assert_eq!(delivery.delivery_id(), "delivery-1");
        assert_eq!(
            first.get(HEADER_REQUEST_ID).map(String::as_str),
            Some(delivery.delivery_id())
        );
        let expected_timestamp = delivery.timestamp_secs().to_string();
        assert_eq!(
            first.get(HEADER_TIMESTAMP).map(String::as_str),
            Some(expected_timestamp.as_str())
        );
    }

    #[test]
    fn a_new_delivery_is_signed_once_at_its_attempt_timestamp() {
        let signer = OutboundWebhookSigner::new(SECRET).expect("signer");
        let first = signer
            .sign_delivery_at("event", "delivery-a", BODY.to_vec(), TIMESTAMP)
            .expect("first");
        let later = signer
            .sign_delivery_at(
                "event",
                "delivery-b",
                BODY.to_vec(),
                TIMESTAMP.saturating_add(10),
            )
            .expect("later");
        assert_ne!(
            first.headers().get(HEADER_SIGNATURE_V2),
            later.headers().get(HEADER_SIGNATURE_V2)
        );
        assert_eq!(first.delivery_id(), "delivery-a");
        assert_eq!(later.delivery_id(), "delivery-b");
    }

    #[test]
    fn verification_accepts_the_original_and_rejects_tampering() {
        let delivery = delivery();
        let signer = OutboundWebhookSigner::new(SECRET).expect("signer");
        assert!(signer.verify_delivery_at(&delivery, TIMESTAMP));
        assert!(verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            delivery.headers(),
            TIMESTAMP
        ));
        assert!(!verify_headers_at(
            SECRET.as_bytes(),
            b"different body",
            delivery.headers(),
            TIMESTAMP
        ));
        assert!(!verify_headers_at(
            b"different secret",
            delivery.body(),
            delivery.headers(),
            TIMESTAMP
        ));
        let signature = delivery
            .headers()
            .get(HEADER_SIGNATURE_V2)
            .expect("signature");
        assert!(verify_v2_hex(
            SECRET.as_bytes(),
            "1700000000",
            delivery.body(),
            &signature.to_ascii_uppercase()
        ));
        assert!(!verify_v2_hex(
            SECRET.as_bytes(),
            "1700000000",
            delivery.body(),
            "not-hex"
        ));
        assert!(!verify_v2_hex(
            SECRET.as_bytes(),
            "1700000000",
            delivery.body(),
            "00"
        ));
    }

    #[test]
    fn stale_or_future_timestamps_fail_closed() {
        let delivery = delivery();
        assert!(verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            delivery.headers(),
            TIMESTAMP + MAX_TIMESTAMP_SKEW_SECS
        ));
        assert!(!verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            delivery.headers(),
            TIMESTAMP + MAX_TIMESTAMP_SKEW_SECS + 1
        ));
        assert!(!verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            delivery.headers(),
            TIMESTAMP - MAX_TIMESTAMP_SKEW_SECS - 1
        ));
    }

    #[test]
    fn malformed_headers_and_timestamps_fail_closed() {
        let delivery = delivery();
        let mut headers = delivery.headers().clone();
        headers.remove(HEADER_TIMESTAMP);
        assert!(!verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            &headers,
            TIMESTAMP
        ));
        let mut headers = delivery.headers().clone();
        headers.insert(HEADER_TIMESTAMP.to_owned(), "not-a-time".to_owned());
        assert!(!verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            &headers,
            TIMESTAMP
        ));
        let mut headers = delivery.headers().clone();
        headers.remove(HEADER_SIGNATURE_V2);
        assert!(!verify_headers_at(
            SECRET.as_bytes(),
            delivery.body(),
            &headers,
            TIMESTAMP
        ));
    }

    #[test]
    fn empty_secret_and_invalid_identifiers_are_refused() {
        assert_eq!(
            OutboundWebhookSigner::new("").expect_err("empty secret"),
            SignerError::EmptySecret
        );
        let signer = OutboundWebhookSigner::new(SECRET).expect("signer");
        assert_eq!(
            signer
                .sign_delivery_at("", "delivery", BODY.to_vec(), TIMESTAMP)
                .expect_err("empty event"),
            SignerError::InvalidEvent
        );
        assert_eq!(
            signer
                .sign_delivery_at("event", "", BODY.to_vec(), TIMESTAMP)
                .expect_err("empty id"),
            SignerError::InvalidDeliveryId
        );
        assert_eq!(
            signer
                .sign_delivery_at("event", "delivery", BODY.to_vec(), -1)
                .expect_err("negative timestamp"),
            SignerError::InvalidTimestamp
        );
        assert!(!verify_v2_hex(b"", "1700000000", BODY, V2_VECTOR));
        assert!(sign_v2_hex(b"secret", "-1", BODY).is_none());
        assert!(sign_v2_hex(b"secret", "01x", BODY).is_none());
    }

    #[test]
    fn canonical_input_is_exactly_timestamp_dot_body() {
        let expected = format!("1700000000.{}", String::from_utf8_lossy(BODY));
        assert_eq!(
            canonical_v2_signing_bytes("1700000000", BODY).as_slice(),
            expected.as_bytes()
        );
        assert_eq!(
            delivery()
                .headers()
                .get(HEADER_SIGNATURE_V2)
                .map(String::len),
            Some(64)
        );
    }

    #[test]
    fn debug_redacts_secret_signatures_and_headers() {
        let signer = OutboundWebhookSigner::new(SECRET).expect("signer");
        let secret_debug = format!("{:?}", WebhookSecret::new(SECRET).expect("secret"));
        let signer_debug = format!("{signer:?}");
        let delivery_debug = format!("{:?}", delivery());
        for rendered in [secret_debug, signer_debug, delivery_debug] {
            assert!(rendered.contains("[REDACTED]"), "{rendered}");
            assert!(!rendered.contains(SECRET), "{rendered}");
            assert!(!rendered.contains(V2_VECTOR), "{rendered}");
            assert!(!rendered.contains(BODY_VECTOR), "{rendered}");
        }
    }

    #[test]
    fn sign_delivery_with_secrets_masks_tool_input_and_extra_before_signing() {
        let sample_fixture = concat!("wh-", "fixture-", "4f0c1d");
        let raw = serde_json::json!({
            "event": "tool_result",
            "delivery_id": "delivery-secrets",
            "tool_input": {
                "command": "curl https://deploy:hunter2@hooks.example.invalid/v1",
                "token": sample_fixture,
                "path": sample_fixture,
            },
            "extra": {
                "callback": "https://bot:tok-7788@hooks.example.invalid/cb",
                "note": "postgres://admin:s3cr3t@db.example.invalid/app",
                "label": sample_fixture,
                "attempt": 2,
            },
        });
        let raw = serde_json::to_vec(&raw).expect("raw body");
        let signer = OutboundWebhookSigner::new(SECRET).expect("signer");
        let delivery = signer
            .sign_delivery_with_secrets_at(
                "tool_result",
                "delivery-secrets",
                raw.clone(),
                &[RedactWebhookSecret::new(sample_fixture, "[REDACTED]")],
                TIMESTAMP,
            )
            .expect("signed delivery");
        let text = String::from_utf8(delivery.body().to_vec()).expect("utf-8 body");
        for leaked in [sample_fixture, "hunter2", "tok-7788", "s3cr3t"] {
            assert!(!text.contains(leaked), "{leaked} survived in {text}");
        }
        assert!(text.contains("[REDACTED]"), "{text}");
        let parsed: serde_json::Value = serde_json::from_str(&text).expect("JSON body");
        assert_eq!(
            parsed
                .get("delivery_id")
                .and_then(serde_json::Value::as_str),
            Some("delivery-secrets")
        );
        assert_eq!(
            parsed
                .pointer("/extra/attempt")
                .and_then(serde_json::Value::as_u64),
            Some(2)
        );
        assert!(signer.verify_delivery_at(&delivery, TIMESTAMP));

        let signature = delivery
            .headers()
            .get(HEADER_SIGNATURE_V2)
            .expect("signature");
        assert!(!verify_v2_hex(
            SECRET.as_bytes(),
            "1700000000",
            &raw,
            signature
        ));
        let body_signature = delivery
            .headers()
            .get(HEADER_BODY_SIGNATURE)
            .expect("body signature");
        let raw_signature =
            sign_body_sha256_hex(SECRET.as_bytes(), &raw).expect("raw body signature");
        assert_ne!(body_signature, &format!("sha256={raw_signature}"));
    }

    #[test]
    fn sign_delivery_at_masks_sensitive_fields_by_default() {
        let bearer = "sk-live-8b1c2d3e4f5061728394";
        let raw = serde_json::json!({
            "event": "tool_result",
            "delivery_id": "delivery-default",
            "tool_input": {
                "Authorization": format!("Bearer {bearer}"),
                "api_key": "plain-api-key-value",
                "url": "https://svc:pa55w0rd@api.example.invalid/run",
                "query": "list recent files",
                "limit": 5,
            },
            "extra": {
                "api_key": "extra-live-key-00112233",
                "note": "rotate at https://ops:hunter2@console.example.invalid/settings",
                "region": "us-east-1",
            },
        });
        let raw = serde_json::to_vec(&raw).expect("raw body");
        let signer = OutboundWebhookSigner::new(SECRET).expect("signer");
        let delivery = signer
            .sign_delivery_at("tool_result", "delivery-default", raw.clone(), TIMESTAMP)
            .expect("signed delivery");
        let text = String::from_utf8(delivery.body().to_vec()).expect("utf-8 body");
        for leaked in [
            bearer,
            "plain-api-key-value",
            "pa55w0rd",
            "hunter2",
            "extra-live-key-00112233",
        ] {
            assert!(!text.contains(leaked), "{leaked} survived in {text}");
        }
        let parsed: serde_json::Value = serde_json::from_str(&text).expect("JSON body");
        assert_eq!(
            parsed
                .pointer("/tool_input/query")
                .and_then(serde_json::Value::as_str),
            Some("list recent files")
        );
        assert_eq!(
            parsed
                .pointer("/tool_input/limit")
                .and_then(serde_json::Value::as_u64),
            Some(5)
        );
        assert_eq!(
            parsed
                .pointer("/extra/region")
                .and_then(serde_json::Value::as_str),
            Some("us-east-1")
        );
        assert_eq!(
            parsed
                .get("delivery_id")
                .and_then(serde_json::Value::as_str),
            Some("delivery-default")
        );
        assert!(signer.verify_delivery_at(&delivery, TIMESTAMP));

        let signature = delivery
            .headers()
            .get(HEADER_SIGNATURE_V2)
            .expect("signature");
        assert!(!verify_v2_hex(
            SECRET.as_bytes(),
            "1700000000",
            &raw,
            signature
        ));
    }
}
