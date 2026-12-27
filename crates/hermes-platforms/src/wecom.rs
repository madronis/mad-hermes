//! WeCom (WeChat Work / Enterprise WeChat) adapter.
//!
//! [`WecomAdapter`] verifies encrypted callback signatures and delivers text
//! through the WeCom message API:
//!
//! - `msg_signature` is a pure-Rust RFC 3174 SHA-1 digest over the sorted
//!   token, timestamp, nonce, and encrypted message, compared with
//!   [`Redactor::constant_time_eq`];
//! - encrypted XML callbacks authenticate `<Encrypt>` before AES-256-CBC
//!   decryption with the configured `encoding_aes_key`, verify the inner
//!   receive id in constant time, and use the vendor's 32-byte PKCS#7 frame;
//!   plaintext JSON callbacks remain available when no encoding key is set;
//! - timestamps are bounded to `WECOM_MAX_CLOCK_SKEW_SECS` seconds, verified
//!   callbacks are deduplicated through a bounded replay cache, and callback
//!   XML is scanned by a strict depth-1 parser that skips comments and CDATA
//!   without smuggling, rejects nested child elements and `DOCTYPE`/`ENTITY`
//!   declarations;
//! - `touser`, `toparty`, and `chatid` values use strict bounded grammars;
//! - the API base is SSRF-validated, resolved, and address-pinned with
//!   redirects disabled; the corp secret and access token are [`zeroize::Zeroizing`],
//!   and fetched tokens are cached with a single-flight refresh;
//! - inbound senders are admitted only through a [`hermes_security::PairingGate`].

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::HeaderValue;
use serde_json::Value;
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text_bytes;
use crate::{
    MAX_APPLICATION_BODY_BYTES, MAX_ERROR_BODY_BYTES, PairingAuth, application_error_code,
    pinned_http_client, read_error_body_bounded, resolve_and_validate, sanitize_url_error,
    scrub_error_preview, scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const WECOM_PLATFORM: &str = "wecom";

/// Default WeCom API origin.
pub const DEFAULT_WECOM_API_BASE: &str = "https://qyapi.weixin.qq.com";

/// Maximum size of one outbound text chunk, the limit the WeCom API enforces
/// on the UTF-8 encoding of the text.
pub const WECOM_MAX_MESSAGE_BYTES: usize = 2_048;

/// Outbound text limit named by the character count earlier callers counted in.
/// Chunks are cut to [`WECOM_MAX_MESSAGE_BYTES`]; a chunk of this many
/// characters only fits while every one of them is a single byte.
pub const WECOM_MAX_MESSAGE_CHARS: usize = WECOM_MAX_MESSAGE_BYTES;

/// Maximum accepted callback clock skew, in seconds.
pub const WECOM_MAX_CLOCK_SKEW_SECS: i64 = 300;

/// Maximum user, party, or chat identifier length, in bytes.
pub const WECOM_MAX_ID_BYTES: usize = 256;

/// Maximum callback XML size, in bytes.
pub const WECOM_MAX_WEBHOOK_BYTES: usize = 64 * 1024;

/// Maximum verified callback digests retained for replay defense.
const MAX_REPLAY_CACHE_ENTRIES: usize = 4_096;

/// How long a verified callback digest blocks replays (both clock-skew
/// windows plus one second, covering a timestamp accepted at either edge).
const REPLAY_CACHE_TTL: Duration =
    Duration::from_secs(WECOM_MAX_CLOCK_SKEW_SECS.unsigned_abs() * 2 + 1);

/// Provider errcodes indicating an expired or invalid access token.
const EXPIRED_TOKEN_ERRCODES: [i64; 3] = [40001, 40014, 42001];

/// Safety margin subtracted from an advertised token lifetime, in seconds.
const TOKEN_EXPIRY_MARGIN_SECS: i64 = 60;

/// Default cached token lifetime when the provider omits `expires_in`, in seconds.
const DEFAULT_TOKEN_LIFETIME_SECS: i64 = 7_200;

/// Bounds of a cached token lifetime, in seconds.
const TOKEN_LIFETIME_BOUNDS_SECS: (i64, i64) = (60, 7_200);

/// Maximum relay events parsed from one JSON payload.
const MAX_INBOUND_EVENTS: usize = 256;

/// Maximum relay text size, in bytes.
const MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum signature length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Maximum encrypted-message length, in characters.
const MAX_ENCRYPTED_CHARS: usize = 32 * 1024;

/// Maximum XML element name length, in bytes.
const MAX_XML_NAME_BYTES: usize = 64;

/// A parsed encrypted WeCom callback envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WecomEncryptedEnvelope {
    /// Receiving corp id.
    pub to_user_name: String,
    /// Receiving agent id.
    pub agent_id: String,
    /// Encrypted message payload.
    pub encrypt: String,
}

/// Configuration for the WeCom adapter.
///
/// The corp secret, callback token, optional EncodingAESKey, and optional
/// access token live in [`Zeroizing`] buffers and never appear in [`Debug`]
/// output.
#[derive(Clone)]
pub struct WecomConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Corporation id.
    corp_id: String,
    /// Corporation secret used to acquire an access token.
    corp_secret: Zeroizing<String>,
    /// Numeric agent id.
    agent_id: String,
    /// Callback signature token.
    callback_token: Zeroizing<String>,
    /// Optional callback EncodingAESKey for encrypted XML envelopes.
    encoding_aes_key: Option<Zeroizing<String>>,
    /// Optional pre-acquired API access token.
    access_token: Option<Zeroizing<String>>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl WecomConfig {
    /// Construct a production configuration with the default API origin.
    pub fn new(
        corp_id: impl AsRef<str>,
        corp_secret: impl AsRef<str>,
        agent_id: impl AsRef<str>,
        callback_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_WECOM_API_BASE,
            corp_id,
            corp_secret,
            agent_id,
            callback_token,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        corp_id: impl AsRef<str>,
        corp_secret: impl AsRef<str>,
        agent_id: impl AsRef<str>,
        callback_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let corp_id = validate_corp_id(corp_id.as_ref())?;
        let corp_secret = Zeroizing::new(validate_header_secret(
            "wecom corp secret",
            corp_secret.as_ref(),
        )?);
        let agent_id = validate_agent_id(agent_id.as_ref())?;
        let callback_token = Zeroizing::new(validate_callback_secret(callback_token.as_ref())?);
        Ok(Self {
            api_base,
            corp_id,
            corp_secret,
            agent_id,
            callback_token,
            encoding_aes_key: None,
            access_token: None,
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
    /// Toggling back to `false` fails closed: the stored API base URL is
    /// re-validated against the new policy before the change is kept.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the stored API base URL
    /// is not allowed under the new private-access policy.
    pub fn with_private_access(mut self, allow_private: bool) -> HermesResult<Self> {
        self.allow_private = allow_private;
        self.api_base = normalize_api_base(&self.api_base, allow_private)?;
        Ok(self)
    }

    /// Attach a pre-acquired WeCom API access token.
    pub fn with_access_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("wecom access token", token.as_ref())?;
        self.access_token = Some(Zeroizing::new(token));
        Ok(self)
    }

    /// Attach the optional callback EncodingAESKey used by encrypted XML.
    ///
    /// The key must be exactly 43 canonical standard Base64 characters that
    /// decode to 32 bytes. A malformed key fails closed during configuration.
    pub fn with_encoding_aes_key(mut self, key: impl AsRef<str>) -> HermesResult<Self> {
        let key = crate::aes_cbc::validate_encoding_aes_key(key.as_ref(), "wecom EncodingAESKey")?;
        self.encoding_aes_key = Some(Zeroizing::new(key));
        Ok(self)
    }

    /// Whether encrypted XML callback decoding is configured.
    pub fn has_encoding_aes_key(&self) -> bool {
        self.encoding_aes_key.is_some()
    }

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Corporation id.
    pub fn corp_id(&self) -> &str {
        &self.corp_id
    }

    /// Numeric agent id.
    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether an API access token was supplied directly.
    pub fn has_access_token(&self) -> bool {
        self.access_token.is_some()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("WECOM_SECRET", self.corp_secret.as_str())?;
        scope.set("WECOM_CALLBACK_TOKEN", self.callback_token.as_str())?;
        if let Some(key) = self.encoding_aes_key.as_ref() {
            scope.set("WECOM_ENCODING_AES_KEY", key.as_str())?;
        }
        if let Some(token) = self.access_token.as_ref() {
            scope.set("WECOM_ACCESS_TOKEN", token.as_str())?;
        }
        Ok(())
    }
}

impl fmt::Debug for WecomConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WecomConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("corp_id", &self.corp_id)
            .field("corp_secret", &"[REDACTED]")
            .field("agent_id", &self.agent_id)
            .field("callback_token", &"[REDACTED]")
            .field("encoding_aes_key", &"[REDACTED]")
            .field("access_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the WeCom API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "wecom API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "wecom API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "wecom API base URL must not contain a query or fragment".to_owned(),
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
            "wecom API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe credential.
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

/// Validate a callback token.
fn validate_callback_secret(raw: &str) -> HermesResult<String> {
    validate_identity_field("wecom callback token", raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a bounded corporation id.
fn validate_corp_id(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > WECOM_MAX_ID_BYTES {
        return Err(HermesError::Validation(
            "wecom corp id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "wecom corp id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a numeric agent id that fits the API's integer field.
fn validate_agent_id(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 20
        || !trimmed.bytes().all(|byte| byte.is_ascii_digit())
        || trimmed.parse::<i64>().map_or(true, |value| value <= 0)
    {
        return Err(HermesError::Validation(
            "wecom agent id must be a positive integer".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a single WeCom user id.
pub fn validate_wecom_user_id(raw: &str) -> HermesResult<&str> {
    validate_id("wecom user id", raw)
}

/// Validate a single WeCom party id.
pub fn validate_wecom_party_id(raw: &str) -> HermesResult<&str> {
    validate_id("wecom party id", raw)
}

/// Validate a single WeCom chat id.
pub fn validate_wecom_chat_id(raw: &str) -> HermesResult<&str> {
    validate_id("wecom chat id", raw)
}

/// Validate a `touser` field, allowing `|`-separated user ids.
pub fn validate_wecom_touser(raw: &str) -> HermesResult<String> {
    validate_id_list("wecom touser", raw)
}

/// Validate a `toparty` field, allowing `|`-separated party ids.
pub fn validate_wecom_toparty(raw: &str) -> HermesResult<String> {
    validate_id_list("wecom toparty", raw)
}

/// Alias for [`validate_wecom_chat_id`] matching the API field name.
pub fn validate_wecom_chatid(raw: &str) -> HermesResult<&str> {
    validate_wecom_chat_id(raw)
}

/// Validate one bounded ASCII identifier.
fn validate_id<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.len() > WECOM_MAX_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {WECOM_MAX_ID_BYTES} bytes"
        )));
    }
    if trimmed.contains("..") {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain '..'"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'@' | b'.'))
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII letters, digits, '_', '-', '@' or '.'"
        )));
    }
    Ok(trimmed)
}

/// Validate a `|`-separated list of bounded ASCII identifiers.
fn validate_id_list(kind: &str, raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    let mut output = Vec::new();
    for part in trimmed.split('|') {
        let valid = validate_id(kind, part)?;
        output.push(valid.to_owned());
    }
    if output.len() > 64 {
        return Err(HermesError::Validation(format!(
            "{kind} must contain at most 64 identifiers"
        )));
    }
    Ok(output.join("|"))
}

/// Parse a callback timestamp expressed in canonical seconds or milliseconds.
fn parse_timestamp_secs(raw: &str) -> Option<i64> {
    crate::parse_vendor_timestamp_secs(raw)
}

/// Whether a timestamp is inside the bounded replay window around `now`.
fn timestamp_is_fresh(raw: &str, now: OffsetDateTime) -> bool {
    let Some(seconds) = parse_timestamp_secs(raw) else {
        return false;
    };
    let difference = seconds.abs_diff(now.unix_timestamp());
    difference <= u64::try_from(WECOM_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
}

/// RFC 3174 SHA-1 digest.
#[allow(clippy::similar_names)]
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut state = [
        0x6745_2301_u32,
        0xEFCD_AB89_u32,
        0x98BA_DCFE_u32,
        0x1032_5476_u32,
        0xC3D2_E1F0_u32,
    ];
    let bit_len = u64::try_from(data.len()).map_or(u64::MAX, |length| length.wrapping_mul(8));
    let mut padded = Vec::with_capacity(data.len().saturating_add(72));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut words = [0_u32; 80];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            let offset = index.saturating_mul(4);
            *word = u32::from_be_bytes([
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]);
        }
        let mut index = 16;
        while index < 80 {
            let value = words[index - 3] ^ words[index - 8] ^ words[index - 14] ^ words[index - 16];
            words[index] = value.rotate_left(1);
            index += 1;
        }
        let mut work_a = state[0];
        let mut work_b = state[1];
        let mut work_c = state[2];
        let mut work_d = state[3];
        let mut work_e = state[4];
        for (index, word) in words.iter().enumerate() {
            let (function, constant) = match index {
                0..=19 => ((work_b & work_c) | ((!work_b) & work_d), 0x5A82_7999_u32),
                20..=39 => (work_b ^ work_c ^ work_d, 0x6ED9_EBA1_u32),
                40..=59 => (
                    (work_b & work_c) | (work_b & work_d) | (work_c & work_d),
                    0x8F1B_BCDC_u32,
                ),
                _ => (work_b ^ work_c ^ work_d, 0xCA62_C1D6_u32),
            };
            let temporary = work_a
                .rotate_left(5)
                .wrapping_add(function)
                .wrapping_add(work_e)
                .wrapping_add(constant)
                .wrapping_add(*word);
            work_e = work_d;
            work_d = work_c;
            work_c = work_b.rotate_left(30);
            work_b = work_a;
            work_a = temporary;
        }
        state[0] = state[0].wrapping_add(work_a);
        state[1] = state[1].wrapping_add(work_b);
        state[2] = state[2].wrapping_add(work_c);
        state[3] = state[3].wrapping_add(work_d);
        state[4] = state[4].wrapping_add(work_e);
    }
    let mut digest = [0_u8; 20];
    for (index, word) in state.iter().enumerate() {
        let offset = index.saturating_mul(4);
        digest[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// Compute the sorted WeCom callback signature as lowercase SHA-1 hex.
fn callback_signature(token: &str, timestamp: &str, nonce: &str, encrypted: &str) -> String {
    let mut parts = [token, timestamp, nonce, encrypted];
    parts.sort_unstable();
    let material = parts.concat();
    hex::encode(sha1_digest(material.as_bytes()))
}

/// Reject XML declarations that can enable external entity expansion.
fn reject_unsafe_xml(xml: &str) -> HermesResult<()> {
    let upper = xml.to_ascii_uppercase();
    if upper.contains("<!DOCTYPE") || upper.contains("<!ENTITY") {
        return Err(HermesError::Security(
            "wecom callback XML must not contain DOCTYPE or ENTITY declarations".to_owned(),
        ));
    }
    Ok(())
}

/// Callback XML tags whose duplication is rejected to prevent value smuggling.
const PROTECTED_XML_TAGS: [&str; 8] = [
    "Encrypt",
    "ToUserName",
    "FromUserName",
    "AgentID",
    "MsgType",
    "Content",
    "MsgId",
    "CreateTime",
];

/// Build a validation error for malformed callback XML.
fn malformed_xml(message: &str) -> HermesError {
    HermesError::Validation(message.to_owned())
}

/// Advance past one markup section, returning the text after its terminator.
fn skip_marker<'a>(rest: &'a str, terminator: &str) -> HermesResult<&'a str> {
    let end = rest
        .find(terminator)
        .ok_or_else(|| malformed_xml("wecom callback XML has an unterminated markup section"))?;
    Ok(&rest[end + terminator.len()..])
}

/// Parse `<name>` without attributes, returning the element name and remainder.
fn parse_open_tag(rest: &str) -> HermesResult<(String, &str)> {
    let after_bracket = rest
        .strip_prefix('<')
        .ok_or_else(|| malformed_xml("wecom callback XML element is malformed"))?;
    let name_end = after_bracket
        .find('>')
        .ok_or_else(|| malformed_xml("wecom callback XML element is unterminated"))?;
    let name = &after_bracket[..name_end];
    if name.is_empty()
        || name.len() > MAX_XML_NAME_BYTES
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(malformed_xml("wecom callback XML element name is invalid"));
    }
    Ok((name.to_owned(), &after_bracket[name_end + 1..]))
}

/// Scan one depth-1 leaf element, returning its raw content and the text after
/// its close tag.
///
/// CDATA sections, comments, and processing instructions are consumed without
/// terminating the scan, so a literal close tag inside CDATA cannot truncate a
/// value. Nested child elements are rejected because callback fields are strict
/// depth-1 leaves.
fn scan_element<'a>(rest: &'a str, tag: &str) -> HermesResult<(String, &'a str)> {
    let close = format!("</{tag}>");
    let mut consumed = 0;
    loop {
        let Some(offset) = rest[consumed..].find('<') else {
            return Err(malformed_xml("wecom callback XML element is unterminated"));
        };
        let at = &rest[consumed + offset..];
        if let Some(after) = at.strip_prefix(&close) {
            return Ok((rest[..consumed + offset].to_owned(), after));
        }
        if at.starts_with("</") {
            return Err(malformed_xml(
                "wecom callback XML close tags are mismatched",
            ));
        }
        let after_marker = at
            .strip_prefix("<!--")
            .map(|after| skip_marker(after, "-->"))
            .or_else(|| {
                at.strip_prefix("<![CDATA[")
                    .map(|after| skip_marker(after, "]]>"))
            })
            .or_else(|| at.strip_prefix("<?").map(|after| skip_marker(after, "?>")))
            .transpose()?;
        if let Some(after) = after_marker {
            consumed = rest.len() - after.len();
            continue;
        }
        let (name, _) = parse_open_tag(at)?;
        return Err(malformed_xml(&format!(
            "wecom callback XML element <{tag}> must not contain nested element <{name}>"
        )));
    }
}

/// Extract the direct-child elements of the `<xml>` root as `(tag, value)` pairs.
///
/// Requires a single `<xml>` root after optional whitespace, comments, and an
/// `<?xml ...?>` declaration; ignores stray text between children; preserves
/// comments and CDATA content verbatim; and rejects nested child elements,
/// duplicates of [`PROTECTED_XML_TAGS`], mismatched close tags, and trailing
/// content after the root.
fn scan_xml_children(xml: &str) -> HermesResult<Vec<(String, String)>> {
    let mut rest = xml.trim_start();
    loop {
        let after = rest
            .strip_prefix("<?")
            .map(|after| skip_marker(after, "?>"))
            .or_else(|| {
                rest.strip_prefix("<!--")
                    .map(|after| skip_marker(after, "-->"))
            })
            .transpose()?;
        match after {
            Some(skip) => rest = skip.trim_start(),
            None => break,
        }
    }
    let mut rest = rest
        .strip_prefix("<xml>")
        .ok_or_else(|| malformed_xml("wecom callback XML must start with an <xml> root"))?;
    let mut children: Vec<(String, String)> = Vec::new();
    loop {
        let Some(offset) = rest.find('<') else {
            return Err(malformed_xml("wecom callback XML root is unterminated"));
        };
        rest = &rest[offset..];
        if let Some(after) = rest.strip_prefix("</xml>") {
            if !after.trim_start().is_empty() {
                return Err(malformed_xml("wecom callback XML has trailing content"));
            }
            return Ok(children);
        }
        if let Some(after) = rest.strip_prefix("<!--") {
            rest = skip_marker(after, "-->")?;
            continue;
        }
        let (name, after_open) = parse_open_tag(rest)?;
        if PROTECTED_XML_TAGS.contains(&name.as_str())
            && children.iter().any(|(tag, _)| tag == &name)
        {
            return Err(HermesError::Validation(format!(
                "wecom callback XML contains duplicate <{name}> elements"
            )));
        }
        let (value, after_close) = scan_element(after_open, &name)?;
        children.push((name, value));
        rest = after_close;
    }
}

/// Unwrap a full CDATA section from a scanned element value.
///
/// Returns the value and whether it was CDATA-encoded. Entity decoding must
/// not run on CDATA content.
fn cdata_parts(raw: &str) -> (&str, bool) {
    let trimmed = raw.trim();
    match trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|inner| inner.strip_suffix("]]>"))
    {
        Some(inner) => (inner.trim(), true),
        None => (trimmed, false),
    }
}

/// Unwrap a full CDATA section from a scanned element value.
fn cdata_value(raw: &str) -> &str {
    cdata_parts(raw).0
}

/// Find the first scanned value for `tag`.
fn xml_child<'a>(children: &'a [(String, String)], tag: &str) -> Option<&'a str> {
    children
        .iter()
        .find(|(name, _)| name == tag)
        .map(|(_, value)| value.as_str())
}

/// Decode the five XML entities used by WeCom callbacks.
fn decode_xml_text(raw: &str) -> String {
    raw.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Decode one scanned child value, leaving CDATA content verbatim.
fn decoded_child(children: &[(String, String)], tag: &str) -> Option<String> {
    let (value, was_cdata) = cdata_parts(xml_child(children, tag)?);
    Some(if was_cdata {
        value.to_owned()
    } else {
        decode_xml_text(value)
    })
}

/// Bind the decrypted inner XML to the configured corp and agent.
fn validate_inner_envelope_binding(
    children: &[(String, String)],
    config: &WecomConfig,
) -> HermesResult<()> {
    let to_user_name = decoded_child(children, "ToUserName").ok_or_else(|| {
        HermesError::Security("wecom decrypted callback is missing ToUserName".to_owned())
    })?;
    let agent_id = decoded_child(children, "AgentID").ok_or_else(|| {
        HermesError::Security("wecom decrypted callback is missing AgentID".to_owned())
    })?;
    if !Redactor::constant_time_eq(to_user_name.as_bytes(), config.corp_id.as_bytes())
        || !Redactor::constant_time_eq(agent_id.as_bytes(), config.agent_id.as_bytes())
    {
        return Err(HermesError::Security(
            "wecom decrypted callback ToUserName or AgentID does not match this adapter".to_owned(),
        ));
    }
    Ok(())
}

/// Parse one decrypted WeCom text message from its inner XML children.
fn message_from_encrypted_children(
    children: &[(String, String)],
    corp_id: &str,
) -> Option<InboundMessage> {
    if decoded_child(children, "MsgType")? != "text" {
        return None;
    }
    let sender = decoded_child(children, "FromUserName")?;
    let sender = validate_wecom_user_id(&sender).ok()?;
    let text = decoded_child(children, "Content")?;
    let text = text.trim();
    if text.is_empty() || text.len() > MAX_INBOUND_TEXT_BYTES {
        return None;
    }
    let timestamp = decoded_child(children, "CreateTime")
        .and_then(|value| value.parse::<i64>().ok())
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
        .unwrap_or_else(OffsetDateTime::now_utc);
    Some(InboundMessage {
        platform: WECOM_PLATFORM.to_owned(),
        channel_id: corp_id.to_owned(),
        sender_id: sender.to_owned(),
        text: text.to_owned(),
        timestamp,
    })
}

/// Decrypt and validate one WeCom framed callback payload.
///
/// The key's first 16 bytes form the CBC IV. The decrypted frame is
/// `[16-byte random][u32 big-endian message length][message][receiveid]`, with
/// 32-byte PKCS#7 padding. The receive id must equal the configured corp id in
/// constant time.
fn decrypt_callback_frame(
    key: &[u8; crate::aes_cbc::AES256_KEY_BYTES],
    corp_id: &str,
    encrypted: &str,
) -> Option<Zeroizing<Vec<u8>>> {
    if encrypted.is_empty() || encrypted.len() > MAX_ENCRYPTED_CHARS {
        return None;
    }
    let ciphertext = base64::engine::general_purpose::STANDARD
        .decode(encrypted)
        .ok()?;
    if ciphertext.len() < 32 || ciphertext.len() % crate::aes_cbc::AES_BLOCK_BYTES != 0 {
        return None;
    }
    let iv: [u8; crate::aes_cbc::AES_BLOCK_BYTES] = key
        .get(..crate::aes_cbc::AES_BLOCK_BYTES)?
        .try_into()
        .ok()?;
    let padded = crate::aes_cbc::decrypt_cbc_pkcs7(
        key,
        &iv,
        &ciphertext,
        crate::aes_cbc::VENDOR_PKCS7_BLOCK_BYTES,
    )?;
    let frame = padded.as_slice();
    let message_length =
        usize::try_from(u32::from_be_bytes(frame.get(16..20)?.try_into().ok()?)).ok()?;
    if message_length > WECOM_MAX_WEBHOOK_BYTES {
        return None;
    }
    let message_end = 20_usize.checked_add(message_length)?;
    let receive_id = frame.get(message_end..)?;
    if !Redactor::constant_time_eq(receive_id, corp_id.as_bytes()) {
        return None;
    }
    Some(Zeroizing::new(frame.get(20..message_end)?.to_vec()))
}

/// Build the random-prefix, length, XML, and corp-id frame.
fn callback_frame(random: &[u8; 16], corp_id: &str, xml: &[u8]) -> HermesResult<Vec<u8>> {
    let xml_length = u32::try_from(xml.len()).map_err(|_| {
        HermesError::Validation("wecom callback XML is too large to encrypt".to_owned())
    })?;
    let mut frame = Vec::with_capacity(xml.len().saturating_add(corp_id.len() + 20));
    frame.extend_from_slice(random);
    frame.extend_from_slice(&xml_length.to_be_bytes());
    frame.extend_from_slice(xml);
    frame.extend_from_slice(corp_id.as_bytes());
    Ok(frame)
}

/// Encrypt one framed payload with the vendor AES layout.
fn encrypt_callback_payload(
    key: &[u8; crate::aes_cbc::AES256_KEY_BYTES],
    random: &[u8; 16],
    corp_id: &str,
    xml: &[u8],
) -> HermesResult<String> {
    let frame = callback_frame(random, corp_id, xml)?;
    let iv: [u8; crate::aes_cbc::AES_BLOCK_BYTES] = key
        .get(..crate::aes_cbc::AES_BLOCK_BYTES)
        .and_then(|value| value.try_into().ok())
        .ok_or_else(|| HermesError::Validation("wecom EncodingAESKey is invalid".to_owned()))?;
    let ciphertext = crate::aes_cbc::encrypt_cbc_pkcs7(
        key,
        &iv,
        &frame,
        crate::aes_cbc::VENDOR_PKCS7_BLOCK_BYTES,
    )
    .ok_or_else(|| {
        HermesError::Validation("wecom callback XML is too large to encrypt".to_owned())
    })?;
    Ok(base64::engine::general_purpose::STANDARD.encode(ciphertext))
}

/// Build an encrypted callback fixture with the vendor wire format.
#[doc(hidden)]
pub fn encrypt_callback_xml_for_test(
    encryption_key: &str,
    corp_id: &str,
    xml: &[u8],
    random: &[u8; 16],
) -> HermesResult<String> {
    let key = Zeroizing::new(
        crate::aes_cbc::decode_encoding_aes_key(encryption_key)
            .ok_or_else(|| HermesError::Validation("wecom EncodingAESKey is invalid".to_owned()))?,
    );
    let corp_id = validate_corp_id(corp_id)?;
    encrypt_callback_payload(&key, random, &corp_id, xml)
}

/// Encrypt an already padded callback frame for negative padding tests.
#[doc(hidden)]
pub fn encrypt_callback_blocks_for_test(
    encryption_key: &str,
    frame: &[u8],
) -> HermesResult<String> {
    let key = crate::aes_cbc::decode_encoding_aes_key(encryption_key)
        .ok_or_else(|| HermesError::Validation("wecom EncodingAESKey is invalid".to_owned()))?;
    let iv: [u8; crate::aes_cbc::AES_BLOCK_BYTES] = key
        .get(..crate::aes_cbc::AES_BLOCK_BYTES)
        .and_then(|value| value.try_into().ok())
        .ok_or_else(|| HermesError::Validation("wecom EncodingAESKey is invalid".to_owned()))?;
    let ciphertext = crate::aes_cbc::encrypt_cbc_blocks(&key, &iv, frame).ok_or_else(|| {
        HermesError::Validation("wecom callback frame is not block aligned".to_owned())
    })?;
    Ok(base64::engine::general_purpose::STANDARD.encode(ciphertext))
}

/// Parse a bounded encrypted callback envelope without XML entity expansion.
pub fn parse_encrypted_envelope(body: &[u8]) -> HermesResult<WecomEncryptedEnvelope> {
    if body.len() > WECOM_MAX_WEBHOOK_BYTES {
        return Err(HermesError::Validation(format!(
            "wecom callback body must be at most {WECOM_MAX_WEBHOOK_BYTES} bytes"
        )));
    }
    let xml = std::str::from_utf8(body)
        .map_err(|_| HermesError::Validation("wecom callback body is not UTF-8".to_owned()))?;
    reject_unsafe_xml(xml)?;
    let children = scan_xml_children(xml)?;
    let encrypted = xml_child(&children, "Encrypt")
        .map(cdata_value)
        .filter(|value| !value.is_empty() && value.len() <= MAX_ENCRYPTED_CHARS)
        .ok_or_else(|| {
            HermesError::Validation("wecom callback envelope is missing Encrypt".to_owned())
        })?
        .to_owned();
    if encrypted.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "wecom encrypted payload must not contain control characters".to_owned(),
        ));
    }
    let to_user_name = xml_child(&children, "ToUserName")
        .map_or_default(cdata_value)
        .to_owned();
    let agent_id = xml_child(&children, "AgentID")
        .map_or_default(cdata_value)
        .to_owned();
    Ok(WecomEncryptedEnvelope {
        to_user_name,
        agent_id,
        encrypt: encrypted,
    })
}

/// A provider access token cached with its expiry.
struct CachedAccessToken {
    /// Token value, zeroized on drop.
    token: Zeroizing<String>,
    /// Instant after which the token must be refreshed.
    expires_at: Instant,
}

impl CachedAccessToken {
    /// Whether the token is still usable at `now`.
    fn is_valid(&self, now: Instant) -> bool {
        now < self.expires_at
    }
}

/// Bounded TTL cache of verified callback digests for replay defense.
struct ReplayCache {
    /// Verified digests with their recording time.
    seen: HashMap<[u8; 32], Instant>,
}

impl ReplayCache {
    /// Record a digest, evicting expired and oldest entries beyond capacity.
    fn record(&mut self, digest: [u8; 32]) {
        self.record_at(digest, Instant::now());
    }

    /// Record a digest at an explicit instant.
    fn record_at(&mut self, digest: [u8; 32], now: Instant) {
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
        self.contains_at(digest, Instant::now())
    }

    /// Whether a digest is still inside the TTL at an explicit instant.
    fn contains_at(&self, digest: &[u8; 32], now: Instant) -> bool {
        self.seen
            .get(digest)
            .is_some_and(|recorded| now.saturating_duration_since(*recorded) < REPLAY_CACHE_TTL)
    }
}

/// Replay digest of a verified callback.
///
/// Keyed on what the signature proves, the signature and the encrypted value
/// it was computed over, rather than on the timestamp and nonce spellings,
/// which a replay can shift between the two headers. See
/// [`crate::callback_replay_digest`].
fn replay_digest(signature: &str, encrypted: &str, timestamp: &str) -> [u8; 32] {
    crate::callback_replay_digest(
        signature,
        encrypted.as_bytes(),
        parse_timestamp_secs(timestamp),
    )
}

/// Lock the replay cache, recovering from lock poisoning.
fn lock_replay_cache(cache: &Mutex<ReplayCache>) -> std::sync::MutexGuard<'_, ReplayCache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether a provider errcode indicates an expired or invalid access token.
fn is_expired_token_errcode(code: i64) -> bool {
    EXPIRED_TOKEN_ERRCODES.contains(&code)
}

/// WeCom adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct WecomAdapter {
    /// Validated configuration.
    config: WecomConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Verified callback replay digests.
    replay_cache: Arc<Mutex<ReplayCache>>,
    /// Cached API access token with expiry.
    token_cache: Arc<tokio::sync::RwLock<Option<CachedAccessToken>>>,
    /// Single-flight lock serializing token refreshes.
    refresh_lock: Arc<tokio::sync::Mutex<()>>,
}

/// Outbound recipient selector.
enum WecomTarget {
    /// `touser` recipient list.
    User(String),
    /// `toparty` recipient list.
    Party(String),
    /// `chatid` recipient.
    Chat(String),
}

impl WecomAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: WecomConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.corp_id = validate_corp_id(&config.corp_id)?;
        config.corp_secret = Zeroizing::new(validate_header_secret(
            "wecom corp secret",
            config.corp_secret.as_str(),
        )?);
        config.agent_id = validate_agent_id(&config.agent_id)?;
        config.callback_token =
            Zeroizing::new(validate_callback_secret(config.callback_token.as_str())?);
        if let Some(key) = config.encoding_aes_key.as_ref() {
            let validated =
                crate::aes_cbc::validate_encoding_aes_key(key.as_str(), "wecom EncodingAESKey")?;
            config.encoding_aes_key = Some(Zeroizing::new(validated));
        }
        if let Some(token) = config.access_token.as_ref() {
            let validated = validate_header_secret("wecom access token", token.as_str())?;
            config.access_token = Some(Zeroizing::new(validated));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            replay_cache: Arc::new(Mutex::new(ReplayCache {
                seen: HashMap::new(),
            })),
            token_cache: Arc::new(tokio::sync::RwLock::new(None)),
            refresh_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &WecomConfig {
        &self.config
    }

    /// Record a verified callback, returning false when it is a replay.
    fn accept_callback(&self, timestamp: &str, signature: &str, encrypted: &str) -> bool {
        let digest = replay_digest(signature, encrypted, timestamp);
        let mut cache = lock_replay_cache(&self.replay_cache);
        if cache.contains(&digest) {
            return false;
        }
        cache.record(digest);
        true
    }

    /// Verify a `msg_signature` without recording replay state.
    fn check_webhook_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypted: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let signature = signature.trim();
        let nonce = nonce.trim();
        let timestamp = timestamp.trim();
        if signature.is_empty()
            || signature.len() > MAX_SIGNATURE_CHARS
            || nonce.is_empty()
            || nonce.len() > MAX_SIGNATURE_CHARS
            || nonce.chars().any(char::is_control)
            || encrypted.is_empty()
            || !timestamp_is_fresh(timestamp, now)
        {
            return false;
        }
        let expected = callback_signature(
            self.config.callback_token.as_str(),
            timestamp,
            nonce,
            encrypted,
        );
        Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes())
    }

    /// Verify a `msg_signature` over an explicit encrypted message at `now`.
    ///
    /// Verification also rejects nonces containing control characters and
    /// replays of an already-verified `(timestamp, nonce, signature)` tuple.
    pub fn verify_webhook_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypted: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        if !self.check_webhook_signature_at(timestamp, nonce, encrypted, signature, now) {
            return false;
        }
        self.accept_callback(timestamp.trim(), signature.trim(), encrypted)
    }

    /// Verify a `msg_signature` using the current clock.
    pub fn verify_webhook_signature(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypted: &str,
        signature: &str,
    ) -> bool {
        self.verify_webhook_signature_at(
            timestamp,
            nonce,
            encrypted,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Alias for [`WecomAdapter::verify_webhook_signature`].
    pub fn verify_signature(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypted: &str,
        signature: &str,
    ) -> bool {
        self.verify_webhook_signature(timestamp, nonce, encrypted, signature)
    }

    /// Verify a callback URL-verification (`echostr`) handshake signature at
    /// an explicit clock value.
    ///
    /// The GET handshake carries `msg_signature`, `timestamp`, `nonce`, and
    /// `echostr`; the signature is the sorted SHA-1 digest over the callback
    /// token, timestamp, nonce, and echo string. On success the verified
    /// echo string is returned so the caller can decrypt it with the
    /// encoding AES key and answer the challenge with the plaintext random
    /// message.
    ///
    /// The handshake intentionally does not consume the message replay
    /// cache: it is an idempotent challenge, and a retried handshake must
    /// keep succeeding.
    ///
    /// # Errors
    /// Returns a security refusal when the signature does not verify or any
    /// parameter is malformed.
    pub fn verify_callback_echo_at(
        &self,
        timestamp: &str,
        nonce: &str,
        echostr: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<String> {
        let signature = signature.trim();
        let nonce = nonce.trim();
        let timestamp = timestamp.trim();
        if signature.is_empty()
            || signature.len() > MAX_SIGNATURE_CHARS
            || nonce.is_empty()
            || nonce.len() > MAX_SIGNATURE_CHARS
            || nonce.chars().any(char::is_control)
            || echostr.is_empty()
            || echostr.len() > MAX_ENCRYPTED_CHARS
            || echostr.chars().any(char::is_control)
            || !timestamp_is_fresh(timestamp, now)
        {
            return Err(HermesError::Security(
                "wecom callback echo verification failed".to_owned(),
            ));
        }
        let expected = callback_signature(
            self.config.callback_token.as_str(),
            timestamp,
            nonce,
            echostr,
        );
        if !Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes()) {
            return Err(HermesError::Security(
                "wecom callback echo verification failed".to_owned(),
            ));
        }
        Ok(echostr.to_owned())
    }

    /// Verify a callback URL-verification (`echostr`) handshake signature
    /// using the current clock.
    ///
    /// # Errors
    /// Returns a security refusal when the signature does not verify or any
    /// parameter is malformed.
    pub fn verify_callback_echo(
        &self,
        timestamp: &str,
        nonce: &str,
        echostr: &str,
        signature: &str,
    ) -> HermesResult<String> {
        self.verify_callback_echo_at(
            timestamp,
            nonce,
            echostr,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify and decrypt a URL-verification `echostr` at an explicit clock.
    ///
    /// The signature is checked before the AES key is loaded or any
    /// ciphertext is decoded. The handshake remains idempotent and never
    /// records replay state.
    pub fn verify_and_decrypt_echo_at(
        &self,
        timestamp: &str,
        nonce: &str,
        echostr: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<String> {
        self.verify_callback_echo_at(timestamp, nonce, echostr, signature, now)?;
        let key = self.encryption_key()?;
        let plaintext =
            decrypt_callback_frame(&key, &self.config.corp_id, echostr).ok_or_else(|| {
                HermesError::Security(
                    "wecom callback echo framing, padding, or receiveid is invalid".to_owned(),
                )
            })?;
        let text = std::str::from_utf8(plaintext.as_slice()).map_err(|_| {
            HermesError::Security("wecom callback echo plaintext is not UTF-8".to_owned())
        })?;
        crate::webhook::validate_echo_token(text).map_err(|_| {
            HermesError::Security("wecom callback echo plaintext is invalid".to_owned())
        })
    }

    /// Verify and decrypt a URL-verification `echostr` using the current clock.
    pub fn verify_and_decrypt_echo(
        &self,
        timestamp: &str,
        nonce: &str,
        echostr: &str,
        signature: &str,
    ) -> HermesResult<String> {
        self.verify_and_decrypt_echo_at(
            timestamp,
            nonce,
            echostr,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify and bind an encrypted callback envelope without recording
    /// replay state or decrypting its payload.
    ///
    /// `msg_signature` authenticates the exact `<Encrypt>` value first. The
    /// envelope is then bound to the configured corp (`ToUserName`) and agent
    /// (`AgentID`) in constant time, rejecting cross-tenant callbacks before
    /// any AES operation.
    pub fn check_encrypted_webhook_envelope_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<WecomEncryptedEnvelope> {
        let envelope = parse_encrypted_envelope(body)?;
        if !self.check_webhook_signature_at(timestamp, nonce, &envelope.encrypt, signature, now) {
            return Err(HermesError::Security(
                "wecom callback signature verification failed".to_owned(),
            ));
        }
        self.bind_envelope(&envelope)?;
        Ok(envelope)
    }

    /// Verify and bind an encrypted callback envelope with the current clock.
    pub fn check_encrypted_webhook_envelope(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<WecomEncryptedEnvelope> {
        self.check_encrypted_webhook_envelope_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify and parse an encrypted callback body.
    ///
    /// After signature verification, the envelope must be bound to the
    /// configured corp (`ToUserName`) and agent (`AgentID`), rejecting
    /// cross-tenant callbacks. The verified tuple is recorded in the adapter
    /// replay cache.
    pub fn verify_and_parse_webhook_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<WecomEncryptedEnvelope> {
        let envelope =
            self.check_encrypted_webhook_envelope_at(body, timestamp, nonce, signature, now)?;
        if !self.accept_callback(timestamp.trim(), signature.trim(), &envelope.encrypt) {
            return Err(HermesError::Security(
                "wecom callback was already verified and cannot be replayed".to_owned(),
            ));
        }
        Ok(envelope)
    }

    /// Verify and parse an encrypted callback body using the current clock.
    pub fn verify_and_parse_webhook(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<WecomEncryptedEnvelope> {
        self.verify_and_parse_webhook_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Bind a verified envelope to this adapter's corp and agent.
    fn bind_envelope(&self, envelope: &WecomEncryptedEnvelope) -> HermesResult<()> {
        if !Redactor::constant_time_eq(
            envelope.to_user_name.as_bytes(),
            self.config.corp_id.as_bytes(),
        ) || !Redactor::constant_time_eq(
            envelope.agent_id.as_bytes(),
            self.config.agent_id.as_bytes(),
        ) {
            return Err(HermesError::Security(
                "wecom callback envelope ToUserName or AgentID does not match this adapter"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Decrypt one authenticated envelope and parse its inner text message.
    ///
    /// The caller must verify `msg_signature` and bind the outer envelope
    /// before invoking this method. The inner receive id and agent id are
    /// checked again in constant time, and malformed padding, UTF-8, or XML
    /// fail closed without exposing key material or plaintext in errors.
    pub fn decrypt_encrypted_webhook_xml(
        &self,
        envelope: &WecomEncryptedEnvelope,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>)> {
        let key = self.encryption_key()?;
        let plaintext = decrypt_callback_frame(&key, &self.config.corp_id, &envelope.encrypt)
            .ok_or_else(|| {
                HermesError::Security(
                    "wecom encrypted callback framing, padding, or receiveid is invalid".to_owned(),
                )
            })?;
        let xml = std::str::from_utf8(plaintext.as_slice()).map_err(|_| {
            HermesError::Validation("wecom decrypted callback is not UTF-8".to_owned())
        })?;
        reject_unsafe_xml(xml)?;
        let children = scan_xml_children(xml)?;
        validate_inner_envelope_binding(&children, &self.config)?;
        let message_id = decoded_child(&children, "MsgId").and_then(|id| {
            let id = id.trim();
            (!id.is_empty() && id.len() <= 128 && !id.chars().any(char::is_control))
                .then(|| id.to_owned())
        });
        Ok((
            message_from_encrypted_children(&children, &self.config.corp_id)
                .into_iter()
                .collect(),
            message_id,
        ))
    }

    /// Check and decrypt an encrypted XML callback without recording replay
    /// state in the adapter.
    pub fn check_and_parse_encrypted_webhook_xml_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>)> {
        let envelope =
            self.check_encrypted_webhook_envelope_at(body, timestamp, nonce, signature, now)?;
        self.decrypt_encrypted_webhook_xml(&envelope)
    }

    /// Verify, record replay state, and decrypt an encrypted XML callback.
    pub fn verify_and_parse_encrypted_webhook_xml_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>)> {
        let envelope = self.verify_and_parse_webhook_at(body, timestamp, nonce, signature, now)?;
        self.decrypt_encrypted_webhook_xml(&envelope)
    }

    /// Check and decrypt an encrypted XML callback using the current clock.
    pub fn check_and_parse_encrypted_webhook_xml(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>)> {
        self.check_and_parse_encrypted_webhook_xml_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify and decrypt an encrypted XML callback using the current clock.
    pub fn verify_and_parse_encrypted_webhook_xml(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>)> {
        self.verify_and_parse_encrypted_webhook_xml_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Decode the configured callback encryption key into a zeroizing buffer.
    fn encryption_key(&self) -> HermesResult<Zeroizing<[u8; crate::aes_cbc::AES256_KEY_BYTES]>> {
        let configured = self.config.encoding_aes_key.as_ref().ok_or_else(|| {
            HermesError::Config(
                "encrypted WeCom callbacks require WECOM_ENCODING_AES_KEY".to_owned(),
            )
        })?;
        crate::aes_cbc::decode_encoding_aes_key(configured.as_str())
            .map(Zeroizing::new)
            .ok_or_else(|| HermesError::Config("wecom EncodingAESKey is invalid".to_owned()))
    }

    /// Parse a plain JSON callback used by internal relays into inbound text.
    ///
    /// This parser performs no signature verification and assumes the payload
    /// arrives from an authenticated upstream relay. Arrays are capped at
    /// `MAX_INBOUND_EVENTS` entries and text at `MAX_INBOUND_TEXT_BYTES`.
    ///
    /// # Errors
    /// Returns a validation refusal when a relay array exceeds the cap.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if let Some(items) = payload.as_array() {
            if items.len() > MAX_INBOUND_EVENTS {
                return Err(HermesError::Validation(format!(
                    "wecom relay payload must contain at most {MAX_INBOUND_EVENTS} events"
                )));
            }
            for item in items {
                Self::parse_one_event(item, &mut messages);
            }
        } else {
            Self::parse_one_event(payload, &mut messages);
        }
        Ok(messages)
    }

    /// Alias for [`WecomAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one plain callback object, skipping malformed events.
    fn parse_one_event(payload: &Value, messages: &mut Vec<InboundMessage>) {
        let sender = payload
            .get("FromUserName")
            .or_else(|| payload.get("from_user_name"))
            .or_else(|| payload.get("sender_id"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_wecom_user_id(raw).ok());
        let channel = payload
            .get("ToUserName")
            .or_else(|| payload.get("to_user_name"))
            .or_else(|| payload.get("chat_id"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_wecom_chat_id(raw).ok());
        let text = payload
            .get("Content")
            .or_else(|| payload.get("content"))
            .or_else(|| payload.get("text"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty() && value.len() <= MAX_INBOUND_TEXT_BYTES);
        let (Some(sender), Some(channel), Some(text)) = (sender, channel, text) else {
            return;
        };
        messages.push(InboundMessage {
            platform: WECOM_PLATFORM.to_owned(),
            channel_id: channel.to_owned(),
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: wecom_timestamp(
                payload
                    .get("CreateTime")
                    .or_else(|| payload.get("create_time")),
            ),
        });
    }

    /// Alias for [`WecomAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`WecomAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound WeCom message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(WECOM_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{WECOM_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(WECOM_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(WECOM_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(WECOM_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(WECOM_PLATFORM, sender_id, code)
    }

    /// Send text to a `touser:`, `toparty:`, or `chatid:` target.
    ///
    /// A bare target is treated as `touser:` for compatibility with direct
    /// recipient ids. Long bodies are split into at most 32 chunks. The access
    /// token is reused from cache while valid, and an expired-token errcode
    /// triggers exactly one refresh and retry per send.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = parse_target(target)?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "wecom outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text_bytes(text, WECOM_MAX_MESSAGE_BYTES);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "wecom outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        let mut access_token = self.cached_access_token(&base).await?;
        let mut url = build_send_url(&base, access_token.as_str())?;
        let (resolved, addrs) =
            resolve_and_validate(url.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let mut refreshed = false;
        for chunk in &chunks {
            let payload = target.payload(chunk, self.config.agent_id.as_str());
            loop {
                let response = client
                    .post(url.as_str())
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|error| {
                        wecom_transport_error(error, &self.config, access_token.as_str())
                    })?;
                let status = response.status();
                if !status.is_success() {
                    let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                    let preview = scrub_wecom_error(&body, &self.config, access_token.as_str());
                    return Err(HermesError::Provider(format!(
                        "wecom message send returned HTTP {status}: {preview}"
                    )));
                }
                let body = read_error_body_bounded(response, MAX_APPLICATION_BODY_BYTES).await;
                let Some(code) = application_error_code(&body, "errcode") else {
                    break;
                };
                if is_expired_token_errcode(code)
                    && self.config.access_token.is_none()
                    && !refreshed
                {
                    refreshed = true;
                    self.invalidate_cached_token().await;
                    access_token = self.cached_access_token(&base).await?;
                    url = build_send_url(&base, access_token.as_str())?;
                    continue;
                }
                return Err(HermesError::Provider(format!(
                    "wecom message send returned application errcode {code}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`WecomAdapter::send_message`].
    pub async fn send_text(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_message(target, text).await
    }

    /// Return a valid access token, refreshing the shared cache when needed.
    ///
    /// A directly configured token always wins; otherwise a cached token is
    /// reused while valid, and refreshes are serialized through a single-flight
    /// lock so concurrent sends cannot exhaust the daily token quota.
    async fn cached_access_token(&self, base: &str) -> HermesResult<Zeroizing<String>> {
        if let Some(token) = self.config.access_token.as_ref() {
            return Ok(Zeroizing::new(token.as_str().to_owned()));
        }
        if let Some(token) = self.valid_cached_token().await {
            return Ok(token);
        }
        let _refresh = self.refresh_lock.lock().await;
        if let Some(token) = self.valid_cached_token().await {
            return Ok(token);
        }
        let (token, lifetime) = self.fetch_access_token(base).await?;
        let cached = CachedAccessToken {
            token: token.clone(),
            expires_at: Instant::now() + Duration::from_secs(lifetime),
        };
        *self.token_cache.write().await = Some(cached);
        Ok(token)
    }

    /// Clone the cached token when it is still valid.
    async fn valid_cached_token(&self) -> Option<Zeroizing<String>> {
        let cache = self.token_cache.read().await;
        let cached = cache.as_ref()?;
        cached
            .is_valid(Instant::now())
            .then(|| Zeroizing::new(cached.token.as_str().to_owned()))
    }

    /// Drop the cached token so the next send refreshes it.
    async fn invalidate_cached_token(&self) {
        *self.token_cache.write().await = None;
    }

    /// Exchange corp credentials for a WeCom API access token.
    ///
    /// Returns the token and its effective lifetime in seconds: the response's
    /// `expires_in` minus a safety margin, clamped to sane bounds, with a
    /// default when the field is absent.
    async fn fetch_access_token(&self, base: &str) -> HermesResult<(Zeroizing<String>, u64)> {
        let endpoint =
            build_token_url(base, &self.config.corp_id, self.config.corp_secret.as_str())?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let empty_token = Zeroizing::new(String::new());
        let response =
            client.get(url.as_str()).send().await.map_err(|error| {
                wecom_transport_error(error, &self.config, empty_token.as_str())
            })?;
        let status = response.status();
        let body = Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
        if !status.is_success() {
            let preview = scrub_wecom_error(body.as_str(), &self.config, empty_token.as_str());
            return Err(HermesError::Provider(format!(
                "wecom access token returned HTTP {status}: {preview}"
            )));
        }
        let parsed = serde_json::from_str::<Value>(body.as_str()).map_err(|_| {
            HermesError::Provider("wecom access token response was not valid JSON".to_owned())
        })?;
        if parsed
            .get("errcode")
            .and_then(Value::as_i64)
            .is_some_and(|code| code != 0)
        {
            return Err(HermesError::Provider(
                "wecom access token request was rejected".to_owned(),
            ));
        }
        let token = parsed
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Provider("wecom access token response omitted the token".to_owned())
            })?;
        let token = validate_header_secret("wecom access token", token)?;
        let advertised = parsed
            .get("expires_in")
            .and_then(Value::as_i64)
            .filter(|secs| *secs > 0)
            .unwrap_or(DEFAULT_TOKEN_LIFETIME_SECS);
        let lifetime = advertised
            .saturating_sub(TOKEN_EXPIRY_MARGIN_SECS)
            .clamp(TOKEN_LIFETIME_BOUNDS_SECS.0, TOKEN_LIFETIME_BOUNDS_SECS.1);
        Ok((Zeroizing::new(token), u64::try_from(lifetime).unwrap_or(60)))
    }
}

impl fmt::Debug for WecomAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WecomAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for WecomAdapter {
    fn platform(&self) -> &str {
        WECOM_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, WECOM_PLATFORM)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

impl WecomTarget {
    /// Build the API payload for one text chunk.
    fn payload(&self, chunk: &str, agent_id: &str) -> Value {
        let mut payload = serde_json::Map::new();
        payload.insert("msgtype".to_owned(), Value::String("text".to_owned()));
        payload.insert(
            "agentid".to_owned(),
            agent_id.parse::<i64>().map_or(Value::Null, Value::from),
        );
        payload.insert("text".to_owned(), serde_json::json!({ "content": chunk }));
        match self {
            Self::User(target) => {
                payload.insert("touser".to_owned(), Value::String(target.clone()));
            }
            Self::Party(target) => {
                payload.insert("toparty".to_owned(), Value::String(target.clone()));
            }
            Self::Chat(target) => {
                payload.insert("chatid".to_owned(), Value::String(target.clone()));
            }
        }
        Value::Object(payload)
    }
}

/// Parse a user, party, or chat target.
fn parse_target(raw: &str) -> HermesResult<WecomTarget> {
    let trimmed = raw.trim();
    if let Some(value) = trimmed
        .strip_prefix("touser:")
        .or_else(|| trimmed.strip_prefix("user:"))
    {
        return Ok(WecomTarget::User(validate_wecom_touser(value)?));
    }
    if let Some(value) = trimmed
        .strip_prefix("toparty:")
        .or_else(|| trimmed.strip_prefix("party:"))
    {
        return Ok(WecomTarget::Party(validate_wecom_toparty(value)?));
    }
    if let Some(value) = trimmed
        .strip_prefix("chatid:")
        .or_else(|| trimmed.strip_prefix("chat:"))
    {
        return Ok(WecomTarget::Chat(validate_wecom_chat_id(value)?.to_owned()));
    }
    Ok(WecomTarget::User(validate_wecom_touser(trimmed)?))
}

/// Build the token-acquisition endpoint below a validated base.
fn build_token_url(api_base: &str, corp_id: &str, corp_secret: &str) -> HermesResult<Url> {
    let mut url = build_path_url(api_base, &["cgi-bin", "gettoken"])?;
    url.query_pairs_mut()
        .append_pair("corpid", corp_id)
        .append_pair("corpsecret", corp_secret);
    Ok(url)
}

/// Build the message-send endpoint with an access token query parameter.
fn build_send_url(api_base: &str, access_token: &str) -> HermesResult<Url> {
    let mut url = build_path_url(api_base, &["cgi-bin", "message", "send"])?;
    url.query_pairs_mut()
        .append_pair("access_token", access_token);
    Ok(url)
}

/// Append a fixed path below a validated base URL.
fn build_path_url(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "wecom API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "wecom API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(path);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn wecom_transport_error(
    error: reqwest::Error,
    config: &WecomConfig,
    access_token: &str,
) -> HermesError {
    let detail = scrub_wecom_error(&error.without_url().to_string(), config, access_token);
    HermesError::Provider(format!("wecom transport failure: {detail}"))
}

/// Scrub corp and callback credentials from a bounded error preview.
///
/// Both the raw secret and its percent-encoded form are redacted, so a query
/// string echoing `corpsecret` cannot leak it in encoded shape.
fn scrub_wecom_error(raw: &str, config: &WecomConfig, access_token: &str) -> String {
    let mut stripped = raw.to_owned();
    let encoding_key = config
        .encoding_aes_key
        .as_ref()
        .map_or("", |key| key.as_str());
    for secret in [
        config.corp_secret.as_str(),
        config.callback_token.as_str(),
        encoding_key,
        access_token,
    ] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
            let percent_encoded: String =
                url::form_urlencoded::byte_serialize(secret.as_bytes()).collect();
            if !percent_encoded.is_empty() {
                stripped = stripped.replace(&percent_encoded, "[REDACTED]");
            }
        }
    }
    scrub_error_preview(&stripped, "")
}

/// Parse a WeCom second timestamp, falling back to the current clock.
fn wecom_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let seconds = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    seconds
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
        .unwrap_or_else(OffsetDateTime::now_utc)
}

/// Parse a bounded authenticated relay callback batch for gateway dispatch.
///
/// Direct deliveries addressed to the receiving account are private chats,
/// while `chat_id`-addressed deliveries are group chats. Native IDs must be
/// present and are scoped by conversation for replay protection, and invalid
/// timestamps, identities, and text are rejected.
///
/// # Errors
/// Returns `TooManyItems` when a relay batch exceeds the inspection cap.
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
    let sender_id = payload
        .get("FromUserName")
        .or_else(|| payload.get("from_user_name"))
        .or_else(|| payload.get("sender_id"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_wecom_user_id(raw).ok())?;
    let (channel_id, chat_type) = payload
        .get("chat_id")
        .and_then(Value::as_str)
        .and_then(|raw| validate_wecom_chat_id(raw).ok())
        .map(|channel| (channel, "group"))
        .or_else(|| {
            ["ToUserName", "to_user_name"]
                .iter()
                .find_map(|key| payload.get(*key).and_then(Value::as_str))
                .and_then(|raw| validate_wecom_chat_id(raw).ok())
                .map(|channel| (channel, "dm"))
        })?;
    let text = crate::webhook::bounded_text(
        payload
            .get("Content")
            .or_else(|| payload.get("content"))
            .or_else(|| payload.get("text")),
    )?;
    let timestamp = crate::webhook::strict_unix_seconds(
        payload
            .get("CreateTime")
            .or_else(|| payload.get("create_time")),
    )?;
    let event_id = crate::webhook::scoped_event_id(
        channel_id,
        payload.get("MsgId").or_else(|| payload.get("msg_id")),
    )?;
    Some(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id.to_owned()),
        channel_id: Some(channel_id.to_owned()),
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

    /// Build a canonical synthetic EncodingAESKey without a credential.
    fn test_encoding_aes_key() -> String {
        let encoded =
            base64::engine::general_purpose::STANDARD.encode((0_u8..32).collect::<Vec<_>>());
        encoded.trim_end_matches('=').to_owned()
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> WecomAdapter {
        let config = WecomConfig::new(
            "ww_corp",
            test_secret("corp-secret"),
            "100001",
            test_secret("callback"),
        )
        .unwrap();
        WecomAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Adapter configured for encrypted XML callbacks.
    fn encrypted_adapter() -> WecomAdapter {
        let config = WecomConfig::new(
            "ww_corp",
            test_secret("corp-secret"),
            "100001",
            test_secret("callback"),
        )
        .unwrap()
        .with_encoding_aes_key(test_encoding_aes_key())
        .unwrap();
        WecomAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a pre-acquired access token.
    fn loopback_adapter(server: &MockServer) -> WecomAdapter {
        let config = WecomConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "ww_corp",
            test_secret("corp-secret"),
            "100001",
            test_secret("callback"),
            true,
        )
        .unwrap()
        .with_access_token(test_secret("access"))
        .unwrap();
        WecomAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Generate a signature for tests without exposing production internals.
    fn signature_for(
        adapter: &WecomAdapter,
        timestamp: &str,
        nonce: &str,
        encrypted: &str,
    ) -> String {
        callback_signature(
            adapter.config.callback_token.as_str(),
            timestamp,
            nonce,
            encrypted,
        )
    }

    /// Mock WeCom API that counts token-endpoint hits.
    ///
    /// When `expire_first_token` is set, the first issued token is rejected by
    /// the message endpoint with errcode 40001 so the refresh path runs.
    struct TokenServer {
        /// Bound loopback address of the server.
        address: std::net::SocketAddr,
        /// Token-endpoint hits recorded so far.
        token_hits: Arc<std::sync::Mutex<u32>>,
    }

    impl TokenServer {
        /// Spawn the mock on a random loopback port.
        async fn spawn(expire_first_token: bool) -> Self {
            let token_hits: Arc<std::sync::Mutex<u32>> = Arc::new(std::sync::Mutex::new(0));
            let hits = token_hits.clone();
            let app = axum::Router::new()
                .route(
                    "/cgi-bin/gettoken",
                    axum::routing::get(move || {
                        let hits = hits.clone();
                        async move {
                            let count = {
                                let mut hits =
                                    hits.lock().expect("token hit counter is not poisoned");
                                *hits += 1;
                                *hits
                            };
                            let token = if expire_first_token && count == 1 {
                                "mock-stale-token"
                            } else {
                                "mock-fresh-token"
                            };
                            let body = serde_json::json!({
                                "access_token": token,
                                "expires_in": 7_200,
                            });
                            (StatusCode::OK, body.to_string())
                        }
                    }),
                )
                .route(
                    "/cgi-bin/message/send",
                    axum::routing::post(|uri: axum::http::Uri| async move {
                        if uri
                            .query()
                            .is_some_and(|query| query.contains("mock-stale-token"))
                        {
                            (
                                StatusCode::OK,
                                "{\"errcode\":40001,\"errmsg\":\"invalid credential\"}".to_owned(),
                            )
                        } else {
                            (
                                StatusCode::OK,
                                "{\"errcode\":0,\"errmsg\":\"ok\"}".to_owned(),
                            )
                        }
                    }),
                );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("token mock binds a loopback port");
            let address = listener
                .local_addr()
                .expect("token mock reports its address");
            tokio::spawn(async move {
                axum::serve(listener, app)
                    .await
                    .expect("token mock serves until the test ends");
            });
            Self {
                address,
                token_hits,
            }
        }

        /// Token-endpoint hits recorded so far.
        fn token_hits(&self) -> u32 {
            *self
                .token_hits
                .lock()
                .expect("token hit counter is not poisoned")
        }
    }

    /// Loopback adapter that fetches tokens instead of using a static one.
    fn fetching_adapter(address: &std::net::SocketAddr) -> WecomAdapter {
        let config = WecomConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "ww_corp",
            test_secret("corp-secret"),
            "100001",
            test_secret("callback"),
            true,
        )
        .unwrap();
        WecomAdapter::new(config, test_secret("pairing")).unwrap()
    }

    #[test]
    fn sha1_matches_rfc3174_vectors() {
        assert_eq!(
            hex::encode(sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            hex::encode(sha1_digest(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
    }

    #[test]
    fn recipient_grammars_and_agent_ids_fail_closed() {
        assert_eq!(validate_wecom_user_id(" user_1 ").unwrap(), "user_1");
        assert_eq!(validate_wecom_party_id("party-1").unwrap(), "party-1");
        assert_eq!(validate_wecom_chat_id("chat_1").unwrap(), "chat_1");
        assert_eq!(
            validate_wecom_touser("user_1|user_2").unwrap(),
            "user_1|user_2"
        );
        assert_eq!(validate_wecom_toparty("1|2").unwrap(), "1|2");
        assert_eq!(validate_wecom_chatid("chat_1").unwrap(), "chat_1");
        for bad in [
            "",
            "   ",
            "../user",
            "user/1",
            "user 1",
            "user\n1",
            "user?x=1",
            "user#frag",
            "user|",
        ] {
            assert!(
                validate_wecom_user_id(bad).is_err(),
                "user accepted: {bad:?}"
            );
            assert!(
                validate_wecom_touser(bad).is_err(),
                "touser accepted: {bad:?}"
            );
        }
        let oversized = "9".repeat(21);
        for bad in ["", "0", "0x10", "1.5", "-1", "ten", oversized.as_str()] {
            assert!(
                WecomConfig::new(
                    "ww_corp",
                    test_secret("corp-secret"),
                    bad,
                    test_secret("callback")
                )
                .is_err(),
                "agent id accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_urls_and_redacts_credentials() {
        for bad in [
            "http://qyapi.weixin.qq.com",
            "https://10.0.0.1",
            "https://127.0.0.1",
            "https://169.254.169.254",
            "ftp://qyapi.weixin.qq.com",
            "https://qyapi.weixin.qq.com?token=1",
            "https://qyapi.weixin.qq.com#fragment",
        ] {
            assert!(
                WecomConfig::new_with_private_access(
                    bad,
                    "ww_corp",
                    test_secret("corp-secret"),
                    "100001",
                    test_secret("callback"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let corp_secret = test_secret("corp-secret");
        let callback = test_secret("callback");
        let access = test_secret("access");
        let config = WecomConfig::new("ww_corp", &corp_secret, "100001", &callback)
            .unwrap()
            .with_access_token(&access)
            .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&corp_secret, &callback, &access] {
            assert!(!rendered.contains(secret), "secret leaked: {rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = WecomAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&corp_secret), "{rendered}");
        assert!(!rendered.contains(&access), "{rendered}");
        assert!(
            WecomConfig::new(
                "ww_corp",
                "bad\r\nsecret",
                "100001",
                test_secret("callback")
            )
            .is_err()
        );
    }

    #[test]
    fn signatures_accept_fresh_and_reject_tampered_stale_or_replayed() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let encrypted = "ciphertext-value";
        let signature = signature_for(&adapter, &timestamp, nonce, encrypted);
        assert!(adapter.verify_webhook_signature_at(&timestamp, nonce, encrypted, &signature, now));
        let signature_nonce2 = signature_for(&adapter, &timestamp, "nonce-2", encrypted);
        assert!(adapter.verify_webhook_signature_at(
            &timestamp,
            "nonce-2",
            encrypted,
            &format!(" {signature_nonce2} "),
            now
        ));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, encrypted, "", now));
        assert!(
            !adapter.verify_webhook_signature_at(&timestamp, nonce, "tampered", &signature, now)
        );
        assert!(!adapter.verify_webhook_signature_at(
            &timestamp,
            nonce,
            encrypted,
            &signature.repeat(8),
            now
        ));
        let control_nonce = "bad\nnonce";
        let control_signature = signature_for(&adapter, &timestamp, control_nonce, encrypted);
        assert!(!adapter.verify_webhook_signature_at(
            &timestamp,
            control_nonce,
            encrypted,
            &control_signature,
            now
        ));
        let stale = (now.unix_timestamp() - WECOM_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = signature_for(&adapter, &stale, nonce, encrypted);
        assert!(!adapter.verify_webhook_signature_at(
            &stale,
            nonce,
            encrypted,
            &stale_signature,
            now
        ));
        let edge = (now.unix_timestamp() - WECOM_MAX_CLOCK_SKEW_SECS).to_string();
        let edge_signature = signature_for(&adapter, &edge, "nonce-3", encrypted);
        assert!(adapter.verify_webhook_signature_at(
            &edge,
            "nonce-3",
            encrypted,
            &edge_signature,
            now
        ));
        let millis = format!("{}000", now.unix_timestamp());
        let millis_signature = signature_for(&adapter, &millis, "nonce-4", encrypted);
        assert!(adapter.verify_webhook_signature_at(
            &millis,
            "nonce-4",
            encrypted,
            &millis_signature,
            now
        ));
        assert!(
            !adapter.verify_webhook_signature_at(&timestamp, nonce, encrypted, &signature, now)
        );
    }

    #[test]
    fn timestamp_nonce_boundary_shift_cannot_replay_a_callback() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let encrypted = "ciphertext-value";

        // Sorted, `00` + `01700000000` and `000` + `1700000000` concatenate
        // to the same signed string and name the same instant.
        let padded = signature_for(&adapter, "01700000000", "00", encrypted);
        let canonical = signature_for(&adapter, "1700000000", "000", encrypted);
        assert_eq!(padded, canonical);

        // The padded spelling is not one the vendor sends and is refused.
        assert!(!adapter.verify_webhook_signature_at("01700000000", "00", encrypted, &padded, now));
        // The canonical spelling is accepted once and refused as a replay after.
        assert!(adapter.verify_webhook_signature_at(
            "1700000000",
            "000",
            encrypted,
            &canonical,
            now
        ));
        assert!(!adapter.verify_webhook_signature_at(
            "1700000000",
            "000",
            encrypted,
            &canonical,
            now
        ));
    }

    #[test]
    fn replay_digest_follows_the_signature_and_the_payload() {
        let adapter = default_adapter();
        let encrypted = "ciphertext-value";
        let signature = signature_for(&adapter, "1700000000", "nonce", encrypted);

        assert_eq!(
            replay_digest(&signature, encrypted, "1700000000"),
            replay_digest(&signature, encrypted, "1700000000123")
        );
        assert_eq!(
            replay_digest(&signature, encrypted, "1700000000"),
            replay_digest(&signature.to_ascii_uppercase(), encrypted, " 1700000000 ")
        );
        assert_ne!(
            replay_digest(&signature, encrypted, "1700000000"),
            replay_digest(&signature, "other-ciphertext", "1700000000")
        );
        assert_ne!(
            replay_digest(&signature, encrypted, "1700000000"),
            replay_digest(&signature, encrypted, "1700000001")
        );
    }

    #[test]
    fn replay_ttl_covers_the_two_window_boundary() {
        let t0 = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = (t0.unix_timestamp() + WECOM_MAX_CLOCK_SKEW_SECS).to_string();
        let replay_at = t0 + time::Duration::seconds(2 * WECOM_MAX_CLOCK_SKEW_SECS);
        let stale_at = t0 + time::Duration::seconds(2 * WECOM_MAX_CLOCK_SKEW_SECS + 1);
        assert!(timestamp_is_fresh(&timestamp, t0));
        assert!(timestamp_is_fresh(&timestamp, replay_at));
        assert!(!timestamp_is_fresh(&timestamp, stale_at));

        let skew = u64::try_from(WECOM_MAX_CLOCK_SKEW_SECS).unwrap();
        assert_eq!(REPLAY_CACHE_TTL, Duration::from_secs(skew * 2 + 1));
        let digest = [9_u8; 32];
        let recorded = Instant::now();
        let mut cache = ReplayCache {
            seen: HashMap::new(),
        };
        cache.record_at(digest, recorded);
        assert!(cache.contains_at(&digest, recorded + Duration::from_secs(skew * 2)));
        assert!(!cache.contains_at(&digest, recorded + Duration::from_secs(skew * 2 + 1)));
    }

    #[test]
    fn xml_envelopes_reject_entities_and_verify_signatures() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let encrypted = "ciphertext-value";
        let signature = signature_for(&adapter, &timestamp, nonce, encrypted);
        let body = format!(
            "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{encrypted}]]></Encrypt></xml>"
        );
        let envelope = adapter
            .verify_and_parse_webhook_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .unwrap();
        assert_eq!(envelope.to_user_name, "ww_corp");
        assert_eq!(envelope.agent_id, "100001");
        assert_eq!(envelope.encrypt, encrypted);
        let replayed = adapter
            .verify_and_parse_webhook_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .unwrap_err();
        assert!(matches!(replayed, HermesError::Security(_)), "{replayed}");
        let tampered = body.replace(encrypted, "tampered");
        let error = adapter
            .verify_and_parse_webhook_at(
                tampered.as_bytes(),
                &timestamp,
                "nonce-2",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let cross_tenant = [
            ("recipient", body.replace("ww_corp", "ww_other"), "nonce-3"),
            ("agent", body.replace("100001", "100002"), "nonce-4"),
            (
                "no recipient",
                body.replace("<ToUserName><![CDATA[ww_corp]]></ToUserName>", ""),
                "nonce-5",
            ),
            (
                "no agent",
                body.replace("<AgentID>100001</AgentID>", ""),
                "nonce-6",
            ),
        ];
        for (label, bound, nonce) in cross_tenant {
            let signature = signature_for(&adapter, &timestamp, nonce, encrypted);
            let error = adapter
                .verify_and_parse_webhook_at(bound.as_bytes(), &timestamp, nonce, &signature, now)
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{label}: {error}"
            );
            assert!(
                error.to_string().contains("ToUserName or AgentID"),
                "{label}: {error}"
            );
        }
        for unsafe_body in [
            "<!DOCTYPE xml [<!ENTITY xxe SYSTEM \"https://example.invalid/x\">]><xml/>",
            "<xml><!ENTITY xxe SYSTEM \"file:///tmp/x\"><Encrypt>x</Encrypt></xml>",
        ] {
            let error = parse_encrypted_envelope(unsafe_body.as_bytes()).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
        assert!(parse_encrypted_envelope(b"<xml></xml>").is_err());
        assert!(
            parse_encrypted_envelope(b"<xml>".repeat(WECOM_MAX_WEBHOOK_BYTES).as_slice()).is_err()
        );
    }

    #[test]
    fn xml_scanner_rejects_smuggling_and_duplicates() {
        let base = "<xml><ToUserName>ww_corp</ToUserName><AgentID>100001</AgentID>";
        let tail = "<Encrypt>cipher</Encrypt></xml>";
        let comments = format!("{base}<!-- <FromUserName>spoof</FromUserName> -->{tail}");
        let children = scan_xml_children(&comments).unwrap();
        assert_eq!(xml_child(&children, "FromUserName"), None);
        let cdata_hijack = format!(
            "{base}<Content><![CDATA[<FromUserName>spoof</FromUserName>]]></Content>{tail}"
        );
        let children = scan_xml_children(&cdata_hijack).unwrap();
        assert_eq!(xml_child(&children, "FromUserName"), None, "{cdata_hijack}");
        assert_eq!(
            xml_child(&children, "Content").map(cdata_value),
            Some("<FromUserName>spoof</FromUserName>"),
            "{cdata_hijack}"
        );
        let inline_comment = format!(
            "{base}<Content>hello<!-- <FromUserName>spoof</FromUserName> --></Content>{tail}"
        );
        let children = scan_xml_children(&inline_comment).unwrap();
        assert_eq!(
            xml_child(&children, "FromUserName"),
            None,
            "{inline_comment}"
        );
        for nested in [
            format!("{base}<Content><FromUserName>spoof</FromUserName></Content>{tail}"),
            format!("{base}<Content><Nested>spoof</Nested></Content>{tail}"),
            format!("{base}<MsgType><Inner/></MsgType>{tail}"),
            "<xml><ToUserName><Inner/></ToUserName></xml>".to_owned(),
        ] {
            let error = scan_xml_children(&nested).unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{nested}: {error}"
            );
        }
        let literal = format!("{base}<Content><![CDATA[a</Content>b]]></Content>{tail}");
        let children = scan_xml_children(&literal).unwrap();
        assert_eq!(
            xml_child(&children, "Content").map(cdata_value),
            Some("a</Content>b")
        );
        for duplicate in [
            format!("{base}<Encrypt>a</Encrypt><Encrypt>b</Encrypt></xml>"),
            format!("{base}<ToUserName>spoof</ToUserName>{tail}"),
        ] {
            let error = scan_xml_children(&duplicate).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        let declared = format!("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n{comments}");
        assert!(scan_xml_children(&declared).is_ok());
        assert!(scan_xml_children(&format!("  {comments}")).is_ok());
        for malformed in [
            "<xml><!-- unterminated".to_owned(),
            "<xml><Encrypt>a</b></Encrypt></xml>".to_owned(),
            "<xml><Encrypt>a</Encrypt></xml>tail".to_owned(),
            format!("<xml>{}x{}</xml>", "<a>".repeat(20), "</a>".repeat(20)),
            "<foo/>".to_owned(),
        ] {
            assert!(
                scan_xml_children(&malformed).is_err(),
                "XML accepted: {malformed}"
            );
        }
    }

    #[test]
    fn encoding_aes_key_is_canonical_and_redacted() {
        let key = test_encoding_aes_key();
        assert_eq!(key.len(), 43);
        let config = WecomConfig::new(
            "ww_corp",
            test_secret("corp-secret"),
            "100001",
            test_secret("callback"),
        )
        .unwrap()
        .with_encoding_aes_key(&key)
        .unwrap();
        assert!(config.has_encoding_aes_key());
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(key.as_str()), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let mut scope = hermes_core::SecretScope::in_memory();
        config.register_redaction(&mut scope).unwrap();
        assert!(!scope.redact(&key).contains(key.as_str()));
        for bad in [
            key[..42].to_owned(),
            format!("{key}="),
            format!("-{}", &key[1..]),
            "not-a-canonical-key".to_owned(),
        ] {
            assert!(
                WecomConfig::new(
                    "ww_corp",
                    test_secret("corp-secret"),
                    "100001",
                    test_secret("callback"),
                )
                .unwrap()
                .with_encoding_aes_key(&bad)
                .is_err(),
                "EncodingAESKey accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn encrypted_callbacks_round_trip_and_reject_replay() {
        let adapter = encrypted_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "encrypted-1";
        let xml = "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><FromUserName><![CDATA[user_1]]></FromUserName><CreateTime>1700000000</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[hello encrypted]]></Content><MsgId>9001</MsgId><AgentID>100001</AgentID></xml>";
        let encrypt = encrypt_callback_xml_for_test(
            &test_encoding_aes_key(),
            "ww_corp",
            xml.as_bytes(),
            &[7_u8; 16],
        )
        .unwrap();
        let body = format!(
            "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{encrypt}]]></Encrypt></xml>"
        );
        let signature = signature_for(&adapter, &timestamp, nonce, &encrypt);
        let (messages, message_id) = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                nonce,
                &signature,
                now,
            )
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].text, "hello encrypted");
        assert_eq!(messages[0].sender_id, "user_1");
        assert_eq!(message_id.as_deref(), Some("9001"));
        let (messages, _) = adapter
            .verify_and_parse_encrypted_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                nonce,
                &signature,
                now,
            )
            .unwrap();
        assert_eq!(messages.len(), 1);
        let replay = adapter
            .verify_and_parse_encrypted_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                nonce,
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(replay, HermesError::Security(_)), "{replay}");
    }

    #[test]
    fn encrypted_callbacks_reject_wrong_key_receiveid_and_forged_signatures() {
        let adapter = encrypted_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let xml = "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><FromUserName><![CDATA[user_1]]></FromUserName><CreateTime>1700000000</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[hello encrypted]]></Content><MsgId>9001</MsgId><AgentID>100001</AgentID></xml>";

        let mut wrong_key_bytes = (1_u8..33).collect::<Vec<_>>();
        wrong_key_bytes[0] = 0xff;
        let wrong_key = base64::engine::general_purpose::STANDARD
            .encode(wrong_key_bytes)
            .trim_end_matches('=')
            .to_owned();
        let wrong_key_encrypt =
            encrypt_callback_xml_for_test(&wrong_key, "ww_corp", xml.as_bytes(), &[8_u8; 16])
                .unwrap();
        let wrong_key_body = format!(
            "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{wrong_key_encrypt}]]></Encrypt></xml>"
        );
        let signature = signature_for(&adapter, &timestamp, "wrong-key", &wrong_key_encrypt);
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                wrong_key_body.as_bytes(),
                &timestamp,
                "wrong-key",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(!error.to_string().contains(test_encoding_aes_key().as_str()));

        let wrong_receiveid_encrypt = encrypt_callback_xml_for_test(
            &test_encoding_aes_key(),
            "ww_other",
            xml.as_bytes(),
            &[9_u8; 16],
        )
        .unwrap();
        let wrong_receiveid_body = format!(
            "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{wrong_receiveid_encrypt}]]></Encrypt></xml>"
        );
        let signature = signature_for(
            &adapter,
            &timestamp,
            "wrong-receiveid",
            &wrong_receiveid_encrypt,
        );
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                wrong_receiveid_body.as_bytes(),
                &timestamp,
                "wrong-receiveid",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        let forged = "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[not-base64]]></Encrypt></xml>";
        let error = adapter
            .check_encrypted_webhook_envelope_at(
                forged.as_bytes(),
                &timestamp,
                "forged",
                &signature_for(&adapter, &timestamp, "forged", "different"),
                now,
            )
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("signature verification failed")),
            "{error}"
        );
        let authentic = signature_for(&adapter, &timestamp, "authentic", "not-base64");
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                forged.as_bytes(),
                &timestamp,
                "authentic",
                &authentic,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn encrypted_callbacks_reject_inner_xxe() {
        let adapter = encrypted_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();

        let xxe = "<!DOCTYPE xml [<!ENTITY xxe SYSTEM \"https://example.invalid/x\">]><xml><ToUserName>ww_corp</ToUserName><FromUserName>user_1</FromUserName><MsgType>text</MsgType><Content>&xxe;</Content><AgentID>100001</AgentID></xml>";
        let xxe_encrypt = encrypt_callback_xml_for_test(
            &test_encoding_aes_key(),
            "ww_corp",
            xxe.as_bytes(),
            &[10_u8; 16],
        )
        .unwrap();
        let xxe_body = format!(
            "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{xxe_encrypt}]]></Encrypt></xml>"
        );
        let signature = signature_for(&adapter, &timestamp, "xxe", &xxe_encrypt);
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                xxe_body.as_bytes(),
                &timestamp,
                "xxe",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn encrypted_callbacks_reject_corrupt_padding() {
        let adapter = encrypted_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let xml = "<xml><ToUserName>ww_corp</ToUserName><FromUserName>user_1</FromUserName><MsgType>text</MsgType><Content>padded</Content><MsgId>7</MsgId><AgentID>100001</AgentID></xml>";
        let mut frame = callback_frame(&[0x19_u8; 16], "ww_corp", xml.as_bytes()).unwrap();
        let padding = 32 - (frame.len() % 32);
        frame.resize(frame.len() + padding, u8::try_from(padding).unwrap());
        let last = frame.len() - 1;
        frame[last] ^= 0x01;
        let encrypt = encrypt_callback_blocks_for_test(&test_encoding_aes_key(), &frame).unwrap();
        let body = format!(
            "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{encrypt}]]></Encrypt></xml>"
        );
        let signature = signature_for(&adapter, &timestamp, "padding", &encrypt);
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "padding",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn encrypted_echo_verification_is_idempotent_and_bounded() {
        let adapter = encrypted_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "echo-nonce";
        let echostr = encrypt_callback_xml_for_test(
            &test_encoding_aes_key(),
            "ww_corp",
            b"echo-plaintext",
            &[0x31_u8; 16],
        )
        .unwrap();
        let signature = signature_for(&adapter, &timestamp, nonce, &echostr);
        for _ in 0..2 {
            assert_eq!(
                adapter
                    .verify_and_decrypt_echo_at(&timestamp, nonce, &echostr, &signature, now)
                    .unwrap(),
                "echo-plaintext"
            );
        }
        let forged = signature_for(&adapter, &timestamp, "other", &echostr);
        assert!(
            adapter
                .verify_and_decrypt_echo_at(&timestamp, nonce, &echostr, &forged, now)
                .is_err()
        );
        let wrong_receiveid = encrypt_callback_xml_for_test(
            &test_encoding_aes_key(),
            "ww_other",
            b"echo-plaintext",
            &[0x32_u8; 16],
        )
        .unwrap();
        let signature = signature_for(&adapter, &timestamp, nonce, &wrong_receiveid);
        assert!(
            adapter
                .verify_and_decrypt_echo_at(&timestamp, nonce, &wrong_receiveid, &signature, now)
                .is_err()
        );
        let missing_key_signature = signature_for(&adapter, &timestamp, "missing-key", &echostr);
        assert!(
            default_adapter()
                .verify_and_decrypt_echo_at(
                    &timestamp,
                    "missing-key",
                    &echostr,
                    &missing_key_signature,
                    now
                )
                .is_err()
        );
    }

    #[test]
    fn plain_callback_parser_skips_malformed_events() {
        let adapter = default_adapter();
        let payload = serde_json::json!([
            {
                "ToUserName": "ww_corp",
                "FromUserName": "user_1",
                "CreateTime": 1_700_000_000,
                "Content": "hello"
            },
            { "FromUserName": "../bad", "Content": "bad" },
            { "ToUserName": "ww_corp", "FromUserName": "user_2", "Content": "  " }
        ]);
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, WECOM_PLATFORM);
        assert_eq!(messages[0].sender_id, "user_1");
        assert_eq!(messages[0].channel_id, "ww_corp");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(WECOM_PLATFORM, "ww_corp", "user_1", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("user_1", &code).unwrap();
        assert!(adapter.is_authorized("user_1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("user_2", &code).is_err());
        let foreign = InboundMessage::new("other", "ww_corp", "user_1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in ["", " ", "../user", "user/1", "chatid:", "touser:"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message = OutboundMessage::new(WECOM_PLATFORM, "user_1", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_utf8_text_for_user_party_and_chat_targets() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!(
            "{}{}",
            "a".repeat(WECOM_MAX_MESSAGE_CHARS - 1),
            "é".repeat(2)
        );
        adapter
            .send_message("touser:user_1|user_2", &text)
            .await
            .unwrap();
        adapter
            .send_message("toparty:1|2", "party body")
            .await
            .unwrap();
        adapter
            .send_message("chatid:chat_1", "chat body")
            .await
            .unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].body["touser"], "user_1|user_2");
        assert_eq!(calls[1].body["touser"], "user_1|user_2");
        assert_eq!(calls[2].body["toparty"], "1|2");
        assert_eq!(calls[3].body["chatid"], "chat_1");
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/cgi-bin/message/send");
            assert_eq!(call.body["msgtype"], "text");
            assert_eq!(call.body["agentid"], 100_001);
        }
        let joined: String = calls[..2]
            .iter()
            .map(|call| call.body["text"]["content"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_cuts_wide_text_to_the_byte_limit_the_api_enforces() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        // 2,048 characters of CJK text sit at the character limit and three
        // times past the byte limit.
        let text = "中文".repeat(1_024);
        adapter.send_message("touser:user_1", &text).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 4, "one chunk per 682 whole characters");
        let joined: String = calls
            .iter()
            .map(|call| {
                let content = call.body["text"]["content"].as_str().unwrap();
                assert!(
                    content.len() <= WECOM_MAX_MESSAGE_BYTES,
                    "chunk of {} bytes was sent",
                    content.len()
                );
                content
            })
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_fails_closed_on_nonzero_errcode_and_accepts_zero() {
        let server = MockServer::spawn_with_body(
            StatusCode::OK,
            r#"{"errcode":40013,"errmsg":"invalid corpid"}"#,
        )
        .await;
        let adapter = loopback_adapter(&server);
        let error = adapter
            .send_message("touser:user_1", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("40013"), "{error}");
        assert_eq!(server.captured().len(), 1);

        let server =
            MockServer::spawn_with_body(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
        let adapter = loopback_adapter(&server);
        adapter
            .send_message("touser:user_1", "hello")
            .await
            .unwrap();
        assert_eq!(server.captured().len(), 1);
    }

    #[test]
    fn endpoints_preserve_paths_and_escape_secrets() {
        let token = build_token_url("https://example.org/gateway/", "ww_corp", "sec+/=").unwrap();
        assert_eq!(token.path(), "/gateway/cgi-bin/gettoken");
        let pairs: std::collections::HashMap<_, _> = token.query_pairs().into_owned().collect();
        assert_eq!(pairs.get("corpid").map(String::as_str), Some("ww_corp"));
        assert_eq!(pairs.get("corpsecret").map(String::as_str), Some("sec+/="));
        let send = build_send_url("https://example.org/gateway/", "tok+/=").unwrap();
        assert_eq!(send.path(), "/gateway/cgi-bin/message/send");
        let pairs: std::collections::HashMap<_, _> = send.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("access_token").map(String::as_str),
            Some("tok+/=")
        );
    }

    #[test]
    fn callback_signature_sorts_all_four_components() {
        let signature = callback_signature("token", "1700000000", "nonce", "cipher");
        let mut parts = ["token", "1700000000", "nonce", "cipher"];
        parts.sort_unstable();
        assert_eq!(
            signature,
            hex::encode(sha1_digest(parts.concat().as_bytes()))
        );
        assert_eq!(signature.len(), 40);
    }

    #[tokio::test]
    async fn consecutive_sends_fetch_the_access_token_once() {
        let server = TokenServer::spawn(false).await;
        let adapter = fetching_adapter(&server.address);
        adapter
            .send_message("touser:user_1", "first body")
            .await
            .unwrap();
        adapter
            .send_message("touser:user_1", "second body")
            .await
            .unwrap();
        assert_eq!(server.token_hits(), 1);
    }

    #[tokio::test]
    async fn expired_token_errcode_refreshes_once_and_retries() {
        let server = TokenServer::spawn(true).await;
        let adapter = fetching_adapter(&server.address);
        adapter
            .send_message("touser:user_1", "hello")
            .await
            .unwrap();
        assert_eq!(server.token_hits(), 2);
        adapter
            .send_message("touser:user_1", "again")
            .await
            .unwrap();
        assert_eq!(server.token_hits(), 2);
    }

    #[test]
    fn relay_parsing_is_bounded_and_scrubs_percent_encoded_secrets() {
        let adapter = default_adapter();
        let events: Vec<Value> = (0..=MAX_INBOUND_EVENTS)
            .map(|index| {
                serde_json::json!({
                    "ToUserName": "ww_corp",
                    "FromUserName": "user_1",
                    "Content": index,
                })
            })
            .collect();
        let error = adapter
            .parse_inbound_events(&Value::Array(events))
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let oversized = "x".repeat(MAX_INBOUND_TEXT_BYTES + 1);
        let messages = adapter
            .parse_inbound_events(&serde_json::json!({
                "ToUserName": "ww_corp",
                "FromUserName": "user_1",
                "Content": oversized,
            }))
            .unwrap();
        assert_eq!(messages.len(), 0);
        let secret = "sec+/=&part";
        let config =
            WecomConfig::new("ww_corp", secret, "100001", test_secret("callback")).unwrap();
        let encoded: String = url::form_urlencoded::byte_serialize(secret.as_bytes()).collect();
        assert_ne!(secret, encoded);
        let raw = format!("upstream echoed {secret} and {encoded}");
        let scrubbed = scrub_wecom_error(&raw, &config, "");
        assert!(!scrubbed.contains(secret), "{scrubbed}");
        assert!(!scrubbed.contains(&encoded), "{scrubbed}");
        let loopback = WecomConfig::new_with_private_access(
            "http://127.0.0.1:8080",
            "ww_corp",
            test_secret("corp-secret"),
            "100001",
            test_secret("callback"),
            true,
        )
        .unwrap();
        assert!(loopback.allows_private_targets());
        assert!(loopback.clone().with_private_access(false).is_err());
    }
}
