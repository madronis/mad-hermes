//! Weixin / WeChat Official Account and bridge adapter.
//!
//! [`WeixinAdapter`] verifies Official Account callbacks and delivers custom
//! text messages:
//!
//! - `signature` is a pure-Rust SHA-1 digest over the lexically sorted token,
//!   timestamp, and nonce, compared with [`Redactor::constant_time_eq`];
//! - encrypted callbacks verify a `msg_signature` over the sorted token,
//!   timestamp, nonce, and `<Encrypt>` payload and decrypt AES-256-CBC
//!   envelopes with 32-byte PKCS#7 padding; plain XML callbacks must be
//!   enabled explicitly with [`WeixinConfig::with_plaintext_webhook`];
//! - timestamps are bounded to `WEIXIN_MAX_CLOCK_SKEW_SECS` seconds, verified
//!   callbacks are deduplicated through a bounded replay cache, and callback
//!   XML is scanned by a strict depth-1 parser that skips comments and CDATA
//!   without smuggling, rejects nested child elements and `DOCTYPE`/`ENTITY`
//!   declarations; deferred verification paths record replay keys only
//!   through an explicit [`WeixinAdapter::commit_callback_replay`], while the
//!   GET URL-verification handshake is idempotent and never consumes replay
//!   state;
//! - `openid` values use a strict bounded ASCII grammar, and envelopes are
//!   bound to the configured account `ToUserName` when set;
//! - the bridge/API base is SSRF-validated, resolved, and address-pinned with
//!   redirects disabled; the app secret and access token are [`zeroize::Zeroizing`],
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
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_APPLICATION_BODY_BYTES, MAX_ERROR_BODY_BYTES, PairingAuth, application_error_code,
    pinned_http_client, read_error_body_bounded, resolve_and_validate, sanitize_url_error,
    scrub_error_preview, scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const WEIXIN_PLATFORM: &str = "weixin";

/// Default WeChat Official Account API origin.
pub const DEFAULT_WEIXIN_API_BASE: &str = "https://api.weixin.qq.com";

/// Maximum UTF-8 characters per outbound text chunk.
pub const WEIXIN_MAX_MESSAGE_CHARS: usize = 2_048;

/// Maximum accepted callback clock skew, in seconds.
pub const WEIXIN_MAX_CLOCK_SKEW_SECS: i64 = 300;

/// Maximum openid or account identifier length, in bytes.
pub const WEIXIN_MAX_ID_BYTES: usize = 128;

/// Maximum callback XML size, in bytes.
pub const WEIXIN_MAX_WEBHOOK_BYTES: usize = 64 * 1024;

/// Maximum verified callback digests retained for replay defense.
const MAX_REPLAY_CACHE_ENTRIES: usize = 4_096;

/// How long a verified callback digest blocks replays (both clock-skew
/// windows plus one second, covering a timestamp accepted at either edge).
const REPLAY_CACHE_TTL: Duration =
    Duration::from_secs(WEIXIN_MAX_CLOCK_SKEW_SECS.unsigned_abs() * 2 + 1);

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

/// Configuration for the Weixin adapter.
///
/// The app secret, callback token, and optional access token live in
/// [`Zeroizing`] buffers and never appear in [`Debug`] output.
#[derive(Clone)]
pub struct WeixinConfig {
    /// Validated API/bridge base URL without a trailing slash.
    api_base: String,
    /// Official Account app id.
    app_id: String,
    /// Official Account app secret.
    app_secret: Zeroizing<String>,
    /// Callback signature token.
    callback_token: Zeroizing<String>,
    /// Official Account EncodingAESKey for encrypted callback payloads.
    callback_encryption_key: Option<Zeroizing<String>>,
    /// Optional pre-acquired API access token.
    access_token: Option<Zeroizing<String>>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
    /// Optional Official Account original id enforced on callbacks.
    account_id: Option<String>,
    /// Whether plain XML callbacks are accepted (legacy migration only).
    allow_plaintext_webhook: bool,
}

impl WeixinConfig {
    /// Construct a production configuration with the default API origin.
    pub fn new(
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        callback_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_WEIXIN_API_BASE,
            app_id,
            app_secret,
            callback_token,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        callback_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let app_id = validate_app_id(app_id.as_ref())?;
        let app_secret = Zeroizing::new(validate_header_secret(
            "weixin app secret",
            app_secret.as_ref(),
        )?);
        let callback_token = Zeroizing::new(validate_callback_secret(callback_token.as_ref())?);
        Ok(Self {
            api_base,
            app_id,
            app_secret,
            callback_token,
            callback_encryption_key: None,
            access_token: None,
            allow_private,
            account_id: None,
            allow_plaintext_webhook: false,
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

    /// Bind callbacks to a specific Official Account original id.
    ///
    /// When set, callback envelopes must carry this id as `ToUserName`.
    ///
    /// # Errors
    /// Returns a validation refusal when the account id is not a bounded
    /// identifier.
    pub fn with_account_id(mut self, account_id: impl Into<String>) -> HermesResult<Self> {
        let account_id = account_id.into();
        let validated = validate_weixin_account_id(&account_id)?;
        self.account_id = Some(validated.to_owned());
        Ok(self)
    }

    /// Set whether plain (unencrypted) XML callbacks are accepted.
    ///
    /// Encrypted callbacks with a verified `msg_signature` are always allowed;
    /// plain XML callbacks are rejected with a security refusal unless this is
    /// enabled explicitly for legacy migration.
    #[must_use]
    pub fn with_plaintext_webhook(mut self, allow: bool) -> Self {
        self.allow_plaintext_webhook = allow;
        self
    }

    /// Attach the Official Account EncodingAESKey used to decrypt `<Encrypt>`.
    pub fn with_callback_encryption_key(mut self, key: impl AsRef<str>) -> HermesResult<Self> {
        let key = validate_callback_encryption_key(key.as_ref())?;
        self.callback_encryption_key = Some(Zeroizing::new(key));
        Ok(self)
    }

    /// Attach a pre-acquired Weixin API access token.
    pub fn with_access_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("weixin access token", token.as_ref())?;
        self.access_token = Some(Zeroizing::new(token));
        Ok(self)
    }

    /// Validated API/bridge base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Official Account app id.
    pub fn app_id(&self) -> &str {
        &self.app_id
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Configured Official Account original id, when callbacks are bound.
    pub fn account_id(&self) -> Option<&str> {
        self.account_id.as_deref()
    }

    /// Whether plain XML callbacks are accepted.
    pub fn allow_plaintext_webhook(&self) -> bool {
        self.allow_plaintext_webhook
    }

    /// Whether encrypted callback payload decoding is configured.
    pub fn has_callback_encryption_key(&self) -> bool {
        self.callback_encryption_key.is_some()
    }

    /// Whether an API access token was supplied directly.
    pub fn has_access_token(&self) -> bool {
        self.access_token.is_some()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("WEIXIN_APP_SECRET", self.app_secret.as_str())?;
        scope.set("WEIXIN_CALLBACK_TOKEN", self.callback_token.as_str())?;
        if let Some(key) = self.callback_encryption_key.as_ref() {
            scope.set("WEIXIN_ENCODING_AES_KEY", key.as_str())?;
        }
        if let Some(token) = self.access_token.as_ref() {
            scope.set("WEIXIN_ACCESS_TOKEN", token.as_str())?;
        }
        Ok(())
    }
}

impl fmt::Debug for WeixinConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeixinConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("app_id", &self.app_id)
            .field("app_secret", &"[REDACTED]")
            .field("callback_token", &"[REDACTED]")
            .field("callback_encryption_key", &"[REDACTED]")
            .field("access_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .field("account_id", &self.account_id)
            .field("allow_plaintext_webhook", &self.allow_plaintext_webhook)
            .finish()
    }
}

/// Normalize and SSRF-validate the Weixin API/bridge base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "weixin API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "weixin API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "weixin API base URL must not contain a query or fragment".to_owned(),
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
            "weixin API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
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
    validate_identity_field("weixin callback token", raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

const AES_BLOCK_BYTES: usize = 16;

/// Weixin Official Account PKCS#7 padding multiple, in bytes.
///
/// AES-CBC still processes 16-byte blocks; the vendor pads the framed
/// plaintext to a multiple of 32 bytes.
const WEIXIN_PKCS7_BLOCK_BYTES: usize = 32;

const AES256_ROUND_KEY_WORDS: usize = 60;
const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

/// Validate a 43-character Official Account EncodingAESKey.
///
/// The accepted alphabet is the full standard Base64 set
/// (`[A-Za-z0-9+/]`); padding, whitespace, control characters, and
/// non-canonical trailing bits fail closed.
fn validate_callback_encryption_key(raw: &str) -> HermesResult<String> {
    if raw.len() != 43
        || !raw
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'))
    {
        return Err(HermesError::Validation(
            "weixin EncodingAESKey must contain exactly 43 standard Base64 characters".to_owned(),
        ));
    }
    let decoded = decode_callback_encryption_key(raw).ok_or_else(|| {
        HermesError::Validation("weixin EncodingAESKey must decode to 32 bytes".to_owned())
    })?;
    let canonical = base64::engine::general_purpose::STANDARD.encode(decoded);
    if canonical.trim_end_matches('=') != raw {
        return Err(HermesError::Validation(
            "weixin EncodingAESKey must be canonical standard Base64".to_owned(),
        ));
    }
    Ok(raw.to_owned())
}

/// Decode the padded Base64 representation of an EncodingAESKey.
fn decode_callback_encryption_key(raw: &str) -> Option<[u8; 32]> {
    base64::engine::general_purpose::STANDARD
        .decode(format!("{raw}="))
        .ok()?
        .try_into()
        .ok()
}

/// Multiply two bytes in the AES finite field.
fn aes_gf_multiply(mut left: u8, mut right: u8) -> u8 {
    let mut product = 0_u8;
    for _ in 0..8 {
        if right & 1 != 0 {
            product ^= left;
        }
        left = (left << 1) ^ if left & 0x80 == 0 { 0 } else { 0x1b };
        right >>= 1;
    }
    product
}

/// Expand a 32-byte key into AES-256 round-key words.
fn aes256_round_keys(key: &[u8; 32]) -> [u32; AES256_ROUND_KEY_WORDS] {
    let mut words = [0_u32; AES256_ROUND_KEY_WORDS];
    for (index, chunk) in key.as_chunks::<4>().0.iter().enumerate() {
        words[index] = u32::from_be_bytes(*chunk);
    }
    let mut round_constant = 1_u8;
    for index in 8..AES256_ROUND_KEY_WORDS {
        let mut temporary = words[index - 1];
        if index % 8 == 0 {
            temporary = aes_sub_word(temporary.rotate_left(8)) ^ (u32::from(round_constant) << 24);
            round_constant = aes_gf_multiply(round_constant, 2);
        } else if index % 8 == 4 {
            temporary = aes_sub_word(temporary);
        }
        words[index] = words[index - 8] ^ temporary;
    }
    words
}

/// Apply the AES S-box to one key-schedule word.
fn aes_sub_word(word: u32) -> u32 {
    let bytes = word.to_be_bytes().map(|byte| AES_SBOX[usize::from(byte)]);
    u32::from_be_bytes(bytes)
}

/// Derive the inverse S-box from the canonical forward table.
fn aes_inverse_sbox() -> [u8; 256] {
    let mut inverse = [0_u8; 256];
    for (index, value) in AES_SBOX.iter().enumerate() {
        inverse[usize::from(*value)] = u8::try_from(index).unwrap_or(0);
    }
    inverse
}

/// XOR one round key into a column-major AES state.
fn aes_add_round_key(state: &mut [u8; 16], words: &[u32; 60], round: usize) {
    for (column, word) in words.iter().skip(round * 4).take(4).enumerate() {
        for (row, byte) in word.to_be_bytes().iter().enumerate() {
            state[column * 4 + row] ^= byte;
        }
    }
}

/// Substitute state bytes with a forward or inverse S-box.
fn aes_substitute(state: &mut [u8; 16], table: &[u8; 256]) {
    for byte in state {
        *byte = table[usize::from(*byte)];
    }
}

/// Shift AES rows, optionally in the inverse direction.
fn aes_shift_rows(state: &mut [u8; 16], inverse: bool) {
    let initial = *state;
    for row in 1..4 {
        for column in 0..4 {
            let source = if inverse {
                (column + 4 - row) % 4
            } else {
                (column + row) % 4
            };
            state[column * 4 + row] = initial[source * 4 + row];
        }
    }
}

/// Mix one AES column with the forward or inverse matrix.
fn aes_mix_columns(state: &mut [u8; 16], inverse: bool) {
    let coefficients = if inverse {
        [
            [14, 11, 13, 9],
            [9, 14, 11, 13],
            [13, 9, 14, 11],
            [11, 13, 9, 14],
        ]
    } else {
        [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]]
    };
    for column in state.as_chunks_mut::<4>().0 {
        let initial: [u8; 4] = *column;
        for (row, output) in column.iter_mut().enumerate() {
            *output = (0..4).fold(0_u8, |value, factor| {
                value ^ aes_gf_multiply(initial[factor], coefficients[row][factor])
            });
        }
    }
}

/// Encrypt one AES-256 block.
fn aes256_encrypt_block(block: [u8; 16], words: &[u32; 60]) -> [u8; 16] {
    let mut state = block;
    aes_add_round_key(&mut state, words, 0);
    for round in 1..14 {
        aes_substitute(&mut state, &AES_SBOX);
        aes_shift_rows(&mut state, false);
        aes_mix_columns(&mut state, false);
        aes_add_round_key(&mut state, words, round);
    }
    aes_substitute(&mut state, &AES_SBOX);
    aes_shift_rows(&mut state, false);
    aes_add_round_key(&mut state, words, 14);
    state
}

/// Decrypt one AES-256 block.
fn aes256_decrypt_block(block: [u8; 16], words: &[u32; 60], inverse_sbox: &[u8; 256]) -> [u8; 16] {
    let mut state = block;
    aes_add_round_key(&mut state, words, 14);
    for round in (1..14).rev() {
        aes_shift_rows(&mut state, true);
        aes_substitute(&mut state, inverse_sbox);
        aes_add_round_key(&mut state, words, round);
        aes_mix_columns(&mut state, true);
    }
    aes_shift_rows(&mut state, true);
    aes_substitute(&mut state, inverse_sbox);
    aes_add_round_key(&mut state, words, 0);
    state
}

/// Encode the Official Account random-prefix, length, XML, and AppID frame.
fn encrypt_callback_payload(
    key: &[u8; 32],
    random: &[u8; 16],
    app_id: &str,
    xml: &[u8],
) -> HermesResult<String> {
    let xml_length = u32::try_from(xml.len()).map_err(|_| {
        HermesError::Validation("weixin callback XML is too large to encrypt".to_owned())
    })?;
    let mut padded = Vec::with_capacity(xml.len().saturating_add(app_id.len() + 48));
    padded.extend_from_slice(random);
    padded.extend_from_slice(&xml_length.to_be_bytes());
    padded.extend_from_slice(xml);
    padded.extend_from_slice(app_id.as_bytes());
    let padding = WEIXIN_PKCS7_BLOCK_BYTES - (padded.len() % WEIXIN_PKCS7_BLOCK_BYTES);
    padded.resize(
        padded.len().saturating_add(padding),
        u8::try_from(padding).unwrap_or(32),
    );
    let words = aes256_round_keys(key);
    let mut previous: [u8; 16] = key[..AES_BLOCK_BYTES].try_into().unwrap_or([0; 16]);
    for chunk in padded.as_chunks_mut::<AES_BLOCK_BYTES>().0 {
        for (byte, prior) in chunk.iter_mut().zip(previous) {
            *byte ^= prior;
        }
        let block: [u8; 16] = *chunk;
        previous = aes256_encrypt_block(block, &words);
        chunk.copy_from_slice(&previous);
    }
    Ok(base64::engine::general_purpose::STANDARD.encode(padded))
}

/// Decrypt and validate one signed Official Account `<Encrypt>` payload.
fn decrypt_callback_payload(key: &[u8; 32], app_id: &str, encrypted: &str) -> Option<Vec<u8>> {
    let ciphertext = base64::engine::general_purpose::STANDARD
        .decode(encrypted)
        .ok()?;
    if ciphertext.is_empty() || ciphertext.len() % AES_BLOCK_BYTES != 0 {
        return None;
    }
    let words = aes256_round_keys(key);
    let inverse_sbox = aes_inverse_sbox();
    let mut previous: [u8; 16] = key[..AES_BLOCK_BYTES].try_into().ok()?;
    let mut padded = Vec::with_capacity(ciphertext.len());
    for chunk in ciphertext.as_chunks::<AES_BLOCK_BYTES>().0 {
        let block: [u8; 16] = *chunk;
        let mut plaintext = aes256_decrypt_block(block, &words, &inverse_sbox);
        for (byte, prior) in plaintext.iter_mut().zip(previous) {
            *byte ^= prior;
        }
        padded.extend_from_slice(&plaintext);
        previous = block;
    }
    let padding = usize::from(*padded.last()?);
    if padding == 0 || padding > WEIXIN_PKCS7_BLOCK_BYTES || padding > padded.len() {
        return None;
    }
    let padding_byte = u8::try_from(padding).ok()?;
    let valid_padding = padded[padded.len() - padding..]
        .iter()
        .fold(0_u8, |difference, byte| difference | (*byte ^ padding_byte));
    if valid_padding != 0 {
        return None;
    }
    let frame = &padded[..padded.len() - padding];
    let xml_length =
        usize::try_from(u32::from_be_bytes(frame.get(16..20)?.try_into().ok()?)).ok()?;
    let xml_end = 20_usize.checked_add(xml_length)?;
    if xml_length > WEIXIN_MAX_WEBHOOK_BYTES
        || !Redactor::constant_time_eq(frame.get(xml_end..)?, app_id.as_bytes())
        || xml_end.checked_add(app_id.len())? != frame.len()
    {
        return None;
    }
    Some(frame.get(20..xml_end)?.to_vec())
}

/// Build an encrypted callback fixture with the vendor wire format.
#[doc(hidden)]
pub fn encrypt_callback_xml_for_test(
    encryption_key: &str,
    app_id: &str,
    xml: &[u8],
    random: &[u8; 16],
) -> HermesResult<String> {
    let key =
        decode_callback_encryption_key(validate_callback_encryption_key(encryption_key)?.as_str())
            .ok_or_else(|| {
                HermesError::Validation("weixin EncodingAESKey is invalid".to_owned())
            })?;
    let app_id = validate_app_id(app_id)?;
    encrypt_callback_payload(&key, random, &app_id, xml)
}

/// Validate a bounded app id (`wx...`).
fn validate_app_id(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > WEIXIN_MAX_ID_BYTES {
        return Err(HermesError::Validation(
            "weixin app id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "weixin app id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a strict Weixin `openid`.
pub fn validate_weixin_openid(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "weixin openid must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > WEIXIN_MAX_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "weixin openid must be at most {WEIXIN_MAX_ID_BYTES} bytes"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "weixin openid must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate the Official Account's original id used as a destination.
pub fn validate_weixin_account_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > WEIXIN_MAX_ID_BYTES {
        return Err(HermesError::Validation(
            "weixin account id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "weixin account id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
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

/// Whether a timestamp is inside the bounded replay window around `now`.
fn timestamp_is_fresh(raw: &str, now: OffsetDateTime) -> bool {
    let Some(seconds) = parse_timestamp_secs(raw) else {
        return false;
    };
    let difference = seconds.abs_diff(now.unix_timestamp());
    difference <= u64::try_from(WEIXIN_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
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

/// Compute the sorted Weixin callback signature as lowercase SHA-1 hex.
fn callback_signature(token: &str, timestamp: &str, nonce: &str) -> String {
    let mut parts = [token, timestamp, nonce];
    parts.sort_unstable();
    hex::encode(sha1_digest(parts.concat().as_bytes()))
}

/// Compute the sorted Weixin encrypted-callback signature as lowercase SHA-1 hex.
///
/// The digest covers the token, timestamp, nonce, and encrypted payload, so a
/// tampered `<Encrypt>` value breaks the signature.
fn encrypted_callback_signature(
    token: &str,
    timestamp: &str,
    nonce: &str,
    encrypt: &str,
) -> String {
    let mut parts = [token, timestamp, nonce, encrypt];
    parts.sort_unstable();
    hex::encode(sha1_digest(parts.concat().as_bytes()))
}

/// Reject XML declarations that can enable external entity expansion.
fn reject_unsafe_xml(xml: &str) -> HermesResult<()> {
    let upper = xml.to_ascii_uppercase();
    if upper.contains("<!DOCTYPE") || upper.contains("<!ENTITY") {
        return Err(HermesError::Security(
            "weixin callback XML must not contain DOCTYPE or ENTITY declarations".to_owned(),
        ));
    }
    Ok(())
}

/// Callback XML tags whose duplication is rejected to prevent value smuggling.
const PROTECTED_XML_TAGS: [&str; 8] = [
    "Encrypt",
    "ToUserName",
    "FromUserName",
    "MsgType",
    "Content",
    "MsgId",
    "CreateTime",
    "EventKey",
];

/// Build a validation error for malformed callback XML.
fn malformed_xml(message: &str) -> HermesError {
    HermesError::Validation(message.to_owned())
}

/// Advance past one markup section, returning the text after its terminator.
fn skip_marker<'a>(rest: &'a str, terminator: &str) -> HermesResult<&'a str> {
    let end = rest
        .find(terminator)
        .ok_or_else(|| malformed_xml("weixin callback XML has an unterminated markup section"))?;
    Ok(&rest[end + terminator.len()..])
}

/// Parse `<name>` without attributes, returning the element name and remainder.
fn parse_open_tag(rest: &str) -> HermesResult<(String, &str)> {
    let after_bracket = rest
        .strip_prefix('<')
        .ok_or_else(|| malformed_xml("weixin callback XML element is malformed"))?;
    let name_end = after_bracket
        .find('>')
        .ok_or_else(|| malformed_xml("weixin callback XML element is unterminated"))?;
    let name = &after_bracket[..name_end];
    if name.is_empty()
        || name.len() > MAX_XML_NAME_BYTES
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(malformed_xml("weixin callback XML element name is invalid"));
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
            return Err(malformed_xml("weixin callback XML element is unterminated"));
        };
        let at = &rest[consumed + offset..];
        if let Some(after) = at.strip_prefix(&close) {
            return Ok((rest[..consumed + offset].to_owned(), after));
        }
        if at.starts_with("</") {
            return Err(malformed_xml(
                "weixin callback XML close tags are mismatched",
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
            "weixin callback XML element <{tag}> must not contain nested element <{name}>"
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
        .ok_or_else(|| malformed_xml("weixin callback XML must start with an <xml> root"))?;
    let mut children: Vec<(String, String)> = Vec::new();
    loop {
        let Some(offset) = rest.find('<') else {
            return Err(malformed_xml("weixin callback XML root is unterminated"));
        };
        rest = &rest[offset..];
        if let Some(after) = rest.strip_prefix("</xml>") {
            if !after.trim_start().is_empty() {
                return Err(malformed_xml("weixin callback XML has trailing content"));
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
                "weixin callback XML contains duplicate <{name}> elements"
            )));
        }
        let (value, after_close) = scan_element(after_open, &name)?;
        children.push((name, value));
        rest = after_close;
    }
}

/// Unwrap a full CDATA section from a scanned element value.
///
/// Returns the value and whether it was CDATA-encoded; entity decoding must
/// not run on CDATA content.
fn cdata_value(raw: &str) -> (&str, bool) {
    let trimmed = raw.trim();
    match trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|inner| inner.strip_suffix("]]>"))
    {
        Some(inner) => (inner.trim(), true),
        None => (trimmed, false),
    }
}

/// Find the first scanned value for `tag`.
fn xml_child<'a>(children: &'a [(String, String)], tag: &str) -> Option<&'a str> {
    children
        .iter()
        .find(|(name, _)| name == tag)
        .map(|(_, value)| value.as_str())
}

/// Decode the five XML entities used by Official Account callbacks.
fn decode_xml_text(raw: &str) -> String {
    raw.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// A parsed encrypted Weixin callback envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeixinEncryptedEnvelope {
    /// Receiving Official Account original id (`ToUserName`).
    pub to_user_name: String,
    /// Encrypted message payload.
    pub encrypt: String,
}

/// Parse a bounded encrypted Weixin callback envelope.
///
/// Missing, empty, oversized, or control-bearing `<Encrypt>` values and
/// `DOCTYPE`/`ENTITY` declarations fail closed. No recursive entity expansion
/// is possible.
///
/// # Errors
/// Returns a validation refusal for malformed, unsafe, or oversized bodies.
pub fn parse_encrypted_envelope(body: &[u8]) -> HermesResult<WeixinEncryptedEnvelope> {
    let children = scan_inbound_children(body)?;
    let encrypt = xml_child(&children, "Encrypt")
        .map(|raw| cdata_value(raw).0)
        .filter(|value| !value.is_empty() && value.len() <= MAX_ENCRYPTED_CHARS)
        .ok_or_else(|| {
            HermesError::Validation("weixin callback envelope is missing Encrypt".to_owned())
        })?
        .to_owned();
    if encrypt.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "weixin encrypted payload must not contain control characters".to_owned(),
        ));
    }
    let to_user_name = xml_child(&children, "ToUserName")
        .map_or_default(|raw| cdata_value(raw).0)
        .to_owned();
    Ok(WeixinEncryptedEnvelope {
        to_user_name,
        encrypt,
    })
}

/// Bounds-check and scan one XML callback body into its child elements.
fn scan_inbound_children(body: &[u8]) -> HermesResult<Vec<(String, String)>> {
    if body.len() > WEIXIN_MAX_WEBHOOK_BYTES {
        return Err(HermesError::Validation(format!(
            "weixin callback body must be at most {WEIXIN_MAX_WEBHOOK_BYTES} bytes"
        )));
    }
    let xml = std::str::from_utf8(body)
        .map_err(|_| HermesError::Validation("weixin callback body is not UTF-8".to_owned()))?;
    reject_unsafe_xml(xml)?;
    scan_xml_children(xml)
}

/// Decode one scanned child value, leaving CDATA content verbatim.
fn decoded_child(children: &[(String, String)], tag: &str) -> Option<String> {
    let (value, was_cdata) = cdata_value(xml_child(children, tag)?);
    Some(if was_cdata {
        value.to_owned()
    } else {
        decode_xml_text(value)
    })
}

/// Parse one inbound message from scanned child elements.
fn message_from_children(children: &[(String, String)]) -> Option<InboundMessage> {
    let message_type = decoded_child(children, "MsgType")?;
    let sender = decoded_child(children, "FromUserName")?;
    let sender = validate_weixin_openid(&sender).ok()?;
    let account = decoded_child(children, "ToUserName")?;
    let account = validate_weixin_account_id(&account).ok()?;
    let text = match message_type.as_str() {
        "text" => decoded_child(children, "Content"),
        "event" => decoded_child(children, "EventKey"),
        _ => None,
    }?;
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let create_time = decoded_child(children, "CreateTime")
        .and_then(|value| value.parse::<i64>().ok())
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
        .unwrap_or_else(OffsetDateTime::now_utc);
    Some(InboundMessage {
        platform: WEIXIN_PLATFORM.to_owned(),
        channel_id: account.to_owned(),
        sender_id: sender.to_owned(),
        text: text.to_owned(),
        timestamp: create_time,
    })
}

/// Parse a bounded Weixin XML callback into inbound text or event messages.
///
/// `DOCTYPE`/`ENTITY` declarations, oversized bodies, non-UTF-8 input, and
/// malformed envelopes fail closed. No recursive entity expansion is possible.
///
/// # Errors
/// Returns a validation refusal for malformed, unsafe, or oversized bodies.
pub fn parse_inbound_xml(body: &[u8]) -> HermesResult<Vec<InboundMessage>> {
    let children = scan_inbound_children(body)?;
    Ok(message_from_children(&children).into_iter().collect())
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

/// Bounded TTL cache of committed and in-flight callback replay digests.
struct ReplayCache {
    /// Committed digests with their recording time.
    seen: HashMap<[u8; 32], Instant>,
    /// Digests reserved while their callbacks undergo admission.
    in_flight: std::collections::HashSet<[u8; 32]>,
}

impl ReplayCache {
    /// Construct an empty replay cache.
    fn new() -> Self {
        Self {
            seen: HashMap::new(),
            in_flight: std::collections::HashSet::new(),
        }
    }

    /// Reserve a digest atomically unless it is committed or already reserved.
    fn reserve(&mut self, digest: [u8; 32]) -> bool {
        self.prune(Instant::now());
        if self.seen.contains_key(&digest)
            || self.in_flight.contains(&digest)
            || self.in_flight.len() >= MAX_REPLAY_CACHE_ENTRIES
        {
            return false;
        }
        self.in_flight.insert(digest)
    }

    /// Promote a reservation into the committed cache without a lock gap.
    fn commit(&mut self, digest: [u8; 32]) {
        self.in_flight.remove(&digest);
        self.record(digest);
    }

    /// Release an uncommitted reservation for a legitimate retry.
    fn rollback(&mut self, digest: &[u8; 32]) {
        self.in_flight.remove(digest);
    }

    /// Record a digest, evicting expired and oldest entries beyond capacity.
    fn record(&mut self, digest: [u8; 32]) {
        self.record_at(digest, Instant::now());
    }

    /// Record a digest at an explicit instant.
    fn record_at(&mut self, digest: [u8; 32], now: Instant) {
        self.prune(now);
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

    /// Remove committed entries beyond the replay TTL.
    fn prune(&mut self, now: Instant) {
        self.seen
            .retain(|_, recorded| now.saturating_duration_since(*recorded) < REPLAY_CACHE_TTL);
    }

    /// Whether a committed digest is still inside the TTL at `now`.
    #[cfg(test)]
    fn contains_at(&self, digest: &[u8; 32], now: Instant) -> bool {
        self.seen
            .get(digest)
            .is_some_and(|recorded| now.saturating_duration_since(*recorded) < REPLAY_CACHE_TTL)
    }
}

/// SHA-256 replay digest over the normalized fields of a verified callback.
///
/// Each field is length-prefixed so distinct tuples cannot collide by
/// concatenation.
fn replay_digest(timestamp: &str, nonce: &str, signature: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in [timestamp, nonce, signature] {
        hasher.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    let mut digest = [0_u8; 32];
    digest.copy_from_slice(&hasher.finalize());
    digest
}

/// Lock the replay cache, recovering from lock poisoning.
fn lock_replay_cache(cache: &Mutex<ReplayCache>) -> std::sync::MutexGuard<'_, ReplayCache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether a provider errcode indicates an expired or invalid access token.
fn is_expired_token_errcode(code: i64) -> bool {
    EXPIRED_TOKEN_ERRCODES.contains(&code)
}

/// Atomic in-flight replay reservation for one verified Weixin callback.
///
/// Dropping the guard without calling [`WeixinCallbackReplay::commit`]
/// releases the reservation. This blocks concurrent duplicates while allowing
/// a legitimate retry after sender rejection, malformed content, or queue
/// backpressure.
pub struct WeixinCallbackReplay {
    /// Shared cache holding this guard's in-flight reservation.
    replay_cache: Arc<Mutex<ReplayCache>>,
    /// SHA-256 digest of the verified `(timestamp, nonce, signature)` tuple.
    digest: [u8; 32],
    /// Whether the reservation has been promoted into the committed cache.
    committed: std::cell::Cell<bool>,
}

impl WeixinCallbackReplay {
    /// Promote the reservation into the committed replay cache.
    ///
    /// Repeated calls are no-ops, so shared admission code may commit safely.
    pub fn commit(&self) {
        if self.committed.replace(true) {
            return;
        }
        lock_replay_cache(&self.replay_cache).commit(self.digest);
    }

    /// Deterministic fallback event id for callbacks without `MsgId`.
    #[must_use]
    pub fn event_id(&self) -> String {
        hex::encode(self.digest)
    }
}

impl fmt::Debug for WeixinCallbackReplay {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeixinCallbackReplay")
            .field("digest", &"[REDACTED]")
            .field("committed", &self.committed.get())
            .finish_non_exhaustive()
    }
}

impl Drop for WeixinCallbackReplay {
    fn drop(&mut self) {
        if !self.committed.get() {
            lock_replay_cache(&self.replay_cache).rollback(&self.digest);
        }
    }
}

/// Weixin adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct WeixinAdapter {
    /// Validated configuration.
    config: WeixinConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Verified callback replay digests.
    replay_cache: Arc<Mutex<ReplayCache>>,
    /// Cached API access token with expiry.
    token_cache: Arc<tokio::sync::RwLock<Option<CachedAccessToken>>>,
    /// Single-flight lock serializing token refreshes.
    refresh_lock: Arc<tokio::sync::Mutex<()>>,
}

impl WeixinAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: WeixinConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.app_id = validate_app_id(&config.app_id)?;
        config.app_secret = Zeroizing::new(validate_header_secret(
            "weixin app secret",
            config.app_secret.as_str(),
        )?);
        config.callback_token =
            Zeroizing::new(validate_callback_secret(config.callback_token.as_str())?);
        if let Some(token) = config.access_token.as_ref() {
            let validated = validate_header_secret("weixin access token", token.as_str())?;
            config.access_token = Some(Zeroizing::new(validated));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            replay_cache: Arc::new(Mutex::new(ReplayCache::new())),
            token_cache: Arc::new(tokio::sync::RwLock::new(None)),
            refresh_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &WeixinConfig {
        &self.config
    }

    /// Atomically reserve a verified callback against committed and in-flight
    /// replay state.
    fn reserve_callback_replay(
        &self,
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> Option<WeixinCallbackReplay> {
        let digest = replay_digest(timestamp.trim(), nonce.trim(), signature.trim());
        let reserved = lock_replay_cache(&self.replay_cache).reserve(digest);
        if !reserved {
            return None;
        }
        Some(WeixinCallbackReplay {
            replay_cache: Arc::clone(&self.replay_cache),
            digest,
            committed: std::cell::Cell::new(false),
        })
    }

    /// Commit a callback reservation after sender authorization and ingress
    /// admission.
    pub fn commit_callback_replay(&self, replay: &WeixinCallbackReplay) {
        replay.commit();
    }

    /// Enforce an envelope recipient against the configured account.
    fn bind_to_account(&self, to_user_name: &str) -> HermesResult<()> {
        let account = to_user_name.trim();
        if validate_weixin_account_id(account).is_err() {
            return Err(HermesError::Security(
                "weixin callback envelope has an invalid ToUserName".to_owned(),
            ));
        }
        if let Some(configured) = self.config.account_id.as_ref()
            && account != configured
        {
            return Err(HermesError::Security(
                "weixin callback envelope is bound to a different account".to_owned(),
            ));
        }
        Ok(())
    }

    /// Verify callback fields, freshness, and signature without recording
    /// replay state.
    fn check_callback_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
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
            || !timestamp_is_fresh(timestamp, now)
        {
            return false;
        }
        let expected = callback_signature(self.config.callback_token.as_str(), timestamp, nonce);
        Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes())
    }

    /// Verify a Weixin callback signature at an explicit clock value.
    ///
    /// Verification also rejects nonces containing control characters and
    /// replays of an already-verified `(timestamp, nonce, signature)` tuple.
    pub fn verify_webhook_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        if !self.check_callback_signature_at(timestamp, nonce, signature, now) {
            return false;
        }
        self.reserve_callback_replay(timestamp, nonce, signature)
            .is_some_and(|replay| {
                replay.commit();
                true
            })
    }

    /// Verify a Weixin callback signature using the current clock.
    pub fn verify_webhook_signature(&self, timestamp: &str, nonce: &str, signature: &str) -> bool {
        self.verify_webhook_signature_at(timestamp, nonce, signature, OffsetDateTime::now_utc())
    }

    /// Alias for [`WeixinAdapter::verify_webhook_signature`].
    pub fn verify_signature(&self, timestamp: &str, nonce: &str, signature: &str) -> bool {
        self.verify_webhook_signature(timestamp, nonce, signature)
    }

    /// Verify a Weixin URL-verification GET handshake at an explicit clock
    /// value without recording replay state.
    ///
    /// The vendor may repeat the GET handshake, so it is idempotent and never
    /// reserves a replay digest. POST callback deliveries still reserve and
    /// commit replay keys.
    pub fn verify_url_challenge_at(
        &self,
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        self.check_callback_signature_at(timestamp, nonce, signature, now)
    }

    /// Verify a Weixin URL-verification GET handshake using the current clock.
    pub fn verify_url_challenge(&self, timestamp: &str, nonce: &str, signature: &str) -> bool {
        self.verify_url_challenge_at(timestamp, nonce, signature, OffsetDateTime::now_utc())
    }

    /// Verify encrypted callback fields without modifying replay state.
    fn check_encrypted_callback_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypt: &str,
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
            || encrypt.is_empty()
            || !timestamp_is_fresh(timestamp, now)
        {
            return false;
        }
        let expected = encrypted_callback_signature(
            self.config.callback_token.as_str(),
            timestamp,
            nonce,
            encrypt,
        );
        Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes())
    }

    /// Verify an encrypted-callback `msg_signature` at an explicit clock value.
    ///
    /// The signature covers the sorted token, timestamp, nonce, and encrypted
    /// payload; replays of an already-verified tuple are rejected.
    pub fn verify_encrypted_webhook_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypt: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        if !self.check_encrypted_callback_signature_at(timestamp, nonce, encrypt, signature, now) {
            return false;
        }
        self.reserve_callback_replay(timestamp, nonce, signature)
            .is_some_and(|replay| {
                replay.commit();
                true
            })
    }

    /// Verify an encrypted-callback `msg_signature` using the current clock.
    pub fn verify_encrypted_webhook_signature(
        &self,
        timestamp: &str,
        nonce: &str,
        encrypt: &str,
        signature: &str,
    ) -> bool {
        self.verify_encrypted_webhook_signature_at(
            timestamp,
            nonce,
            encrypt,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify an encrypted callback and reserve its replay key at `now`.
    ///
    /// The caller must commit the returned guard after admission. Any error or
    /// early return rolls the reservation back.
    ///
    /// # Errors
    /// Returns a security refusal for signature, replay, or binding failures
    /// and a validation refusal for malformed bodies.
    pub fn check_and_parse_encrypted_webhook_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<(WeixinEncryptedEnvelope, WeixinCallbackReplay)> {
        let envelope = parse_encrypted_envelope(body)?;
        if !self.check_encrypted_callback_signature_at(
            timestamp,
            nonce,
            &envelope.encrypt,
            signature,
            now,
        ) {
            return Err(HermesError::Security(
                "weixin encrypted callback signature verification failed".to_owned(),
            ));
        }
        let Some(replay) = self.reserve_callback_replay(timestamp, nonce, signature) else {
            return Err(HermesError::Security(
                "weixin encrypted callback replay was rejected".to_owned(),
            ));
        };
        self.bind_to_account(&envelope.to_user_name)?;
        Ok((envelope, replay))
    }

    /// Verify and parse an encrypted callback body at an explicit clock value.
    ///
    /// # Errors
    /// See [`WeixinAdapter::check_and_parse_encrypted_webhook_at`].
    pub fn verify_and_parse_encrypted_webhook_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<WeixinEncryptedEnvelope> {
        let (envelope, replay) =
            self.check_and_parse_encrypted_webhook_at(body, timestamp, nonce, signature, now)?;
        replay.commit();
        Ok(envelope)
    }

    /// Verify and parse an encrypted callback body using the current clock.
    ///
    /// # Errors
    /// See [`WeixinAdapter::verify_and_parse_encrypted_webhook_at`].
    pub fn verify_and_parse_encrypted_webhook(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<WeixinEncryptedEnvelope> {
        self.verify_and_parse_encrypted_webhook_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Decrypt and validate the inner XML payload of a signed envelope.
    fn decrypt_callback_xml(&self, envelope: &WeixinEncryptedEnvelope) -> HermesResult<Vec<u8>> {
        let key = self
            .config
            .callback_encryption_key
            .as_ref()
            .ok_or_else(|| {
                HermesError::Config(
                    "encrypted Weixin callbacks require WEIXIN_ENCODING_AES_KEY".to_owned(),
                )
            })?;
        let key = decode_callback_encryption_key(key.as_str())
            .ok_or_else(|| HermesError::Config("weixin EncodingAESKey is invalid".to_owned()))?;
        decrypt_callback_payload(&key, &self.config.app_id, &envelope.encrypt).ok_or_else(|| {
            HermesError::Security(
                "weixin encrypted callback payload framing, padding, or app id is invalid"
                    .to_owned(),
            )
        })
    }

    /// Verify, decrypt, and parse an Official Account XML callback at `now`.
    ///
    /// `msg_signature` authenticates the exact `<Encrypt>` value before AES
    /// decoding starts. The inner and outer recipients must agree, and the
    /// decrypted frame must be bound to the configured AppID.
    ///
    /// # Errors
    /// Returns a security refusal for authentication, replay, decryption, or
    /// binding failures, and a validation refusal for malformed XML.
    pub fn check_and_parse_encrypted_webhook_xml_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>, WeixinCallbackReplay)> {
        let (envelope, replay) =
            self.check_and_parse_encrypted_webhook_at(body, timestamp, nonce, signature, now)?;
        let plaintext = self.decrypt_callback_xml(&envelope)?;
        let children = scan_inbound_children(&plaintext)?;
        let account = decoded_child(&children, "ToUserName").unwrap_or_default();
        self.bind_to_account(&account)?;
        if account.trim() != envelope.to_user_name.trim() {
            return Err(HermesError::Security(
                "weixin encrypted callback inner and outer recipients differ".to_owned(),
            ));
        }
        let message_id = decoded_child(&children, "MsgId").and_then(|id| {
            let id = id.trim();
            (!id.is_empty() && id.len() <= 128 && !id.chars().any(char::is_control))
                .then(|| id.to_owned())
        });
        Ok((
            message_from_children(&children).into_iter().collect(),
            message_id,
            replay,
        ))
    }

    /// Verify, decrypt, and parse an encrypted XML callback using the current
    /// clock.
    ///
    /// # Errors
    /// See [`WeixinAdapter::check_and_parse_encrypted_webhook_xml_at`].
    pub fn check_and_parse_encrypted_webhook_xml(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<(Vec<InboundMessage>, Option<String>, WeixinCallbackReplay)> {
        self.check_and_parse_encrypted_webhook_xml_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify and parse a legacy plain XML callback with a replay reservation.
    ///
    /// Plain XML callbacks require the explicit legacy opt-in. The reservation
    /// is inserted after signature verification and before potentially fallible
    /// parsing, so concurrent duplicates fail closed and malformed or
    /// unauthorized deliveries roll back when the guard drops.
    ///
    /// # Errors
    /// Returns a security refusal when plain callbacks are disabled or the
    /// signature, replay, or account-binding check fails, and a validation
    /// refusal for malformed bodies.
    pub fn check_and_parse_webhook_xml_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<(Vec<InboundMessage>, WeixinCallbackReplay)> {
        if !self.config.allow_plaintext_webhook {
            return Err(HermesError::Security(
                "weixin plaintext XML callbacks are disabled; enable them explicitly or use encrypted callbacks"
                    .to_owned(),
            ));
        }
        if !self.check_callback_signature_at(timestamp, nonce, signature, now) {
            return Err(HermesError::Security(
                "weixin callback signature verification failed".to_owned(),
            ));
        }
        let Some(replay) = self.reserve_callback_replay(timestamp, nonce, signature) else {
            return Err(HermesError::Security(
                "weixin callback replay was rejected".to_owned(),
            ));
        };
        let children = scan_inbound_children(body)?;
        self.bind_to_account(&decoded_child(&children, "ToUserName").unwrap_or_default())?;
        Ok((
            message_from_children(&children).into_iter().collect(),
            replay,
        ))
    }

    /// Verify and parse an XML callback body without committing replay
    /// state, using the current clock.
    ///
    /// # Errors
    /// See [`WeixinAdapter::check_and_parse_webhook_xml_at`].
    pub fn check_and_parse_webhook_xml(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<(Vec<InboundMessage>, WeixinCallbackReplay)> {
        self.check_and_parse_webhook_xml_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Verify and parse an XML callback body.
    ///
    /// Plain XML callbacks are rejected unless explicitly enabled through
    /// [`WeixinConfig::with_plaintext_webhook`] for legacy migration; the
    /// callback must carry a fresh verified signature, must not be a replay,
    /// and its `ToUserName` must match the configured account when bound.
    /// The verified tuple is committed to the replay cache once the body
    /// parses and binds, matching
    /// [`WeixinAdapter::check_and_parse_webhook_xml_at`] followed by
    /// [`WeixinAdapter::commit_callback_replay`].
    ///
    /// # Errors
    /// Returns a security refusal when plain callbacks are disabled or the
    /// signature, replay, or account-binding check fails, and a validation
    /// refusal for malformed bodies.
    pub fn verify_and_parse_webhook_xml_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<Vec<InboundMessage>> {
        let (messages, replay) =
            self.check_and_parse_webhook_xml_at(body, timestamp, nonce, signature, now)?;
        self.commit_callback_replay(&replay);
        Ok(messages)
    }

    /// Verify and parse an XML callback using the current clock.
    ///
    /// # Errors
    /// See [`WeixinAdapter::verify_and_parse_webhook_xml_at`].
    pub fn verify_and_parse_webhook_xml(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<Vec<InboundMessage>> {
        self.verify_and_parse_webhook_xml_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Parse bounded JSON callbacks used by local relays.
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
                    "weixin relay payload must contain at most {MAX_INBOUND_EVENTS} events"
                )));
            }
            for item in items {
                if let Some(message) = message_from_value(item) {
                    messages.push(message);
                }
            }
        } else if let Some(message) = message_from_value(payload) {
            messages.push(message);
        }
        Ok(messages)
    }

    /// Alias for [`WeixinAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`WeixinAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`WeixinAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound Weixin message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(WEIXIN_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{WEIXIN_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(WEIXIN_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(WEIXIN_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(WEIXIN_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(WEIXIN_PLATFORM, sender_id, code)
    }

    /// Send text to a validated Weixin `openid`.
    ///
    /// The access token is reused from cache while valid, and an
    /// expired-token errcode triggers exactly one refresh and retry per send.
    pub async fn send_message(&self, openid: &str, text: &str) -> HermesResult<()> {
        let openid = validate_weixin_openid(openid)?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "weixin outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, WEIXIN_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "weixin outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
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
            let payload = serde_json::json!({
                "touser": openid,
                "msgtype": "text",
                "text": { "content": chunk.as_str() },
            });
            loop {
                let response = client
                    .post(url.as_str())
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|error| {
                        weixin_transport_error(error, &self.config, access_token.as_str())
                    })?;
                let status = response.status();
                if !status.is_success() {
                    let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                    let preview = scrub_weixin_error(&body, &self.config, access_token.as_str());
                    return Err(HermesError::Provider(format!(
                        "weixin message send returned HTTP {status}: {preview}"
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
                    "weixin message send returned application errcode {code}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`WeixinAdapter::send_message`].
    pub async fn send_text(&self, openid: &str, text: &str) -> HermesResult<()> {
        self.send_message(openid, text).await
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

    /// Exchange app credentials for an Official Account access token.
    ///
    /// Returns the token and its effective lifetime in seconds: the response's
    /// `expires_in` minus a safety margin, clamped to sane bounds, with a
    /// default when the field is absent.
    async fn fetch_access_token(&self, base: &str) -> HermesResult<(Zeroizing<String>, u64)> {
        let endpoint = build_token_url(base, &self.config.app_id, self.config.app_secret.as_str())?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let empty_token = Zeroizing::new(String::new());
        let response =
            client.get(url.as_str()).send().await.map_err(|error| {
                weixin_transport_error(error, &self.config, empty_token.as_str())
            })?;
        let status = response.status();
        let body = Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
        if !status.is_success() {
            let preview = scrub_weixin_error(body.as_str(), &self.config, empty_token.as_str());
            return Err(HermesError::Provider(format!(
                "weixin access token returned HTTP {status}: {preview}"
            )));
        }
        let parsed = serde_json::from_str::<Value>(body.as_str()).map_err(|_| {
            HermesError::Provider("weixin access token response was not valid JSON".to_owned())
        })?;
        if parsed
            .get("errcode")
            .and_then(Value::as_i64)
            .is_some_and(|code| code != 0)
        {
            return Err(HermesError::Provider(
                "weixin access token request was rejected".to_owned(),
            ));
        }
        let token = parsed
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Provider("weixin access token response omitted the token".to_owned())
            })?;
        let token = validate_header_secret("weixin access token", token)?;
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

impl fmt::Debug for WeixinAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeixinAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for WeixinAdapter {
    fn platform(&self) -> &str {
        WEIXIN_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, WEIXIN_PLATFORM)?;
        validate_weixin_openid(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Parse an inbound message from a bounded JSON callback object.
fn message_from_value(payload: &Value) -> Option<InboundMessage> {
    let message_type = payload
        .get("MsgType")
        .or_else(|| payload.get("msg_type"))
        .and_then(Value::as_str)?;
    let sender = payload
        .get("FromUserName")
        .or_else(|| payload.get("from_user_name"))
        .or_else(|| payload.get("openid"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_weixin_openid(raw).ok())?;
    let account = payload
        .get("ToUserName")
        .or_else(|| payload.get("to_user_name"))
        .or_else(|| payload.get("account_id"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_weixin_account_id(raw).ok())?;
    let text = match message_type {
        "text" => payload.get("Content").or_else(|| payload.get("content")),
        "event" => payload.get("EventKey").or_else(|| payload.get("event_key")),
        _ => None,
    }
    .and_then(Value::as_str)
    .map(str::trim)
    .filter(|value| !value.is_empty() && value.len() <= MAX_INBOUND_TEXT_BYTES)?;
    let timestamp = payload
        .get("CreateTime")
        .or_else(|| payload.get("create_time"))
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
        })
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
        .unwrap_or_else(OffsetDateTime::now_utc);
    Some(InboundMessage {
        platform: WEIXIN_PLATFORM.to_owned(),
        channel_id: account.to_owned(),
        sender_id: sender.to_owned(),
        text: text.to_owned(),
        timestamp,
    })
}

/// Build the access-token endpoint below a validated base.
fn build_token_url(api_base: &str, app_id: &str, app_secret: &str) -> HermesResult<Url> {
    let mut url = build_path_url(api_base, &["cgi-bin", "token"])?;
    url.query_pairs_mut()
        .append_pair("grant_type", "client_credential")
        .append_pair("appid", app_id)
        .append_pair("secret", app_secret);
    Ok(url)
}

/// Build the custom-message endpoint with an access token query parameter.
fn build_send_url(api_base: &str, access_token: &str) -> HermesResult<Url> {
    let mut url = build_path_url(api_base, &["cgi-bin", "message", "custom", "send"])?;
    url.query_pairs_mut()
        .append_pair("access_token", access_token);
    Ok(url)
}

/// Append a fixed path below a validated base URL.
fn build_path_url(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "weixin API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "weixin API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(path);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn weixin_transport_error(
    error: reqwest::Error,
    config: &WeixinConfig,
    access_token: &str,
) -> HermesError {
    let detail = scrub_weixin_error(&error.without_url().to_string(), config, access_token);
    HermesError::Provider(format!("weixin transport failure: {detail}"))
}

/// Scrub app and callback credentials from a bounded error preview.
///
/// Both the raw secret and its percent-encoded form are redacted, so a query
/// string echoing the app secret cannot leak it in encoded shape.
fn scrub_weixin_error(raw: &str, config: &WeixinConfig, access_token: &str) -> String {
    let mut stripped = raw.to_owned();
    for secret in [
        config.app_secret.as_str(),
        config.callback_token.as_str(),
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

/// Parse a bounded authenticated relay callback batch for gateway dispatch.
///
/// Only text messages are extracted; menu and subscription events carry no
/// user text. Each follower converses privately with the account, so every
/// delivery is a direct message. Native IDs must be present and are scoped
/// by account for replay protection, and invalid timestamps, identities,
/// and text are rejected.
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
    if payload
        .get("MsgType")
        .or_else(|| payload.get("msg_type"))
        .and_then(Value::as_str)
        != Some("text")
    {
        return None;
    }
    let sender_id = payload
        .get("FromUserName")
        .or_else(|| payload.get("from_user_name"))
        .or_else(|| payload.get("openid"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_weixin_openid(raw).ok())?;
    let account_id = payload
        .get("ToUserName")
        .or_else(|| payload.get("to_user_name"))
        .or_else(|| payload.get("account_id"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_weixin_account_id(raw).ok())?;
    let text =
        crate::webhook::bounded_text(payload.get("Content").or_else(|| payload.get("content")))?;
    let timestamp = crate::webhook::strict_unix_seconds(
        payload
            .get("CreateTime")
            .or_else(|| payload.get("create_time")),
    )?;
    let event_id = crate::webhook::scoped_event_id(
        account_id,
        payload.get("MsgId").or_else(|| payload.get("msg_id")),
    )?;
    Some(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id.to_owned()),
        channel_id: Some(account_id.to_owned()),
        chat_type: Some("dm".to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some("dm")),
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

    /// Build a valid synthetic EncodingAESKey without a literal credential.
    fn test_encryption_key() -> String {
        let encoded =
            base64::engine::general_purpose::STANDARD.encode((0_u8..32).collect::<Vec<_>>());
        encoded.trim_end_matches('=').to_owned()
    }

    /// Build the unpadded Official Account callback frame.
    fn callback_frame(random: &[u8; 16], app_id: &str, xml: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(random);
        frame.extend_from_slice(
            &u32::try_from(xml.len())
                .expect("test XML fits in u32")
                .to_be_bytes(),
        );
        frame.extend_from_slice(xml);
        frame.extend_from_slice(app_id.as_bytes());
        frame
    }

    /// Encrypt whole AES blocks with CBC directly, independent of the frame
    /// builder under test.
    fn cbc_encrypt_blocks(key: &[u8; 32], plaintext: &[u8]) -> String {
        assert_eq!(plaintext.len() % AES_BLOCK_BYTES, 0);
        let words = aes256_round_keys(key);
        let mut previous: [u8; AES_BLOCK_BYTES] = key[..AES_BLOCK_BYTES]
            .try_into()
            .expect("AES-256 key has a first block");
        let mut ciphertext = Vec::with_capacity(plaintext.len());
        for chunk in plaintext.as_chunks::<AES_BLOCK_BYTES>().0 {
            let mut block: [u8; AES_BLOCK_BYTES] = *chunk;
            for (byte, prior) in block.iter_mut().zip(previous) {
                *byte ^= prior;
            }
            previous = aes256_encrypt_block(block, &words);
            ciphertext.extend_from_slice(&previous);
        }
        base64::engine::general_purpose::STANDARD.encode(ciphertext)
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    ///
    /// Plain XML callback tests explicitly opt in to legacy plain mode.
    fn default_adapter() -> WeixinAdapter {
        let config = WeixinConfig::new(
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
        )
        .unwrap()
        .with_callback_encryption_key(test_encryption_key())
        .unwrap()
        .with_plaintext_webhook(true);
        WeixinAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a pre-acquired access token.
    fn loopback_adapter(server: &MockServer) -> WeixinAdapter {
        let config = WeixinConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
            true,
        )
        .unwrap()
        .with_access_token(test_secret("access"))
        .unwrap();
        WeixinAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Generate a signature for tests without exposing production internals.
    fn signature_for(adapter: &WeixinAdapter, timestamp: &str, nonce: &str) -> String {
        callback_signature(adapter.config.callback_token.as_str(), timestamp, nonce)
    }

    /// Generate an encrypted-callback signature for tests.
    fn encrypted_signature_for(
        adapter: &WeixinAdapter,
        timestamp: &str,
        nonce: &str,
        encrypt: &str,
    ) -> String {
        encrypted_callback_signature(
            adapter.config.callback_token.as_str(),
            timestamp,
            nonce,
            encrypt,
        )
    }

    /// Mock Weixin API that counts token-endpoint hits.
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
                    "/cgi-bin/token",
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
                    "/cgi-bin/message/custom/send",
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
    fn fetching_adapter(address: &std::net::SocketAddr) -> WeixinAdapter {
        let config = WeixinConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
            true,
        )
        .unwrap();
        WeixinAdapter::new(config, test_secret("pairing")).unwrap()
    }

    #[test]
    fn aes256_matches_the_independent_fips197_block_vector() {
        let key: [u8; 32] = (0_u8..32).collect::<Vec<_>>().try_into().unwrap();
        let block = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let expected = hex::decode("8ea2b7ca516745bfeafc49904b496089").unwrap();
        let words = aes256_round_keys(&key);
        let encrypted = aes256_encrypt_block(block, &words);
        assert_eq!(encrypted.as_slice(), expected.as_slice());
        assert_eq!(
            aes256_decrypt_block(encrypted, &words, &aes_inverse_sbox()),
            block
        );
    }

    #[test]
    fn encrypted_callback_decrypts_weixin_32_byte_pkcs7_padding() {
        let key: [u8; 32] = (0_u8..32).collect::<Vec<_>>().try_into().unwrap();
        let app_id = "wx_test_app";
        let random = [0x11_u8; 16];

        let valid_cases = [
            (b"123456789".as_slice(), 24_usize),
            (b"x".as_slice(), 32_usize),
        ];
        for (xml, expected_padding) in valid_cases {
            let mut plaintext = callback_frame(&random, app_id, xml);
            let padding = 32 - (plaintext.len() % 32);
            assert_eq!(padding, expected_padding);
            plaintext.resize(plaintext.len() + padding, u8::try_from(padding).unwrap());
            assert_eq!(
                decrypt_callback_payload(&key, app_id, &cbc_encrypt_blocks(&key, &plaintext)),
                Some(xml.to_vec())
            );
        }

        let mut no_pad = callback_frame(&random, app_id, b"x");
        no_pad.extend_from_slice(&[0_u8; AES_BLOCK_BYTES]);
        assert_eq!(no_pad.last().copied(), Some(0_u8));
        assert_eq!(
            decrypt_callback_payload(&key, app_id, &cbc_encrypt_blocks(&key, &no_pad)),
            None
        );

        let mut oversize = callback_frame(&random, app_id, b"x");
        oversize.extend_from_slice(&[33_u8; AES_BLOCK_BYTES]);
        assert_eq!(oversize.last().copied(), Some(33_u8));
        assert_eq!(
            decrypt_callback_payload(&key, app_id, &cbc_encrypt_blocks(&key, &oversize)),
            None
        );

        let mut tampered = callback_frame(&random, app_id, b"123456789");
        let pad_len = 32 - (tampered.len() % 32);
        tampered.resize(tampered.len() + pad_len, u8::try_from(pad_len).unwrap());
        let bad_index = tampered.len() - pad_len;
        tampered[bad_index] ^= 0x01;
        assert_eq!(
            tampered.last().copied(),
            Some(u8::try_from(pad_len).unwrap())
        );
        assert_eq!(
            decrypt_callback_payload(&key, app_id, &cbc_encrypt_blocks(&key, &tampered)),
            None
        );
    }

    #[test]
    fn sha1_and_callback_signatures_are_stable() {
        assert_eq!(
            hex::encode(sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        let signature = callback_signature("token", "1700000000", "nonce");
        let mut parts = ["token", "1700000000", "nonce"];
        parts.sort_unstable();
        assert_eq!(
            signature,
            hex::encode(sha1_digest(parts.concat().as_bytes()))
        );
        assert_eq!(signature.len(), 40);
    }

    #[test]
    fn openids_and_accounts_reject_path_and_control_injection() {
        assert_eq!(validate_weixin_openid(" openid_1 ").unwrap(), "openid_1");
        assert_eq!(
            validate_weixin_account_id("gh_abc123").unwrap(),
            "gh_abc123"
        );
        let oversized = "a".repeat(WEIXIN_MAX_ID_BYTES + 1);
        for bad in [
            "",
            "   ",
            "../openid",
            "openid/1",
            "openid 1",
            "openid\n1",
            "openid?x=1",
            "openid#frag",
            oversized.as_str(),
        ] {
            assert!(
                validate_weixin_openid(bad).is_err(),
                "openid accepted: {bad:?}"
            );
            assert!(
                validate_weixin_account_id(bad).is_err(),
                "account accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_urls_and_redacts_all_secrets() {
        for bad in [
            "http://api.weixin.qq.com",
            "https://10.0.0.1",
            "https://127.0.0.1",
            "https://169.254.169.254",
            "ftp://api.weixin.qq.com",
            "https://api.weixin.qq.com?token=1",
            "https://api.weixin.qq.com#fragment",
        ] {
            assert!(
                WeixinConfig::new_with_private_access(
                    bad,
                    "wx_test_app",
                    test_secret("app-secret"),
                    test_secret("callback"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let app_secret = test_secret("app-secret");
        let callback = test_secret("callback");
        let access = test_secret("access");
        let config = WeixinConfig::new("wx_test_app", &app_secret, &callback)
            .unwrap()
            .with_access_token(&access)
            .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&app_secret, &callback, &access] {
            assert!(!rendered.contains(secret), "secret leaked: {rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = WeixinAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&app_secret), "{rendered}");
        assert!(!rendered.contains(&access), "{rendered}");
        assert!(
            WeixinConfig::new("wx_test_app", "bad\r\nsecret", test_secret("callback")).is_err()
        );
    }

    #[test]
    fn signatures_accept_fresh_and_reject_tampered_stale_or_replayed() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let signature = signature_for(&adapter, &timestamp, nonce);
        assert!(adapter.verify_webhook_signature_at(&timestamp, nonce, &signature, now));
        let signature_nonce2 = signature_for(&adapter, &timestamp, "nonce-2");
        assert!(adapter.verify_webhook_signature_at(
            &timestamp,
            "nonce-2",
            &format!(" {signature_nonce2} "),
            now
        ));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, "", now));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, &signature.repeat(8), now));
        let first = signature.as_bytes()[0];
        let replacement = if first == b'0' { '1' } else { '0' };
        let tampered = format!("{replacement}{}", &signature[1..]);
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, &tampered, now));
        let control_nonce = "bad\nnonce";
        let control_signature = signature_for(&adapter, &timestamp, control_nonce);
        assert!(!adapter.verify_webhook_signature_at(
            &timestamp,
            control_nonce,
            &control_signature,
            now
        ));
        let stale = (now.unix_timestamp() - WEIXIN_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = signature_for(&adapter, &stale, nonce);
        assert!(!adapter.verify_webhook_signature_at(&stale, nonce, &stale_signature, now));
        let future = (now.unix_timestamp() + WEIXIN_MAX_CLOCK_SKEW_SECS + 1).to_string();
        let future_signature = signature_for(&adapter, &future, nonce);
        assert!(!adapter.verify_webhook_signature_at(&future, nonce, &future_signature, now));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, &signature, now));
    }

    #[test]
    fn url_verification_get_is_idempotent_and_post_replay_still_consumes() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "url-verify";
        let signature = signature_for(&adapter, &timestamp, nonce);
        assert!(adapter.verify_url_challenge_at(&timestamp, nonce, &signature, now));
        assert!(adapter.verify_url_challenge_at(&timestamp, nonce, &signature, now));

        let stale = (now.unix_timestamp() - WEIXIN_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = signature_for(&adapter, &stale, nonce);
        assert!(!adapter.verify_url_challenge_at(&stale, nonce, &stale_signature, now));
        let first = signature.as_bytes()[0];
        let replacement = if first == b'0' { "1" } else { "0" };
        let tampered = format!("{replacement}{}", &signature[1..]);
        assert!(!adapter.verify_url_challenge_at(&timestamp, nonce, &tampered, now));

        assert!(adapter.verify_webhook_signature_at(&timestamp, nonce, &signature, now));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, &signature, now));
    }

    #[test]
    fn deferred_callback_replay_keys_commit_or_roll_back_cleanly() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[hello weixin]]></Content><MsgId>1001</MsgId></xml>";
        let nonce = "deferred-1";
        let signature = signature_for(&adapter, &timestamp, nonce);

        let (messages, replay) = adapter
            .check_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .expect("fresh callback returns a reservation");
        assert_eq!(messages.len(), 1);
        assert!(format!("{replay:?}").contains("[REDACTED]"));
        let error = adapter
            .check_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .expect_err("an in-flight duplicate must be rejected");
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        drop(replay);

        let (_, replay) = adapter
            .check_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .expect("dropping the first guard releases its reservation");
        adapter.commit_callback_replay(&replay);
        let error = adapter
            .check_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .expect_err("committed callbacks cannot be rechecked");
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        adapter.commit_callback_replay(&replay);
    }

    #[test]
    fn concurrent_identical_callbacks_share_one_reservation() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "concurrent-1";
        let signature = signature_for(&adapter, &timestamp, nonce);
        let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[hello weixin]]></Content><MsgId>1001</MsgId></xml>";
        let start = Arc::new(std::sync::Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let adapter = adapter.clone();
            let timestamp = timestamp.clone();
            let signature = signature.clone();
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                adapter.check_and_parse_webhook_xml_at(
                    body.as_bytes(),
                    &timestamp,
                    nonce,
                    &signature,
                    now,
                )
            }));
        }
        let reservations = handles
            .into_iter()
            .map(|handle| handle.join().expect("verification thread completes"))
            .collect::<Vec<_>>();
        assert_eq!(reservations.iter().filter(|entry| entry.is_ok()).count(), 1);
        drop(reservations);
        let (_messages, _retry) = adapter
            .check_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .expect("dropping every racing guard releases the reservation");
    }

    #[test]
    fn replay_ttl_covers_the_two_window_boundary() {
        let t0 = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = (t0.unix_timestamp() + WEIXIN_MAX_CLOCK_SKEW_SECS).to_string();
        let replay_at = t0 + time::Duration::seconds(2 * WEIXIN_MAX_CLOCK_SKEW_SECS);
        let stale_at = t0 + time::Duration::seconds(2 * WEIXIN_MAX_CLOCK_SKEW_SECS + 1);
        assert!(timestamp_is_fresh(&timestamp, t0));
        assert!(timestamp_is_fresh(&timestamp, replay_at));
        assert!(!timestamp_is_fresh(&timestamp, stale_at));

        let skew = u64::try_from(WEIXIN_MAX_CLOCK_SKEW_SECS).unwrap();
        assert_eq!(REPLAY_CACHE_TTL, Duration::from_secs(skew * 2 + 1));
        let digest = [9_u8; 32];
        let recorded = Instant::now();
        let mut cache = ReplayCache::new();
        cache.record_at(digest, recorded);
        assert!(cache.contains_at(&digest, recorded + Duration::from_secs(skew * 2)));
        assert!(!cache.contains_at(&digest, recorded + Duration::from_secs(skew * 2 + 1)));
    }

    #[test]
    fn xml_parser_rejects_doctype_entities_and_handles_text_and_events() {
        let text = "<xml><ToUserName><![CDATA[gh_abc123]]></ToUserName><FromUserName><![CDATA[openid_1]]></FromUserName><CreateTime>1700000000</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[hello <world> & all]]></Content><MsgId>1</MsgId></xml>";
        let messages = parse_inbound_xml(text.as_bytes()).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, WEIXIN_PLATFORM);
        assert_eq!(messages[0].channel_id, "gh_abc123");
        assert_eq!(messages[0].sender_id, "openid_1");
        assert_eq!(messages[0].text, "hello <world> & all");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

        let event = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_2</FromUserName><CreateTime>1700000001</CreateTime><MsgType>event</MsgType><EventKey>menu-open</EventKey></xml>";
        let messages = parse_inbound_xml(event.as_bytes()).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].text, "menu-open");

        for unsafe_body in [
            "<!DOCTYPE xml [<!ENTITY xxe SYSTEM \"https://example.invalid/x\">]><xml/>",
            "<xml><!ENTITY xxe SYSTEM \"file:///tmp/x\"><Content>x</Content></xml>",
        ] {
            assert!(
                parse_inbound_xml(unsafe_body.as_bytes()).is_err(),
                "unsafe XML accepted: {unsafe_body}"
            );
        }
        assert_eq!(
            parse_inbound_xml(
                b"<xml><FromUserName>../bad</FromUserName><ToUserName>gh_abc</ToUserName><MsgType>text</MsgType><Content>x</Content></xml>"
            )
            .unwrap()
            .len(),
            0
        );
        assert!(parse_inbound_xml(&vec![b'x'; WEIXIN_MAX_WEBHOOK_BYTES + 1]).is_err());
        assert!(parse_inbound_xml(&[0xFF, 0xFE]).is_err());
    }

    #[test]
    fn encoding_aes_key_accepts_standard_base64_and_rejects_non_canonical_forms() {
        const BASE64_ALPHABET: &[u8] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

        let bytes = [0xf7_u8, 0xbd, 0xfe, 0xfb]
            .iter()
            .copied()
            .cycle()
            .take(32)
            .collect::<Vec<_>>();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let key = encoded.trim_end_matches('=');
        assert_eq!(key.len(), 43);
        assert!(key.contains('+'), "{key}");
        assert!(key.contains('/'), "{key}");

        let config = WeixinConfig::new("wx_test_app", test_secret("app"), test_secret("callback"))
            .unwrap()
            .with_callback_encryption_key(key)
            .unwrap();
        assert!(config.has_callback_encryption_key());
        assert_eq!(decode_callback_encryption_key(key).unwrap().to_vec(), bytes);

        let last_index = BASE64_ALPHABET
            .iter()
            .position(|byte| *byte == key.as_bytes()[42])
            .unwrap();
        let mut non_canonical = key[..42].to_owned();
        non_canonical.push(char::from(BASE64_ALPHABET[last_index + 1]));

        for bad in [
            format!("{key}="),
            key.replace('+', "-"),
            key.replace('/', "_"),
            key[..42].to_owned(),
            non_canonical,
            format!(" {key}"),
            format!("{key}\n"),
            format!("{}\t{}", &key[..21], &key[22..]),
        ] {
            assert!(
                validate_callback_encryption_key(&bad).is_err(),
                "EncodingAESKey accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn register_redaction_covers_every_weixin_credential() {
        let access = test_secret("access");
        let encryption_key = test_encryption_key();
        let config = WeixinConfig::new("wx_native", test_secret("app"), test_secret("callback"))
            .unwrap()
            .with_callback_encryption_key(&encryption_key)
            .unwrap()
            .with_access_token(&access)
            .unwrap();
        let mut scope = hermes_core::SecretScope::in_memory();
        config.register_redaction(&mut scope).unwrap();
        let redacted = scope.redact(&format!(
            "{} {} {} {}",
            test_secret("app"),
            test_secret("callback"),
            encryption_key,
            access
        ));
        assert!(!redacted.contains(&test_secret("app")), "{redacted}");
        assert!(!redacted.contains(&test_secret("callback")), "{redacted}");
        assert!(!redacted.contains(&encryption_key), "{redacted}");
        assert!(!redacted.contains(&access), "{redacted}");
        assert!(scope.get("WEIXIN_APP_SECRET").is_some());
        assert!(scope.get("WEIXIN_CALLBACK_TOKEN").is_some());
        assert!(scope.get("WEIXIN_ENCODING_AES_KEY").is_some());
        assert!(scope.get("WEIXIN_ACCESS_TOKEN").is_some());
    }

    #[test]
    fn verified_xml_requires_signature_and_clock_window() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let signature = signature_for(&adapter, &timestamp, nonce);
        let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType>text</MsgType><Content>hello</Content></xml>";
        let messages = adapter
            .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "openid_1");
        assert!(
            adapter
                .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, "", now)
                .is_err()
        );
        assert!(
            adapter
                .verify_and_parse_webhook_xml_at(
                    body.as_bytes(),
                    &timestamp,
                    nonce,
                    &signature,
                    now - time::Duration::seconds(WEIXIN_MAX_CLOCK_SKEW_SECS + 1)
                )
                .is_err()
        );
    }

    #[test]
    fn json_callback_parser_skips_malformed_events() {
        let adapter = default_adapter();
        let payload = serde_json::json!([
            {
                "ToUserName": "gh_abc123",
                "FromUserName": "openid_1",
                "CreateTime": 1_700_000_000,
                "MsgType": "text",
                "Content": "hello"
            },
            {
                "ToUserName": "gh_abc123",
                "FromUserName": "../bad",
                "MsgType": "text",
                "Content": "bad"
            },
            {
                "ToUserName": "gh_abc123",
                "FromUserName": "openid_2",
                "MsgType": "text",
                "Content": "  "
            }
        ]);
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "openid_1");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "MsgType": "image" }))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(WEIXIN_PLATFORM, "gh_abc123", "openid_1", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("openid_1", &code).unwrap();
        assert!(adapter.is_authorized("openid_1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("openid_2", &code).is_err());
        let foreign = InboundMessage::new("other", "gh_abc123", "openid_1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in ["", " ", "../openid", "openid/1", "openid?x=1"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message = OutboundMessage::new(WEIXIN_PLATFORM, "openid_1", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_utf8_text_with_preacquired_token() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!(
            "{}{}",
            "a".repeat(WEIXIN_MAX_MESSAGE_CHARS - 1),
            "é".repeat(2)
        );
        adapter.send_message("openid_1", &text).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/cgi-bin/message/custom/send");
            assert_eq!(call.body["touser"], "openid_1");
            assert_eq!(call.body["msgtype"], "text");
        }
        let joined: String = calls
            .iter()
            .map(|call| call.body["text"]["content"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_fails_closed_on_nonzero_errcode_and_accepts_zero() {
        let server = MockServer::spawn_with_body(
            StatusCode::OK,
            r#"{"errcode":40003,"errmsg":"invalid openid"}"#,
        )
        .await;
        let adapter = loopback_adapter(&server);
        let error = adapter.send_message("openid_1", "hello").await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("40003"), "{error}");
        assert_eq!(server.captured().len(), 1);

        let server =
            MockServer::spawn_with_body(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
        let adapter = loopback_adapter(&server);
        adapter.send_message("openid_1", "hello").await.unwrap();
        assert_eq!(server.captured().len(), 1);
    }

    #[test]
    fn endpoints_preserve_paths_and_escape_query_secrets() {
        let token = build_token_url("https://example.org/gateway/", "wx_app", "sec+/=").unwrap();
        assert_eq!(token.path(), "/gateway/cgi-bin/token");
        let pairs: std::collections::HashMap<_, _> = token.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("grant_type").map(String::as_str),
            Some("client_credential")
        );
        assert_eq!(pairs.get("appid").map(String::as_str), Some("wx_app"));
        assert_eq!(pairs.get("secret").map(String::as_str), Some("sec+/="));
        let send = build_send_url("https://example.org/gateway/", "tok+/=").unwrap();
        assert_eq!(send.path(), "/gateway/cgi-bin/message/custom/send");
        let pairs: std::collections::HashMap<_, _> = send.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("access_token").map(String::as_str),
            Some("tok+/=")
        );
    }

    #[test]
    fn encrypted_xml_payloads_decrypt_verify_and_fail_closed() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let xml = "<xml><ToUserName><![CDATA[gh_abc123]]></ToUserName><FromUserName><![CDATA[openid_1]]></FromUserName><CreateTime>1700000000</CreateTime><MsgType>text</MsgType><Content><![CDATA[hello encrypted]]></Content><MsgId>1001</MsgId></xml>";
        let encrypt = encrypt_callback_xml_for_test(
            &test_encryption_key(),
            "wx_test_app",
            xml.as_bytes(),
            &[7_u8; 16],
        )
        .unwrap();
        let body = format!(
            "<xml><ToUserName><![CDATA[gh_abc123]]></ToUserName><Encrypt><![CDATA[{encrypt}]]></Encrypt></xml>"
        );
        let signature = encrypted_signature_for(&adapter, &timestamp, "encrypted-1", &encrypt);
        let (messages, message_id, replay) = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "encrypted-1",
                &signature,
                now,
            )
            .expect("properly encrypted XML parses");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].text, "hello encrypted");
        assert_eq!(message_id.as_deref(), Some("1001"));
        let duplicate = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "encrypted-1",
                &signature,
                now,
            )
            .expect_err("in-flight encrypted callbacks cannot both verify");
        assert!(matches!(duplicate, HermesError::Security(_)), "{duplicate}");
        drop(replay);

        let tampered = body.replace(&encrypt, "tampered");
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                tampered.as_bytes(),
                &timestamp,
                "encrypted-2",
                &signature,
                now,
            )
            .expect_err("tampering with Encrypt breaks msg_signature");
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        let wrong_app = encrypt_callback_xml_for_test(
            &test_encryption_key(),
            "wx_other_app",
            xml.as_bytes(),
            &[7_u8; 16],
        )
        .unwrap();
        let wrong_body = format!(
            "<xml><ToUserName>gh_abc123</ToUserName><Encrypt><![CDATA[{wrong_app}]]></Encrypt></xml>"
        );
        let wrong_signature =
            encrypted_signature_for(&adapter, &timestamp, "encrypted-3", &wrong_app);
        let error = adapter
            .check_and_parse_encrypted_webhook_xml_at(
                wrong_body.as_bytes(),
                &timestamp,
                "encrypted-3",
                &wrong_signature,
                now,
            )
            .expect_err("an encrypted frame for another AppID is rejected");
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn encrypted_callbacks_verify_signatures_replay_and_binding() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let encrypt = "ciphertext-value";
        let body = format!(
            "<xml><ToUserName><![CDATA[gh_abc123]]></ToUserName><Encrypt><![CDATA[{encrypt}]]></Encrypt></xml>"
        );
        let signature = encrypted_signature_for(&adapter, &timestamp, "nonce-1", encrypt);
        let envelope = adapter
            .verify_and_parse_encrypted_webhook_at(
                body.as_bytes(),
                &timestamp,
                "nonce-1",
                &signature,
                now,
            )
            .unwrap();
        assert_eq!(envelope.to_user_name, "gh_abc123");
        assert_eq!(envelope.encrypt, encrypt);
        let replayed = adapter
            .verify_and_parse_encrypted_webhook_at(
                body.as_bytes(),
                &timestamp,
                "nonce-1",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(replayed, HermesError::Security(_)), "{replayed}");
        let tampered = body.replace(encrypt, "tampered");
        let error = adapter
            .verify_and_parse_encrypted_webhook_at(
                tampered.as_bytes(),
                &timestamp,
                "nonce-2",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let stale = (now.unix_timestamp() - WEIXIN_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = encrypted_signature_for(&adapter, &stale, "nonce-3", encrypt);
        let error = adapter
            .verify_and_parse_encrypted_webhook_at(
                body.as_bytes(),
                &stale,
                "nonce-3",
                &stale_signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let bound = WeixinAdapter::new(
            WeixinConfig::new(
                "wx_test_app",
                test_secret("app-secret"),
                test_secret("callback"),
            )
            .unwrap()
            .with_account_id("gh_expected")
            .unwrap(),
            test_secret("pairing"),
        )
        .unwrap();
        let bound_signature = encrypted_signature_for(&bound, &timestamp, "nonce-4", encrypt);
        let error = bound
            .verify_and_parse_encrypted_webhook_at(
                body.as_bytes(),
                &timestamp,
                "nonce-4",
                &bound_signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("different account"), "{error}");
        let matching =
            format!("<xml><ToUserName>gh_expected</ToUserName><Encrypt>{encrypt}</Encrypt></xml>");
        let matching_signature = encrypted_signature_for(&bound, &timestamp, "nonce-5", encrypt);
        let envelope = bound
            .verify_and_parse_encrypted_webhook_at(
                matching.as_bytes(),
                &timestamp,
                "nonce-5",
                &matching_signature,
                now,
            )
            .unwrap();
        assert_eq!(envelope.to_user_name, "gh_expected");
        let anonymous = format!("<xml><Encrypt>{encrypt}</Encrypt></xml>");
        let anonymous_signature = encrypted_signature_for(&adapter, &timestamp, "nonce-6", encrypt);
        let error = adapter
            .verify_and_parse_encrypted_webhook_at(
                anonymous.as_bytes(),
                &timestamp,
                "nonce-6",
                &anonymous_signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("invalid ToUserName"), "{error}");
        for bad in [
            "<xml></xml>".to_owned(),
            "<xml><Encrypt></Encrypt></xml>".to_owned(),
            format!(
                "<xml><Encrypt>{}</Encrypt></xml>",
                "x".repeat(MAX_ENCRYPTED_CHARS + 1)
            ),
            "<xml><Encrypt>ctrl\u{1}char</Encrypt></xml>".to_owned(),
            "<xml><Encrypt>a</Encrypt><Encrypt>b</Encrypt></xml>".to_owned(),
        ] {
            let error = parse_encrypted_envelope(bad.as_bytes()).unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
        }
    }

    #[test]
    fn plaintext_xml_callbacks_require_explicit_opt_in() {
        let config = WeixinConfig::new(
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
        )
        .unwrap();
        let adapter = WeixinAdapter::new(config, test_secret("pairing")).unwrap();
        assert!(!adapter.config().allow_plaintext_webhook());
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let signature = signature_for(&adapter, &timestamp, "nonce-1");
        let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType>text</MsgType><Content>hello</Content></xml>";
        let error = adapter
            .verify_and_parse_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "nonce-1",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("plaintext"), "{error}");
        let legacy = WeixinAdapter::new(
            WeixinConfig::new(
                "wx_test_app",
                test_secret("app-secret"),
                test_secret("callback"),
            )
            .unwrap()
            .with_plaintext_webhook(true),
            test_secret("pairing"),
        )
        .unwrap();
        let messages = legacy
            .verify_and_parse_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "nonce-1",
                &signature,
                now,
            )
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "openid_1");
        let replayed = legacy
            .verify_and_parse_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "nonce-1",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(replayed, HermesError::Security(_)), "{replayed}");
        let cross_tenant = legacy
            .config()
            .clone()
            .with_account_id("gh_expected")
            .unwrap();
        assert_eq!(cross_tenant.account_id(), Some("gh_expected"));
        let bound_adapter = WeixinAdapter::new(cross_tenant, test_secret("pairing")).unwrap();
        let signature = signature_for(&bound_adapter, &timestamp, "nonce-2");
        let error = bound_adapter
            .verify_and_parse_webhook_xml_at(
                body.as_bytes(),
                &timestamp,
                "nonce-2",
                &signature,
                now,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("different account"), "{error}");
    }

    #[test]
    fn xml_scanner_rejects_smuggling_and_duplicates() {
        let base = "<xml><ToUserName>gh_abc</ToUserName>";
        let tail = "<MsgType>text</MsgType></xml>";
        let comments = format!("{base}<!-- <FromUserName>spoof</FromUserName> -->{tail}");
        let children = scan_xml_children(&comments).unwrap();
        assert_eq!(xml_child(&children, "FromUserName"), None);
        let cdata_hijack = format!(
            "{base}<Content><![CDATA[<FromUserName>spoof</FromUserName>]]></Content>{tail}"
        );
        let children = scan_xml_children(&cdata_hijack).unwrap();
        assert_eq!(xml_child(&children, "FromUserName"), None, "{cdata_hijack}");
        assert_eq!(
            xml_child(&children, "Content").map(|raw| cdata_value(raw).0),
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
            format!("{base}<EventKey><Inner/></EventKey>{tail}"),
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
            xml_child(&children, "Content").map(|raw| cdata_value(raw).0),
            Some("a</Content>b")
        );
        let cdata_entities = format!("{base}<Content><![CDATA[a &lt; b]]></Content>{tail}");
        let children = scan_xml_children(&cdata_entities).unwrap();
        assert_eq!(
            xml_child(&children, "Content").map(|raw| cdata_value(raw).0),
            Some("a &lt; b")
        );
        let decoded = message_from_children(
            &scan_xml_children(&format!(
                "{base}<FromUserName>openid_1</FromUserName><Content>p &lt; q</Content>{tail}"
            ))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(decoded.text, "p < q");
        for duplicate in [
            format!("{base}<Encrypt>a</Encrypt><Encrypt>b</Encrypt></xml>"),
            format!(
                "{base}<FromUserName>openid_1</FromUserName><FromUserName>openid_2</FromUserName>{tail}"
            ),
        ] {
            let error = scan_xml_children(&duplicate).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        let declared = format!("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n{comments}");
        assert!(scan_xml_children(&declared).is_ok());
        for malformed in [
            "<xml><!-- unterminated".to_owned(),
            "<xml><Content>a</b></Content></xml>".to_owned(),
            "<xml><Content>a</Content></xml>tail".to_owned(),
            format!("<xml>{}x{}</xml>", "<a>".repeat(20), "</a>".repeat(20)),
            "<data/>".to_owned(),
        ] {
            assert!(
                scan_xml_children(&malformed).is_err(),
                "XML accepted: {malformed}"
            );
        }
    }

    #[tokio::test]
    async fn consecutive_sends_fetch_the_access_token_once() {
        let server = TokenServer::spawn(false).await;
        let adapter = fetching_adapter(&server.address);
        adapter
            .send_message("openid_1", "first body")
            .await
            .unwrap();
        adapter
            .send_message("openid_1", "second body")
            .await
            .unwrap();
        assert_eq!(server.token_hits(), 1);
    }

    #[tokio::test]
    async fn expired_token_errcode_refreshes_once_and_retries() {
        let server = TokenServer::spawn(true).await;
        let adapter = fetching_adapter(&server.address);
        adapter.send_message("openid_1", "hello").await.unwrap();
        assert_eq!(server.token_hits(), 2);
        adapter.send_message("openid_1", "again").await.unwrap();
        assert_eq!(server.token_hits(), 2);
    }

    #[test]
    fn relay_parsing_is_bounded_and_scrubs_percent_encoded_secrets() {
        let adapter = default_adapter();
        let events: Vec<Value> = (0..=MAX_INBOUND_EVENTS)
            .map(|index| {
                serde_json::json!({
                    "ToUserName": "gh_abc123",
                    "FromUserName": "openid_1",
                    "MsgType": "text",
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
                "ToUserName": "gh_abc123",
                "FromUserName": "openid_1",
                "MsgType": "text",
                "Content": oversized,
            }))
            .unwrap();
        assert_eq!(messages.len(), 0);
        let secret = "sec+/=&part";
        let config = WeixinConfig::new("wx_test_app", secret, test_secret("callback")).unwrap();
        let encoded: String = url::form_urlencoded::byte_serialize(secret.as_bytes()).collect();
        assert_ne!(secret, encoded);
        let raw = format!("upstream echoed {secret} and {encoded}");
        let scrubbed = scrub_weixin_error(&raw, &config, "");
        assert!(!scrubbed.contains(secret), "{scrubbed}");
        assert!(!scrubbed.contains(&encoded), "{scrubbed}");
        let loopback = WeixinConfig::new_with_private_access(
            "http://127.0.0.1:8080",
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
            true,
        )
        .unwrap();
        assert!(loopback.allows_private_targets());
        assert!(loopback.clone().with_private_access(false).is_err());
        let account = WeixinConfig::new(
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
        )
        .unwrap();
        assert_eq!(account.account_id(), None);
        assert!(account.with_account_id("../bad").is_err());
    }
}
