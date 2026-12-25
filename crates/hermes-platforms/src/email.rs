//! HTTP email gateway and webhook-ingress adapter.
//!
//! [`EmailAdapter`] receives JSON webhook payloads and delivers plain-text
//! mail through an HTTP gateway:
//!
//! - the API base defaults to an HTTPS placeholder, is validated with
//!   [`SsrfPolicy::validate_url`], and is resolved and address-pinned before
//!   each batch; loopback HTTP requires the explicit private-target test flag;
//! - the bearer/API key and webhook secret are held in [`zeroize::Zeroizing`] buffers,
//!   never appear in [`Debug`] output, and are scrubbed from bounded provider
//!   error previews;
//! - addresses accept one bare RFC 5322 addr-spec or one `display <addr>`
//!   mailbox, while rejecting controls, Unicode bidi/format characters,
//!   multiple angle addresses, address lists, header folding, and malformed
//!   local/domain parts;
//! - `subject`, `message_id`, and `in_reply_to` values pass the same
//!   CRLF/control/bidi header checks before they can reach a request body;
//! - webhook secrets are compared with [`Redactor::constant_time_eq`], inbound
//!   senders pass through a [`hermes_security::PairingGate`], and attachment-bearing events are
//!   skipped rather than fetched;
//! - long bodies are split at 50,000 characters (at most 32 chunks) and POST
//!   as JSON with optional subject, `In-Reply-To`, and `References` headers;
//! - `parse_rfc5322_message` bounds and validates raw RFC 5322 envelopes and
//!   headers, refuses obsolete folding, and fails closed unless
//!   `EMAIL_TRUST_FROM_HEADER_ENV` is exactly `true`.

mod email_mailbox;
pub use email_mailbox::*;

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
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::sync::watch;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_outbound,
};

/// Stable lowercase platform label.
pub const EMAIL_PLATFORM: &str = "email";

/// Default HTTPS email-gateway origin.
pub const DEFAULT_EMAIL_API_BASE: &str = "https://email-gateway.example.invalid";

/// Maximum UTF-8 characters in one email body chunk.
pub const EMAIL_MAX_MESSAGE_CHARS: usize = 50_000;

/// Maximum accepted email address length, in bytes.
pub const EMAIL_MAX_ADDRESS_BYTES: usize = 254;

/// Maximum accepted subject length, in characters.
pub const EMAIL_MAX_SUBJECT_CHARS: usize = 512;

/// Maximum accepted threading-header length, in characters.
pub const EMAIL_MAX_MESSAGE_ID_CHARS: usize = 998;

/// Environment variable that opts in to trusting the RFC 5322 `From` header.
pub const EMAIL_TRUST_FROM_HEADER_ENV: &str = "EMAIL_TRUST_FROM_HEADER";

/// Maximum accepted raw RFC 5322 message size, in bytes.
pub const EMAIL_MAX_RAW_MESSAGE_BYTES: usize = 64 * 1024;

/// Maximum number of message identifiers retained from `References`.
pub const EMAIL_MAX_REFERENCES: usize = 32;

/// Maximum raw bytes read from one email bridge poll response.
pub const EMAIL_MAX_INBOUND_BODY_BYTES: usize = 512 * 1024;

/// Maximum number of senders in a native email allowlist.
pub const EMAIL_MAX_ALLOWED_SENDERS: usize = 256;

/// Maximum number of retained email event ids used for replay suppression.
pub const EMAIL_MAX_SEEN_EVENTS: usize = 1_024;

/// Number of records requested from one email poll page.
const EMAIL_POLL_PAGE_SIZE: usize = 50;

/// Maximum number of offset pages fetched during one email poll pass.
const EMAIL_MAX_PAGES_PER_POLL: usize = 8;

/// Maximum inbound email body length in bytes.
pub const EMAIL_MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Maximum native email poll interval.
const EMAIL_MAX_POLL_INTERVAL: Duration = Duration::from_secs(300);

/// Maximum number of header fields accepted in one raw message.
const EMAIL_MAX_HEADER_FIELDS: usize = 128;

/// Maximum bytes in one unfolded RFC 5322 header line.
const EMAIL_MAX_HEADER_LINE_BYTES: usize = 998;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential or webhook-secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Local-part limit from RFC 5321.
const MAX_LOCAL_PART_BYTES: usize = 64;

/// Domain-name limit from RFC 5321.
const MAX_DOMAIN_BYTES: usize = 253;

/// Maximum label length from RFC 1035.
const MAX_DOMAIN_LABEL_BYTES: usize = 63;

/// Configuration for the HTTP email adapter.
///
/// The API key and webhook secret are held in [`Zeroizing`] buffers and omitted
/// from [`Debug`] output. The API base is validated with
/// [`SsrfPolicy::validate_url`]; loopback HTTP requires the explicit
/// private-target test flag.
#[derive(Clone)]
pub struct EmailConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Validated bare sender address.
    from_address: String,
    /// Bearer/API key sent to the HTTP gateway.
    api_key: Zeroizing<String>,
    /// Shared secret presented by inbound webhooks.
    webhook_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl EmailConfig {
    /// Construct a configuration with the default HTTPS gateway origin.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid sender,
    /// API key, or webhook secret.
    pub fn new(
        from_address: impl AsRef<str>,
        api_key: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_EMAIL_API_BASE,
            from_address,
            api_key,
            webhook_secret,
            false,
        )
    }

    /// Construct a configuration with an explicit API base and private-target
    /// policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid API base,
    /// sender, API key, or webhook secret.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        from_address: impl AsRef<str>,
        api_key: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let from_address = validate_email_address(from_address.as_ref())?.to_owned();
        let api_key = Zeroizing::new(validate_header_secret("email API key", api_key.as_ref())?);
        let webhook_secret = Zeroizing::new(validate_header_secret(
            "email webhook secret",
            webhook_secret.as_ref(),
        )?);
        Ok(Self {
            api_base,
            from_address,
            api_key,
            webhook_secret,
            allow_private,
        })
    }

    /// Replace the API base URL, preserving the current private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid URL.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the stored URL, so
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

    /// Validated bare sender address.
    pub fn from_address(&self) -> &str {
        &self.from_address
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether both credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.api_key.is_empty() && !self.webhook_secret.is_empty()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("EMAIL_API_KEY", self.api_key.as_str())?;
        scope.set("EMAIL_WEBHOOK_TOKEN", self.webhook_secret.as_str())?;
        Ok(())
    }
}

impl fmt::Debug for EmailConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmailConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("from_address", &self.from_address)
            .field("api_key", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// One validated inbound webhook email.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailInbound {
    /// Lowercased bare sender address.
    pub from: String,
    /// Optional validated recipient address.
    pub to: Option<String>,
    /// Optional validated subject header.
    pub subject: Option<String>,
    /// Plain-text body.
    pub text: String,
    /// Optional validated message-id header.
    pub message_id: Option<String>,
    /// Optional validated reply-threading header.
    pub in_reply_to: Option<String>,
}

/// Validated shape returned by a native email-loop handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailOutboundReply {
    text: String,
    subject: Option<String>,
    in_reply_to: Option<String>,
    references: Vec<String>,
}

impl EmailOutboundReply {
    /// Build a plain-text reply without optional headers.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            subject: None,
            in_reply_to: None,
            references: Vec::new(),
        }
    }

    /// Set the reply subject.
    #[must_use]
    pub fn with_subject(mut self, subject: impl Into<String>) -> Self {
        self.subject = Some(subject.into());
        self
    }

    /// Set the `In-Reply-To` message id.
    #[must_use]
    pub fn with_in_reply_to(mut self, in_reply_to: impl Into<String>) -> Self {
        self.in_reply_to = Some(in_reply_to.into());
        self
    }

    /// Append one `References` message id.
    #[must_use]
    pub fn with_references(mut self, reference: impl Into<String>) -> Self {
        self.references.push(reference.into());
        self
    }
}

/// One bounded RFC 5322 inbound message with threading metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailRfc5322Message {
    /// Lowercased bare sender address from the trusted `From` header.
    pub from: String,
    /// Optional lowercased recipient address from the `To` header.
    pub to: Option<String>,
    /// Optional validated subject.
    pub subject: Option<String>,
    /// Plain-text body with CRLF normalized to LF.
    pub text: String,
    /// Optional validated `Message-ID`.
    pub message_id: Option<String>,
    /// Optional validated `In-Reply-To` message identifier.
    pub in_reply_to: Option<String>,
    /// Zero or more validated identifiers from all `References` headers.
    pub references: Vec<String>,
}

impl EmailRfc5322Message {
    /// Build a reply subject without repeating an existing `Re:` prefix.
    #[must_use]
    pub fn reply_subject(&self) -> Option<String> {
        self.subject.as_deref().map(|subject| {
            let already_reply = subject
                .get(..3)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("re:"));
            if already_reply {
                subject.to_owned()
            } else {
                format!("Re: {subject}")
            }
        })
    }

    /// Return a bounded `References` list ending with this message's id.
    #[must_use]
    pub fn reply_references(&self) -> Vec<String> {
        let mut references = self.references.clone();
        if let Some(message_id) = self.message_id.as_deref() {
            references.retain(|existing| existing.as_str() != message_id);
            references.truncate(EMAIL_MAX_REFERENCES.saturating_sub(1));
            references.push(message_id.to_owned());
        }
        references.truncate(EMAIL_MAX_REFERENCES);
        references
    }
}

/// Interpret an `EMAIL_TRUST_FROM_HEADER` value with fail-closed semantics.
///
/// Only the ASCII case-insensitive value `true` opts in. Missing, empty,
/// malformed, or non-UTF-8 values are treated as untrusted.
#[must_use]
pub fn email_trust_from_header(value: Option<&str>) -> bool {
    value.is_some_and(|raw| raw.trim().eq_ignore_ascii_case("true"))
}

/// Return whether the process environment explicitly opts in to the `From`
/// header as the sender identity.
#[must_use]
pub fn trust_from_header_enabled() -> bool {
    match std::env::var(EMAIL_TRUST_FROM_HEADER_ENV) {
        Ok(value) => email_trust_from_header(Some(value.as_str())),
        Err(_) => false,
    }
}

/// Parse one bounded RFC 5322 message into a validated envelope and body.
///
/// The parser accepts CRLF or LF line endings, rejects NUL and bare CR bytes,
/// rejects obsolete header folding and duplicate single-value headers, and
/// bounds the raw message, header count, header-line length, references, and
/// body controls. The `From` header is used only when `trust_from_header` is
/// true; otherwise parsing fails closed with a security refusal.
///
/// # Errors
/// Returns a security refusal when the `From` header is untrusted, and a
/// validation error for malformed, oversized, or control-bearing input.
pub fn parse_rfc5322_message(
    raw: &[u8],
    trust_from_header: bool,
) -> HermesResult<EmailRfc5322Message> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "email raw message must not be empty".to_owned(),
        ));
    }
    if raw.len() > EMAIL_MAX_RAW_MESSAGE_BYTES {
        return Err(HermesError::Validation(format!(
            "email raw message must be at most {EMAIL_MAX_RAW_MESSAGE_BYTES} bytes"
        )));
    }
    if raw.contains(&0) {
        return Err(HermesError::Validation(
            "email raw message must not contain NUL bytes".to_owned(),
        ));
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| HermesError::Validation("email raw message must be valid UTF-8".to_owned()))?;
    let (header_block, body) = split_rfc5322_sections(text)?;
    let headers = parse_rfc5322_headers(header_block)?;
    if !trust_from_header {
        return Err(HermesError::Security(format!(
            "email RFC 5322 ingress requires {EMAIL_TRUST_FROM_HEADER_ENV}=true to trust the From header"
        )));
    }
    let from = parse_mailbox(required_single_header(&headers, "from")?)?.to_ascii_lowercase();
    let to = optional_single_header(&headers, "to")?
        .map(|value| parse_mailbox(value))
        .transpose()?
        .map(str::to_ascii_lowercase);
    let subject = optional_single_header(&headers, "subject")?
        .map(|value| {
            validate_header_value("email subject", value, EMAIL_MAX_SUBJECT_CHARS)
                .map(str::to_owned)
        })
        .transpose()?;
    let message_id = optional_single_header(&headers, "message-id")?
        .map(|value| validate_message_id_header("email message_id", value).map(str::to_owned))
        .transpose()?;
    let in_reply_to = optional_single_header(&headers, "in-reply-to")?
        .map(|value| validate_message_id_header("email in_reply_to", value).map(str::to_owned))
        .transpose()?;
    let references = parse_rfc5322_references(&headers)?;
    let text = normalize_rfc5322_body(body)?;
    Ok(EmailRfc5322Message {
        from,
        to,
        subject,
        text,
        message_id,
        in_reply_to,
        references,
    })
}

/// Split a raw message at its first header/body separator.
fn split_rfc5322_sections(text: &str) -> HermesResult<(&str, &str)> {
    if let Some(index) = text.find("\r\n\r\n") {
        let body_start = index.saturating_add(4);
        return Ok((&text[..index], &text[body_start..]));
    }
    if let Some(index) = text.find("\n\n") {
        let body_start = index.saturating_add(2);
        return Ok((&text[..index], &text[body_start..]));
    }
    Err(HermesError::Validation(
        "email raw message must contain a header/body separator".to_owned(),
    ))
}

/// Parse and validate the folded-free RFC 5322 header block.
fn parse_rfc5322_headers(block: &str) -> HermesResult<Vec<(String, String)>> {
    if block.trim().is_empty() {
        return Err(HermesError::Validation(
            "email raw message must contain headers".to_owned(),
        ));
    }
    let mut headers: Vec<(String, String)> = Vec::new();
    for raw_line in block.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() || line.contains('\r') {
            return Err(HermesError::Validation(
                "email raw message contains a malformed header line".to_owned(),
            ));
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            return Err(HermesError::Validation(
                "email raw message must not use obsolete header folding".to_owned(),
            ));
        }
        if line.len() > EMAIL_MAX_HEADER_LINE_BYTES {
            return Err(HermesError::Validation(format!(
                "email header line must be at most {EMAIL_MAX_HEADER_LINE_BYTES} bytes"
            )));
        }
        if line.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "email header line must not contain control characters".to_owned(),
            ));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HermesError::Validation(
                "email header line must contain a colon".to_owned(),
            ));
        };
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(HermesError::Validation(
                "email header name contains an unsupported character".to_owned(),
            ));
        }
        if headers.len() >= EMAIL_MAX_HEADER_FIELDS {
            return Err(HermesError::Validation(format!(
                "email raw message must contain at most {EMAIL_MAX_HEADER_FIELDS} headers"
            )));
        }
        let name = name.to_ascii_lowercase();
        if matches!(
            name.as_str(),
            "from" | "to" | "subject" | "message-id" | "in-reply-to"
        ) && headers.iter().any(|(existing, _)| existing == &name)
        {
            return Err(HermesError::Validation(format!(
                "email raw message contains duplicate '{name}' headers"
            )));
        }
        headers.push((name, value.trim().to_owned()));
    }
    Ok(headers)
}

/// Return the one value of a required single-value header.
fn required_single_header<'a>(
    headers: &'a [(String, String)],
    name: &str,
) -> HermesResult<&'a str> {
    optional_single_header(headers, name)?.ok_or_else(|| {
        HermesError::Validation(format!("email raw message is missing the '{name}' header"))
    })
}

/// Return the optional single value of a header, rejecting duplicates.
fn optional_single_header<'a>(
    headers: &'a [(String, String)],
    name: &str,
) -> HermesResult<Option<&'a str>> {
    let mut matched = headers
        .iter()
        .filter(|(existing, _)| existing.as_str() == name)
        .map(|(_, value)| value.as_str());
    let first = matched.next();
    if matched.next().is_some() {
        return Err(HermesError::Validation(format!(
            "email raw message contains duplicate '{name}' headers"
        )));
    }
    Ok(first)
}

/// Parse and bound every message identifier from all `References` headers.
fn parse_rfc5322_references(headers: &[(String, String)]) -> HermesResult<Vec<String>> {
    let mut references = Vec::new();
    for (_, value) in headers
        .iter()
        .filter(|(name, _)| name.as_str() == "references")
    {
        if value.trim().is_empty() {
            return Err(HermesError::Validation(
                "email References header must not be empty".to_owned(),
            ));
        }
        for token in value.split_ascii_whitespace() {
            if references.len() >= EMAIL_MAX_REFERENCES {
                return Err(HermesError::Validation(format!(
                    "email References header must contain at most {EMAIL_MAX_REFERENCES} identifiers"
                )));
            }
            references.push(validate_message_id_header("email references", token)?.to_owned());
        }
    }
    Ok(references)
}

/// Normalize a bounded body to LF and reject unsafe controls.
fn normalize_rfc5322_body(body: &str) -> HermesResult<String> {
    if body.trim().is_empty() {
        return Err(HermesError::Validation(
            "email raw message body must not be empty".to_owned(),
        ));
    }
    let mut normalized = String::with_capacity(body.len());
    let mut characters = body.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '\0' => {
                return Err(HermesError::Validation(
                    "email raw message body must not contain NUL".to_owned(),
                ));
            }
            '\r' => {
                if characters.peek() == Some(&'\n') {
                    characters.next();
                    normalized.push('\n');
                } else {
                    return Err(HermesError::Validation(
                        "email raw message body must not contain a bare carriage return".to_owned(),
                    ));
                }
            }
            '\n' => normalized.push('\n'),
            control if control.is_control() && control != '\t' => {
                return Err(HermesError::Validation(
                    "email raw message body must not contain control characters".to_owned(),
                ));
            }
            other => normalized.push(other),
        }
    }
    if normalized.trim().is_empty() {
        return Err(HermesError::Validation(
            "email raw message body must not be blank".to_owned(),
        ));
    }
    Ok(normalized)
}

/// Normalize and SSRF-validate the HTTP gateway base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "email API base URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "email API base URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "email API base URL must not contain a query or fragment".to_owned(),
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
            "email API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a bounded, printable-ASCII header secret.
fn validate_header_secret(kind: &str, raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {MAX_SECRET_CHARS} characters"
        )));
    }
    if !trimmed.is_ascii() || trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only printable ASCII characters"
        )));
    }
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(format!(
            "{kind} cannot form a valid authorization header"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Reject controls and Unicode format/bidirectional characters.
fn contains_forbidden_header_character(value: &str) -> bool {
    value.chars().any(|character| {
        character.is_control()
            || matches!(
                character,
                '\u{00AD}'
                    | '\u{061C}'
                    | '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{2064}'
                    | '\u{2066}'..='\u{206F}'
                    | '\u{FEFF}'
                    | '\u{FFF9}'..='\u{FFFB}'
                    | '\u{E0001}'
                    | '\u{E0020}'..='\u{E007F}'
            )
    })
}

/// Validate a bounded, single-line header value.
fn validate_header_value<'a>(kind: &str, raw: &'a str, max_chars: usize) -> HermesResult<&'a str> {
    if contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain controls, line breaks, or bidi/format characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.chars().count() > max_chars {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {max_chars} characters"
        )));
    }
    Ok(trimmed)
}

/// Validate a bare RFC 5322 addr-spec.
///
/// # Errors
/// Returns a static validation error for non-ASCII, overlong, quoted, grouped,
/// list-shaped, multi-angle, or malformed local-part/domain input.
pub fn validate_email_address(raw: &str) -> HermesResult<&str> {
    if contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(
            "email address must not contain controls or bidi/format characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    validate_addr_spec(trimmed)
}

/// Validate one bare addr-spec.
fn validate_addr_spec(raw: &str) -> HermesResult<&str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "email address must not be empty".to_owned(),
        ));
    }
    if raw.len() > EMAIL_MAX_ADDRESS_BYTES {
        return Err(HermesError::Validation(format!(
            "email address must be at most {EMAIL_MAX_ADDRESS_BYTES} bytes"
        )));
    }
    if !raw.is_ascii() || contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(
            "email address must be ASCII without controls or bidi/format characters".to_owned(),
        ));
    }
    if raw
        .chars()
        .any(|character| matches!(character, '<' | '>' | ',' | ';' | ':' | '"'))
        || raw.chars().any(char::is_whitespace)
    {
        return Err(HermesError::Validation(
            "email address must be one bare addr-spec without separators".to_owned(),
        ));
    }
    let Some((local, domain)) = raw.split_once('@') else {
        return Err(HermesError::Validation(
            "email address must contain exactly one '@'".to_owned(),
        ));
    };
    if local.is_empty() || domain.is_empty() || domain.contains('@') {
        return Err(HermesError::Validation(
            "email address must contain exactly one non-empty local part and domain".to_owned(),
        ));
    }
    if local.len() > MAX_LOCAL_PART_BYTES
        || local.starts_with('.')
        || local.ends_with('.')
        || local.contains("..")
    {
        return Err(HermesError::Validation(
            "email local part is malformed or overlong".to_owned(),
        ));
    }
    if !local.chars().all(|character| {
        character.is_ascii_alphanumeric() || "!#$%&'*+-/=?^_`{|}~.".contains(character)
    }) {
        return Err(HermesError::Validation(
            "email local part contains an unsupported character".to_owned(),
        ));
    }
    if domain.len() > MAX_DOMAIN_BYTES || domain.starts_with('.') || domain.ends_with('.') {
        return Err(HermesError::Validation(
            "email domain is malformed or overlong".to_owned(),
        ));
    }
    if domain.split('.').count() < 2 {
        return Err(HermesError::Validation(
            "email domain must contain at least two labels".to_owned(),
        ));
    }
    for label in domain.split('.') {
        if label.is_empty()
            || label.len() > MAX_DOMAIN_LABEL_BYTES
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(HermesError::Validation(
                "email domain contains a malformed label".to_owned(),
            ));
        }
    }
    Ok(raw)
}

/// Parse exactly one mailbox, optionally with a display name.
fn parse_mailbox(raw: &str) -> HermesResult<&str> {
    if contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(
            "email mailbox contains controls or bidi/format characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "email mailbox must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > EMAIL_MAX_ADDRESS_BYTES.saturating_mul(4) {
        return Err(HermesError::Validation(
            "email mailbox is overlong".to_owned(),
        ));
    }
    let open_count = trimmed.bytes().filter(|byte| *byte == b'<').count();
    let close_count = trimmed.bytes().filter(|byte| *byte == b'>').count();
    if open_count == 0 && close_count == 0 {
        return validate_addr_spec(trimmed);
    }
    if open_count != 1 || close_count != 1 {
        return Err(HermesError::Validation(
            "email mailbox must contain exactly one angle address".to_owned(),
        ));
    }
    let Some(open) = trimmed.find('<') else {
        return Err(HermesError::Validation(
            "email mailbox has no opening angle bracket".to_owned(),
        ));
    };
    let Some(close) = trimmed.rfind('>') else {
        return Err(HermesError::Validation(
            "email mailbox has no closing angle bracket".to_owned(),
        ));
    };
    if close != trimmed.len().saturating_sub(1) || open >= close {
        return Err(HermesError::Validation(
            "email mailbox must end with one angle address".to_owned(),
        ));
    }
    let display = trimmed[..open].trim();
    let address = &trimmed[open + 1..close];
    if display.is_empty()
        || display
            .chars()
            .any(|character| matches!(character, '<' | '>' | '@' | ',' | ';' | ':'))
        || contains_forbidden_header_character(display)
    {
        return Err(HermesError::Validation(
            "email display name must be non-empty and free of address separators".to_owned(),
        ));
    }
    validate_addr_spec(address)
}

/// Validate an RFC 5322 message-id or reply header.
fn validate_message_id_header<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = validate_header_value(kind, raw, EMAIL_MAX_MESSAGE_ID_CHARS)?;
    let open_count = trimmed.bytes().filter(|byte| *byte == b'<').count();
    let close_count = trimmed.bytes().filter(|byte| *byte == b'>').count();
    if open_count == 0 && close_count == 0 {
        if trimmed.chars().any(char::is_whitespace) {
            return Err(HermesError::Validation(format!(
                "{kind} must not contain whitespace"
            )));
        }
        return Ok(trimmed);
    }
    if open_count != 1 || close_count != 1 {
        return Err(HermesError::Validation(format!(
            "{kind} must contain at most one angle message id"
        )));
    }
    let Some(open) = trimmed.find('<') else {
        return Err(HermesError::Validation(format!(
            "{kind} has no opening angle bracket"
        )));
    };
    let Some(close) = trimmed.rfind('>') else {
        return Err(HermesError::Validation(format!(
            "{kind} has no closing angle bracket"
        )));
    };
    if open != 0 || close != trimmed.len().saturating_sub(1) || open >= close {
        return Err(HermesError::Validation(format!(
            "{kind} must be exactly one bracketed message id"
        )));
    }
    let inner = &trimmed[open + 1..close];
    if inner.is_empty() || inner.chars().any(char::is_whitespace) || inner.matches('@').count() != 1
    {
        return Err(HermesError::Validation(format!(
            "{kind} bracketed value is malformed"
        )));
    }
    Ok(trimmed)
}

/// HTTP email gateway adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct EmailAdapter {
    /// Validated configuration.
    config: EmailConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl EmailAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security refusal when a stored field no longer
    /// passes validation or the pairing secret is unusable.
    pub fn new(mut config: EmailConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        let normalized_from = validate_email_address(&config.from_address)?.to_owned();
        config.from_address = normalized_from;
        config.api_key = Zeroizing::new(validate_header_secret(
            "email API key",
            config.api_key.as_str(),
        )?);
        config.webhook_secret = Zeroizing::new(validate_header_secret(
            "email webhook secret",
            config.webhook_secret.as_str(),
        )?);
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &EmailConfig {
        &self.config
    }

    /// Compare a presented webhook secret in constant time.
    pub fn verify_webhook_secret(&self, provided: &str) -> bool {
        let expected = self.config.webhook_secret.as_str().as_bytes();
        let provided = provided.trim().as_bytes();
        !expected.is_empty() && Redactor::constant_time_eq(expected, provided)
    }

    /// Alias for [`EmailAdapter::verify_webhook_secret`].
    pub fn verify_webhook_token(&self, provided: &str) -> bool {
        self.verify_webhook_secret(provided)
    }

    /// Parse an inbound JSON webhook payload.
    ///
    /// The payload may be one object, an array of objects, or an object with a
    /// `messages` array. Attachment-bearing entries, malformed addresses, and
    /// empty bodies are skipped. Header values are validated before use.
    ///
    /// # Errors
    /// Returns a validation error only when a declared `messages` member is not
    /// an array.
    pub fn parse_webhook_payload(&self, payload: &Value) -> HermesResult<Vec<EmailInbound>> {
        let mut parsed = Vec::new();
        if let Some(items) = payload.get("messages") {
            let Some(items) = items.as_array() else {
                return Err(HermesError::Validation(
                    "email webhook 'messages' member must be an array".to_owned(),
                ));
            };
            for item in items {
                self.parse_one_payload(item, &mut parsed);
            }
        } else if let Some(items) = payload.as_array() {
            for item in items {
                self.parse_one_payload(item, &mut parsed);
            }
        } else {
            self.parse_one_payload(payload, &mut parsed);
        }
        Ok(parsed)
    }

    /// Alias for [`EmailAdapter::parse_inbound_messages`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_messages(payload)
    }

    /// Alias for [`EmailAdapter::parse_inbound_messages`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_messages(payload)
    }

    /// Parse an inbound JSON payload into generic inbound messages.
    ///
    /// `channel_id` and `sender_id` are both the lowercased sender address.
    ///
    /// # Errors
    /// Returns the same validation errors as
    /// [`EmailAdapter::parse_webhook_payload`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        Ok(self
            .parse_webhook_payload(payload)?
            .into_iter()
            .map(|email| InboundMessage {
                platform: EMAIL_PLATFORM.to_owned(),
                channel_id: email.from.clone(),
                sender_id: email.from,
                text: email.text,
                timestamp: OffsetDateTime::now_utc(),
            })
            .collect())
    }

    /// Authorize an inbound email through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(EMAIL_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{EMAIL_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(EMAIL_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(EMAIL_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    ///
    /// # Errors
    /// Returns an error when the gate's outstanding-code bound is reached.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    ///
    /// # Errors
    /// Returns a pairing error for an invalid, expired, or locked-out code.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(EMAIL_PLATFORM, sender_id, code)
    }

    /// Parse one bounded RFC 5322 message with the process trust policy.
    ///
    /// When `EMAIL_TRUST_FROM_HEADER_ENV` is not exactly `true`, this method
    /// fails closed before the `From` header can become a sender identity.
    ///
    /// # Errors
    /// Returns a security refusal for untrusted `From` headers and validation
    /// errors for malformed raw input or a message sent by this adapter.
    pub fn parse_inbound_rfc5322(&self, raw: &[u8]) -> HermesResult<EmailRfc5322Message> {
        self.parse_inbound_rfc5322_with_trust(raw, trust_from_header_enabled())
    }

    /// Parse one bounded RFC 5322 message with an explicit trust decision.
    ///
    /// # Errors
    /// Returns the same errors as [`EmailAdapter::parse_inbound_rfc5322`].
    pub fn parse_inbound_rfc5322_with_trust(
        &self,
        raw: &[u8],
        trust_from_header: bool,
    ) -> HermesResult<EmailRfc5322Message> {
        let message = parse_rfc5322_message(raw, trust_from_header)?;
        if message
            .from
            .eq_ignore_ascii_case(self.config.from_address.as_str())
        {
            return Err(HermesError::Validation(
                "email raw message sender matches the configured sender".to_owned(),
            ));
        }
        if !message
            .to
            .as_deref()
            .is_some_and(|recipient| recipient.eq_ignore_ascii_case(&self.config.from_address))
        {
            return Err(HermesError::Security(
                "email raw message recipient is outside the configured mailbox".to_owned(),
            ));
        }
        Ok(message)
    }

    /// Send plain text to one validated recipient.
    ///
    /// Long bodies are split at [`EMAIL_MAX_MESSAGE_CHARS`] characters (at most
    /// 32 chunks). Every chunk carries the optional subject and `in_reply_to`
    /// threading value. The destination is resolved, SSRF-validated, and
    /// address-pinned once for the batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed recipients or headers and
    /// oversized text, a security refusal for an unvetted destination, and
    /// provider errors for transport failures or non-2xx responses.
    pub async fn send_email(
        &self,
        to: &str,
        text: &str,
        subject: Option<&str>,
        in_reply_to: Option<&str>,
    ) -> HermesResult<()> {
        self.send_threaded_email(to, text, subject, in_reply_to, &[])
            .await
    }

    /// Send plain text with optional `In-Reply-To` and `References` metadata.
    ///
    /// Every reference is validated with the same message-id rules as
    /// `in_reply_to`, and at most [`EMAIL_MAX_REFERENCES`] identifiers are
    /// accepted before any network I/O.
    ///
    /// # Errors
    /// Returns validation errors for malformed recipients, headers, or
    /// references and oversized text, a security refusal for an unvetted
    /// destination, and provider errors for transport failures or non-2xx
    /// responses.
    pub async fn send_threaded_email(
        &self,
        to: &str,
        text: &str,
        subject: Option<&str>,
        in_reply_to: Option<&str>,
        references: &[String],
    ) -> HermesResult<()> {
        let target = validate_email_address(to)?.to_owned();
        let subject = subject
            .map(|value| validate_header_value("email subject", value, EMAIL_MAX_SUBJECT_CHARS))
            .transpose()?;
        let in_reply_to = in_reply_to
            .map(|value| validate_message_id_header("email in_reply_to", value))
            .transpose()?;
        if references.len() > EMAIL_MAX_REFERENCES {
            return Err(HermesError::Validation(format!(
                "email references must contain at most {EMAIL_MAX_REFERENCES} identifiers"
            )));
        }
        let mut validated_references = Vec::with_capacity(references.len());
        for reference in references {
            validated_references
                .push(validate_message_id_header("email reference", reference)?.to_owned());
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        validate_email_address(&self.config.from_address)?;
        validate_header_secret("email API key", self.config.api_key.as_str())?;
        validate_header_secret("email webhook secret", self.config.webhook_secret.as_str())?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "email outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, EMAIL_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "email outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_send_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = bearer_authorization(self.config.api_key.as_str())?;
        for chunk in &chunks {
            let mut payload = serde_json::Map::new();
            payload.insert(
                "from".to_owned(),
                Value::String(self.config.from_address.clone()),
            );
            payload.insert("to".to_owned(), Value::String(target.clone()));
            payload.insert("text".to_owned(), Value::String(chunk.clone()));
            if let Some(subject) = subject {
                payload.insert("subject".to_owned(), Value::String(subject.to_owned()));
            }
            if let Some(in_reply_to) = in_reply_to {
                payload.insert(
                    "in_reply_to".to_owned(),
                    Value::String(in_reply_to.to_owned()),
                );
            }
            if !validated_references.is_empty() {
                payload.insert(
                    "references".to_owned(),
                    Value::Array(
                        validated_references
                            .iter()
                            .cloned()
                            .map(Value::String)
                            .collect(),
                    ),
                );
            }
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .json(&Value::Object(payload))
                .send()
                .await
                .map_err(|error| transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_email_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "email gateway send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Send a threaded reply to a parsed RFC 5322 message.
    ///
    /// The reply targets the parsed sender, reuses or adds a `Re:` subject,
    /// sets `In-Reply-To` to the parsed message id, and appends that id to a
    /// bounded `References` list. The message must carry a `Message-ID` before
    /// it can be threaded.
    ///
    /// # Errors
    /// Returns a validation error when the parsed message has no `Message-ID`
    /// and the same send errors as [`EmailAdapter::send_threaded_email`].
    pub async fn send_thread_reply(
        &self,
        inbound: &EmailRfc5322Message,
        text: &str,
    ) -> HermesResult<()> {
        let Some(message_id) = inbound.message_id.as_deref() else {
            return Err(HermesError::Validation(
                "email reply requires an inbound Message-ID".to_owned(),
            ));
        };
        let subject = inbound.reply_subject();
        let references = inbound.reply_references();
        self.send_threaded_email(
            inbound.from.as_str(),
            text,
            subject.as_deref(),
            Some(message_id),
            &references,
        )
        .await
    }

    /// Alias for [`EmailAdapter::send_email`] without optional headers.
    ///
    /// # Errors
    /// Returns the same errors as the aliased method.
    pub async fn send_message(&self, to: &str, text: &str) -> HermesResult<()> {
        self.send_email(to, text, None, None).await
    }

    /// Parse one webhook object into zero or one validated entry.
    fn parse_one_payload(&self, payload: &Value, parsed: &mut Vec<EmailInbound>) {
        if !payload.is_object() || has_attachments(payload) {
            return;
        }
        let Some(from_raw) = payload.get("from").and_then(Value::as_str) else {
            return;
        };
        let Ok(from) = parse_mailbox(from_raw) else {
            return;
        };
        let from = from.to_ascii_lowercase();
        if from.eq_ignore_ascii_case(self.config.from_address.as_str()) {
            return;
        }
        let Some(text) = payload.get("text").and_then(Value::as_str) else {
            return;
        };
        if text.trim().is_empty() {
            return;
        }
        let Some(to) = payload
            .get("to")
            .and_then(Value::as_str)
            .and_then(|raw| parse_mailbox(raw).ok())
            .map(str::to_ascii_lowercase)
        else {
            return;
        };
        if !to.eq_ignore_ascii_case(&self.config.from_address) {
            return;
        }
        let subject = payload
            .get("subject")
            .and_then(Value::as_str)
            .filter(|raw| !raw.trim().is_empty())
            .and_then(|raw| {
                validate_header_value("email subject", raw, EMAIL_MAX_SUBJECT_CHARS)
                    .ok()
                    .map(str::to_owned)
            });
        let message_id = payload
            .get("message_id")
            .or_else(|| payload.get("messageId"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_message_id_header("email message_id", raw).ok())
            .map(str::to_owned);
        let in_reply_to = payload
            .get("in_reply_to")
            .or_else(|| payload.get("inReplyTo"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_message_id_header("email in_reply_to", raw).ok())
            .map(str::to_owned);
        parsed.push(EmailInbound {
            from,
            to: Some(to),
            subject,
            text: text.to_owned(),
            message_id,
            in_reply_to,
        });
    }
}

impl fmt::Debug for EmailAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmailAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for EmailAdapter {
    fn platform(&self) -> &str {
        EMAIL_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, EMAIL_PLATFORM)?;
        validate_email_address(&msg.channel_id)?;
        self.send_email(&msg.channel_id, &msg.text, None, None)
            .await
    }
}

/// Build the gateway send endpoint below a validated API base.
fn build_send_url(api_base: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "email API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "email API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["v1", "messages"]);
    drop(segments);
    Ok(url)
}

/// Build a sensitive bearer authorization header.
fn bearer_authorization(api_key: &str) -> HermesResult<HeaderValue> {
    let value = Zeroizing::new(format!("Bearer {api_key}"));
    let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
        HermesError::Validation("email API key cannot form a valid authorization header".to_owned())
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Return whether a payload carries attachments.
fn has_attachments(payload: &Value) -> bool {
    payload.get("attachments").is_some_and(|value| match value {
        Value::Array(items) => !items.is_empty(),
        Value::Null => false,
        _ => true,
    }) || payload
        .get("attachment")
        .is_some_and(|value| !value.is_null())
}

/// Map a transport failure to a bounded, credential-free provider error.
fn transport_error(error: reqwest::Error, config: &EmailConfig) -> HermesError {
    let detail = scrub_email_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("email request transport failure: {detail}"))
}

/// Scrub the API key and webhook secret before bounding a preview.
fn scrub_email_error(raw: &str, config: &EmailConfig) -> String {
    let mut stripped = raw.to_owned();
    for secret in [config.api_key.as_str(), config.webhook_secret.as_str()] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Configuration for [`EmailNativeLoop`].
///
/// Only senders on the explicit allowlist are dispatched. The configured
/// mailbox recipient is required on every record and the adapter's own sender
/// address is always ignored to prevent echo loops.
#[derive(Debug, Clone)]
pub struct EmailNativeConfig {
    sender_allowlist: Vec<String>,
    poll_interval: Duration,
}

impl EmailNativeConfig {
    /// Build a fail-closed native email poll configuration.
    ///
    /// # Errors
    /// Returns a validation error for an empty or oversized sender allowlist
    /// or a malformed sender address.
    pub fn new(sender_allowlist: Vec<String>) -> HermesResult<Self> {
        if sender_allowlist.is_empty() {
            return Err(HermesError::Validation(
                "email native loop requires at least one sender address".to_owned(),
            ));
        }
        if sender_allowlist.len() > EMAIL_MAX_ALLOWED_SENDERS {
            return Err(HermesError::Validation(format!(
                "email sender allowlist accepts at most {EMAIL_MAX_ALLOWED_SENDERS} addresses"
            )));
        }
        let mut validated_senders = Vec::with_capacity(sender_allowlist.len());
        for raw in sender_allowlist {
            let valid = validate_email_address(&raw)?.to_ascii_lowercase();
            if !validated_senders.contains(&valid) {
                validated_senders.push(valid);
            }
        }
        Ok(Self {
            sender_allowlist: validated_senders,
            poll_interval: Duration::from_secs(1),
        })
    }

    /// Set the delay between completed poll passes.
    ///
    /// # Errors
    /// Returns a validation error for a zero or excessively large interval.
    pub fn with_poll_interval(mut self, interval: Duration) -> HermesResult<Self> {
        if interval.is_zero() {
            return Err(HermesError::Validation(
                "email poll interval must be greater than zero".to_owned(),
            ));
        }
        if interval > EMAIL_MAX_POLL_INTERVAL {
            return Err(HermesError::Validation(format!(
                "email poll interval must be at most {} seconds",
                EMAIL_MAX_POLL_INTERVAL.as_secs()
            )));
        }
        self.poll_interval = interval;
        Ok(self)
    }

    /// Allowed normalized sender addresses.
    pub fn sender_allowlist(&self) -> &[String] {
        &self.sender_allowlist
    }

    /// Delay between completed poll passes.
    pub fn poll_interval(&self) -> Duration {
        self.poll_interval
    }
}

struct EmailPollEvent {
    message: InboundMessage,
    event_id: String,
    cursor: i64,
}

struct EmailPollBatch {
    events: Vec<EmailPollEvent>,
    max_cursor: i64,
    record_count: usize,
    next_offset: Option<usize>,
}

#[derive(Clone, Copy)]
struct EmailPollPosition {
    visible_cursor: i64,
    query_cursor: i64,
    offset: usize,
}

/// HTTP email-bridge poll loop with mailbox/sender admission, replay
/// suppression, caller-persistable in-memory cursors, and interruptible
/// dispatch.
#[derive(Clone)]
pub struct EmailNativeLoop {
    adapter: EmailAdapter,
    config: EmailNativeConfig,
    cursor: std::sync::Arc<RwLock<Option<i64>>>,
    seen: std::sync::Arc<Mutex<VecDeque<String>>>,
    pagination: std::sync::Arc<Mutex<Option<EmailPollPosition>>>,
}

impl EmailNativeLoop {
    /// Construct a native poll loop from a validated adapter and config.
    pub fn new(adapter: EmailAdapter, config: EmailNativeConfig) -> Self {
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
    /// Callers may persist this value and restore it with [`Self::set_cursor`].
    pub fn cursor(&self) -> i64 {
        let guard = match self.cursor.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        (*guard).unwrap_or(0)
    }

    /// Replace the poll cursor after restoring caller-managed state.
    ///
    /// # Errors
    /// Returns a validation error for a negative cursor.
    pub fn set_cursor(&self, cursor_millis: i64) -> HermesResult<()> {
        if cursor_millis < 0 {
            return Err(HermesError::Validation(
                "email poll cursor must not be negative".to_owned(),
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
    /// Numeric seconds and milliseconds are normalized consistently for both
    /// message timestamps and cursor tracking. Cursors advance only from
    /// structurally valid records within the future-skew ceiling and only
    /// after every admitted event has completed; out-of-scope recipients are
    /// never dispatched. A loop with no restored cursor starts at local wall
    /// clock time, while an explicit `set_cursor(0)` still enables replay.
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
        Fut: std::future::Future<Output = HermesResult<Option<EmailOutboundReply>>> + Send,
    {
        if *shutdown.borrow() {
            return Ok(());
        }
        self.initialize_cursor();
        let allow_private = self.adapter.config().allows_private_targets();
        let base = normalize_api_base(self.adapter.config().api_base(), allow_private)?;
        validate_header_secret("email API key", self.adapter.config().api_key.as_str())?;
        validate_header_secret(
            "email webhook secret",
            self.adapter.config().webhook_secret.as_str(),
        )?;
        let (resolved, addrs) = resolve_and_validate(&base, allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let auth_header = bearer_authorization(self.adapter.config().api_key.as_str())?;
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
                batch = self.fetch_messages(&client, &base, self.cursor(), &auth_header) => batch?,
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
                    && !reply.text.trim().is_empty()
                {
                    let sending = self.adapter.send_threaded_email(
                        &message.channel_id,
                        &reply.text,
                        reply.subject.as_deref(),
                        reply.in_reply_to.as_deref(),
                        &reply.references,
                    );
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

    async fn fetch_messages(
        &self,
        client: &reqwest::Client,
        base: &str,
        since: i64,
        auth_header: &HeaderValue,
    ) -> HermesResult<EmailPollBatch> {
        let position = self.prepare_pagination(since);
        let since = position.query_cursor;
        let trust_from_header = trust_from_header_enabled();
        let mut batch = EmailPollBatch {
            events: Vec::new(),
            max_cursor: 0,
            record_count: 0,
            next_offset: None,
        };
        let mut offset = position.offset;
        let mut pages = 0_usize;
        loop {
            let url = build_poll_url(base, since, offset)?;
            let response = client
                .get(url)
                .header(AUTHORIZATION, auth_header.clone())
                .send()
                .await
                .map_err(|error| poll_transport_error(error, self.adapter.config()))?;
            let status = response.status();
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                return Err(HermesError::Security(
                    "email poll rejected the configured API key".to_owned(),
                ));
            }
            if !status.is_success() {
                return Err(HermesError::Provider(format!(
                    "email poll returned HTTP {status}"
                )));
            }
            let body = read_poll_body(response, self.adapter.config()).await?;
            let payload = serde_json::from_slice::<Value>(&body).map_err(|_| {
                HermesError::Protocol("email poll returned invalid JSON".to_owned())
            })?;
            let mut page = parse_poll_payload(
                &payload,
                &self.config,
                self.adapter.config().from_address(),
                OffsetDateTime::now_utc(),
                since,
                trust_from_header,
            )?;
            let full_page = page.record_count == EMAIL_POLL_PAGE_SIZE;
            batch.events.append(&mut page.events);
            batch.max_cursor = batch.max_cursor.max(page.max_cursor);
            batch.record_count = page.record_count;
            pages = pages.saturating_add(1);
            if !full_page || pages >= EMAIL_MAX_PAGES_PER_POLL {
                if full_page {
                    batch.next_offset = Some(offset.saturating_add(page.record_count));
                }
                return Ok(batch);
            }
            offset = offset.saturating_add(page.record_count);
        }
    }

    /// Establish a cold-start watermark without overriding an explicit zero.
    fn initialize_cursor(&self) {
        let mut guard = match self.cursor.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_none() {
            *guard = Some(
                OffsetDateTime::now_utc()
                    .unix_timestamp()
                    .saturating_mul(1_000)
                    .max(0),
            );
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

    fn prepare_pagination(&self, visible_cursor: i64) -> EmailPollPosition {
        let mut guard = match self.pagination.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(position) = *guard
            && position.visible_cursor == visible_cursor
        {
            return position;
        }
        let position = EmailPollPosition {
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
        while guard.len() > EMAIL_MAX_SEEN_EVENTS {
            guard.pop_front();
        }
    }
}

impl fmt::Debug for EmailNativeLoop {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmailNativeLoop")
            .field("adapter", &self.adapter)
            .field("config", &self.config)
            .field("cursor", &self.cursor())
            .finish_non_exhaustive()
    }
}

fn build_poll_url(api_base: &str, since: i64, offset: usize) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "email API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "email API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["v1", "messages"]);
    drop(segments);
    let limit = EMAIL_POLL_PAGE_SIZE.to_string();
    url.query_pairs_mut()
        .append_pair("since", &since.to_string())
        .append_pair("limit", &limit)
        .append_pair("offset", &offset.to_string());
    Ok(url)
}

async fn read_poll_body(
    mut response: reqwest::Response,
    config: &EmailConfig,
) -> HermesResult<Vec<u8>> {
    let max_bytes = EMAIL_MAX_INBOUND_BODY_BYTES;
    if let Some(length) = response.content_length() {
        let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if length > limit {
            return Err(HermesError::Validation(format!(
                "email poll response exceeds {max_bytes} bytes"
            )));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "email poll read failure: {}",
            scrub_email_error(&error.without_url().to_string(), config)
        ))
    })? {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(HermesError::Validation(format!(
                "email poll response exceeds {max_bytes} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

fn poll_transport_error(error: reqwest::Error, config: &EmailConfig) -> HermesError {
    let detail = scrub_email_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("email poll transport failure: {detail}"))
}

fn parse_poll_payload(
    payload: &Value,
    config: &EmailNativeConfig,
    own_address: &str,
    now: OffsetDateTime,
    since: i64,
    trust_from_header: bool,
) -> HermesResult<EmailPollBatch> {
    let records = if let Some(items) = payload.get("messages") {
        let Some(items) = items.as_array() else {
            return Err(HermesError::Protocol(
                "email poll messages must be an array".to_owned(),
            ));
        };
        items
    } else if let Some(items) = payload.as_array() {
        items
    } else {
        std::slice::from_ref(payload)
    };
    if records.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
        return Err(HermesError::Validation(
            "email poll response exceeds the inspected-item limit".to_owned(),
        ));
    }
    let mut events = Vec::new();
    let mut max_cursor = 0_i64;
    let now_millis = now.unix_timestamp().saturating_mul(1_000).max(0);
    for record in records {
        let Some(cursor) = email_cursor_millis(record) else {
            continue;
        };
        if !record_timestamp_within_future_skew(cursor, now) {
            continue;
        }
        if cursor < since || !email_poll_record_is_structurally_valid(record) {
            continue;
        }
        if !trust_from_header && !email_bridge_auth_verified(record) {
            continue;
        }
        max_cursor = max_cursor.max(cursor.min(now_millis));
        let Some(recipients) = email_recipient_addresses(record.get("to")) else {
            continue;
        };
        let Some(event) = parse_gateway_message(record) else {
            continue;
        };
        let Some(event_id) = event.event_id.clone() else {
            continue;
        };
        let Some(sender_id) = event.sender_id.clone() else {
            continue;
        };
        let Some(message) = event.into_inbound_message(EMAIL_PLATFORM) else {
            continue;
        };
        if message.text.len() > EMAIL_MAX_INBOUND_TEXT_BYTES {
            continue;
        }
        if !recipients
            .iter()
            .any(|recipient| recipient.eq_ignore_ascii_case(own_address))
            || own_address.eq_ignore_ascii_case(sender_id.as_str())
            || !config
                .sender_allowlist()
                .iter()
                .any(|allowed| allowed == &sender_id)
        {
            continue;
        }
        events.push(EmailPollEvent {
            message,
            event_id,
            cursor,
        });
    }
    Ok(EmailPollBatch {
        events,
        max_cursor,
        record_count: records.len(),
        next_offset: None,
    })
}

/// Validate enough of a bridge record to let its timestamp move the cursor.
fn email_poll_record_is_structurally_valid(record: &Value) -> bool {
    if !record.is_object() {
        return false;
    }
    let sender_valid = record
        .get("from")
        .and_then(Value::as_str)
        .and_then(|raw| parse_mailbox(raw).ok())
        .is_some();
    if !sender_valid {
        return false;
    }
    if !email_recipient_field_is_structurally_valid(record.get("to")) {
        return false;
    }
    let provider_id = record
        .get("message_id")
        .or_else(|| record.get("messageId"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_message_id_header("email message_id", raw).ok());
    if provider_id.is_none() {
        return false;
    }
    if record
        .get("attachments")
        .is_some_and(|value| !value.is_null() && !value.is_array())
    {
        return false;
    }
    if let Some(subject) = record.get("subject")
        && subject
            .as_str()
            .and_then(|raw| {
                validate_header_value("email subject", raw, EMAIL_MAX_SUBJECT_CHARS).ok()
            })
            .is_none()
    {
        return false;
    }
    true
}

/// Validate a single recipient or a bounded bridge recipient list.
fn email_recipient_field_is_structurally_valid(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(value)) => {
            let mut count = 0_usize;
            for recipient in value.split(',').map(str::trim) {
                count = count.saturating_add(1);
                if count > 32 || parse_mailbox(recipient).is_err() {
                    return false;
                }
            }
            count > 0
        }
        Some(Value::Array(values)) => {
            !values.is_empty()
                && values.len() <= 32
                && values.iter().all(|value| {
                    value
                        .as_str()
                        .and_then(|raw| parse_mailbox(raw).ok())
                        .is_some()
                })
        }
        _ => false,
    }
}

fn email_recipient_addresses(value: Option<&Value>) -> Option<Vec<String>> {
    if !email_recipient_field_is_structurally_valid(value) {
        return None;
    }
    let raw = match value? {
        Value::String(value) => value.split(',').map(str::trim).collect::<Vec<_>>(),
        Value::Array(values) => values
            .iter()
            .map(Value::as_str)
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    raw.into_iter()
        .map(|recipient| parse_mailbox(recipient).ok().map(str::to_owned))
        .collect()
}

/// Return whether the bridge explicitly authenticated the sender identity.
fn email_bridge_auth_verified(record: &Value) -> bool {
    if record.get("auth_verified").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    let authentication = record.get("authentication");
    let dkim = record
        .get("dkim")
        .or_else(|| record.get("dkim_result"))
        .or_else(|| authentication.and_then(|value| value.get("dkim")));
    let dmarc = record
        .get("dmarc")
        .or_else(|| record.get("dmarc_result"))
        .or_else(|| authentication.and_then(|value| value.get("dmarc")));
    email_auth_verdict_pass(dkim) && email_auth_verdict_pass(dmarc)
}

/// Interpret one bridge authentication verdict with fail-closed semantics.
fn email_auth_verdict_pass(value: Option<&Value>) -> bool {
    value
        .and_then(|value| {
            value
                .as_str()
                .or_else(|| value.get("result").and_then(Value::as_str))
        })
        .is_some_and(|result| result.eq_ignore_ascii_case("pass"))
}

fn email_timestamp_and_cursor(raw: Option<&Value>) -> Option<(OffsetDateTime, i64)> {
    let raw = raw?;
    let millis = match raw {
        Value::Number(number) => normalize_email_numeric_timestamp(number.as_i64()?)?,
        Value::String(text) => {
            if let Ok(value) = text.parse::<i64>() {
                normalize_email_numeric_timestamp(value)?
            } else {
                let parsed = OffsetDateTime::parse(text, &Rfc3339).ok()?;
                let millis = parsed.unix_timestamp_nanos().checked_div(1_000_000)?;
                i64::try_from(millis).ok().filter(|value| *value >= 0)?
            }
        }
        _ => return None,
    };
    let seconds = millis.checked_div(1_000)?;
    let timestamp = OffsetDateTime::from_unix_timestamp(seconds).ok()?;
    Some((timestamp, millis))
}

fn normalize_email_numeric_timestamp(value: i64) -> Option<i64> {
    if value < 0 {
        return None;
    }
    if value >= 100_000_000_000 {
        Some(value)
    } else {
        value.checked_mul(1_000)
    }
}

fn email_cursor_millis(record: &Value) -> Option<i64> {
    email_timestamp_and_cursor(
        record
            .get("timestamp")
            .or_else(|| record.get("date"))
            .or_else(|| record.get("created_at")),
    )
    .map(|(_, cursor)| cursor)
}

/// Parse an authenticated email relay message or bounded `messages` batch.
///
/// Sender and optional recipient/header fields use the adapter's mailbox and
/// header validators. The message ID is scoped by sender for replay protection.
///
/// # Errors
/// Returns `TooManyItems` when a batch exceeds the inspection cap.
pub fn parse_gateway_webhook(payload: &Value) -> crate::webhook::WebhookParseResult {
    let mut messages = Vec::new();
    if let Some(items) = payload
        .get("messages")
        .and_then(Value::as_array)
        .or_else(|| payload.as_array())
    {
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
    } else {
        messages.extend(parse_gateway_message(payload));
    }
    Ok(messages)
}

fn parse_gateway_message(payload: &Value) -> Option<crate::webhook::InboundWebhook> {
    if !payload.is_object() || has_attachments(payload) {
        return None;
    }
    let sender_id = parse_mailbox(payload.get("from")?.as_str()?)
        .ok()?
        .to_ascii_lowercase();
    if payload.get("to").is_some()
        && !email_recipient_field_is_structurally_valid(payload.get("to"))
    {
        return None;
    }
    if let Some(subject) = payload.get("subject") {
        validate_header_value("email subject", subject.as_str()?, EMAIL_MAX_SUBJECT_CHARS).ok()?;
    }
    let text = crate::webhook::bounded_text(payload.get("text"))?;
    let (timestamp, _) = email_timestamp_and_cursor(
        payload
            .get("timestamp")
            .or_else(|| payload.get("date"))
            .or_else(|| payload.get("created_at")),
    )?;
    let provider_id = payload
        .get("message_id")
        .or_else(|| payload.get("messageId"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_message_id_header("email message_id", raw).ok())?;
    let provider_id = Value::String(provider_id.to_owned());
    let event_id = crate::webhook::scoped_event_id(&sender_id, Some(&provider_id))?;
    Some(crate::webhook::InboundWebhook {
        channel_id: Some(sender_id.clone()),
        sender_id: Some(sender_id),
        chat_type: Some("dm".to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some("dm")),
        event_id: Some(event_id),
        text: text.to_owned(),
        timestamp,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::extract::Query;
    use axum::http::{StatusCode, Uri};
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without embedding a production-shaped key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Build a test address without embedding a literal mailbox.
    fn test_address(local: &str) -> String {
        [local, "example.org"].join("@")
    }

    /// Build an angle-bracketed message id at runtime.
    fn test_message_id(local: &str) -> String {
        let address = test_address(local);
        let mut message_id = String::from("<");
        message_id.push_str(&address);
        message_id.push('>');
        message_id
    }

    /// Build an adapter with public defaults.
    fn default_adapter() -> EmailAdapter {
        let config = EmailConfig::new(
            test_address("sender"),
            test_secret("key"),
            test_secret("webhook"),
        )
        .unwrap();
        EmailAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Build a loopback adapter.
    fn loopback_adapter(server: &MockServer) -> EmailAdapter {
        let config = EmailConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_address("sender"),
            test_secret("key"),
            test_secret("webhook"),
            true,
        )
        .unwrap();
        EmailAdapter::new(config, test_secret("pairing")).unwrap()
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
    fn address_and_header_validation_reject_injection_and_multiple_mailboxes() {
        let address = test_address("user");
        let other = test_address("other");
        assert_eq!(
            validate_email_address(&format!("  {address}  ")).unwrap(),
            address
        );
        assert_eq!(
            parse_mailbox(&format!("User Name <{address}>")).unwrap(),
            address
        );
        for bad in [
            String::new(),
            "plain".to_owned(),
            ["", "example.org"].join("@"),
            ["user", ""].join("@"),
            ["user", "example.org", "example.org"].join("@"),
            format!("{address},{other}"),
            format!("A <{address}> <{other}>"),
            format!("{address}\r\nBcc: {other}"),
            format!("\u{202E}{address}"),
            ["user name", "example.org"].join("@"),
            ["user", "-bad.example.org"].join("@"),
            ["user", "example..org"].join("@"),
            ["user", "localhost"].join("@"),
            format!("{address}\n"),
        ] {
            assert!(
                validate_email_address(&bad).is_err(),
                "address accepted: {bad:?}"
            );
        }
        assert!(validate_header_value("subject", "hello", EMAIL_MAX_SUBJECT_CHARS).is_ok());
        for bad in [
            "line\nbreak",
            "return\rvalue",
            "trailing\n",
            "hidden\u{200B}value",
            "bidi\u{202E}value",
        ] {
            assert!(
                validate_header_value("subject", bad, EMAIL_MAX_SUBJECT_CHARS).is_err(),
                "header accepted: {bad:?}"
            );
        }
        let message_id = test_message_id("message");
        let paired = format!("{}{}", test_message_id("one"), test_message_id("two"));
        assert!(validate_message_id_header("message id", &message_id).is_ok());
        assert!(validate_message_id_header("message id", &paired).is_err());
        assert!(
            validate_message_id_header("message id", &format!("{message_id}\nBcc: x")).is_err()
        );
    }

    #[test]
    fn config_refuses_private_targets_and_redacts_debug() {
        let userinfo = ["https://user:secret", "gateway.example.org"].join("@");
        for bad in [
            "",
            "http://gateway.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            userinfo.as_str(),
            "https://gateway.example.org?token=1",
        ] {
            assert!(
                EmailConfig::new_with_private_access(
                    bad,
                    test_address("sender"),
                    test_secret("key"),
                    test_secret("webhook"),
                    false
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let key = test_secret("key");
        let webhook = test_secret("webhook");
        let config = EmailConfig::new(test_address("sender"), &key, &webhook).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&key), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains(DEFAULT_EMAIL_API_BASE), "{rendered}");
        assert!(config.has_credentials());
        assert!(!config.allows_private_targets());
        assert!(EmailConfig::new(test_address("bad\rname"), &key, &webhook).is_err());
        assert!(EmailConfig::new(test_address("sender"), "", &webhook).is_err());
        assert!(EmailConfig::new(test_address("sender"), &key, "bad\nsecret").is_err());
        let loopback = EmailConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_address("sender"),
            &key,
            &webhook,
            true,
        )
        .unwrap();
        assert_eq!(loopback.api_base(), "http://127.0.0.1:8080");
        assert!(loopback.allows_private_targets());
        assert!(
            EmailAdapter::new(loopback.with_private_access(false), test_secret("pairing")).is_err()
        );
    }

    #[test]
    fn webhook_secret_and_inbound_payloads_are_validated() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        assert!(adapter.verify_webhook_secret(&format!("  {secret} ")));
        assert!(!adapter.verify_webhook_secret(&format!("{secret}x")));
        assert!(!adapter.verify_webhook_token(""));
        let from = test_address("sender-other");
        let to = test_address("sender");
        let message_id = test_message_id("message");
        let reply_id = test_message_id("prior");
        let payload = serde_json::json!({
            "from": format!("Name <{from}>"),
            "to": to,
            "subject": "Weekly summary",
            "text": "body text",
            "message_id": message_id.clone(),
            "in_reply_to": reply_id.clone()
        });
        let parsed = adapter.parse_webhook_payload(&payload).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].from, from);
        assert_eq!(parsed[0].subject.as_deref(), Some("Weekly summary"));
        assert_eq!(parsed[0].message_id.as_deref(), Some(message_id.as_str()));
        assert_eq!(parsed[0].in_reply_to.as_deref(), Some(reply_id.as_str()));
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({ "messages": "bad" }))
                .is_err()
        );
        assert_eq!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "from": from.clone(),
                    "text": "attachment",
                    "attachments": [{ "name": "invoice.pdf" }]
                }))
                .unwrap()
                .len(),
            0
        );
        let inbound = adapter.parse_inbound_messages(&payload).unwrap();
        assert_eq!(inbound.len(), 1);
        assert_eq!(inbound[0].sender_id, from);
        assert_eq!(inbound[0].channel_id, from);
        assert_eq!(inbound[0].text, "body text");
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let sender = test_address("sender-other");
        let message = InboundMessage::new(EMAIL_PLATFORM, sender.clone(), sender.clone(), "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized(&sender));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair(&sender, &code).unwrap();
        assert!(adapter.is_authorized(&sender));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair(&test_address("third"), &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_chunks_json_and_carries_subject_and_threading() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let target = test_address("recipient");
        let reply_id = test_message_id("prior");
        let text = "a".repeat(EMAIL_MAX_MESSAGE_CHARS + 1);

        adapter
            .send_email(&target, &text, Some("Summary"), Some(&reply_id))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("key"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v1/messages");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["from"], test_address("sender"));
            assert_eq!(call.body["to"], target);
            assert_eq!(call.body["subject"], "Summary");
            assert_eq!(call.body["in_reply_to"], reply_id);
        }
    }

    #[tokio::test]
    async fn send_rejects_headers_overflow_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let target = test_address("recipient");
        assert!(
            adapter
                .send_email(&target, "hello", Some("line\r\nbreak"), None)
                .await
                .is_err()
        );
        let paired = format!("{}{}", test_message_id("one"), test_message_id("two"));
        assert!(
            adapter
                .send_email(&target, "hello", None, Some(&paired))
                .await
                .is_err()
        );
        let overflow = "b".repeat(EMAIL_MAX_MESSAGE_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(
            adapter
                .send_email(&target, &overflow, None, None)
                .await
                .is_err()
        );

        let mut text_and_media = OutboundMessage::new(EMAIL_PLATFORM, &target, "summary text");
        text_and_media
            .media
            .push("https://example.org/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(EMAIL_PLATFORM, &target, "");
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
    async fn provider_errors_are_bounded_and_redacted() {
        let key = test_secret("key");
        let webhook = test_secret("webhook");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {key} and {webhook}, plus {{ \"api_key\": \"{key}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = EmailConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_address("sender"),
            key.clone(),
            webhook.clone(),
            true,
        )
        .unwrap();
        let adapter = EmailAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_email(&test_address("recipient"), "hello", None, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&key), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn endpoint_builder_preserves_a_proxy_path() {
        let url = build_send_url("https://gateway.example.org/proxy/").unwrap();
        assert_eq!(url.path(), "/proxy/v1/messages");
        assert_eq!(url.query(), None);
    }

    #[test]
    fn polled_from_identity_requires_trust_or_bridge_authentication() {
        let sender = test_address("allowed");
        let mailbox = test_address("sender");
        let config = EmailNativeConfig::new(vec![sender.clone()]).unwrap();
        let now = OffsetDateTime::now_utc();
        let base = now.unix_timestamp().saturating_mul(1_000);
        let unauthenticated = serde_json::json!({
            "from": sender,
            "to": mailbox,
            "text": "spoofable",
            "message_id": test_message_id("unauthenticated"),
            "timestamp": base.saturating_sub(2)
        });
        let verified = serde_json::json!({
            "from": test_address("allowed"),
            "to": test_address("sender"),
            "text": "verified",
            "message_id": test_message_id("verified"),
            "timestamp": base.saturating_sub(1),
            "authentication": {
                "dkim": { "result": "pass" },
                "dmarc": "PASS"
            }
        });
        let payload = serde_json::json!({
            "messages": [unauthenticated.clone(), verified]
        });

        let gated =
            parse_poll_payload(&payload, &config, &test_address("sender"), now, 0, false).unwrap();
        assert_eq!(gated.events.len(), 1);
        assert_eq!(gated.events[0].message.text, "verified");
        assert_eq!(gated.max_cursor, base.saturating_sub(1));

        let trusted = parse_poll_payload(
            &serde_json::json!({ "messages": [unauthenticated] }),
            &config,
            &test_address("sender"),
            now,
            0,
            true,
        )
        .unwrap();
        assert_eq!(trusted.events.len(), 1);
        assert_eq!(trusted.events[0].message.text, "spoofable");
    }

    #[test]
    fn skipped_valid_polled_mail_advances_a_capped_cursor() {
        let allowed = test_address("allowed");
        let mailbox = test_address("sender");
        let config = EmailNativeConfig::new(vec![allowed.clone()]).unwrap();
        let now = OffsetDateTime::now_utc();
        let now_millis = now.unix_timestamp().saturating_mul(1_000);
        let payload = serde_json::json!({
            "messages": [
                {
                    "from": allowed,
                    "to": mailbox,
                    "message_id": test_message_id("attachment"),
                    "attachments": [{ "name": "document.pdf" }],
                    "auth_verified": true,
                    "timestamp": now_millis.saturating_sub(2)
                },
                {
                    "from": test_address("denied"),
                    "to": test_address("sender"),
                    "text": "denied",
                    "message_id": test_message_id("denied"),
                    "auth_verified": true,
                    "timestamp": now_millis.saturating_sub(1)
                },
                {
                    "from": test_address("allowed"),
                    "to": format!(
                        "{},{}",
                        test_address("other"),
                        test_address("third")
                    ),
                    "text": "multiple recipients",
                    "message_id": test_message_id("multiple"),
                    "auth_verified": true,
                    "timestamp": now_millis.saturating_add(1)
                }
            ]
        });
        let parsed = parse_poll_payload(&payload, &config, &mailbox, now, 0, false).unwrap();
        assert_eq!(parsed.events.len(), 0);
        assert_eq!(parsed.max_cursor, now_millis);
    }

    fn native_config() -> EmailNativeConfig {
        EmailNativeConfig::new(vec![test_address("allowed")]).unwrap()
    }

    fn native_loop_at(address: SocketAddr) -> EmailNativeLoop {
        let config = EmailConfig::new_with_private_access(
            format!("http://{address}"),
            test_address("sender"),
            test_secret("key"),
            test_secret("webhook"),
            true,
        )
        .unwrap();
        let adapter = EmailAdapter::new(config, test_secret("pairing")).unwrap();
        EmailNativeLoop::new(adapter, native_config())
    }

    fn poll_mail(index: usize, timestamp: i64, to: &Value) -> Value {
        serde_json::json!({
            "from": test_address("allowed"),
            "to": to,
            "text": format!("body-{index}"),
            "message_id": test_message_id(&format!("poll-{index}")),
            "timestamp": timestamp,
            "auth_verified": true
        })
    }

    #[test]
    fn unauthenticated_future_mail_cannot_advance_the_cursor() {
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000)
            .unwrap()
            .replace_nanosecond(123_000_000)
            .unwrap();
        let now_millis = now.unix_timestamp().saturating_mul(1_000);
        let legitimate_timestamp = now_millis.saturating_sub(1_000);
        let legitimate = poll_mail(
            1,
            legitimate_timestamp,
            &Value::String(test_address("sender")),
        );
        let mut spoofed = poll_mail(
            2,
            now_millis.saturating_add(1),
            &Value::String(test_address("sender")),
        );
        spoofed["auth_verified"] = Value::Bool(false);
        let parsed = parse_poll_payload(
            &serde_json::json!({ "messages": [spoofed, legitimate] }),
            &native_config(),
            &test_address("sender"),
            now,
            0,
            false,
        )
        .unwrap();
        assert_eq!(parsed.events.len(), 1);
        assert_eq!(parsed.events[0].message.text, "body-1");
        assert_eq!(parsed.max_cursor, legitimate_timestamp);
    }

    #[test]
    fn same_timestamp_records_admit_new_ids_with_replay_suppression() {
        let now = OffsetDateTime::now_utc();
        let timestamp = now.unix_timestamp().saturating_mul(1_000);
        let parsed = parse_poll_payload(
            &serde_json::json!({
                "messages": [
                    poll_mail(1, timestamp, &Value::String(test_address("sender"))),
                    poll_mail(2, timestamp, &Value::String(test_address("sender")))
                ]
            }),
            &native_config(),
            &test_address("sender"),
            now,
            timestamp,
            false,
        )
        .unwrap();
        assert_eq!(parsed.events.len(), 2);
        assert_ne!(parsed.events[0].event_id, parsed.events[1].event_id);
        let native = EmailNativeLoop::new(default_adapter(), native_config());
        native.mark_seen(&parsed.events[0].event_id);
        assert!(native.seen_contains(&parsed.events[0].event_id));
        assert!(!native.seen_contains(&parsed.events[1].event_id));
    }

    #[test]
    fn recipient_lists_admit_the_configured_mailbox() {
        let now = OffsetDateTime::now_utc();
        let timestamp = now.unix_timestamp().saturating_mul(1_000);
        let comma_separated = format!("{}, {}", test_address("other"), test_address("sender"));
        let array = serde_json::json!([test_address("third"), test_address("sender")]);
        let parsed = parse_poll_payload(
            &serde_json::json!({
                "messages": [
                    poll_mail(1, timestamp, &Value::String(comma_separated)),
                    poll_mail(2, timestamp, &array)
                ]
            }),
            &native_config(),
            &test_address("sender"),
            now,
            0,
            false,
        )
        .unwrap();
        assert_eq!(parsed.events.len(), 2);
        assert_eq!(parsed.events[0].cursor, parsed.events[1].cursor);
    }

    #[tokio::test]
    async fn coarse_timestamp_burst_walks_bounded_offset_pages() {
        let timestamp = OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_sub(1)
            .saturating_mul(1_000);
        let records: Arc<Vec<Value>> = Arc::new(
            (0..51)
                .map(|index| poll_mail(index, timestamp, &Value::String(test_address("sender"))))
                .collect(),
        );
        let offsets = Arc::new(Mutex::new(Vec::new()));
        let peer_records = Arc::clone(&records);
        let peer_offsets = Arc::clone(&offsets);
        let app = Router::new().route(
            "/v1/messages",
            get(move |Query(query): Query<HashMap<String, String>>| {
                let records = Arc::clone(&peer_records);
                let offsets = Arc::clone(&peer_offsets);
                async move {
                    let offset = query
                        .get("offset")
                        .and_then(|raw| raw.parse::<usize>().ok())
                        .unwrap_or(0);
                    let limit = query
                        .get("limit")
                        .and_then(|raw| raw.parse::<usize>().ok())
                        .unwrap_or(EMAIL_POLL_PAGE_SIZE);
                    offsets.lock().unwrap().push(offset);
                    let messages: Vec<Value> =
                        records.iter().skip(offset).take(limit).cloned().collect();
                    Json(serde_json::json!({ "messages": messages }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let native = native_loop_at(address);
        let authorization = bearer_authorization(&test_secret("key")).unwrap();
        let batch = native
            .fetch_messages(
                &reqwest::Client::new(),
                &format!("http://{address}"),
                timestamp,
                &authorization,
            )
            .await
            .unwrap();
        assert_eq!(batch.events.len(), 51);
        assert_eq!(batch.max_cursor, timestamp);
        assert_eq!(*offsets.lock().unwrap(), [0, 50]);
    }

    #[tokio::test]
    async fn false_watch_notification_does_not_abort_the_batch() {
        let timestamp = OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_sub(1)
            .saturating_mul(1_000);
        let requests = Arc::new(AtomicUsize::new(0));
        let peer_requests = Arc::clone(&requests);
        let app = Router::new().route(
            "/v1/messages",
            get(move || {
                let requests = Arc::clone(&peer_requests);
                async move {
                    let response: Response = if requests.fetch_add(1, Ordering::SeqCst) == 0 {
                        Json(serde_json::json!({
                            "messages": [poll_mail(
                                1,
                                timestamp,
                                &Value::String(test_address("sender"))
                            )]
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
        let native = EmailNativeLoop::new(adapter, config);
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
    fn cold_start_watermark_preserves_an_explicit_replay_cursor() {
        let build = || {
            let config = EmailNativeConfig::new(vec![test_address("allowed")]).unwrap();
            EmailNativeLoop::new(default_adapter(), config)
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
}
