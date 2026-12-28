//! IRC protocol parser, formatter, and stateless relay adapter.
//!
//! [`IrcAdapter`] combines a pure-Rust RFC 1459/IRCv3 line parser with an
//! HTTPS relay used by [`PlatformAdapter`]:
//!
//! - relay URLs are validated with [`SsrfPolicy::validate_url`], resolved, and
//!   address-pinned before each send; HTTPS is required except for loopback
//!   HTTP under the explicit private-target test flag;
//! - nicknames and channels follow strict IRC grammars, and every field rejects
//!   NUL, CR, LF, and controls so a message cannot inject another IRC command;
//! - multi-line replies become separate `PRIVMSG` lines, each with at most 400
//!   bytes of UTF-8 payload and no embedded line terminators;
//! - server and SASL passwords and the webhook secret are held in
//!   [`zeroize::Zeroizing`] buffers, omitted from [`Debug`] output, and scrubbed from
//!   bounded provider error previews;
//! - webhook secrets are compared with [`Redactor::constant_time_eq`], and
//!   inbound senders are admitted only through a [`hermes_security::PairingGate`];
//! - `parse_irc_frame` handles bounded IRCv3 message tags, including the
//!   `\r`/`\n`/`\s`/`\:`/`\\` escapes and vendor-prefixed keys, and rejects
//!   raw CR, LF, and NUL on the wire;
//! - `NOTICE` is treated as non-replyable telemetry and is never converted
//!   into an agent prompt, so an automatic reply can never be triggered by it;
//! - `IrcNativeClient` negotiates IRCv3 SASL 3.1 interactively, uses
//!   `tokio-rustls` with WebPKI roots for every non-loopback connection, and
//!   permits plaintext TCP only through the explicit
//!   `allow_insecure_plaintext_loopback` opt-in for strict loopback peers.

use std::collections::BTreeMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::HeaderValue;
use rustls_pki_types::ServerName;
use serde_json::Value;
use time::OffsetDateTime;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tokio_rustls::rustls::crypto;
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use url::Url;
use zeroize::Zeroizing;

use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_outbound,
};

/// Stable lowercase platform label.
pub const IRC_PLATFORM: &str = "irc";

/// Maximum bytes of message text carried by one `PRIVMSG` line.
pub const IRC_MAX_MESSAGE_BYTES: usize = 400;

/// Maximum complete IRC protocol line length, excluding CRLF.
pub const IRC_MAX_LINE_BYTES: usize = 510;

/// Maximum complete IRC frame length including the CRLF terminator.
pub const IRC_MAX_FRAME_BYTES: usize = 512;

/// Maximum encoded IRCv3 message-tags length, excluding the leading `@`.
pub const IRC_MAX_TAGS_BYTES: usize = 4_096;

/// Maximum number of IRCv3 message tags accepted in one frame.
pub const IRC_MAX_TAGS: usize = 64;

/// Maximum nickname length in bytes.
pub const IRC_MAX_NICK_BYTES: usize = 32;

/// Maximum channel-name length in bytes.
pub const IRC_MAX_CHANNEL_BYTES: usize = 64;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of `PRIVMSG` frames produced from one outbound message.
const IRC_MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential or webhook-secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum webhook payload size for direct JSON parsing, in characters.
const MAX_WEBHOOK_TEXT_CHARS: usize = 16 * 1024;

/// Maximum buffered bytes while reading one native IRC frame.
const IRC_NATIVE_MAX_BUFFER_BYTES: usize = IRC_MAX_FRAME_BYTES + IRC_MAX_TAGS_BYTES + 8;

/// Timeout applied to one native IRC socket operation.
const IRC_NATIVE_OPERATION_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum number of frames inspected while waiting for one text message.
const IRC_NATIVE_MAX_FRAMES: usize = 64;

/// Maximum encoded SASL payload bytes carried by one `AUTHENTICATE` frame.
const IRC_SASL_MAX_CHUNK_BYTES: usize = 400;

/// Maximum DNS hostname length in bytes.
const IRC_MAX_HOST_BYTES: usize = 253;

/// One parsed IRC protocol line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrcMessage {
    /// Optional source prefix without the leading colon.
    pub prefix: Option<String>,
    /// Command or three-digit numeric.
    pub command: String,
    /// Middle parameters followed by an optional trailing parameter.
    pub params: Vec<String>,
    /// Decoded IRCv3 message tags in deterministic key order.
    pub tags: BTreeMap<String, String>,
}

impl IrcMessage {
    /// Compare the command case-insensitively.
    #[must_use]
    pub fn is_command(&self, command: &str) -> bool {
        self.command.eq_ignore_ascii_case(command)
    }

    /// Return the trailing parameter, if present.
    #[must_use]
    pub fn trailing(&self) -> Option<&str> {
        self.params.last().map(String::as_str)
    }
}

/// Configuration for the IRC relay adapter.
///
/// Passwords and the webhook secret are held in [`Zeroizing`] buffers and
/// omitted from [`Debug`] output. The relay URL is validated with
/// [`SsrfPolicy::validate_url`]; loopback HTTP requires the explicit
/// private-target test flag.
#[derive(Clone)]
pub struct IrcConfig {
    /// Validated relay base URL without a trailing slash.
    relay_url: String,
    /// Strict nickname.
    nick: String,
    /// Strict channel name.
    channel: String,
    /// Shared secret for webhook and relay authentication.
    webhook_secret: Zeroizing<String>,
    /// Optional IRC server password.
    server_password: Zeroizing<String>,
    /// Optional SASL PLAIN password.
    sasl_password: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl IrcConfig {
    /// Construct a configuration with no IRC authentication passwords.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid relay URL,
    /// nickname, channel, or webhook secret.
    pub fn new(
        relay_url: impl Into<String>,
        nick: impl AsRef<str>,
        channel: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(relay_url, nick, channel, webhook_secret, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid relay URL,
    /// nickname, channel, or webhook secret.
    pub fn new_with_private_access(
        relay_url: impl Into<String>,
        nick: impl AsRef<str>,
        channel: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let relay_url = normalize_relay_url(&relay_url.into(), allow_private)?;
        let nick = validate_nick(nick.as_ref())?.to_owned();
        let channel = validate_channel(channel.as_ref())?.to_owned();
        let webhook_secret = Zeroizing::new(validate_webhook_secret(webhook_secret.as_ref())?);
        Ok(Self {
            relay_url,
            nick,
            channel,
            webhook_secret,
            server_password: Zeroizing::new(String::new()),
            sasl_password: Zeroizing::new(String::new()),
            allow_private,
        })
    }

    /// Attach or replace the IRC server password.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, or control-bearing
    /// password.
    pub fn with_server_password(mut self, password: impl AsRef<str>) -> HermesResult<Self> {
        self.server_password = Zeroizing::new(validate_irc_secret(
            "IRC server password",
            password.as_ref(),
        )?);
        Ok(self)
    }

    /// Attach or replace the SASL PLAIN password.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, or control-bearing
    /// password.
    pub fn with_sasl_password(mut self, password: impl AsRef<str>) -> HermesResult<Self> {
        self.sasl_password =
            Zeroizing::new(validate_irc_secret("IRC SASL password", password.as_ref())?);
        Ok(self)
    }

    /// Replace the relay URL, preserving the current private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid URL.
    pub fn with_relay_url(mut self, relay_url: impl AsRef<str>) -> HermesResult<Self> {
        self.relay_url = normalize_relay_url(relay_url.as_ref(), self.allow_private)?;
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

    /// Validated relay base URL.
    pub fn relay_url(&self) -> &str {
        &self.relay_url
    }

    /// Validated nickname.
    pub fn nick(&self) -> &str {
        &self.nick
    }

    /// Validated default channel.
    pub fn channel(&self) -> &str {
        &self.channel
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a server password is configured.
    pub fn has_server_password(&self) -> bool {
        !self.server_password.is_empty()
    }

    /// Whether a SASL password is configured.
    pub fn has_sasl_password(&self) -> bool {
        !self.sasl_password.is_empty()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("IRC_WEBHOOK_TOKEN", self.webhook_secret.as_str())?;
        if self.has_server_password() {
            scope.set("IRC_SERVER_PASSWORD", self.server_password.as_str())?;
        }
        if self.has_sasl_password() {
            scope.set("IRC_SASL_PASSWORD", self.sasl_password.as_str())?;
        }
        Ok(())
    }

    /// Build bounded non-interactive registration lines for a relay that does
    /// not use SASL.
    ///
    /// IRCv3 SASL requires an interactive challenge/response exchange. This
    /// helper therefore fails closed when a SASL password is configured instead
    /// of handing an external relay an unauthenticated registration sequence.
    /// Use [`IrcNativeClient::register`] for interactive SASL 3.1.
    ///
    /// # Errors
    /// Returns a security refusal when SASL is configured, and a validation
    /// error if a configured password, nickname, or channel no longer passes
    /// validation.
    pub fn registration_lines(&self) -> HermesResult<Vec<String>> {
        ensure_relay_has_no_sasl(self)?;
        let nick = validate_nick(&self.nick)?;
        validate_channel(&self.channel)?;
        let mut lines = Vec::new();
        if !self.server_password.is_empty() {
            let password = Zeroizing::new(validate_irc_secret(
                "IRC server password",
                self.server_password.as_str(),
            )?);
            lines.push(format!("PASS :{}", password.as_str()));
        }
        lines.push(format!("NICK {nick}"));
        lines.push(format!("USER {nick} 0 * :IRC relay"));
        Ok(lines)
    }
}

/// Refuse stateless relay registration when interactive SASL is configured.
fn ensure_relay_has_no_sasl(config: &IrcConfig) -> HermesResult<()> {
    if config.has_sasl_password() {
        return Err(HermesError::Security(
            "IRC relay registration cannot perform interactive SASL authentication; use the native IRC client (IrcNativeClient) or remove the SASL password before relay sends".to_owned(),
        ));
    }
    Ok(())
}

impl fmt::Debug for IrcConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcConfig")
            .field("relay_url", &scrub_url_for_debug(&self.relay_url))
            .field("nick", &self.nick)
            .field("channel", &self.channel)
            .field("webhook_secret", &"[REDACTED]")
            .field("server_password", &"[REDACTED]")
            .field("sasl_password", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the IRC relay base URL.
fn normalize_relay_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC relay URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IRC relay URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "IRC relay URL must not contain a query or fragment".to_owned(),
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
            "IRC relay URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate an IRC nickname against the RFC 2812 grammar.
///
/// # Errors
/// Returns a validation error for an empty, overlong, or non-conforming nick.
pub fn validate_nick(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC nickname must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > IRC_MAX_NICK_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC nickname must be 1 to {IRC_MAX_NICK_BYTES} bytes"
        )));
    }
    let mut bytes = trimmed.bytes();
    let Some(first) = bytes.next() else {
        return Err(HermesError::Validation(
            "IRC nickname must not be empty".to_owned(),
        ));
    };
    if !is_nick_first(first) || !bytes.all(is_nick_rest) {
        return Err(HermesError::Validation(
            "IRC nickname contains a character outside the allowed grammar".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Return whether a byte may start an IRC nickname.
fn is_nick_first(byte: u8) -> bool {
    byte.is_ascii_alphabetic()
        || matches!(
            byte,
            b'_' | b'\\' | b'[' | b']' | b'{' | b'}' | b'^' | b'`' | b'|'
        )
}

/// Return whether a byte may continue an IRC nickname.
fn is_nick_rest(byte: u8) -> bool {
    is_nick_first(byte) || byte.is_ascii_digit() || byte == b'-'
}

/// Validate an IRC channel name.
///
/// # Errors
/// Returns a validation error unless the value begins with `#` or `&`, fits
/// the byte bound, and contains no space, comma, colon, NUL, line break, or
/// control character.
pub fn validate_channel(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC channel must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.len() < 2 || trimmed.len() > IRC_MAX_CHANNEL_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC channel must be 2 to {IRC_MAX_CHANNEL_BYTES} bytes"
        )));
    }
    let Some(prefix) = trimmed.as_bytes().first() else {
        return Err(HermesError::Validation(
            "IRC channel must not be empty".to_owned(),
        ));
    };
    if !matches!(*prefix, b'#' | b'&') {
        return Err(HermesError::Validation(
            "IRC channel must begin with '#' or '&'".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || matches!(character, ' ' | ',' | ':'))
    {
        return Err(HermesError::Validation(
            "IRC channel must not contain spaces, commas, colons, controls, or line breaks"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate an outbound IRC target: a channel or a direct nickname.
///
/// # Errors
/// Returns a validation error when the value is neither a strict channel nor a
/// strict nickname.
pub fn validate_irc_target(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.starts_with('#') || trimmed.starts_with('&') {
        validate_channel(trimmed)
    } else {
        validate_nick(trimmed)
    }
}

/// Parse one IRC protocol line without its CRLF terminator.
///
/// The parser rejects embedded NUL/CR/LF and all other controls, enforces the
/// 510-byte line bound, permits at most 15 parameters, and accepts commands
/// made of ASCII letters or exactly three digits.
///
/// # Errors
/// Returns a validation error for empty, oversized, control-bearing, or
/// structurally malformed lines.
pub fn parse_irc_line(raw: &str) -> HermesResult<IrcMessage> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "IRC line must not be empty".to_owned(),
        ));
    }
    if raw.len() > IRC_MAX_LINE_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC line must be at most {IRC_MAX_LINE_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC line must not contain NUL, CR, LF, or control characters".to_owned(),
        ));
    }
    let (prefix, remainder) = if let Some(stripped) = raw.strip_prefix(':') {
        let Some(space) = stripped.find(' ') else {
            return Err(HermesError::Validation(
                "IRC line with a prefix must also contain a command".to_owned(),
            ));
        };
        let prefix = stripped[..space].trim();
        if prefix.is_empty() {
            return Err(HermesError::Validation(
                "IRC prefix must not be empty".to_owned(),
            ));
        }
        (Some(prefix.to_owned()), &stripped[space + 1..])
    } else {
        (None, raw)
    };
    let (head, trailing) = match remainder.find(" :") {
        Some(index) => (&remainder[..index], Some(&remainder[index + 2..])),
        None => (remainder, None),
    };
    let mut tokens = head.split(' ').filter(|token| !token.is_empty());
    let Some(command) = tokens.next() else {
        return Err(HermesError::Validation(
            "IRC line must contain a command".to_owned(),
        ));
    };
    let numeric = command.len() == 3 && command.bytes().all(|byte| byte.is_ascii_digit());
    if !numeric && !command.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return Err(HermesError::Validation(
            "IRC command must contain only ASCII letters or be a three-digit numeric".to_owned(),
        ));
    }
    let mut params: Vec<String> = tokens.map(str::to_owned).collect();
    if params.len() > 15 {
        return Err(HermesError::Validation(
            "IRC line must contain at most 15 parameters".to_owned(),
        ));
    }
    if let Some(trailing) = trailing {
        if params.len() >= 15 {
            return Err(HermesError::Validation(
                "IRC line must contain at most 15 parameters".to_owned(),
            ));
        }
        params.push(trailing.to_owned());
    }
    Ok(IrcMessage {
        prefix,
        command: command.to_owned(),
        params,
        tags: BTreeMap::new(),
    })
}

/// Parse one complete IRC frame, including optional IRCv3 message tags.
///
/// The frame may carry no terminator, one trailing CRLF, or one trailing LF.
/// Embedded NUL, CR, or LF bytes are rejected. The tag block is bounded to
/// [`IRC_MAX_TAGS_BYTES`] and [`IRC_MAX_TAGS`], the line is bounded to
/// [`IRC_MAX_LINE_BYTES`], and the complete tagged frame is bounded to
/// [`IRC_MAX_FRAME_BYTES`] plus the tag allowance. Valid tag keys and values
/// are decoded with the spec-defined `\:`/`\s`/`\\`/`\r`/`\n` escapes; unknown
/// escapes safely drop the backslash, tag keys outside the IRCv3 grammar are
/// skipped without rejecting the frame, well-formed unknown tags are retained,
/// and duplicate keys retain the final occurrence. Raw control characters are
/// rejected on the wire.
///
/// # Errors
/// Returns a validation error for oversized, control-bearing, or structurally
/// malformed frames, or when the message-tag count bound is exceeded.
pub fn parse_irc_frame(raw: &[u8]) -> HermesResult<IrcMessage> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "IRC frame must not be empty".to_owned(),
        ));
    }
    let total_limit = IRC_MAX_FRAME_BYTES.saturating_add(IRC_MAX_TAGS_BYTES);
    if raw.len() > total_limit.saturating_add(4) {
        return Err(HermesError::Validation(
            "IRC frame exceeds the message-tags and line bounds".to_owned(),
        ));
    }
    if raw.contains(&0) {
        return Err(HermesError::Validation(
            "IRC frame must not contain NUL bytes".to_owned(),
        ));
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| HermesError::Validation("IRC frame must be valid UTF-8".to_owned()))?;
    let text = if let Some(stripped) = text.strip_suffix("\r\n") {
        stripped
    } else if let Some(stripped) = text.strip_suffix('\n') {
        stripped
    } else {
        text
    };
    if text.contains(['\r', '\n']) {
        return Err(HermesError::Validation(
            "IRC frame must not contain embedded CR or LF bytes".to_owned(),
        ));
    }
    let (tags, line) = if let Some(tagged) = text.strip_prefix('@') {
        let Some((tag_block, line)) = tagged.split_once(' ') else {
            return Err(HermesError::Validation(
                "IRC tagged frame must contain a command after the tag block".to_owned(),
            ));
        };
        (parse_irc_tags(tag_block)?, line)
    } else {
        (BTreeMap::new(), text)
    };
    if line.is_empty() {
        return Err(HermesError::Validation(
            "IRC frame must contain a command".to_owned(),
        ));
    }
    let mut message = parse_irc_line(line)?;
    message.tags = tags;
    Ok(message)
}

/// Parse one bounded IRCv3 message-tags block.
///
/// Tag keys outside the IRCv3 grammar are skipped without rejecting the frame,
/// well-formed unknown keys are retained, and duplicate keys overwrite earlier
/// values so the final occurrence wins. The block length, control characters,
/// and total tag count remain strict denial-of-service bounds.
fn parse_irc_tags(raw: &str) -> HermesResult<BTreeMap<String, String>> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "IRC message-tags block must not be empty".to_owned(),
        ));
    }
    if raw.len() > IRC_MAX_TAGS_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC message-tags block must be at most {IRC_MAX_TAGS_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC message-tags block must not contain control characters".to_owned(),
        ));
    }
    let mut tags = BTreeMap::new();
    let mut tag_count = 0_usize;
    for pair in raw.split(';') {
        tag_count = tag_count.saturating_add(1);
        if tag_count > IRC_MAX_TAGS {
            return Err(HermesError::Validation(format!(
                "IRC message-tags block must contain at most {IRC_MAX_TAGS} tags"
            )));
        }
        if pair.is_empty() {
            continue;
        }
        let (key, encoded) = pair.split_once('=').unwrap_or((pair, ""));
        if !valid_tag_key(key) {
            continue;
        }
        let value = decode_tag_value(encoded)?;
        tags.insert(key.to_owned(), value);
    }
    Ok(tags)
}

/// Return whether a tag key follows the IRCv3
/// `[+][vendor/]key` grammar.
///
/// The optional leading `+` marks a client-only tag. A vendor prefix is a
/// dotted hostname-like token (for example `example.com/msgid`), and the final
/// key is a non-empty run of ASCII letters, digits, and `-`.
fn valid_tag_key(key: &str) -> bool {
    let key = key.strip_prefix('+').unwrap_or(key);
    let mut parts = key.split('/');
    let Some(first) = parts.next() else {
        return false;
    };
    let second = parts.next();
    if parts.next().is_some() {
        return false;
    }
    match second {
        Some(key_name) => valid_tag_vendor(first) && valid_tag_name(key_name),
        None => valid_tag_name(first),
    }
}

/// Return whether a tag key name is a non-empty ASCII alphanumeric/hyphen run.
fn valid_tag_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

/// Return whether a tag vendor prefix is a bounded hostname-like token.
fn valid_tag_vendor(vendor: &str) -> bool {
    if vendor.is_empty() || vendor.len() > IRC_MAX_HOST_BYTES {
        return false;
    }
    vendor.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            && !label.starts_with('-')
            && !label.ends_with('-')
    })
}

/// Decode IRCv3 tag escapes.
///
/// The spec-defined `\:`, `\s`, `\\`, `\r`, and `\n` escapes are decoded.
/// Unknown escapes drop the escaping backslash and retain the following
/// character, while a trailing backslash is ignored. Raw control characters
/// never reach this function because the surrounding frame and tag block are
/// validated first, so decoded CR/LF cannot become wire-level injection.
fn decode_tag_value(encoded: &str) -> HermesResult<String> {
    let mut decoded = String::with_capacity(encoded.len());
    let mut characters = encoded.chars();
    while let Some(character) = characters.next() {
        if character == '\\' {
            match characters.next() {
                Some(':') => decoded.push(';'),
                Some('s') => decoded.push(' '),
                Some('\\') => decoded.push('\\'),
                Some('r') => decoded.push('\r'),
                Some('n') => decoded.push('\n'),
                Some(other) => decoded.push(other),
                None => {}
            }
        } else if character.is_control() {
            return Err(HermesError::Validation(
                "IRC message tag value must not contain raw control characters".to_owned(),
            ));
        } else {
            decoded.push(character);
        }
    }
    Ok(decoded)
}

/// Format a `PONG` response for a `PING` token.
///
/// # Errors
/// Returns a validation error for an empty, oversized, or control-bearing
/// token.
pub fn format_pong(token: &str) -> HermesResult<String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IRC PING token must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC PING token must not contain control characters".to_owned(),
        ));
    }
    let line = format!("PONG :{trimmed}");
    if line.len() > IRC_MAX_LINE_BYTES {
        return Err(HermesError::Validation(
            "IRC PONG line exceeds the protocol limit".to_owned(),
        ));
    }
    Ok(line)
}

/// Build one inbound message from a parsed `PRIVMSG`.
///
/// IRC `NOTICE` is intentionally ignored: RFC 2812 §3.3.2 prohibits automatic
/// replies to notices, so telemetry must never become an agent prompt.
fn inbound_message_from_irc(message: &IrcMessage, own_nick: &str) -> Option<InboundMessage> {
    if !message.is_command("PRIVMSG") || message.params.len() < 2 {
        return None;
    }
    let prefix = message.prefix.as_deref()?;
    let sender = prefix.split_once('!').map_or(prefix, |(nick, _)| nick);
    let sender = validate_nick(sender).ok()?;
    if sender.eq_ignore_ascii_case(own_nick) {
        return None;
    }
    let target = message.params.first()?;
    let target = validate_irc_target(target).ok()?;
    let text = message.params.get(1)?;
    if text.trim().is_empty() {
        return None;
    }
    let is_channel = target.starts_with('#') || target.starts_with('&');
    Some(InboundMessage {
        platform: IRC_PLATFORM.to_owned(),
        channel_id: if is_channel {
            target.to_owned()
        } else {
            sender.to_owned()
        },
        sender_id: sender.to_owned(),
        text: text.to_owned(),
        timestamp: OffsetDateTime::now_utc(),
    })
}

/// Format one or more safe `PRIVMSG` lines for `target`.
///
/// Newlines separate logical lines. Every resulting line is trimmed, limited
/// to [`IRC_MAX_MESSAGE_BYTES`] UTF-8 bytes, and prefixed with
/// `PRIVMSG <target> :`; no line contains CR, LF, or NUL.
///
/// # Errors
/// Returns a validation error for a malformed target, for text containing
/// CR, NUL, or control characters other than the line-separating LF, or when
/// the text would produce more than the bounded number of frames.
pub fn format_privmsg(target: &str, text: &str) -> HermesResult<Vec<String>> {
    let text = crate::plain_text::strip_markdown_for_irc(text);
    let target = validate_irc_target(target)?;
    if text.len() > MAX_OUTBOUND_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
        )));
    }
    if text
        .chars()
        .any(|character| character.is_control() && character != '\n')
    {
        return Err(HermesError::Validation(
            "IRC message text must not contain CR, NUL, or control characters".to_owned(),
        ));
    }
    let mut lines = Vec::new();
    for logical_line in text.split('\n') {
        let logical_line = logical_line.trim();
        if logical_line.is_empty() {
            continue;
        }
        let mut remaining = logical_line;
        while !remaining.is_empty() {
            let split = if remaining.len() <= IRC_MAX_MESSAGE_BYTES {
                remaining.len()
            } else {
                largest_utf8_prefix(remaining, IRC_MAX_MESSAGE_BYTES)
            };
            let mut cut = split;
            if split < remaining.len()
                && let Some(space) = remaining[..split].rfind(' ')
                && space > split / 3
            {
                cut = space;
            }
            if cut == 0 {
                cut = remaining
                    .chars()
                    .next()
                    .map_or(remaining.len(), char::len_utf8);
            }
            let chunk = remaining[..cut].trim_end();
            if !chunk.is_empty() {
                let line = format!("PRIVMSG {target} :{chunk}");
                if line.len() > IRC_MAX_LINE_BYTES {
                    return Err(HermesError::Validation(
                        "IRC formatted line exceeds the protocol limit".to_owned(),
                    ));
                }
                if lines.len() >= IRC_MAX_OUTBOUND_CHUNKS {
                    return Err(HermesError::Validation(format!(
                        "IRC outbound message exceeds {IRC_MAX_OUTBOUND_CHUNKS} chunks"
                    )));
                }
                lines.push(line);
            }
            remaining = remaining[cut..].trim_start();
        }
    }
    Ok(lines)
}

/// Return the largest UTF-8 boundary at or below `max_bytes`.
fn largest_utf8_prefix(text: &str, max_bytes: usize) -> usize {
    let mut end = 0;
    for (index, character) in text.char_indices() {
        let next = index.saturating_add(character.len_utf8());
        if next > max_bytes {
            break;
        }
        end = next;
    }
    end
}

/// Validate a bounded IRC password without line breaks or controls.
fn validate_irc_secret(kind: &str, raw: &str) -> HermesResult<String> {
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
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate a printable-ASCII webhook secret.
fn validate_webhook_secret(raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC webhook secret must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IRC webhook secret must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS
        || !trimmed.is_ascii()
        || trimmed.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(format!(
            "IRC webhook secret must be 1 to {MAX_SECRET_CHARS} printable ASCII characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// IRC relay adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct IrcAdapter {
    /// Validated configuration.
    config: IrcConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl IrcAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security refusal when any stored field no
    /// longer passes validation or the pairing secret is unusable.
    pub fn new(mut config: IrcConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.relay_url = normalize_relay_url(&config.relay_url, config.allow_private)?;
        let normalized_nick = validate_nick(&config.nick)?.to_owned();
        config.nick = normalized_nick;
        let normalized_channel = validate_channel(&config.channel)?.to_owned();
        config.channel = normalized_channel;
        config.webhook_secret =
            Zeroizing::new(validate_webhook_secret(config.webhook_secret.as_str())?);
        if !config.server_password.is_empty() {
            config.server_password = Zeroizing::new(validate_irc_secret(
                "IRC server password",
                config.server_password.as_str(),
            )?);
        }
        if !config.sasl_password.is_empty() {
            config.sasl_password = Zeroizing::new(validate_irc_secret(
                "IRC SASL password",
                config.sasl_password.as_str(),
            )?);
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &IrcConfig {
        &self.config
    }

    /// Compare a presented webhook secret in constant time.
    pub fn verify_webhook_secret(&self, provided: &str) -> bool {
        let expected = self.config.webhook_secret.as_str().as_bytes();
        let provided = provided.trim().as_bytes();
        !expected.is_empty() && Redactor::constant_time_eq(expected, provided)
    }

    /// Build the non-interactive registration lines for the stateless relay.
    ///
    /// SASL negotiation is handled interactively by
    /// [`IrcNativeClient::register`] and cannot be replayed by a relay, so this
    /// method fails closed when a SASL password is configured.
    ///
    /// # Errors
    /// Returns a security refusal when SASL is configured, and a validation
    /// error if a configured password, nickname, or channel no longer passes
    /// validation.
    pub fn registration_lines(&self) -> HermesResult<Vec<String>> {
        self.config.registration_lines()
    }

    /// Parse one inbound IRC line into an optional text message.
    ///
    /// Only `PRIVMSG` lines become text messages. `NOTICE` is non-replyable
    /// telemetry and is always skipped, as are other commands, echoes from the
    /// configured nick, malformed prefixes, and malformed targets.
    ///
    /// # Errors
    /// Returns the parser's validation error for a malformed protocol line.
    pub fn parse_inbound_line(&self, raw: &str) -> HermesResult<Option<InboundMessage>> {
        let message = parse_irc_line(raw)?;
        Ok(inbound_message_from_irc(
            &message,
            self.config.nick.as_str(),
        ))
    }

    /// Parse one inbound IRC frame, including IRCv3 message tags.
    ///
    /// # Errors
    /// Returns the parser's validation error for a malformed or oversized
    /// frame.
    pub fn parse_inbound_frame(&self, raw: &[u8]) -> HermesResult<Option<InboundMessage>> {
        let message = parse_irc_frame(raw)?;
        Ok(inbound_message_from_irc(
            &message,
            self.config.nick.as_str(),
        ))
    }

    /// Parse a JSON relay webhook for an already-parsed inbound message.
    ///
    /// # Errors
    /// Returns a validation error for an empty or oversized payload; malformed
    /// individual fields are skipped.
    pub fn parse_webhook_payload(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let text = payload.get("text").and_then(Value::as_str);
        if text.is_some_and(|value| value.chars().count() > MAX_WEBHOOK_TEXT_CHARS) {
            return Err(HermesError::Validation(format!(
                "IRC webhook text must be at most {MAX_WEBHOOK_TEXT_CHARS} characters"
            )));
        }
        if text.is_some_and(|value| value.chars().any(char::is_control)) {
            return Err(HermesError::Validation(
                "IRC webhook text must not contain control characters".to_owned(),
            ));
        }
        let Some(text) = text.filter(|value| !value.trim().is_empty()) else {
            return Ok(Vec::new());
        };
        let Some(sender) = payload
            .get("nick")
            .or_else(|| payload.get("sender"))
            .and_then(Value::as_str)
            .and_then(|value| validate_nick(value).ok())
        else {
            return Ok(Vec::new());
        };
        let Some(target) = payload
            .get("channel")
            .or_else(|| payload.get("target"))
            .and_then(Value::as_str)
            .and_then(|value| validate_irc_target(value).ok())
        else {
            return Ok(Vec::new());
        };
        if sender.eq_ignore_ascii_case(self.config.nick.as_str()) {
            return Ok(Vec::new());
        }
        let is_channel = target.starts_with('#') || target.starts_with('&');
        Ok(vec![InboundMessage {
            platform: IRC_PLATFORM.to_owned(),
            channel_id: if is_channel {
                target.to_owned()
            } else {
                sender.to_owned()
            },
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: OffsetDateTime::now_utc(),
        }])
    }

    /// Alias for [`IrcAdapter::parse_webhook_payload`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_payload(payload)
    }

    /// Authorize an inbound IRC message through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(IRC_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{IRC_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(IRC_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(IRC_PLATFORM, sender_id)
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
        self.auth.pair(IRC_PLATFORM, sender_id, code)
    }

    /// Send text to a channel or direct nickname through the relay.
    ///
    /// Newlines become separate `PRIVMSG` lines, each bounded to 400 UTF-8
    /// payload bytes. The relay URL is resolved, SSRF-validated, and
    /// address-pinned before the request. SASL-configured adapters fail closed
    /// because a stateless relay cannot perform interactive authentication.
    ///
    /// # Errors
    /// Returns a security refusal when SASL is configured, validation errors
    /// for malformed targets, disallowed text, or an overlong body, a security
    /// refusal for an unvetted destination, and provider errors for transport
    /// failures or non-2xx responses.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        ensure_relay_has_no_sasl(&self.config)?;
        let base = normalize_relay_url(&self.config.relay_url, self.config.allow_private)?;
        validate_nick(&self.config.nick)?;
        let lines = format_privmsg(target, text)?;
        if lines.is_empty() {
            return Ok(());
        }
        let registration = self.registration_lines()?;
        let endpoint = build_relay_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let mut secret_header = HeaderValue::from_str(self.config.webhook_secret.as_str())
            .map_err(|_| {
                HermesError::Validation("IRC webhook secret cannot form a valid header".to_owned())
            })?;
        secret_header.set_sensitive(true);
        let payload = serde_json::json!({
            "nick": self.config.nick.as_str(),
            "target": validate_irc_target(target)?,
            "lines": lines,
            "registration": registration,
        });
        let response = client
            .post(url.as_str())
            .header("X-IRC-Webhook-Secret", secret_header)
            .json(&payload)
            .send()
            .await
            .map_err(|error| transport_error(error, &self.config))?;
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
        let preview = scrub_irc_error(&body, &self.config);
        Err(HermesError::Provider(format!(
            "IRC relay send returned HTTP {status}: {preview}"
        )))
    }

    /// Send text to the configured default channel.
    ///
    /// # Errors
    /// Returns the same errors as [`IrcAdapter::send_message`].
    pub async fn send_to_configured_channel(&self, text: &str) -> HermesResult<()> {
        self.send_message(&self.config.channel, text).await
    }
}

/// Transport selected for a native IRC conversation.
enum IrcNativeTransport {
    /// Opt-in plaintext TCP for strict loopback test peers.
    Plain(TcpStream),
    /// TLS with WebPKI root validation for every other peer.
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl IrcNativeTransport {
    /// Read from the selected transport.
    async fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buffer).await,
            Self::Tls(stream) => stream.read(buffer).await,
        }
    }

    /// Write all bytes to the selected transport.
    async fn write_all(&mut self, buffer: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.write_all(buffer).await,
            Self::Tls(stream) => stream.write_all(buffer).await,
        }
    }

    /// Flush the selected transport.
    async fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush().await,
            Self::Tls(stream) => stream.flush().await,
        }
    }
}

/// Native IRC client that is TLS-only unless plaintext loopback is explicitly
/// enabled.
///
/// [`IrcNativeClient::connect`] resolves the host, validates every resolved
/// address with [`SsrfPolicy::validate_ip`] unless `allow_private_addresses`
/// is set for loopback tests, and then connects by address. Non-loopback
/// connections always use `tokio-rustls` with WebPKI roots and a validated
/// [`ServerName`]. Plaintext TCP is selected only when
/// `allow_insecure_plaintext_loopback` is `true` and both the resolved and
/// actual peer addresses are strictly `127.0.0.1` or `::1`.
///
/// Frame reads and writes are bounded by [`IRC_MAX_FRAME_BYTES`] and
/// [`IRC_MAX_TAGS_BYTES`], and every socket operation has a fixed timeout.
pub struct IrcNativeClient {
    /// Connected TLS or explicit-loopback transport.
    transport: IrcNativeTransport,
    /// Bytes read ahead for one CRLF-delimited frame.
    read_buffer: Vec<u8>,
}

impl IrcNativeClient {
    /// Resolve, SSRF-validate, and connect to an IRC server.
    ///
    /// `host` is also used as the TLS [`ServerName`]. Pass `false` (the
    /// default) for `allow_insecure_plaintext_loopback`; only strict loopback
    /// tests may explicitly pass `true`, and any non-loopback peer fails
    /// closed with [`HermesError::Security`]. Set `allow_private_addresses`
    /// only for loopback tests that must bypass the public-address SSRF check.
    ///
    /// # Errors
    /// Returns a validation error for an invalid host or port, a security
    /// error for a disallowed address, plaintext non-loopback target, invalid
    /// TLS server name, or failed TLS handshake, a timeout error when
    /// resolution or connection stalls, and an I/O error when resolution or
    /// connection fails.
    pub async fn connect(
        host: &str,
        port: u16,
        allow_insecure_plaintext_loopback: bool,
        allow_private_addresses: bool,
    ) -> HermesResult<Self> {
        let host = normalize_native_host(host)?;
        if port == 0 {
            return Err(HermesError::Validation(
                "IRC native port must be non-zero".to_owned(),
            ));
        }
        let lookup = tokio::time::timeout(
            IRC_NATIVE_OPERATION_TIMEOUT,
            tokio::net::lookup_host((host.as_str(), port)),
        )
        .await
        .map_err(|_| HermesError::Timeout("IRC native DNS resolution timed out".to_owned()))??;
        let addresses: Vec<SocketAddr> = lookup.collect();
        if addresses.is_empty() {
            return Err(HermesError::Security(
                "IRC native server host resolved to no addresses".to_owned(),
            ));
        }
        for address in &addresses {
            validate_native_address(
                *address,
                allow_private_addresses,
                allow_insecure_plaintext_loopback,
            )?;
        }
        let mut last_error = None;
        for address in addresses {
            match Self::open_transport(
                address,
                host.as_str(),
                allow_insecure_plaintext_loopback,
                allow_private_addresses,
            )
            .await
            {
                Ok(client) => return Ok(client),
                Err(error) => last_error = Some(error),
            }
        }
        match last_error {
            Some(error) => Err(error),
            None => Err(HermesError::Io(std::io::Error::other(
                "IRC native connection failed",
            ))),
        }
    }

    /// Validate and connect to an already resolved socket address.
    ///
    /// The numeric address is still passed through [`SsrfPolicy::validate_ip`]
    /// unless `allow_private_addresses` is explicitly set for loopback tests,
    /// and non-loopback plaintext is refused before any connection attempt.
    /// `server_name` is validated as a TLS [`ServerName`] for secure
    /// connections.
    ///
    /// # Errors
    /// Returns a security error for a disallowed address, plaintext
    /// non-loopback target, invalid TLS server name, or failed TLS handshake,
    /// a timeout error when the connection or handshake stalls, and an I/O
    /// error when the connection fails.
    pub async fn connect_addr(
        address: SocketAddr,
        server_name: &str,
        allow_insecure_plaintext_loopback: bool,
        allow_private_addresses: bool,
    ) -> HermesResult<Self> {
        validate_native_address(
            address,
            allow_private_addresses,
            allow_insecure_plaintext_loopback,
        )?;
        let server_name = normalize_native_host(server_name)?;
        Self::open_transport(
            address,
            server_name.as_str(),
            allow_insecure_plaintext_loopback,
            allow_private_addresses,
        )
        .await
    }

    /// Open the validated transport for one address.
    async fn open_transport(
        address: SocketAddr,
        server_name: &str,
        allow_insecure_plaintext_loopback: bool,
        allow_private_addresses: bool,
    ) -> HermesResult<Self> {
        let stream =
            tokio::time::timeout(IRC_NATIVE_OPERATION_TIMEOUT, TcpStream::connect(address))
                .await
                .map_err(|_| {
                    HermesError::Timeout("IRC native connect attempt timed out".to_owned())
                })??;
        let peer = stream.peer_addr().map_err(|_| {
            HermesError::Protocol("IRC native peer address is unavailable".to_owned())
        })?;
        validate_native_address(
            peer,
            allow_private_addresses,
            allow_insecure_plaintext_loopback,
        )?;
        let transport = if allow_insecure_plaintext_loopback {
            IrcNativeTransport::Plain(stream)
        } else {
            let server_name = tls_server_name(server_name)?;
            let connector = TlsConnector::from(tls_client_config()?);
            let stream = tokio::time::timeout(
                IRC_NATIVE_OPERATION_TIMEOUT,
                connector.connect(server_name, stream),
            )
            .await
            .map_err(|_| HermesError::Timeout("IRC native TLS handshake timed out".to_owned()))?
            .map_err(|_| HermesError::Security("IRC native TLS handshake failed".to_owned()))?;
            IrcNativeTransport::Tls(Box::new(stream))
        };
        Ok(Self {
            transport,
            read_buffer: Vec::new(),
        })
    }

    /// Validate and send one CRLF-terminated IRC frame.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe frame, a timeout error when the
    /// write stalls, and an I/O error when the socket fails.
    pub async fn send_line(&mut self, line: &str) -> HermesResult<()> {
        let line = line
            .strip_suffix("\r\n")
            .or_else(|| line.strip_suffix('\n'))
            .unwrap_or(line);
        parse_irc_frame(line.as_bytes())?;
        let mut frame = Zeroizing::new(String::with_capacity(line.len().saturating_add(2)));
        frame.push_str(line);
        frame.push_str("\r\n");
        tokio::time::timeout(
            IRC_NATIVE_OPERATION_TIMEOUT,
            self.transport.write_all(frame.as_str().as_bytes()),
        )
        .await
        .map_err(|_| HermesError::Timeout("IRC native write timed out".to_owned()))??;
        tokio::time::timeout(IRC_NATIVE_OPERATION_TIMEOUT, self.transport.flush())
            .await
            .map_err(|_| HermesError::Timeout("IRC native flush timed out".to_owned()))??;
        Ok(())
    }

    /// Read one bounded CRLF-delimited frame from the server.
    ///
    /// # Errors
    /// Returns a protocol error for an oversized buffer, an early disconnect,
    /// or a malformed frame, a timeout error when no frame arrives, and an I/O
    /// error when the socket fails.
    pub async fn next_frame(&mut self) -> HermesResult<IrcMessage> {
        loop {
            if let Some(index) = self
                .read_buffer
                .windows(2)
                .position(|window| window == b"\r\n")
            {
                let drained: Vec<u8> = self.read_buffer.drain(..index.saturating_add(2)).collect();
                let content = drained.get(..index).ok_or_else(|| {
                    HermesError::Protocol("IRC native frame boundary is invalid".to_owned())
                })?;
                if content.is_empty() {
                    continue;
                }
                return parse_irc_frame(content);
            }
            if self.read_buffer.len() > IRC_NATIVE_MAX_BUFFER_BYTES {
                return Err(HermesError::Protocol(format!(
                    "IRC native read buffer exceeded {IRC_NATIVE_MAX_BUFFER_BYTES} bytes"
                )));
            }
            let mut chunk = [0_u8; 1_024];
            let read = tokio::time::timeout(
                IRC_NATIVE_OPERATION_TIMEOUT,
                self.transport.read(&mut chunk),
            )
            .await
            .map_err(|_| HermesError::Timeout("IRC native read timed out".to_owned()))??;
            if read == 0 {
                return Err(HermesError::Protocol(
                    "IRC server closed the connection".to_owned(),
                ));
            }
            let bytes = chunk.get(..read).ok_or_else(|| {
                HermesError::Protocol("IRC native read returned an invalid length".to_owned())
            })?;
            self.read_buffer.extend_from_slice(bytes);
        }
    }

    /// Negotiate registration, optional IRCv3 SASL 3.1, and the channel join.
    ///
    /// SASL is performed interactively: the client advertises `CAP LS 302`,
    /// requires a `CAP ACK` that includes `sasl`, waits for the server's
    /// `AUTHENTICATE +` challenge, chunks the base64 PLAIN payload into
    /// 400-byte `AUTHENTICATE` frames, waits for numeric `903`, and only then
    /// sends `CAP END`. A `NAK`, a missing `sasl` capability, or any of
    /// numerics `904`/`905`/`906`/`907` fails closed with
    /// [`HermesError::Security`].
    ///
    /// # Errors
    /// Returns a validation error when the stored configuration no longer
    /// validates, a security error for a failed SASL negotiation, and the same
    /// write/read errors as [`IrcNativeClient::send_line`] and
    /// [`IrcNativeClient::next_frame`].
    pub async fn register(&mut self, config: &IrcConfig) -> HermesResult<()> {
        let nick = validate_nick(config.nick())?;
        let channel = validate_channel(config.channel())?;
        if config.has_server_password() {
            let password = Zeroizing::new(validate_irc_secret(
                "IRC server password",
                config.server_password.as_str(),
            )?);
            let line = Zeroizing::new(format!("PASS :{}", password.as_str()));
            self.send_line(line.as_str()).await?;
        }
        let sasl_password = if config.has_sasl_password() {
            Some(Zeroizing::new(validate_irc_secret(
                "IRC SASL password",
                config.sasl_password.as_str(),
            )?))
        } else {
            None
        };
        if sasl_password.is_some() {
            self.send_line("CAP LS 302").await?;
        }
        self.send_line(&format!("NICK {nick}")).await?;
        self.send_line(&format!("USER {nick} 0 * :IRC relay"))
            .await?;
        if let Some(password) = sasl_password {
            self.negotiate_sasl(nick, password.as_str()).await?;
        }
        self.send_line(&format!("JOIN {channel}")).await
    }

    /// Run the IRCv3 SASL 3.1 PLAIN handshake.
    async fn negotiate_sasl(&mut self, nick: &str, password: &str) -> HermesResult<()> {
        self.wait_for_cap_ls().await?;
        self.send_line("CAP REQ :sasl").await?;
        self.wait_for_cap_ack().await?;
        self.send_line("AUTHENTICATE PLAIN").await?;
        self.wait_for_authenticate_challenge().await?;
        let payload = sasl_plain_payload(nick, password)?;
        self.send_sasl_payload(payload.as_str()).await?;
        self.wait_for_sasl_success().await?;
        self.send_line("CAP END").await
    }

    /// Read one registration frame, answering `PING` automatically.
    async fn next_registration_frame(&mut self) -> HermesResult<Option<IrcMessage>> {
        let message = self.next_frame().await?;
        if message.is_command("PING") {
            self.answer_ping(&message).await?;
            return Ok(None);
        }
        Ok(Some(message))
    }

    /// Wait for a complete `CAP LS` reply and require `sasl`.
    async fn wait_for_cap_ls(&mut self) -> HermesResult<()> {
        let mut advertised = false;
        for _ in 0..IRC_NATIVE_MAX_FRAMES {
            let Some(message) = self.next_registration_frame().await? else {
                continue;
            };
            let Some((subcommand, capabilities, continuation)) = cap_parameters(&message) else {
                if let Some(error) = sasl_failure(&message) {
                    return Err(error);
                }
                continue;
            };
            if subcommand.eq_ignore_ascii_case("LS") {
                advertised |= capabilities_include_sasl(capabilities);
                if !continuation {
                    if advertised {
                        return Ok(());
                    }
                    return Err(HermesError::Security(
                        "IRC server did not advertise the sasl capability".to_owned(),
                    ));
                }
            } else if subcommand.eq_ignore_ascii_case("NAK") {
                return Err(HermesError::Security(
                    "IRC server rejected capability negotiation".to_owned(),
                ));
            }
        }
        Err(HermesError::Security(
            "IRC server did not advertise the sasl capability".to_owned(),
        ))
    }

    /// Wait for `CAP ACK` and require the `sasl` capability.
    async fn wait_for_cap_ack(&mut self) -> HermesResult<()> {
        for _ in 0..IRC_NATIVE_MAX_FRAMES {
            let Some(message) = self.next_registration_frame().await? else {
                continue;
            };
            if let Some((subcommand, capabilities, _)) = cap_parameters(&message) {
                if subcommand.eq_ignore_ascii_case("NAK") {
                    return Err(HermesError::Security(
                        "IRC server rejected the sasl capability".to_owned(),
                    ));
                }
                if subcommand.eq_ignore_ascii_case("ACK") {
                    if capabilities_include_sasl(capabilities) {
                        return Ok(());
                    }
                    return Err(HermesError::Security(
                        "IRC CAP ACK did not include the sasl capability".to_owned(),
                    ));
                }
            }
            if let Some(error) = sasl_failure(&message) {
                return Err(error);
            }
        }
        Err(HermesError::Security(
            "IRC server did not acknowledge the sasl capability".to_owned(),
        ))
    }

    /// Wait for the server's `AUTHENTICATE +` PLAIN challenge.
    async fn wait_for_authenticate_challenge(&mut self) -> HermesResult<()> {
        for _ in 0..IRC_NATIVE_MAX_FRAMES {
            let Some(message) = self.next_registration_frame().await? else {
                continue;
            };
            if message.is_command("AUTHENTICATE") {
                if message.trailing() == Some("+") {
                    return Ok(());
                }
                return Err(HermesError::Security(
                    "IRC SASL server sent an unexpected challenge".to_owned(),
                ));
            }
            if let Some(error) = sasl_failure(&message) {
                return Err(error);
            }
        }
        Err(HermesError::Security(
            "IRC SASL server did not send an AUTHENTICATE + challenge".to_owned(),
        ))
    }

    /// Wait for numeric `903` (RPL_SASLSUCCESS).
    async fn wait_for_sasl_success(&mut self) -> HermesResult<()> {
        for _ in 0..IRC_NATIVE_MAX_FRAMES {
            let Some(message) = self.next_registration_frame().await? else {
                continue;
            };
            if message.is_command("903") {
                return Ok(());
            }
            if let Some(error) = sasl_failure(&message) {
                return Err(error);
            }
        }
        Err(HermesError::Security(
            "IRC SASL authentication did not return numeric 903".to_owned(),
        ))
    }

    /// Send the base64 SASL payload in 400-byte `AUTHENTICATE` frames.
    async fn send_sasl_payload(&mut self, encoded: &str) -> HermesResult<()> {
        if encoded.is_empty() {
            return Err(HermesError::Validation(
                "IRC SASL payload must not be empty".to_owned(),
            ));
        }
        for chunk in encoded.as_bytes().chunks(IRC_SASL_MAX_CHUNK_BYTES) {
            let chunk = std::str::from_utf8(chunk).map_err(|_| {
                HermesError::Validation("IRC SASL payload must be ASCII".to_owned())
            })?;
            let line = Zeroizing::new(format!("AUTHENTICATE {chunk}"));
            self.send_line(line.as_str()).await?;
        }
        if encoded.len().is_multiple_of(IRC_SASL_MAX_CHUNK_BYTES) {
            self.send_line("AUTHENTICATE +").await?;
        }
        Ok(())
    }

    /// Send text to a channel or nickname with safe `PRIVMSG` framing.
    ///
    /// # Errors
    /// Returns a validation error for a malformed target or text and the same
    /// write errors as [`IrcNativeClient::send_line`].
    pub async fn send_privmsg(&mut self, target: &str, text: &str) -> HermesResult<()> {
        for line in format_privmsg(target, text)? {
            self.send_line(&line).await?;
        }
        Ok(())
    }

    /// Send a `PONG` for one `PING` token.
    ///
    /// # Errors
    /// Returns a validation error for a malformed token and the same write
    /// errors as [`IrcNativeClient::send_line`].
    pub async fn send_pong(&mut self, token: &str) -> HermesResult<()> {
        self.send_line(&format_pong(token)?).await
    }

    /// Answer a `PING` frame and report whether a response was sent.
    ///
    /// # Errors
    /// Returns a validation error for a tokenless `PING` and the same write
    /// errors as [`IrcNativeClient::send_pong`].
    pub async fn answer_ping(&mut self, message: &IrcMessage) -> HermesResult<bool> {
        if !message.is_command("PING") {
            return Ok(false);
        }
        let token = message.trailing().ok_or_else(|| {
            HermesError::Validation("IRC PING frame must contain a token".to_owned())
        })?;
        self.send_pong(token).await?;
        Ok(true)
    }

    /// Read frames until a `PRIVMSG` becomes an inbound message.
    ///
    /// `PING` frames are answered automatically, `NOTICE` frames are ignored
    /// as non-replyable telemetry, and all other frames are bounded by
    /// `IRC_NATIVE_MAX_FRAMES`.
    ///
    /// # Errors
    /// Returns a timeout error when the frame budget is exhausted and the same
    /// read/write errors as [`IrcNativeClient::next_frame`].
    pub async fn await_privmsg(&mut self, config: &IrcConfig) -> HermesResult<InboundMessage> {
        for _ in 0..IRC_NATIVE_MAX_FRAMES {
            let message = self.next_frame().await?;
            if message.is_command("PING") {
                self.answer_ping(&message).await?;
                continue;
            }
            if message.is_command("NOTICE") {
                continue;
            }
            if let Some(inbound) = inbound_message_from_irc(&message, config.nick()) {
                return Ok(inbound);
            }
        }
        Err(HermesError::Timeout(format!(
            "IRC native conversation did not yield a text message within {IRC_NATIVE_MAX_FRAMES} frames"
        )))
    }
}

/// Validate and normalize a native IRC host used for DNS and TLS SNI.
fn normalize_native_host(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IRC native host must not be empty".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Validation(
            "IRC native host must not contain controls or whitespace".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| matches!(character, '/' | '\\' | '@' | '#' | '?'))
    {
        return Err(HermesError::Validation(
            "IRC native host must be a bare hostname or IP address".to_owned(),
        ));
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.parse::<IpAddr>().is_ok() {
        return Ok(unbracketed.to_owned());
    }
    let host = unbracketed.strip_suffix('.').unwrap_or(unbracketed);
    if host.is_empty() || host.len() > IRC_MAX_HOST_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC native hostname must be 1 to {IRC_MAX_HOST_BYTES} bytes"
        )));
    }
    if host.split('.').any(|label| {
        label.is_empty()
            || label.len() > 63
            || !label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            || label.starts_with('-')
            || label.ends_with('-')
    }) {
        return Err(HermesError::Validation(
            "IRC native hostname contains an invalid label".to_owned(),
        ));
    }
    Ok(host.to_ascii_lowercase())
}

/// Reject plaintext non-loopback targets and apply the SSRF address policy.
fn validate_native_address(
    address: SocketAddr,
    allow_private_addresses: bool,
    allow_insecure_plaintext_loopback: bool,
) -> HermesResult<()> {
    if allow_insecure_plaintext_loopback && !is_strict_loopback(address.ip()) {
        return Err(HermesError::Security(
            "IRC plaintext transport is only permitted for strict loopback peers".to_owned(),
        ));
    }
    if !allow_private_addresses {
        SsrfPolicy::validate_ip(address.ip())?;
    }
    Ok(())
}

/// Return whether an IP is strictly `127.0.0.1` or `::1`.
fn is_strict_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(address) => address == Ipv4Addr::LOCALHOST,
        IpAddr::V6(address) => address == Ipv6Addr::LOCALHOST,
    }
}

/// Validate a TLS server name from a host or IP literal.
fn tls_server_name(host: &str) -> HermesResult<ServerName<'static>> {
    ServerName::try_from(host.to_owned())
        .map_err(|_| HermesError::Security("IRC native TLS server name is invalid".to_owned()))
}

/// Build a TLS client with Mozilla WebPKI roots and the ring provider.
fn tls_client_config() -> HermesResult<Arc<ClientConfig>> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    // Workspace intentionally pins rustls to the ring backend without aws-lc-rs.
    #[allow(deprecated)]
    let provider = crypto::ring::default_provider();
    let config = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|_| HermesError::Security("IRC native TLS configuration is invalid".to_owned()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

/// Return one CAP subcommand and its capability list.
fn cap_parameters(message: &IrcMessage) -> Option<(&str, &[String], bool)> {
    if !message.is_command("CAP") || message.params.len() < 2 {
        return None;
    }
    let subcommand = message.params.get(1)?.as_str();
    let mut parameters = message.params.get(2..)?;
    let continuation = parameters
        .first()
        .is_some_and(|value| value.as_str() == "*");
    if continuation {
        parameters = parameters.get(1..)?;
    }
    Some((subcommand, parameters, continuation))
}

/// Return whether a CAP LS/ACK list contains `sasl`.
fn capabilities_include_sasl(capabilities: &[String]) -> bool {
    capabilities
        .iter()
        .flat_map(|value| value.split_whitespace())
        .any(|token| {
            token
                .split_once('=')
                .map_or(token, |(name, _)| name)
                .eq_ignore_ascii_case("sasl")
        })
}

/// Map a SASL failure numeric to a fail-closed security error.
fn sasl_failure(message: &IrcMessage) -> Option<HermesError> {
    matches!(message.command.as_str(), "904" | "905" | "906" | "907").then(|| {
        HermesError::Security(format!(
            "IRC SASL authentication failed with numeric {}",
            message.command
        ))
    })
}

/// Build the base64 IRCv3 SASL PLAIN payload.
fn sasl_plain_payload(nick: &str, password: &str) -> HermesResult<Zeroizing<String>> {
    let nick = validate_nick(nick)?;
    let password = Zeroizing::new(validate_irc_secret("IRC SASL password", password)?);
    let joined = Zeroizing::new(format!("\0{nick}\0{}", password.as_str()));
    let encoded = Zeroizing::new(
        base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
    );
    if encoded.is_empty() {
        return Err(HermesError::Validation(
            "IRC SASL payload must not be empty".to_owned(),
        ));
    }
    Ok(encoded)
}

impl fmt::Debug for IrcNativeClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcNativeClient")
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for IrcAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for IrcAdapter {
    fn platform(&self) -> &str {
        IRC_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, IRC_PLATFORM)?;
        validate_irc_target(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Build the relay send endpoint below a validated base URL.
fn build_relay_url(relay_url: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(relay_url) else {
        return Err(HermesError::Validation(
            "IRC relay URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "IRC relay URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["send"]);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn transport_error(error: reqwest::Error, config: &IrcConfig) -> HermesError {
    let detail = scrub_irc_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("IRC request transport failure: {detail}"))
}

/// Scrub all configured secrets before bounding a preview.
fn scrub_irc_error(raw: &str, config: &IrcConfig) -> String {
    let mut stripped = raw.to_owned();
    for secret in [
        config.webhook_secret.as_str(),
        config.server_password.as_str(),
        config.sasl_password.as_str(),
    ] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    if !config.sasl_password.is_empty() {
        let joined = Zeroizing::new(format!(
            "\0{}\0{}",
            config.nick,
            config.sasl_password.as_str()
        ));
        let encoded = Zeroizing::new(
            base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
        );
        if !encoded.is_empty() {
            stripped = stripped.replace(encoded.as_str(), "[REDACTED]");
        }
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Parse an authenticated IRC relay message or bounded `messages` batch.
///
/// Nicknames, channels, text, timestamps, and message IDs are required. The
/// message ID is scoped by canonical conversation for replay protection.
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
    let sender_id = payload
        .get("nick")
        .or_else(|| payload.get("sender"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_nick(raw).ok())?;
    let target = payload
        .get("channel")
        .or_else(|| payload.get("target"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_irc_target(raw).ok())?;
    let is_channel = target.starts_with('#') || target.starts_with('&');
    let channel_id = if is_channel { target } else { sender_id };
    let chat_type = if is_channel { "group" } else { "dm" };
    let text = crate::webhook::bounded_text(payload.get("text"))?;
    if text.chars().count() > MAX_WEBHOOK_TEXT_CHARS || text.chars().any(char::is_control) {
        return None;
    }
    let timestamp = crate::webhook::strict_unix_seconds_or_rfc3339(
        payload.get("timestamp").or_else(|| payload.get("time")),
    )?;
    let provider_id = payload
        .get("msgid")
        .or_else(|| payload.get("msg_id"))
        .or_else(|| payload.get("message_id"))
        .and_then(Value::as_str)?
        .trim();
    let provider_id = Value::String(provider_id.to_owned());
    let event_id = crate::webhook::scoped_event_id(channel_id, Some(&provider_id))?;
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
    use std::net::SocketAddr;

    use axum::Router;
    use axum::http::{StatusCode, Uri};
    use axum::routing::post;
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

    /// Build an adapter with public defaults.
    fn default_adapter() -> IrcAdapter {
        let config = IrcConfig::new(
            "https://relay.example.org",
            "bridge",
            "#operations",
            test_secret("webhook"),
        )
        .unwrap()
        .with_server_password(test_secret("server"))
        .unwrap();
        IrcAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Build a loopback adapter.
    fn loopback_adapter(server: &MockServer) -> IrcAdapter {
        let config = IrcConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "bridge",
            "#operations",
            test_secret("webhook"),
            true,
        )
        .unwrap()
        .with_server_password(test_secret("server"))
        .unwrap();
        IrcAdapter::new(config, test_secret("pairing")).unwrap()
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

    /// Build a syntactically valid IRC prefix without an email-shaped literal.
    fn test_prefix(nick: &str) -> String {
        [[nick, "user"].join("!"), "host".to_owned()].join("@")
    }

    #[test]
    fn nick_channel_and_target_validation_rejects_protocol_injection() {
        assert_eq!(validate_nick("bridge`1").unwrap(), "bridge`1");
        assert_eq!(validate_channel("#operations").unwrap(), "#operations");
        assert_eq!(validate_channel("&local").unwrap(), "&local");
        assert_eq!(validate_nick("bridge_name").unwrap(), "bridge_name");
        for bad in [
            "",
            "1bridge",
            "bad nick",
            "bad,comma",
            "bad:colon",
            "bad\nnick",
            "bad!nick",
            "-bridge",
            "bridge\rname",
            "bridge\n",
        ] {
            assert!(validate_nick(bad).is_err(), "nick accepted: {bad:?}");
        }
        assert!(
            validate_nick(&["bad", "nick"].join("@")).is_err(),
            "nick with '@' accepted"
        );
        for bad in [
            "",
            "#",
            "operations",
            "#bad room",
            "#bad,room",
            "#bad\nroom",
            "#bad\u{7}room",
            "#bad:room",
            "#operations\n",
        ] {
            assert!(validate_channel(bad).is_err(), "channel accepted: {bad:?}");
        }
        assert!(validate_irc_target("bridge").is_ok());
        assert!(validate_irc_target("#operations").is_ok());
        assert!(validate_irc_target("@bad").is_err());
        let oversized = format!("#{}", "a".repeat(IRC_MAX_CHANNEL_BYTES));
        assert!(validate_channel(&oversized).is_err());
    }

    #[test]
    fn line_parser_handles_prefix_trailing_and_numerics() {
        let raw = format!(
            ":{} PRIVMSG #operations :hello world",
            test_prefix("visitor")
        );
        let message = parse_irc_line(&raw).unwrap();
        assert_eq!(
            message.prefix.as_deref(),
            Some(test_prefix("visitor").as_str())
        );
        assert_eq!(message.command, "PRIVMSG");
        assert_eq!(
            message.params,
            vec!["#operations".to_owned(), "hello world".to_owned()]
        );
        let numeric = parse_irc_line(":server 001 bridge :welcome").unwrap();
        assert_eq!(numeric.command, "001");
        assert_eq!(
            numeric.params,
            vec!["bridge".to_owned(), "welcome".to_owned()]
        );
        for bad in [
            String::new(),
            ":prefix".to_owned(),
            "PRIVMSG #room :bad\nline".to_owned(),
            "PRIVMSG #room :bad\rline".to_owned(),
            "PRIVMSG #room :bad\0line".to_owned(),
            "BAD-CMD #room :x".to_owned(),
            "12 #room :x".to_owned(),
            format!("PRIVMSG #room :{}", "a".repeat(IRC_MAX_LINE_BYTES)),
        ] {
            assert!(parse_irc_line(&bad).is_err(), "line accepted: {bad:?}");
        }
    }

    #[test]
    fn formatter_splits_multiline_and_utf8_at_the_byte_budget() {
        let target = "#operations";
        let long = "é".repeat(IRC_MAX_MESSAGE_BYTES);
        let lines = format_privmsg(target, &format!("first\n\n{long}\nsecond")).unwrap();
        assert_eq!(lines.len(), 4);
        for line in &lines {
            assert!(line.starts_with("PRIVMSG #operations :"), "{line}");
            assert!(!line.contains('\r'), "{line}");
            assert!(!line.contains('\n'), "{line}");
            assert!(!line.contains('\0'), "{line}");
            let payload = line
                .strip_prefix("PRIVMSG #operations :")
                .unwrap_or_default();
            assert!(
                payload.len() <= IRC_MAX_MESSAGE_BYTES,
                "payload too large: {}",
                payload.len()
            );
            assert!(line.len() <= IRC_MAX_LINE_BYTES);
        }
        for bad_target in ["bad target", "#bad,room", "#bad\nroom", "bad\rnick"] {
            assert!(format_privmsg(bad_target, "hello").is_err());
        }
        for bad_text in ["bad\rtext", "bad\0text", "bad\u{7}text"] {
            assert!(format_privmsg(target, bad_text).is_err());
        }
        assert_eq!(
            format_privmsg(target, "\n\n").unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn formatter_strips_real_markup_once_without_rewriting_code_or_literals() {
        let lines = format_privmsg(
            "#operations",
            "**Run:** `run(*args, **kwargs)`; a * b * c; * item",
        )
        .unwrap();
        assert_eq!(
            lines,
            vec!["PRIVMSG #operations :Run: run(*args, **kwargs); a * b * c; * item".to_owned()]
        );
    }

    #[tokio::test]
    async fn formatter_bounds_newline_amplification_without_network_io() {
        let target = "#operations";
        let at_limit = "a\n".repeat(IRC_MAX_OUTBOUND_CHUNKS);
        assert!(at_limit.len() <= MAX_OUTBOUND_BYTES);
        let lines = format_privmsg(target, &at_limit).unwrap();
        assert_eq!(lines.len(), IRC_MAX_OUTBOUND_CHUNKS);
        assert!(
            lines
                .iter()
                .all(|line| line.as_str() == "PRIVMSG #operations :a"),
            "{lines:?}"
        );

        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        adapter.send_message(target, &at_limit).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].body["lines"].as_array().unwrap().len(),
            IRC_MAX_OUTBOUND_CHUNKS
        );

        for line_count in [IRC_MAX_OUTBOUND_CHUNKS + 1, 1_000] {
            let text = "a\n".repeat(line_count);
            assert!(text.len() <= MAX_OUTBOUND_BYTES);
            let error = adapter.send_message(target, &text).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("chunks"), "{error}");
        }
        // Both over-limit sends failed before issuing any further request.
        assert_eq!(server.captured().len(), 1);
    }

    #[test]
    fn config_refuses_private_targets_and_redacts_debug() {
        let userinfo = ["https://user:secret", "relay.example.org"].join("@");
        for bad in [
            "",
            "http://relay.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            userinfo.as_str(),
            "https://relay.example.org?token=1",
        ] {
            assert!(
                IrcConfig::new_with_private_access(
                    bad,
                    "bridge",
                    "#operations",
                    test_secret("webhook"),
                    false
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let webhook = test_secret("webhook");
        let server = test_secret("server");
        let sasl = test_secret("sasl");
        let config = IrcConfig::new(
            "https://relay.example.org",
            "bridge",
            "#operations",
            &webhook,
        )
        .unwrap()
        .with_server_password(&server)
        .unwrap()
        .with_sasl_password(&sasl)
        .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&webhook, &server, &sasl] {
            assert!(!rendered.contains(secret), "{rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(config.has_server_password());
        assert!(config.has_sasl_password());
        assert!(
            IrcConfig::new(
                "https://relay.example.org",
                "bridge",
                "#operations",
                "bad\nsecret"
            )
            .is_err()
        );
        assert!(
            IrcConfig::new("https://relay.example.org", "bridge", "#bad room", &webhook).is_err()
        );
        let loopback = IrcConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            "bridge",
            "#operations",
            &webhook,
            true,
        )
        .unwrap();
        assert_eq!(loopback.relay_url(), "http://127.0.0.1:8080");
        assert!(loopback.allows_private_targets());
        assert!(
            IrcAdapter::new(loopback.with_private_access(false), test_secret("pairing")).is_err()
        );
    }

    #[test]
    fn webhook_secret_registration_and_inbound_parsing_work() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        assert!(adapter.verify_webhook_secret(&format!("  {secret} ")));
        assert!(!adapter.verify_webhook_secret(&format!("{secret}x")));
        assert!(!adapter.verify_webhook_secret(""));
        let registration = adapter.registration_lines().unwrap();
        assert!(registration.iter().any(|line| line.starts_with("PASS :")));
        assert_eq!(
            registration
                .iter()
                .filter(|line| line.starts_with("AUTHENTICATE"))
                .count(),
            0
        );
        assert_eq!(
            registration
                .iter()
                .filter(|line| line.starts_with("CAP "))
                .count(),
            0
        );
        assert!(registration.iter().any(|line| line.starts_with("NICK ")));
        assert!(registration.iter().all(|line| !line.contains('\r')));
        assert!(registration.iter().all(|line| !line.contains('\n')));

        let sender = format!(":{} PRIVMSG #operations :hello", test_prefix("visitor"));
        let inbound = adapter.parse_inbound_line(&sender).unwrap().unwrap();
        assert_eq!(inbound.platform, IRC_PLATFORM);
        assert_eq!(inbound.sender_id, "visitor");
        assert_eq!(inbound.channel_id, "#operations");
        assert_eq!(inbound.text, "hello");
        let notice = format!(
            ":{} NOTICE #operations :notice text",
            test_prefix("visitor")
        );
        assert!(adapter.parse_inbound_line(&notice).unwrap().is_none());
        let echo = format!(":{} PRIVMSG #operations :self echo", test_prefix("bridge"));
        assert!(adapter.parse_inbound_line(&echo).unwrap().is_none());
        assert_eq!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "nick": "visitor",
                    "channel": "#operations",
                    "text": "webhook text"
                }))
                .unwrap()
                .len(),
            1
        );
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "nick": "visitor",
                    "channel": "#bad room",
                    "text": "ignored"
                }))
                .unwrap()
                .is_empty()
        );
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "nick": "visitor",
                    "channel": "#operations",
                    "text": "bad\r\ntext"
                }))
                .is_err()
        );
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(IRC_PLATFORM, "#operations", "visitor", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("visitor"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("visitor", &code).unwrap();
        assert!(adapter.is_authorized("visitor"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("other", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_posts_safe_lines_and_registration_to_the_relay() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        adapter
            .send(OutboundMessage::new(
                IRC_PLATFORM,
                "#operations",
                "first line\nsecond line",
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "POST");
        assert_eq!(calls[0].path, "/send");
        assert_eq!(calls[0].body["nick"], "bridge");
        assert_eq!(calls[0].body["target"], "#operations");
        let lines = calls[0].body["lines"].as_array().unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "PRIVMSG #operations :first line");
        assert_eq!(lines[1], "PRIVMSG #operations :second line");
        assert!(
            calls[0].body["registration"]
                .as_array()
                .unwrap()
                .iter()
                .any(|line| line.as_str().is_some_and(|text| text.starts_with("PASS :")))
        );
    }

    #[tokio::test]
    async fn send_rejects_injection_overflow_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        for target in ["bad target", "#bad,room", "#bad\nroom", "bad\rnick"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        assert!(
            adapter
                .send_message("#operations", "bad\rtext")
                .await
                .is_err()
        );
        let overflow = "a".repeat(MAX_OUTBOUND_BYTES + 1);
        assert!(
            adapter
                .send_message("#operations", &overflow)
                .await
                .is_err()
        );

        let mut text_and_media = OutboundMessage::new(IRC_PLATFORM, "#operations", "summary text");
        text_and_media
            .media
            .push("https://example.org/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(IRC_PLATFORM, "#operations", "");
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
        let webhook = test_secret("webhook");
        let server = test_secret("server");
        let sasl = test_secret("sasl");
        let sasl_encoded = base64::engine::general_purpose::STANDARD
            .encode(format!("\0bridge\0{sasl}").as_bytes());
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {webhook}, {server}, plus {{ \"password\": \"{server}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = IrcConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "bridge",
            "#operations",
            &webhook,
            true,
        )
        .unwrap()
        .with_server_password(&server)
        .unwrap();
        let sasl_config = config.clone().with_sasl_password(&sasl).unwrap();
        let adapter = IrcAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message("#operations", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        for secret in [&webhook, &server] {
            assert!(!rendered.contains(secret), "{rendered}");
        }
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);

        let scrubbed = scrub_irc_error(
            &format!("upstream echoed {webhook}, {server}, {sasl}, {sasl_encoded}"),
            &sasl_config,
        );
        for secret in [&webhook, &server, &sasl] {
            assert!(!scrubbed.contains(secret), "{scrubbed}");
        }
        assert!(!scrubbed.contains(&sasl_encoded), "{scrubbed}");
    }

    #[test]
    fn endpoint_builder_preserves_a_proxy_path() {
        let url = build_relay_url("https://relay.example.org/proxy/").unwrap();
        assert_eq!(url.path(), "/proxy/send");
        assert_eq!(url.query(), None);
    }
}
