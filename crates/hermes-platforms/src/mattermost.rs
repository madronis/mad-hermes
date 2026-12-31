//! Self-hosted Mattermost REST API v4 outbound adapter.
//!
//! [`MattermostAdapter`] publishes plain-text posts (and optional thread
//! replies) to a Mattermost server through the REST API v4:
//!
//! - the server base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS-only, no userinfo, query, or fragment; loopback `http` requires
//!   the test-only `allow_private` flag) and re-validated on every adapter
//!   construction and send, so flipping private access back off fails
//!   closed;
//! - the bot token is required, held in a [`zeroize::Zeroizing`] buffer, validated
//!   upfront as header-safe `Bearer` material, and never appears in `Debug`
//!   output or error messages;
//! - channel ids and optional thread-reply `root_id`s are strictly validated
//!   against the Mattermost identifier grammar (ASCII lowercase letters and
//!   digits, at most `MATTERMOST_MAX_CHANNEL_ID_BYTES` bytes), so an id can
//!   never smuggle path traversal, extra path segments, percent-encoding, or
//!   header-breaking characters into the request;
//! - long bodies are chunked at 4096 characters (at most 32 chunks), the
//!   destination is resolved and address-pinned once per batch, and every
//!   chunk is POST as JSON to `api/v4/posts` with a sensitive `Bearer`
//!   authorization header; non-2xx responses surface as static provider
//!   errors that never echo the token, the server URL, or the upstream body.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use crate::adapter::{
    InboundMessage, OutboundMessage, PlatformAdapter, record_timestamp_within_future_skew,
};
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
pub const MATTERMOST_PLATFORM: &str = "mattermost";

/// Maximum Mattermost identifier length in bytes.
///
/// Standard Mattermost channel and post ids are 26-character lowercase
/// z-base-32 strings; capping identifiers at 64 ASCII lowercase alphanumeric
/// bytes admits the standard ids plus test and custom ids while rejecting
/// path traversal, separators, uppercase, and whitespace.
pub const MATTERMOST_MAX_CHANNEL_ID_BYTES: usize = 64;

/// Maximum UTF-8 characters per outbound Mattermost message chunk.
pub const MATTERMOST_MAX_MESSAGE_CHARS: usize = 4_096;

/// Maximum server base-path length in bytes.
pub const MATTERMOST_MAX_BASE_PATH_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum bot-token length, in characters.
const MAX_TOKEN_CHARS: usize = 1024;

/// Validate a Mattermost identifier segment shared by channel and root ids.
///
/// Identifiers must be non-empty, at most [`MATTERMOST_MAX_CHANNEL_ID_BYTES`]
/// bytes, and consist solely of ASCII lowercase letters and digits, so they
/// are always safe to embed in a JSON body or URL segment.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed
/// identifiers; the rejected value is never echoed.
fn validate_id_segment<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if raw.len() > MATTERMOST_MAX_CHANNEL_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {MATTERMOST_MAX_CHANNEL_ID_BYTES} bytes"
        )));
    }
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII lowercase letters and digits"
        )));
    }
    Ok(raw)
}

/// Validate a Mattermost channel id.
///
/// Channel ids are the only caller-supplied addressing values and are
/// strictly validated even though they travel in the JSON body, never the URL
/// path: non-empty, at most [`MATTERMOST_MAX_CHANNEL_ID_BYTES`] bytes of
/// ASCII lowercase letters and digits, rejecting whitespace, control
/// characters, separators, traversal, percent-encoding, uppercase, and
/// non-ASCII.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed
/// channel ids; the rejected value is never echoed.
pub fn validate_mattermost_channel_id(raw: &str) -> HermesResult<&str> {
    validate_id_segment("mattermost channel id", raw)
}

/// Validate an optional Mattermost thread-reply `root_id`.
///
/// Root ids share the channel-id grammar (non-empty, at most
/// [`MATTERMOST_MAX_CHANNEL_ID_BYTES`] bytes of ASCII lowercase letters and
/// digits), so a reply target can never smuggle traversal or header-breaking
/// characters into the request.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed root
/// ids; the rejected value is never echoed.
pub fn validate_mattermost_root_id(raw: &str) -> HermesResult<&str> {
    validate_id_segment("mattermost root id", raw)
}

/// Configuration for the Mattermost adapter.
///
/// The bot token is required and held in a [`Zeroizing`] buffer, the
/// `Debug` implementation redacts it and scrubs the server URL, and the
/// server URL is validated with [`SsrfPolicy::validate_url`]; loopback
/// targets require the test-only `allow_private` flag.
#[derive(Clone)]
pub struct MattermostConfig {
    /// Validated server base URL without a trailing slash.
    server_url: String,
    /// Mattermost bot token.
    bot_token: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl MattermostConfig {
    /// Construct a configuration that refuses private destinations.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid server URL or
    /// bot token.
    pub fn new(server_url: impl AsRef<str>, bot_token: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(server_url, bot_token, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; the
    /// bot token is still required and validated upfront.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid server URL or
    /// bot token.
    pub fn new_with_private_access(
        server_url: impl AsRef<str>,
        bot_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let server_url = normalize_server_url(server_url.as_ref(), allow_private)?;
        let bot_token = Zeroizing::new(validate_bot_token(bot_token.as_ref())?.to_owned());
        Ok(Self {
            server_url,
            bot_token,
            allow_private,
        })
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Toggling back to `false` fails closed: the stored server URL is
    /// re-validated against the new policy before the change is kept.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the stored server URL
    /// is not allowed under the new private-access policy.
    pub fn with_private_access(mut self, allow_private: bool) -> HermesResult<Self> {
        self.allow_private = allow_private;
        self.server_url = normalize_server_url(&self.server_url, allow_private)?;
        Ok(self)
    }

    /// Validated server base URL.
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Whether a bot token is configured.
    pub fn has_bot_token(&self) -> bool {
        !self.bot_token.is_empty()
    }
}

impl fmt::Debug for MattermostConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MattermostConfig")
            .field("server_url", &scrub_url_for_debug(&self.server_url))
            .field("bot_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Mattermost server base URL.
///
/// # Errors
/// Returns a validation or security refusal for empty, non-HTTPS,
/// credential-bearing, query/fragment-carrying, control-character-bearing,
/// oversized-path, or private server URLs.
fn normalize_server_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "mattermost server URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "mattermost server URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "mattermost server URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    if url.scheme() != "https" && !(allow_private && loopback && url.scheme() == "http") {
        return Err(HermesError::Validation(
            "mattermost server URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    if url.path().len() > MATTERMOST_MAX_BASE_PATH_BYTES {
        return Err(HermesError::Validation(format!(
            "mattermost server base path must be at most {MATTERMOST_MAX_BASE_PATH_BYTES} bytes"
        )));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a required, bounded, header-safe Mattermost bot token in place.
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
fn validate_bot_token(raw: &str) -> HermesResult<&str> {
    validate_identity_field("mattermost bot token", raw, MAX_TOKEN_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(
            "mattermost bot token must contain only valid HTTP header characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Mattermost REST API v4 adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct MattermostAdapter {
    /// Validated configuration.
    config: MattermostConfig,
}

impl MattermostAdapter {
    /// Construct an adapter, re-validating the stored server URL and bot
    /// token against the current private-access policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the server URL or bot
    /// token no longer passes validation.
    pub fn new(mut config: MattermostConfig) -> HermesResult<Self> {
        config.server_url = normalize_server_url(config.server_url.as_str(), config.allow_private)?;
        config.bot_token =
            Zeroizing::new(validate_bot_token(config.bot_token.as_str())?.to_owned());
        Ok(Self { config })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &MattermostConfig {
        &self.config
    }

    /// Build the `api/v4/posts` endpoint URL below a validated server base
    /// URL.
    ///
    /// # Errors
    /// Returns a static validation error when the server URL cannot be
    /// parsed or cannot serve as a URL base.
    fn build_posts_url(server_url: &str) -> HermesResult<Url> {
        let Ok(mut url) = Url::parse(server_url) else {
            return Err(HermesError::Validation(
                "mattermost server URL is invalid".to_owned(),
            ));
        };
        let Ok(mut segments) = url.path_segments_mut() else {
            return Err(HermesError::Validation(
                "mattermost server URL cannot be a base".to_owned(),
            ));
        };
        segments.pop_if_empty().extend(["api", "v4", "posts"]);
        drop(segments);
        Ok(url)
    }

    /// Publish a plain-text post (or thread reply) to `channel_id`.
    ///
    /// Long bodies are split into chunks of at most
    /// [`MATTERMOST_MAX_MESSAGE_CHARS`] characters (at most 32 chunks) and
    /// every chunk is POST as JSON to `api/v4/posts`; when `root_id` is
    /// supplied, every chunk replies in that thread. The destination is
    /// resolved, SSRF-validated, and address-pinned once per batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed channel/root ids or oversized
    /// text, a security refusal for unvetted destinations, and provider
    /// errors for transport failures or non-2xx responses.
    pub async fn send_post(
        &self,
        channel_id: &str,
        message: &str,
        root_id: Option<&str>,
    ) -> HermesResult<()> {
        let channel_id = validate_mattermost_channel_id(channel_id)?;
        let root_id = root_id.map(validate_mattermost_root_id).transpose()?;
        // Fail closed before any network I/O when the stored URL no longer
        // passes the (possibly flipped-back) private-access policy.
        let base = normalize_server_url(&self.config.server_url, self.config.allow_private)?;
        let token = validate_bot_token(self.config.bot_token.as_str())?;
        // The byte bound is checked before the whitespace no-op so an
        // oversized whitespace-only body fails closed with a validation
        // error instead of silently being dropped (matching the matrix
        // adapter).
        if message.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "mattermost outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if message.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(message, MATTERMOST_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "mattermost outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let (resolved, addrs) = resolve_and_validate(&base, self.config.allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let url = Self::build_posts_url(&base)?;
        let bearer = Zeroizing::new(format!("Bearer {token}"));
        let mut auth_header = HeaderValue::from_str(bearer.as_str()).map_err(|_| {
            HermesError::Validation("mattermost bot token is not valid header text".to_owned())
        })?;
        auth_header.set_sensitive(true);
        for chunk in &chunks {
            let payload = match root_id {
                Some(root_id) => serde_json::json!({
                    "channel_id": channel_id,
                    "message": chunk,
                    "root_id": root_id,
                }),
                None => serde_json::json!({
                    "channel_id": channel_id,
                    "message": chunk,
                }),
            };
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, auth_header.clone())
                .json(&payload)
                .send()
                .await
                .map_err(|error| transport_error(error, token))?;
            let status = response.status();
            if !status.is_success() {
                // Static status-only message: never echo the upstream body
                // (which may contain secrets) or the raw server URL.
                return Err(HermesError::Provider(format!(
                    "mattermost publish returned HTTP {status}"
                )));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for MattermostAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MattermostAdapter")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for MattermostAdapter {
    fn platform(&self) -> &str {
        MATTERMOST_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, MATTERMOST_PLATFORM)?;
        self.send_post(&msg.channel_id, &msg.text, None).await
    }
}

/// Constant-time verification of a Mattermost outgoing-webhook token.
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

/// Parse a Mattermost outgoing-webhook payload into one inbound message.
///
/// Requires non-empty, bounded `user_id`, `channel_id`, `post_id`, and `text`
/// fields; missing, oversized, or control-character-bearing fields fail closed
/// and yield `None`. `channel_type` markers `D` map to a direct chat and
/// `O`/`P`/`G` map to a shared channel; the provider `timestamp` is read as
/// Unix milliseconds.
#[must_use]
pub fn parse_outgoing_webhook(payload: &Value) -> Option<crate::webhook::InboundWebhook> {
    let sender_id = crate::webhook::sender_value(payload.get("user_id"))?;
    let channel_id = crate::webhook::sender_value(payload.get("channel_id"))?;
    let event_id = crate::webhook::bounded_event_id_value(payload.get("post_id"))?;
    let text = crate::webhook::bounded_text(payload.get("text"))?.to_owned();
    let raw_chat_type = match payload.get("channel_type").and_then(Value::as_str) {
        Some("D") => Some("dm"),
        Some("O" | "P" | "G") => Some("group"),
        _ => payload.get("chat_type").and_then(Value::as_str),
    };
    Some(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id),
        channel_id: Some(channel_id),
        chat_type: crate::webhook::session_chat_type(raw_chat_type),
        reported_chat_type: crate::webhook::reported_chat_type(raw_chat_type),
        event_id: Some(event_id),
        text,
        timestamp: crate::webhook::unix_millis_timestamp(payload.get("timestamp")),
    })
}

/// Map a reqwest transport failure to a bounded, secret-free provider error.
///
/// The URL is stripped from the error and the bot token (plus generic secret
/// patterns) is redacted by [`scrub_error_preview`] before the detail is
/// embedded, bounding the message to the shared error preview budget.
fn transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("mattermost publish transport failure: {detail}"))
}

/// Maximum raw bytes read from one Mattermost poll response.
pub const MATTERMOST_MAX_INBOUND_BODY_BYTES: usize = 512 * 1024;

/// Maximum number of posts accepted from one Mattermost poll response.
pub const MATTERMOST_MAX_INBOUND_POSTS: usize = 64;

/// Initial Mattermost page size for one bounded newest-first poll.
const MATTERMOST_QUERY_PAGE_SIZE: usize = 8;

/// Maximum number of additional older pages fetched per poll pass while
/// closing one cursor gap.
///
/// Exhausting the allowance only pauses the backfill: the public cursor stays
/// pinned and older pages resume from the same anchor on a later poll pass, so
/// a hostile or broken server that keeps returning full pages can neither
/// force unbounded work in one pass nor make the cursor skip the gap.
const MATTERMOST_MAX_BACKFILL_PAGES: usize = 8;

/// Maximum number of channels polled by one native Mattermost loop.
pub const MATTERMOST_MAX_POLL_CHANNELS: usize = 64;

/// Maximum number of sender ids accepted in the native inbound allowlist.
pub const MATTERMOST_MAX_ALLOWED_SENDERS: usize = 256;

/// Maximum number of retained post ids used for replay suppression.
///
/// This exceeds the maximum number of structurally valid minimal posts that
/// fit in one bounded 512 KiB response, so equal-timestamp chunk draining
/// cannot cycle after older ids are evicted.
pub const MATTERMOST_MAX_SEEN_EVENTS: usize = 16_384;

/// Maximum inbound Mattermost post text length in bytes.
pub const MATTERMOST_MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Maximum native Mattermost poll interval.
const MATTERMOST_MAX_POLL_INTERVAL: Duration = Duration::from_secs(300);

/// The placeholder logged when no part of a URL can be told apart from a credential.
const UNSAFE_URL_PLACEHOLDER: &str = "<unparseable URL redacted>";

/// Return a URL string safe for logs (no query, fragment, or userinfo).
///
/// Only a parsed `scheme://host[:port]` and a media file name are kept. Without a parsed
/// authority (`bob:<pw>`, `//bob:<pw>`, `http:bob:<pw>`, `proxy:8080/<pw>`,
/// `u:p@proxy`, `http://u:p@[::1`) no part of the text can be told apart from a
/// credential, so a fixed placeholder is logged, never the input. A presigned
/// link is a credential: its query never reaches a log line.
#[must_use]
pub fn safe_url_for_log(url: &str, max_len: usize) -> String {
    if max_len == 0 || url.is_empty() {
        return String::new();
    }
    let Ok(parsed) = Url::parse(url) else {
        return fit_url_log(UNSAFE_URL_PLACEHOLDER, max_len);
    };
    if parsed.scheme() == "file"
        && matches!(parsed.host_str(), None | Some(""))
        && !url.contains('@')
    {
        // A local media path (`file:///.../cache/image.png`) has no authority by definition.
        return fit_url_log(parsed.path(), max_len);
    }
    let Some(authority) = authority_for_log(url, &parsed) else {
        return fit_url_log(UNSAFE_URL_PLACEHOLDER, max_len);
    };
    let path = parsed.path();
    let basename = path.rsplit('/').next().unwrap_or_default();
    // Keep a media file name (`image.png`) for context, never a bare token segment
    // (`/services/T/B/<secret>`, `/x/<secret>` on a proxy URL).
    let basename = if is_media_file_name(basename) {
        basename
    } else {
        ""
    };
    let tail = if path.is_empty() || path == "/" {
        String::new()
    } else if basename.is_empty() {
        "/...".to_owned()
    } else {
        format!("/.../{basename}")
    };
    fit_url_log(&format!("{}://{authority}{tail}", parsed.scheme()), max_len)
}

fn authority_for_log(raw: &str, parsed: &Url) -> Option<String> {
    // An `@` outside the parsed netloc means an unencoded `/`, `?` or `#` in the
    // password ended the authority early: the "host" is the username and the
    // password sits in the path or query.
    if raw.matches('@').count() != parsed.as_str().matches('@').count() {
        return None;
    }
    let host = parsed.host_str()?;
    if !is_plausible_host(host) {
        return None;
    }
    let host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    Some(match parsed.port() {
        Some(port) => format!("{host}:{port}"),
        None => host,
    })
}

fn is_plausible_host(host: &str) -> bool {
    !host.is_empty()
        && host
            .chars()
            .all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-' | ':' | '%'))
}

fn is_media_file_name(name: &str) -> bool {
    let Some((stem, extension)) = name.rsplit_once('.') else {
        return false;
    };
    if extension.is_empty()
        || extension.len() > 5
        || !extension.chars().all(|ch| ch.is_ascii_alphanumeric())
    {
        return false;
    }
    !stem.is_empty()
        && stem.len() <= 40
        && stem
            .chars()
            .all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '-'))
}

fn fit_url_log(safe: &str, max_len: usize) -> String {
    if safe.chars().count() <= max_len {
        return safe.to_owned();
    }
    if max_len <= 3 {
        return ".".repeat(max_len);
    }
    let mut fitted: String = safe.chars().take(max_len - 3).collect();
    fitted.push_str("...");
    fitted
}

/// Configuration for [`MattermostNativeLoop`].
///
/// The loop polls only explicitly listed channels and admits only explicitly
/// listed sender user ids. An empty sender allowlist therefore denies every
/// inbound post, and posts from senders outside the allowlist are refused
/// without ever reaching the dispatch handler.
#[derive(Debug, Clone)]
pub struct MattermostNativeConfig {
    channel_ids: Vec<String>,
    bot_user_id: String,
    sender_allowlist: Vec<String>,
    poll_interval: Duration,
}

impl MattermostNativeConfig {
    /// Build a fail-closed native poll configuration.
    ///
    /// # Errors
    /// Returns a validation error for an empty or oversized channel list, a
    /// malformed channel/post/user id, or an oversized sender allowlist.
    pub fn new(
        channel_ids: Vec<String>,
        bot_user_id: impl AsRef<str>,
        sender_allowlist: Vec<String>,
    ) -> HermesResult<Self> {
        if channel_ids.is_empty() {
            return Err(HermesError::Validation(
                "mattermost native loop requires at least one channel id".to_owned(),
            ));
        }
        if channel_ids.len() > MATTERMOST_MAX_POLL_CHANNELS {
            return Err(HermesError::Validation(format!(
                "mattermost native loop accepts at most {MATTERMOST_MAX_POLL_CHANNELS} channels"
            )));
        }
        let mut validated_channels = Vec::with_capacity(channel_ids.len());
        for raw in channel_ids {
            let valid = validate_mattermost_channel_id(&raw)?.to_owned();
            if !validated_channels.contains(&valid) {
                validated_channels.push(valid);
            }
        }
        let bot_user_id = bot_user_id.as_ref();
        validate_id_segment("mattermost bot user id", bot_user_id)?;
        if sender_allowlist.len() > MATTERMOST_MAX_ALLOWED_SENDERS {
            return Err(HermesError::Validation(format!(
                "mattermost sender allowlist accepts at most {MATTERMOST_MAX_ALLOWED_SENDERS} ids"
            )));
        }
        let mut validated_senders = Vec::with_capacity(sender_allowlist.len());
        for raw in sender_allowlist {
            let valid = validate_id_segment("mattermost sender id", &raw)?.to_owned();
            if !validated_senders.contains(&valid) {
                validated_senders.push(valid);
            }
        }
        Ok(Self {
            channel_ids: validated_channels,
            bot_user_id: bot_user_id.to_owned(),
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
                "mattermost poll interval must be greater than zero".to_owned(),
            ));
        }
        if interval > MATTERMOST_MAX_POLL_INTERVAL {
            return Err(HermesError::Validation(format!(
                "mattermost poll interval must be at most {} seconds",
                MATTERMOST_MAX_POLL_INTERVAL.as_secs()
            )));
        }
        self.poll_interval = interval;
        Ok(self)
    }

    /// Polled channel ids.
    pub fn channel_ids(&self) -> &[String] {
        &self.channel_ids
    }

    /// Bot user id ignored to prevent reply echo loops.
    pub fn bot_user_id(&self) -> &str {
        &self.bot_user_id
    }

    /// Allowed inbound sender user ids.
    pub fn sender_allowlist(&self) -> &[String] {
        &self.sender_allowlist
    }

    /// Delay between completed poll passes.
    pub fn poll_interval(&self) -> Duration {
        self.poll_interval
    }
}

/// One post fetched from the Mattermost REST API.
struct MattermostPollEvent {
    message: InboundMessage,
    event_id: String,
}

/// One channel poll result: admitted events plus cursor and pagination
/// metadata for structurally valid records.
///
/// Malformed or far-future posts contribute neither an event nor a cursor
/// value. Valid deleted, self-authored, or denied posts may advance the cursor
/// without being dispatched, preventing a permanently repeating poll.
struct MattermostChannelPoll {
    events: Vec<MattermostPollEvent>,
    max_create_at: i64,
    processed_ids: Vec<String>,
    /// Whether the response filled the requested page and may hide older posts.
    page_full: bool,
    /// Oldest structurally valid `create_at` on the page, including records
    /// already seen in an earlier poll.
    oldest_processed_create_at: Option<i64>,
    /// Post id of the oldest structurally valid record, used as `before` for
    /// the next bounded backfill request.
    oldest_processed_id: Option<String>,
}

impl MattermostChannelPoll {
    /// Whether a full page may hide posts between its oldest record and the
    /// original public cursor.
    ///
    /// A full page with no structurally valid anchor must keep the gap open:
    /// without an anchor there is no safe `before` value, and advancing the
    /// public cursor would skip every older post the page may hide.
    fn gap_remains(&self, original_since: i64) -> bool {
        if !self.page_full {
            return false;
        }
        if self.oldest_processed_id.is_none() {
            return true;
        }
        self.oldest_processed_create_at
            .is_some_and(|oldest| oldest > original_since)
    }
}

/// One bounded backfill window for a single configured channel.
///
/// The public cursor stays at [`Self::original_since`] until the older pages
/// reach that boundary. [`Self::pending_max_create_at`] is applied only after
/// the contiguous range is handled; exhausting the per-pass page allowance
/// instead pauses the backfill and resumes it on a later poll pass.
#[derive(Debug, Clone)]
struct MattermostBackfillState {
    /// Oldest processed post id from the previous page; request posts before it.
    before_id: String,
    /// Public high-water cursor that the backfill must reach.
    original_since: i64,
    /// Highest `create_at` already handled while the public cursor stays put.
    pending_max_create_at: i64,
    /// Remaining older-page requests allowed for this gap.
    pages_remaining: usize,
}

/// Production-grade Mattermost REST poll loop with per-channel cursor state,
/// bounded responses, sender/channel allowlists, echo suppression, and
/// graceful cancellation.
#[derive(Clone)]
pub struct MattermostNativeLoop {
    adapter: MattermostAdapter,
    config: MattermostNativeConfig,
    cursors: std::sync::Arc<RwLock<HashMap<String, i64>>>,
    seen: std::sync::Arc<Mutex<VecDeque<String>>>,
    backfills: std::sync::Arc<Mutex<HashMap<String, MattermostBackfillState>>>,
}

impl MattermostNativeLoop {
    /// Construct a native poll loop from a validated adapter and config.
    pub fn new(adapter: MattermostAdapter, config: MattermostNativeConfig) -> Self {
        Self {
            adapter,
            config,
            cursors: std::sync::Arc::new(RwLock::new(HashMap::new())),
            seen: std::sync::Arc::new(Mutex::new(VecDeque::new())),
            backfills: std::sync::Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Lowest in-memory channel cursor in Unix milliseconds.
    ///
    /// Callers may persist this backward-compatible aggregate and restore it
    /// with [`Self::set_cursor`]. Use [`Self::cursor_for_channel`] when
    /// preserving independent channel progress.
    pub fn cursor(&self) -> i64 {
        let guard = match self.cursors.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.config
            .channel_ids()
            .iter()
            .map(|channel| guard.get(channel).copied().unwrap_or(0))
            .min()
            .unwrap_or(0)
    }

    /// Return one channel's in-memory cursor.
    ///
    /// # Errors
    /// Returns a validation error for an invalid or unconfigured channel id.
    pub fn cursor_for_channel(&self, channel_id: &str) -> HermesResult<Option<i64>> {
        validate_mattermost_channel_id(channel_id)?;
        if !self
            .config
            .channel_ids()
            .iter()
            .any(|configured| configured == channel_id)
        {
            return Err(HermesError::Validation(
                "mattermost cursor channel is not configured".to_owned(),
            ));
        }
        let guard = match self.cursors.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard.get(channel_id).copied())
    }

    /// Replace every channel cursor after restoring caller-managed state.
    ///
    /// # Errors
    /// Returns a validation error for a negative cursor.
    pub fn set_cursor(&self, cursor_millis: i64) -> HermesResult<()> {
        if cursor_millis < 0 {
            return Err(HermesError::Validation(
                "mattermost poll cursor must not be negative".to_owned(),
            ));
        }
        let mut guard = match self.cursors.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        for channel in self.config.channel_ids() {
            guard.insert(channel.clone(), cursor_millis);
        }
        drop(guard);
        self.clear_all_backfills();
        Ok(())
    }

    /// Replace one configured channel's cursor.
    ///
    /// # Errors
    /// Returns a validation error for a negative cursor or an invalid or
    /// unconfigured channel id.
    pub fn set_cursor_for_channel(&self, channel_id: &str, cursor_millis: i64) -> HermesResult<()> {
        if cursor_millis < 0 {
            return Err(HermesError::Validation(
                "mattermost poll cursor must not be negative".to_owned(),
            ));
        }
        validate_mattermost_channel_id(channel_id)?;
        if !self
            .config
            .channel_ids()
            .iter()
            .any(|configured| configured == channel_id)
        {
            return Err(HermesError::Validation(
                "mattermost cursor channel is not configured".to_owned(),
            ));
        }
        self.store_channel_cursor(channel_id, cursor_millis);
        self.clear_backfill(channel_id);
        Ok(())
    }

    /// Run the poll/dispatch/reply loop until shutdown is signalled.
    ///
    /// Every inbound post must pass the channel and sender allowlists; posts
    /// from the configured bot user id are skipped so a reply can never feed
    /// back into the loop. In-flight handler and outbound reply futures are
    /// raced against the shutdown channel, so a stalled handler or send is
    /// cancelled promptly instead of blocking shutdown. Each channel cursor
    /// advances independently only after that channel's admitted posts have
    /// completed. A loop with no restored cursor starts at local wall-clock
    /// time; an explicit `set_cursor(0)` still enables deterministic replay.
    /// Polling starts with one newest-first page. When a full page does not
    /// reach the channel cursor, the original public cursor is retained and a
    /// bounded backfill window requests older pages with Mattermost's
    /// `before` parameter. Exhausting the per-pass page allowance pauses the
    /// backfill and resumes it from the same anchor on a later poll pass
    /// instead of advancing the cursor. The public cursor advances only after
    /// the backfill reaches the original cursor (or a non-full page shows that
    /// no older posts are hidden).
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
        self.initialize_missing_cursors();
        let allow_private = self.adapter.config().allow_private();
        let base = normalize_server_url(self.adapter.config().server_url(), allow_private)?;
        let token = validate_bot_token(self.adapter.config().bot_token.as_str())?;
        let (resolved, addrs) = resolve_and_validate(&base, allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let auth_header = bearer_header(token)?;
        loop {
            if *shutdown.borrow() {
                return Ok(());
            }
            for channel_id in self.config.channel_ids().to_vec() {
                if *shutdown.borrow() {
                    return Ok(());
                }
                let since = self.channel_cursor(&channel_id);
                let seen_ids = self.seen_snapshot();
                let backfill = self.backfill_for_channel(&channel_id);
                let (poll_since, before_id) = match backfill.as_ref() {
                    Some(state) => (state.original_since, Some(state.before_id.clone())),
                    None => (since, None),
                };
                let poll = loop {
                    tokio::select! {
                        changed = shutdown.changed() => {
                            if changed.is_err() || *shutdown.borrow() {
                                return Ok(());
                            }
                        }
                        poll = self.fetch_channel(
                            &client,
                            &auth_header,
                            &channel_id,
                            poll_since,
                            &seen_ids,
                            before_id.as_deref(),
                        ) => {
                            break poll?;
                        }
                    }
                };
                let mut channel_complete = true;
                for event in &poll.events {
                    if self.seen_contains(&event.event_id) {
                        continue;
                    }
                    let message = event.message.clone();
                    let reply = tokio::select! {
                        changed = shutdown.changed() => {
                            if changed.is_err() || *shutdown.borrow() {
                                return Ok(());
                            }
                            channel_complete = false;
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
                                channel_complete = false;
                                break;
                            }
                            sent = self.adapter.send_post(&message.channel_id, &reply, None) => sent?,
                        }
                    }
                    self.mark_seen(&event.event_id);
                }
                if channel_complete {
                    for event_id in &poll.processed_ids {
                        self.mark_seen(event_id);
                    }
                    self.apply_poll_progress(&channel_id, since, backfill, &poll);
                }
            }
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

    /// Fetch and normalize one channel poll response.
    async fn fetch_channel(
        &self,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        channel_id: &str,
        since: i64,
        seen_ids: &[String],
        before: Option<&str>,
    ) -> HermesResult<MattermostChannelPoll> {
        let mut per_page = MATTERMOST_QUERY_PAGE_SIZE;
        loop {
            let result = self
                .fetch_channel_page(
                    client,
                    auth_header,
                    channel_id,
                    since,
                    seen_ids,
                    per_page,
                    before,
                )
                .await;
            match result {
                Err(error) if mattermost_body_capacity_error(&error) && per_page > 1 => {
                    per_page = (per_page / 2).max(1);
                    tracing::warn!(
                        "mattermost poll response exceeded its intake cap; retrying with a smaller page size"
                    );
                }
                Err(error) if mattermost_body_capacity_error(&error) => {
                    tracing::warn!(
                        "mattermost poll response exceeded its intake cap at the minimum page size"
                    );
                    return Err(error);
                }
                result => return result,
            }
        }
    }

    /// Fetch and normalize one channel response at a fixed page size.
    async fn fetch_channel_page(
        &self,
        client: &reqwest::Client,
        auth_header: &HeaderValue,
        channel_id: &str,
        since: i64,
        seen_ids: &[String],
        per_page: usize,
        before: Option<&str>,
    ) -> HermesResult<MattermostChannelPoll> {
        let base = normalize_server_url(
            self.adapter.config().server_url(),
            self.adapter.config().allow_private(),
        )?;
        let url = build_posts_poll_url(&base, channel_id, per_page, before)?;
        let response = client
            .get(url)
            .header(AUTHORIZATION, auth_header.clone())
            .send()
            .await
            .map_err(|error| {
                poll_transport_error(error, self.adapter.config().bot_token.as_str())
            })?;
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(HermesError::Security(
                "mattermost poll rejected the configured bot token".to_owned(),
            ));
        }
        if !status.is_success() {
            return Err(HermesError::Provider(format!(
                "mattermost poll returned HTTP {status}"
            )));
        }
        let body = read_poll_body(response, self.adapter.config().bot_token.as_str()).await?;
        let payload = serde_json::from_slice::<Value>(&body).map_err(|_| {
            HermesError::Protocol("mattermost poll returned invalid JSON".to_owned())
        })?;
        parse_channel_poll_page(
            &payload,
            channel_id,
            &self.config,
            OffsetDateTime::now_utc(),
            since,
            seen_ids,
            per_page,
        )
    }

    /// Initialize only channels with no caller-restored cursor.
    fn initialize_missing_cursors(&self) {
        let now_millis = OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_mul(1_000)
            .max(0);
        let mut guard = match self.cursors.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        for channel in self.config.channel_ids() {
            guard.entry(channel.clone()).or_insert(now_millis);
        }
    }

    /// Read one initialized channel cursor.
    fn channel_cursor(&self, channel_id: &str) -> i64 {
        let guard = match self.cursors.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(channel_id).copied().unwrap_or(0)
    }

    /// Store one channel cursor after its poll batch completes.
    fn store_channel_cursor(&self, channel_id: &str, cursor: i64) {
        let mut guard = match self.cursors.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(channel_id.to_owned(), cursor);
    }

    /// Advance one channel cursor only when the candidate is higher.
    fn advance_channel_cursor(&self, channel_id: &str, candidate: i64, current: i64) {
        if candidate > current {
            self.store_channel_cursor(channel_id, candidate);
        }
    }

    /// Read one channel's bounded backfill state without holding the lock.
    fn backfill_for_channel(&self, channel_id: &str) -> Option<MattermostBackfillState> {
        let guard = match self.backfills.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(channel_id).cloned()
    }

    /// Store one channel's bounded backfill state.
    fn store_backfill(&self, channel_id: &str, state: MattermostBackfillState) {
        let mut guard = match self.backfills.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(channel_id.to_owned(), state);
    }

    /// Drop one channel's backfill state.
    fn clear_backfill(&self, channel_id: &str) {
        let mut guard = match self.backfills.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(channel_id);
    }

    /// Drop every channel's backfill state after a caller-managed reset.
    fn clear_all_backfills(&self) {
        let mut guard = match self.backfills.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
    }

    /// Apply one completed poll page to the public cursor or backfill state.
    fn apply_poll_progress(
        &self,
        channel_id: &str,
        public_since: i64,
        backfill: Option<MattermostBackfillState>,
        poll: &MattermostChannelPoll,
    ) {
        if let Some(mut state) = backfill {
            state.pending_max_create_at = state.pending_max_create_at.max(poll.max_create_at);
            if !poll.gap_remains(state.original_since) {
                self.clear_backfill(channel_id);
                self.advance_channel_cursor(channel_id, state.pending_max_create_at, public_since);
                return;
            }
            let Some(before_id) = poll.oldest_processed_id.clone() else {
                // A full page without a structurally valid anchor may hide
                // older posts and offers no `before` value to page from. Keep
                // the backfill (including its pending high-water mark) so a
                // later pass retries the same range instead of advancing the
                // public cursor over the unfetched gap.
                tracing::warn!("mattermost backfill page has no pagination anchor; holding cursor");
                self.store_backfill(channel_id, state);
                return;
            };
            if before_id == state.before_id {
                // Non-progressing server pagination must not loop forever or
                // skip past an unfetched gap.
                tracing::warn!("mattermost backfill made no pagination progress; holding cursor");
                self.clear_backfill(channel_id);
                return;
            }
            state.before_id = before_id;
            state.pages_remaining = state.pages_remaining.saturating_sub(1);
            if state.pages_remaining == 0 {
                // Pause this channel's backfill pass at the per-pass budget and
                // resume from `state.before_id` on subsequent poll passes without
                // advancing the public cursor past the unfetched gap.
                tracing::warn!(
                    "mattermost bounded backfill hit per-pass page budget; continuing on next poll without advancing cursor"
                );
                state.pages_remaining = MATTERMOST_MAX_BACKFILL_PAGES;
            }
            self.store_backfill(channel_id, state);
            return;
        }

        if !poll.gap_remains(public_since) {
            self.advance_channel_cursor(channel_id, poll.max_create_at, public_since);
            return;
        }
        let Some(before_id) = poll.oldest_processed_id.clone() else {
            // The newest page is full but has no anchor to page from yet.
            // Retry it on the next pass with the public cursor pinned.
            tracing::warn!("mattermost poll page has no pagination anchor; holding cursor");
            return;
        };
        self.store_backfill(
            channel_id,
            MattermostBackfillState {
                before_id,
                original_since: public_since,
                pending_max_create_at: poll.max_create_at.max(public_since),
                pages_remaining: MATTERMOST_MAX_BACKFILL_PAGES,
            },
        );
    }

    /// Whether an event id was already dispatched.
    fn seen_contains(&self, event_id: &str) -> bool {
        let guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().any(|seen| seen.as_str() == event_id)
    }

    /// Snapshot the bounded replay window without holding its lock over I/O.
    fn seen_snapshot(&self) -> Vec<String> {
        let guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().cloned().collect()
    }

    /// Remember a dispatched event id in a bounded replay window.
    fn mark_seen(&self, event_id: &str) {
        let mut guard = match self.seen.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.iter().any(|seen| seen == event_id) {
            return;
        }
        guard.push_back(event_id.to_owned());
        while guard.len() > MATTERMOST_MAX_SEEN_EVENTS {
            guard.pop_front();
        }
    }
}

impl fmt::Debug for MattermostNativeLoop {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MattermostNativeLoop")
            .field("adapter", &self.adapter)
            .field("config", &self.config)
            .field("cursor", &self.cursor())
            .finish_non_exhaustive()
    }
}

/// Build a sensitive Mattermost bearer header.
fn bearer_header(token: &str) -> HermesResult<HeaderValue> {
    let bearer = Zeroizing::new(format!("Bearer {token}"));
    let mut header = HeaderValue::from_str(bearer.as_str()).map_err(|_| {
        HermesError::Validation("mattermost bot token is not valid header text".to_owned())
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Map a poll transport failure to a bounded, token-free provider error.
fn poll_transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("mattermost poll transport failure: {detail}"))
}

/// Whether a Mattermost poll failed only because its body exceeded the cap.
fn mattermost_body_capacity_error(error: &HermesError) -> bool {
    matches!(
        error,
        HermesError::Validation(message)
            if message.starts_with("mattermost poll response exceeds ")
                && message.ends_with(" bytes")
    )
}

/// Build the bounded channel-posts poll endpoint.
///
/// `before` requests posts older than the supplied post id for bounded
/// backfill; it is validated with the same identifier grammar as every other
/// Mattermost path value.
fn build_posts_poll_url(
    server_url: &str,
    channel_id: &str,
    per_page: usize,
    before: Option<&str>,
) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(server_url) else {
        return Err(HermesError::Validation(
            "mattermost server URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "mattermost server URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["api", "v4", "channels", channel_id, "posts"]);
    drop(segments);
    if let Some(before) = before {
        validate_id_segment("mattermost backfill post id", before)?;
    }
    let mut query = url.query_pairs_mut();
    query
        .append_pair("page", "0")
        .append_pair("per_page", &per_page.to_string());
    if let Some(before) = before {
        query.append_pair("before", before);
    }
    drop(query);
    Ok(url)
}

/// Read a Mattermost poll response with a hard byte cap.
async fn read_poll_body(mut response: reqwest::Response, token: &str) -> HermesResult<Vec<u8>> {
    let max_bytes = MATTERMOST_MAX_INBOUND_BODY_BYTES;
    if let Some(length) = response.content_length() {
        let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if length > limit {
            return Err(HermesError::Validation(format!(
                "mattermost poll response exceeds {max_bytes} bytes"
            )));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "mattermost poll read failure: {}",
            scrub_error_preview(&error.without_url().to_string(), token)
        ))
    })? {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(HermesError::Validation(format!(
                "mattermost poll response exceeds {max_bytes} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Select at most one newest-first page from a `GetPostsForChannel` response.
fn latest_mattermost_poll_records(
    object: &serde_json::Map<String, Value>,
) -> HermesResult<Vec<&Value>> {
    let posts = object.get("posts").ok_or_else(|| {
        HermesError::Protocol("mattermost poll payload is missing posts".to_owned())
    })?;
    let mut records = Vec::new();
    match posts {
        Value::Array(items) => records.extend(items.iter()),
        Value::Object(map) => {
            if let Some(order) = object.get("order").and_then(Value::as_array) {
                for id in order {
                    if let Some(id) = id.as_str()
                        && let Some(post) = map.get(id)
                    {
                        records.push(post);
                    }
                }
            } else {
                records.extend(map.values());
            }
        }
        _ => {
            return Err(HermesError::Protocol(
                "mattermost poll posts must be an object or array".to_owned(),
            ));
        }
    }
    records.sort_by_key(|post| {
        post.get("create_at")
            .and_then(Value::as_i64)
            .filter(|value| *value >= 0)
            .unwrap_or(-1)
    });
    records.reverse();
    records.truncate(MATTERMOST_MAX_INBOUND_POSTS);
    Ok(records)
}

/// Parse one `GetPostsForChannel` response into admitted poll events.
///
/// A post is admitted only when it is structurally valid end to end: a
/// present, numeric, non-negative `create_at` (missing, negative, non-numeric,
/// or wrong-typed values reject the post instead of defaulting to the Unix
/// epoch), no positive `delete_at`, a valid post id, the polled channel id, a
/// sender on the allowlist other than the bot user, and bounded non-empty
/// text. `create_at` values beyond the future-skew ceiling reject the post, so
/// a poisoned timestamp can never jump the cursor past future legitimate
/// posts. Structurally valid deleted, self-authored, and denied posts may move
/// `max_create_at`, but malformed records never can.
///
/// This wrapper assumes the initial page size; poll fetching calls
/// [`parse_channel_poll_page`] with the page size actually requested so a full
/// page can open a bounded backfill window.
#[cfg(test)]
fn parse_channel_poll(
    payload: &Value,
    expected_channel_id: &str,
    config: &MattermostNativeConfig,
    now: OffsetDateTime,
    since: i64,
    seen_ids: &[String],
) -> HermesResult<MattermostChannelPoll> {
    parse_channel_poll_page(
        payload,
        expected_channel_id,
        config,
        now,
        since,
        seen_ids,
        MATTERMOST_QUERY_PAGE_SIZE,
    )
}

/// Parse one channel response at a fixed requested page size.
fn parse_channel_poll_page(
    payload: &Value,
    expected_channel_id: &str,
    config: &MattermostNativeConfig,
    now: OffsetDateTime,
    since: i64,
    seen_ids: &[String],
    per_page: usize,
) -> HermesResult<MattermostChannelPoll> {
    let object = payload.as_object().ok_or_else(|| {
        HermesError::Protocol("mattermost poll payload must be an object".to_owned())
    })?;
    let mut raw_posts = latest_mattermost_poll_records(object)?;
    let page_full = per_page > 0 && raw_posts.len() >= per_page;
    let oldest_processed = raw_posts.iter().rev().find_map(|post| {
        mattermost_poll_record_position(post, expected_channel_id, now)
            .map(|(create_at, post_id)| (create_at, post_id.to_owned()))
    });
    let (oldest_processed_create_at, oldest_processed_id) = match oldest_processed {
        Some((create_at, post_id)) => (Some(create_at), Some(post_id)),
        None => (None, None),
    };
    raw_posts.retain(|post| {
        mattermost_poll_record_is_structurally_valid(post, expected_channel_id, now, since)
            && post
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|event_id| !seen_ids.iter().any(|seen| seen == event_id))
    });
    raw_posts.sort_by_key(|post| post.get("create_at").and_then(Value::as_i64).unwrap_or(0));
    let mut events = Vec::new();
    let mut max_create_at = 0_i64;
    let mut processed_ids = Vec::new();
    let now_millis = now.unix_timestamp().saturating_mul(1_000).max(0);
    for post in raw_posts {
        // A missing, negative, non-numeric, or wrong-typed create_at rejects
        // the post instead of defaulting it to the Unix epoch.
        let Some(create_at) = post
            .get("create_at")
            .and_then(Value::as_i64)
            .filter(|value| *value >= 0)
        else {
            continue;
        };
        if !record_timestamp_within_future_skew(create_at, now) {
            continue;
        }
        if create_at <= since {
            continue;
        }
        let Some(post_id) = post.get("id").and_then(Value::as_str) else {
            continue;
        };
        let Ok(post_id) = validate_id_segment("mattermost post id", post_id) else {
            continue;
        };
        let Some(channel_id) = post.get("channel_id").and_then(Value::as_str) else {
            continue;
        };
        if channel_id != expected_channel_id {
            continue;
        }
        let Some(user_id) = post.get("user_id").and_then(Value::as_str) else {
            continue;
        };
        let Ok(user_id) = validate_id_segment("mattermost sender id", user_id) else {
            continue;
        };
        let Some(timestamp) = create_at
            .checked_div(1_000)
            .and_then(|seconds| OffsetDateTime::from_unix_timestamp(seconds).ok())
        else {
            continue;
        };
        let delete_at = match post.get("delete_at") {
            None => 0,
            Some(value) => {
                let Some(value) = value.as_i64().filter(|value| *value >= 0) else {
                    continue;
                };
                value
            }
        };
        processed_ids.push(post_id.to_owned());
        if delete_at > 0 {
            max_create_at = max_create_at.max(create_at.min(now_millis));
            continue;
        }
        // Structurally valid but non-dispatchable posts still advance this
        // channel's cursor so empty, oversized, self, or denied posts cannot
        // pin the poll forever.
        max_create_at = max_create_at.max(create_at.min(now_millis));
        let Some(text) = post.get("message").and_then(Value::as_str) else {
            continue;
        };
        if text.len() > MATTERMOST_MAX_INBOUND_TEXT_BYTES {
            continue;
        }
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        // Admission filtering happens only after the record is known to be
        // structurally valid, so denied records cannot pin the poll cursor.
        if user_id == config.bot_user_id()
            || !config
                .sender_allowlist()
                .iter()
                .any(|id| id.as_str() == user_id)
        {
            continue;
        }
        events.push(MattermostPollEvent {
            message: InboundMessage {
                platform: MATTERMOST_PLATFORM.to_owned(),
                channel_id: channel_id.to_owned(),
                sender_id: user_id.to_owned(),
                text: text.to_owned(),
                timestamp,
            },
            event_id: post_id.to_owned(),
        });
    }
    Ok(MattermostChannelPoll {
        events,
        max_create_at,
        processed_ids,
        page_full,
        oldest_processed_create_at,
        oldest_processed_id,
    })
}

/// Validate a post's position and return its timestamp and validated id.
///
/// This deliberately ignores the lower cursor bound so a backfill page that
/// crosses the original cursor can still be recognized as the final page.
fn mattermost_poll_record_position<'a>(
    post: &'a Value,
    expected_channel_id: &str,
    now: OffsetDateTime,
) -> Option<(i64, &'a str)> {
    let create_at = post
        .get("create_at")
        .and_then(Value::as_i64)
        .filter(|value| *value >= 0)?;
    if !record_timestamp_within_future_skew(create_at, now) {
        return None;
    }
    let post_id = post.get("id").and_then(Value::as_str)?;
    let post_id = validate_id_segment("mattermost post id", post_id).ok()?;
    if post.get("channel_id").and_then(Value::as_str) != Some(expected_channel_id) {
        return None;
    }
    let user_id = post.get("user_id").and_then(Value::as_str)?;
    validate_id_segment("mattermost sender id", user_id).ok()?;
    create_at
        .checked_div(1_000)
        .and_then(|seconds| OffsetDateTime::from_unix_timestamp(seconds).ok())?;
    let delete_at = match post.get("delete_at") {
        None => 0,
        Some(value) => value.as_i64().filter(|value| *value >= 0)?,
    };
    if delete_at == 0 && !post.get("message").is_some_and(Value::is_string) {
        return None;
    }
    Some((create_at, post_id))
}

/// Validate enough of a post for bounded chunking and cursor advancement.
fn mattermost_poll_record_is_structurally_valid(
    post: &Value,
    expected_channel_id: &str,
    now: OffsetDateTime,
    since: i64,
) -> bool {
    mattermost_poll_record_position(post, expected_channel_id, now)
        .is_some_and(|(create_at, _)| create_at > since)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::HashSet;
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;

    /// One POST captured by the Mattermost mock server.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        path: String,
        authorization: Option<String>,
        body: Value,
    }

    /// Spawn a loopback Axum server that records every Mattermost post
    /// (path, authorization header, JSON body) and always answers with
    /// `status` and `body`.
    async fn spawn_mattermost_mock(
        status: StatusCode,
        body: &'static str,
    ) -> (SocketAddr, Arc<Mutex<Vec<CapturedPost>>>) {
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/api/v4/posts",
            post(move |uri: Uri, headers: HeaderMap, bytes: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .expect("mock request log is not poisoned")
                        .push(CapturedPost {
                            path: uri.path().to_owned(),
                            authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            body: serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                        });
                    (status, body)
                }
            }),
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

    /// Loopback config with a bot token and private access enabled.
    fn loopback_config(address: &SocketAddr) -> MattermostConfig {
        MattermostConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "test-mattermost-token",
            true,
        )
        .expect("loopback mattermost config is valid")
    }

    /// Adapter wired to the loopback mock server.
    fn loopback_adapter(address: &SocketAddr) -> MattermostAdapter {
        MattermostAdapter::new(loopback_config(address))
            .expect("loopback mattermost adapter is valid")
    }

    /// Backfill regression mock state.
    #[derive(Clone)]
    struct BackfillPollState {
        queries: Arc<Mutex<Vec<std::collections::HashMap<String, String>>>>,
    }

    /// Serve a newest-first page, then one older page when `before` is set.
    async fn backfill_poll(
        axum::extract::State(state): axum::extract::State<BackfillPollState>,
        axum::extract::Path(_channel_id): axum::extract::Path<String>,
        axum::extract::Query(query): axum::extract::Query<
            std::collections::HashMap<String, String>,
        >,
    ) -> (StatusCode, axum::Json<Value>) {
        state
            .queries
            .lock()
            .expect("mock query log is not poisoned")
            .push(query.clone());
        let post = |id: &str, user: &str, text: &str, create_at: i64| {
            serde_json::json!({
                "id": id,
                "channel_id": "channel1",
                "user_id": user,
                "message": text,
                "create_at": create_at,
                "delete_at": 0
            })
        };
        let posts: Vec<Value> = if query.contains_key("before") {
            vec![
                post("post101", "mallory", "noise-101", 101),
                post("post100", "victim", "recovered", 100),
            ]
        } else {
            (102_i64..=109)
                .rev()
                .map(|create_at| {
                    post(
                        &format!("post{create_at}"),
                        "mallory",
                        &format!("noise-{create_at}"),
                        create_at,
                    )
                })
                .collect()
        };
        (
            StatusCode::OK,
            axum::Json(serde_json::json!({ "posts": posts })),
        )
    }

    /// Multi-page backfill regression mock state.
    #[derive(Clone)]
    struct MultiPagePollState {
        posts: Arc<Vec<Value>>,
        queries: Arc<Mutex<Vec<std::collections::HashMap<String, String>>>>,
    }

    /// Serve bounded newest-first pages of a fixed channel history.
    async fn multi_page_poll(
        axum::extract::State(state): axum::extract::State<MultiPagePollState>,
        axum::extract::Path(_channel_id): axum::extract::Path<String>,
        axum::extract::Query(query): axum::extract::Query<
            std::collections::HashMap<String, String>,
        >,
    ) -> (StatusCode, axum::Json<Value>) {
        state
            .queries
            .lock()
            .expect("mock query log is not poisoned")
            .push(query.clone());
        let per_page = query
            .get("per_page")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(8);
        let start = match query.get("before") {
            Some(before) => state
                .posts
                .iter()
                .position(|post| post.get("id").and_then(Value::as_str) == Some(before.as_str()))
                .map_or(state.posts.len(), |index| index + 1),
            None => 0,
        };
        let page: Vec<Value> = state
            .posts
            .iter()
            .skip(start)
            .take(per_page)
            .cloned()
            .collect();
        (
            StatusCode::OK,
            axum::Json(serde_json::json!({ "posts": page })),
        )
    }

    #[test]
    fn validate_mattermost_ids_accept_and_reject() {
        // Standard 26-character lowercase z-base-32 channel and root ids.
        assert_eq!(
            validate_mattermost_channel_id("q7sjztstjtyjy8mkaidhbtqk9w").unwrap(),
            "q7sjztstjtyjy8mkaidhbtqk9w"
        );
        assert_eq!(
            validate_mattermost_root_id("abcdefghij0123456789klmnop").unwrap(),
            "abcdefghij0123456789klmnop"
        );
        // Shorter test/custom ids stay valid within the 64-byte bound.
        assert_eq!(validate_mattermost_channel_id("abc123").unwrap(), "abc123");
        assert_eq!(validate_mattermost_root_id("r00t1d").unwrap(), "r00t1d");
        for bad in [
            "",
            "   ",
            "ABC123",
            "abc-123",
            "abc_123",
            "abc.123",
            "abc/123",
            "abc\\123",
            "abc%2f123",
            "abc?123",
            "abc#123",
            "abc 123",
            "abc\n123",
            "abc\u{1}123",
            "abcé123",
        ] {
            let result = validate_mattermost_channel_id(bad);
            assert!(result.is_err(), "channel id accepted: {bad:?}");
            if !bad.is_empty() {
                let rendered = result.unwrap_err().to_string();
                assert!(!rendered.contains(bad), "channel id echoed: {rendered}");
            }
            assert!(
                validate_mattermost_root_id(bad).is_err(),
                "root id accepted: {bad:?}"
            );
        }
        // The 64-byte bound is enforced on both validators.
        let max = "a".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES);
        assert!(validate_mattermost_channel_id(&max).is_ok());
        assert!(validate_mattermost_root_id(&max).is_ok());
        let over = "a".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES + 1);
        assert!(validate_mattermost_channel_id(&over).is_err());
        assert!(validate_mattermost_root_id(&over).is_err());
    }

    #[test]
    fn config_and_adapter_validation_fail_closed() {
        // Bot tokens are required and must be header-safe.
        assert!(MattermostConfig::new("https://mattermost.example.org", "").is_err());
        assert!(MattermostConfig::new("https://mattermost.example.org", "   ").is_err());
        assert!(MattermostConfig::new("https://mattermost.example.org", "bad\r\ntoken").is_err());
        assert!(MattermostConfig::new("https://mattermost.example.org", "tok-é-secret").is_err());
        assert!(
            MattermostConfig::new(
                "https://mattermost.example.org",
                "t".repeat(MAX_TOKEN_CHARS + 1)
            )
            .is_err()
        );
        assert!(MattermostConfig::new("https://mattermost.example.org", "good-token").is_ok());

        // URLs that fail closed while private access is off: plain HTTP
        // (loopback or not), private/metadata targets, non-HTTP schemes,
        // userinfo, query, and fragment.
        for bad in [
            "",
            "   ",
            "http://mattermost.example.org",
            "http://127.0.0.1:8065",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://mattermost.example.org",
            "https://user:secret@mattermost.example.org",
            "https://mattermost.example.org?token=1",
            "https://mattermost.example.org#frag",
        ] {
            assert!(MattermostConfig::new(bad, "token").is_err(), "{bad}");
        }

        // Trailing slashes are stripped from valid base URLs.
        let config =
            MattermostConfig::new("https://mattermost.example.org/", "mattermost-token").unwrap();
        assert_eq!(config.server_url(), "https://mattermost.example.org");
        assert!(!config.allow_private());
        assert!(config.has_bot_token());

        // Loopback HTTP requires the test-only private-access flag.
        let loopback = MattermostConfig::new_with_private_access(
            "http://127.0.0.1:8065",
            "mattermost-token",
            true,
        )
        .unwrap();
        assert!(loopback.allow_private());
        assert!(MattermostAdapter::new(loopback.clone()).is_ok());
        // Flipping private access back off fails closed at the builder.
        assert!(loopback.with_private_access(false).is_err());

        // Control characters in the path are rejected with a static message
        // that never echoes the URL (the parser strips CRLF, so the raw
        // input is checked).
        assert!(MattermostConfig::new("https://mattermost.example.org/a\r\nb", "t").is_err());
        let error =
            MattermostConfig::new("https://mattermost.example.org/a\u{1}b", "t").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("control characters"), "{rendered}");
        assert!(!rendered.contains("example.org"), "{rendered}");

        // Oversized base paths are rejected.
        let deep = format!(
            "https://mattermost.example.org/{}",
            "a".repeat(MATTERMOST_MAX_BASE_PATH_BYTES + 1)
        );
        assert!(MattermostConfig::new(deep, "t").is_err());
        let shallow = format!(
            "https://mattermost.example.org/{}",
            "a".repeat(MATTERMOST_MAX_BASE_PATH_BYTES - 1)
        );
        assert!(MattermostConfig::new(shallow, "t").is_ok());
    }

    #[test]
    fn debug_output_redacts_token_and_url() {
        let config = MattermostConfig::new(
            "https://mattermost.example.org",
            "mattermost-secret-token-9876543210",
        )
        .unwrap();
        let rendered = format!("{config:?}");
        assert!(
            !rendered.contains("mattermost-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains("mattermost.example.org"), "{rendered}");

        let adapter = MattermostAdapter::new(config).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(
            !rendered.contains("mattermost-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("MattermostConfig"), "{rendered}");
    }

    #[test]
    fn safe_url_for_log_keeps_only_scheme_host_and_a_media_name() {
        assert_eq!(
            safe_url_for_log("https://user:pass@github.com/owner/repo", 80),
            "https://github.com/..."
        );
        assert_eq!(
            safe_url_for_log("https://example.com/image.png?token=SECRET", 80),
            "https://example.com/.../image.png"
        );
        assert_eq!(
            safe_url_for_log("https://example.com:8443/a/b/c.png#frag", 80),
            "https://example.com:8443/.../c.png"
        );
        assert_eq!(
            safe_url_for_log("https://example.com/", 80),
            "https://example.com"
        );
        assert_eq!(
            safe_url_for_log("https://example.com", 80),
            "https://example.com"
        );
        assert_eq!(
            safe_url_for_log("file:///tmp/cache/image.png", 80),
            "/tmp/cache/image.png"
        );
    }

    #[test]
    fn safe_url_for_log_redacts_a_credential_that_masquerades_as_a_url() {
        for raw in [
            "bob:<pw>",
            "//bob:<pw>",
            "http:bob:<pw>",
            "proxy:8080/<pw>",
            "u:p@proxy",
            "http://u:p@[::1",
            "https://[",
        ] {
            assert_eq!(
                safe_url_for_log(raw, 80),
                "<unparseable URL redacted>",
                "raw accepted: {raw}"
            );
        }
        assert_eq!(safe_url_for_log("", 80), "");
        assert_eq!(safe_url_for_log("https://example.com/x", 0), "");
    }

    #[test]
    fn safe_url_for_log_bounds_the_rendered_length() {
        assert_eq!(
            safe_url_for_log("https://example.com/very/long/path/image.png", 20),
            "https://example.c..."
        );
        assert_eq!(safe_url_for_log("https://example.com/x", 3), "...");
        assert_eq!(safe_url_for_log("https://example.com/x", 2), "..");
    }

    #[tokio::test]
    async fn invalid_input_empty_and_oversized_skip_network() {
        let (address, captured) = spawn_mattermost_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);

        // Mismatched platforms never reach the network.
        let error = adapter
            .send(OutboundMessage::new("whatsapp", "abc123", "hi"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Malformed channel and root ids never reach the network.
        for channel in ["", "  ", "ABC123", "abc/123", "abc?123"] {
            let result = adapter.send_post(channel, "hi", None).await;
            assert!(result.is_err(), "channel accepted: {channel:?}");
        }
        for root in ["", "ABC123", "abc/123"] {
            let result = adapter.send_post("abc123", "hi", Some(root)).await;
            assert!(result.is_err(), "root id accepted: {root:?}");
        }

        // Oversized bodies are rejected before chunking and any network I/O.
        let oversized = "\u{1F600}".repeat(MAX_OUTBOUND_BYTES / 4 + 1);
        let error = adapter
            .send_post("abc123", &oversized, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Empty and whitespace-only bodies are no-ops.
        adapter.send_post("abc123", "", None).await.unwrap();
        adapter.send_post("abc123", "   ", None).await.unwrap();
        // Platform sends still require non-empty text before chunking.
        let result = adapter
            .send(OutboundMessage::new("mattermost", "abc123", ""))
            .await;
        assert!(result.is_err());

        // An oversized whitespace-only body fails closed with a validation
        // error instead of silently becoming a no-op.
        let oversized_whitespace = " ".repeat(MAX_OUTBOUND_BYTES + 1);
        let error = adapter
            .send_post("abc123", &oversized_whitespace, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // 32 full 4096-character chunks plus one more character stay under
        // the byte budget but exceed the chunk budget.
        let too_many_chunks = "a".repeat(MATTERMOST_MAX_MESSAGE_CHARS * MAX_OUTBOUND_CHUNKS + 1);
        let error = adapter
            .send_post("abc123", &too_many_chunks, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("chunks"), "{error}");

        // Nothing above touched the network.
        assert_eq!(captured.lock().unwrap().len(), 0);
    }

    #[test]
    fn build_posts_url_preserves_non_root_base_path() {
        let url =
            MattermostAdapter::build_posts_url("https://example.org/sub/mattermost/").unwrap();
        assert_eq!(url.scheme(), "https");
        assert_eq!(url.domain(), Some("example.org"));
        // The REST API v4 route is appended below the base path instead of
        // replacing it.
        assert_eq!(url.path(), "/sub/mattermost/api/v4/posts");
    }

    #[tokio::test]
    async fn send_posts_chunked_messages_with_optional_root_id_and_bearer() {
        let (address, captured) = spawn_mattermost_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);
        let text = "a".repeat(8_000);

        adapter
            .send(OutboundMessage::new("mattermost", "abc123", &text))
            .await
            .unwrap();

        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 2);
        for post in &posts {
            assert_eq!(post.path, "/api/v4/posts");
            assert_eq!(
                post.authorization.as_deref(),
                Some("Bearer test-mattermost-token")
            );
            assert_eq!(post.body["channel_id"], "abc123");
            // Plain sends never carry a root_id field.
            assert!(post.body.get("root_id").is_none());
        }
        assert_eq!(
            posts[0].body["message"].as_str().unwrap().chars().count(),
            MATTERMOST_MAX_MESSAGE_CHARS
        );
        assert_eq!(
            posts[1].body["message"].as_str().unwrap().chars().count(),
            8_000 - MATTERMOST_MAX_MESSAGE_CHARS
        );
        let joined: String = posts
            .iter()
            .map(|post| post.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);

        // An optional root_id threads the reply under the same bearer auth.
        adapter
            .send_post("abc123", "threaded reply", Some("root123"))
            .await
            .unwrap();
        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 3);
        assert_eq!(posts[2].body["root_id"], "root123");
        assert_eq!(posts[2].body["channel_id"], "abc123");
        assert_eq!(posts[2].body["message"], "threaded reply");
    }

    #[tokio::test]
    async fn send_surfaces_http_errors_without_leaking() {
        let (address, captured) = spawn_mattermost_mock(
            StatusCode::FORBIDDEN,
            "upstream echoed test-mattermost-token and super-secret-mattermost-body",
        )
        .await;
        let adapter = loopback_adapter(&address);

        let error = adapter
            .send_post("abc123", "hello", None)
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("403"), "{rendered}");
        assert!(!rendered.contains("test-mattermost-token"), "{rendered}");
        assert!(
            !rendered.contains("super-secret-mattermost-body"),
            "{rendered}"
        );
        assert_eq!(captured.lock().unwrap().len(), 1);
    }

    #[test]
    fn transport_detail_redacts_token_and_bounds_length() {
        // Transport details are bounded to the shared preview budget even
        // for oversized upstream strings, and never leak the token.
        let token = "tok-mattermost-secret-9876543210";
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

    #[test]
    fn oversized_channel_poll_keeps_latest_bounded_page_in_timestamp_order() {
        let config = MattermostNativeConfig::new(
            vec!["channel1".to_owned()],
            "bot",
            vec!["alice".to_owned()],
        )
        .unwrap();
        let posts: Vec<Value> = (1_i64..=70)
            .rev()
            .map(|index| {
                serde_json::json!({
                    "id": format!("post{index}"),
                    "channel_id": "channel1",
                    "user_id": "alice",
                    "message": format!("message-{index}"),
                    "create_at": index,
                    "delete_at": 0
                })
            })
            .collect();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let first = parse_channel_poll(
            &serde_json::json!({ "posts": posts }),
            "channel1",
            &config,
            now,
            0,
            &[],
        )
        .unwrap();
        assert_eq!(first.events.len(), MATTERMOST_MAX_INBOUND_POSTS);
        assert_eq!(first.max_create_at, 70);
        assert_eq!(first.events[0].message.text, "message-7");
        assert_eq!(first.events[63].message.text, "message-70");
        let seen_ids = first.processed_ids.clone();

        let second_posts: Vec<Value> = (1_i64..=70)
            .map(|index| {
                serde_json::json!({
                    "id": format!("post{index}"),
                    "channel_id": "channel1",
                    "user_id": "alice",
                    "message": format!("message-{index}"),
                    "create_at": index,
                    "delete_at": 0
                })
            })
            .collect();
        let second = parse_channel_poll(
            &serde_json::json!({ "posts": second_posts }),
            "channel1",
            &config,
            now,
            first.max_create_at,
            &seen_ids,
        )
        .unwrap();
        assert_eq!(second.events.len(), 0);
        assert_eq!(second.max_create_at, 0);
    }

    #[test]
    fn newest_first_gap_backfills_victim_across_poll_passes() {
        let adapter = MattermostAdapter::new(
            MattermostConfig::new("https://mattermost.example.org", "token").unwrap(),
        )
        .unwrap();
        let config = MattermostNativeConfig::new(
            vec!["channel1".to_owned()],
            "bot",
            vec!["victim".to_owned()],
        )
        .unwrap();
        let native = MattermostNativeLoop::new(adapter, config.clone());
        native.set_cursor(0).unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let post = |id: &str, user: &str, text: &str, create_at: i64| {
            serde_json::json!({
                "id": id,
                "channel_id": "channel1",
                "user_id": user,
                "message": text,
                "create_at": create_at,
                "delete_at": 0
            })
        };

        let newest: Vec<Value> = (102_i64..=109)
            .rev()
            .map(|create_at| {
                post(
                    &format!("post{create_at}"),
                    "mallory",
                    &format!("noise-{create_at}"),
                    create_at,
                )
            })
            .collect();
        let first = parse_channel_poll_page(
            &serde_json::json!({ "posts": newest }),
            "channel1",
            &config,
            now,
            0,
            &[],
            8,
        )
        .unwrap();
        assert!(first.events.is_empty());
        assert!(first.gap_remains(0));
        assert_eq!(first.oldest_processed_id.as_deref(), Some("post102"));
        native.apply_poll_progress("channel1", 0, None, &first);
        assert_eq!(native.cursor_for_channel("channel1").unwrap(), Some(0));
        let state = native.backfill_for_channel("channel1").unwrap();
        assert_eq!(state.before_id, "post102");
        assert_eq!(state.original_since, 0);
        assert_eq!(state.pending_max_create_at, 109);
        let backfill_url = build_posts_poll_url(
            "https://mattermost.example.org",
            "channel1",
            8,
            Some(&state.before_id),
        )
        .unwrap();
        assert!(
            backfill_url
                .query()
                .is_some_and(|query| query.contains("before=post102")),
            "{backfill_url}"
        );
        assert!(
            build_posts_poll_url(
                "https://mattermost.example.org",
                "channel1",
                8,
                Some("post/102"),
            )
            .is_err()
        );

        let older = vec![
            post("post101", "mallory", "noise-101", 101),
            post("post100", "victim", "recovered", 100),
        ];
        let second = parse_channel_poll_page(
            &serde_json::json!({ "posts": older }),
            "channel1",
            &config,
            now,
            state.original_since,
            &[],
            8,
        )
        .unwrap();
        assert_eq!(second.events.len(), 1);
        assert_eq!(second.events[0].message.sender_id, "victim");
        assert_eq!(second.events[0].message.text, "recovered");
        assert!(!second.gap_remains(state.original_since));
        native.apply_poll_progress("channel1", 0, Some(state), &second);
        assert_eq!(native.cursor_for_channel("channel1").unwrap(), Some(109));
        assert!(native.backfill_for_channel("channel1").is_none());
    }

    #[tokio::test]
    async fn newest_first_gap_dispatches_victim_across_live_poll_passes() {
        let state = BackfillPollState {
            queries: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route(
                "/api/v4/channels/{channel_id}/posts",
                axum::routing::get(backfill_poll),
            )
            .with_state(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("backfill mock binds a loopback port");
        let address = listener
            .local_addr()
            .expect("backfill mock reports its address");
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("backfill mock serves until the test ends");
        });

        let adapter = MattermostAdapter::new(
            MattermostConfig::new_with_private_access(
                format!("http://127.0.0.1:{}", address.port()),
                "test-mattermost-token",
                true,
            )
            .expect("loopback mattermost config is valid"),
        )
        .expect("loopback mattermost adapter is valid");
        let config = MattermostNativeConfig::new(
            vec!["channel1".to_owned()],
            "bot",
            vec!["victim".to_owned()],
        )
        .expect("native mattermost config is valid")
        .with_poll_interval(std::time::Duration::from_millis(1))
        .expect("poll interval is valid");
        let native = MattermostNativeLoop::new(adapter, config);
        native.set_cursor(0).expect("replay cursor is valid");
        let native_for_assert = native.clone();

        let (message_tx, mut message_rx) = tokio::sync::mpsc::unbounded_channel();
        let handler = move |message: InboundMessage| {
            let message_tx = message_tx.clone();
            async move {
                let _ = message_tx.send(message);
                Ok::<Option<String>, HermesError>(None)
            }
        };
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });

        let message = tokio::time::timeout(std::time::Duration::from_secs(5), message_rx.recv())
            .await
            .expect("victim dispatch timeout")
            .expect("victim dispatch");
        assert_eq!(message.sender_id, "victim");
        assert_eq!(message.text, "recovered");

        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if native_for_assert
                    .cursor_for_channel("channel1")
                    .expect("channel cursor")
                    == Some(109)
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("backfill cursor advance timeout");

        shutdown_tx.send(true).expect("shutdown receiver exists");
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .expect("loop shutdown timeout")
            .expect("loop task");
        assert!(result.is_ok(), "{result:?}");

        let queries = state.queries.lock().expect("mock query log").clone();
        assert!(
            queries
                .iter()
                .any(|query| query.get("before").map(String::as_str) == Some("post102"))
        );
    }

    #[test]
    fn channel_cursors_advance_independently() {
        let adapter = MattermostAdapter::new(
            MattermostConfig::new("https://mattermost.example.org", "token").unwrap(),
        )
        .unwrap();
        let config = MattermostNativeConfig::new(
            vec!["channela".to_owned(), "channelb".to_owned()],
            "bot",
            vec!["alice".to_owned()],
        )
        .unwrap();
        let native = MattermostNativeLoop::new(adapter, config);
        native.set_cursor(10).unwrap();
        native.set_cursor_for_channel("channela", 20).unwrap();
        assert_eq!(native.cursor_for_channel("channela").unwrap(), Some(20));
        assert_eq!(native.cursor_for_channel("channelb").unwrap(), Some(10));
        assert_eq!(native.cursor(), 10);
    }

    #[test]
    fn cold_start_watermarks_missing_cursors_but_preserves_explicit_zero() {
        let build = || {
            let adapter = MattermostAdapter::new(
                MattermostConfig::new("https://mattermost.example.org", "token").unwrap(),
            )
            .unwrap();
            let config = MattermostNativeConfig::new(
                vec!["channel1".to_owned()],
                "bot",
                vec!["alice".to_owned()],
            )
            .unwrap();
            MattermostNativeLoop::new(adapter, config)
        };
        let cold = build();
        let before = OffsetDateTime::now_utc()
            .unix_timestamp()
            .saturating_mul(1_000);
        cold.initialize_missing_cursors();
        assert!(cold.cursor() >= before);

        let replay = build();
        replay.set_cursor(0).unwrap();
        replay.initialize_missing_cursors();
        assert_eq!(replay.cursor(), 0);
    }

    /// Parse a full page of non-deleted records with no dispatchable message.
    ///
    /// Every record is rejected before cursor advancement, so the page has no
    /// structurally valid pagination anchor even though the server returned a
    /// full page.
    fn anchorless_full_page(
        config: &MattermostNativeConfig,
        now: OffsetDateTime,
        since: i64,
    ) -> MattermostChannelPoll {
        let posts: Vec<Value> = (0_i64..8)
            .map(|index| {
                serde_json::json!({
                    "id": format!("malformed{index}"),
                    "channel_id": "channel1",
                    "user_id": "alice",
                    "create_at": 70 + index,
                    "delete_at": 0
                })
            })
            .collect();
        parse_channel_poll_page(
            &serde_json::json!({ "posts": posts }),
            "channel1",
            config,
            now,
            since,
            &[],
            8,
        )
        .unwrap()
    }

    #[test]
    fn anchorless_full_page_on_initial_poll_keeps_cursor_pinned() {
        let adapter = MattermostAdapter::new(
            MattermostConfig::new("https://mattermost.example.org", "token").unwrap(),
        )
        .unwrap();
        let config = MattermostNativeConfig::new(
            vec!["channel1".to_owned()],
            "bot",
            vec!["alice".to_owned()],
        )
        .unwrap();
        let native = MattermostNativeLoop::new(adapter, config.clone());
        native.set_cursor(0).unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let anchorless = anchorless_full_page(&config, now, 0);
        assert!(anchorless.page_full);
        assert!(anchorless.oldest_processed_id.is_none());
        assert!(anchorless.oldest_processed_create_at.is_none());
        assert_eq!(anchorless.max_create_at, 0);
        assert_eq!(anchorless.processed_ids.len(), 0);
        assert_eq!(anchorless.events.len(), 0);
        assert!(anchorless.gap_remains(0));

        native.apply_poll_progress("channel1", 0, None, &anchorless);
        assert_eq!(
            native.cursor_for_channel("channel1").unwrap(),
            Some(0),
            "anchorless initial page must not advance the public cursor"
        );
        assert!(native.backfill_for_channel("channel1").is_none());
    }

    #[test]
    fn anchorless_full_page_during_backfill_keeps_cursor_pinned() {
        let adapter = MattermostAdapter::new(
            MattermostConfig::new("https://mattermost.example.org", "token").unwrap(),
        )
        .unwrap();
        let config = MattermostNativeConfig::new(
            vec!["channel1".to_owned()],
            "bot",
            vec!["alice".to_owned()],
        )
        .unwrap();
        let native = MattermostNativeLoop::new(adapter, config.clone());
        native.set_cursor(0).unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let post = |id: &str, user: &str, text: &str, create_at: i64| {
            serde_json::json!({
                "id": id,
                "channel_id": "channel1",
                "user_id": user,
                "message": text,
                "create_at": create_at,
                "delete_at": 0
            })
        };

        let newest: Vec<Value> = (73_i64..=80)
            .rev()
            .map(|create_at| {
                post(
                    &format!("post{create_at}"),
                    "mallory",
                    &format!("noise-{create_at}"),
                    create_at,
                )
            })
            .collect();
        let first = parse_channel_poll_page(
            &serde_json::json!({ "posts": newest }),
            "channel1",
            &config,
            now,
            0,
            &[],
            8,
        )
        .unwrap();
        assert!(first.page_full);
        assert!(first.gap_remains(0));
        native.apply_poll_progress("channel1", 0, None, &first);
        let state = native.backfill_for_channel("channel1").unwrap();
        assert_eq!(state.before_id, "post73");
        assert_eq!(state.original_since, 0);
        assert_eq!(state.pending_max_create_at, 80);
        assert_eq!(native.cursor_for_channel("channel1").unwrap(), Some(0));

        // The server returns another full page, but none of its records is
        // dispatchable or offers a usable anchor, so no safe `before` value
        // exists for the next page.
        let anchorless = anchorless_full_page(&config, now, 0);
        native.apply_poll_progress("channel1", 0, Some(state), &anchorless);
        assert_eq!(
            native.cursor_for_channel("channel1").unwrap(),
            Some(0),
            "anchorless full page must never jump the public cursor past unfetched posts"
        );
        let held = native
            .backfill_for_channel("channel1")
            .expect("anchorless full page must preserve the backfill gap");
        assert_eq!(held.before_id, "post73");
        assert_eq!(held.original_since, 0);
        assert_eq!(held.pending_max_create_at, 80);
        assert_eq!(held.pages_remaining, MATTERMOST_MAX_BACKFILL_PAGES);
    }

    #[tokio::test]
    async fn backfill_beyond_per_pass_budget_continues_without_skipping_victim() {
        // Ten real newest-first pages of eight posts each (80 posts total).
        // Allowed `victim` posts are every tenth post plus post5; the noise is
        // posted by the denied user `mallory`. The allowed posts straddle the
        // 8-page per-pass budget boundary: post10 arrives on the last page of
        // the first pass and post5 on the first page of the resumed pass.
        let allowed_create_ats = [5_i64, 10, 20, 30, 40, 50, 60, 70, 80];
        let posts: Vec<Value> = (1_i64..=80)
            .rev()
            .map(|create_at| {
                let allowed = allowed_create_ats.contains(&create_at);
                serde_json::json!({
                    "id": format!("post{create_at}"),
                    "channel_id": "channel1",
                    "user_id": if allowed { "victim" } else { "mallory" },
                    "message": format!("post{create_at}"),
                    "create_at": create_at,
                    "delete_at": 0
                })
            })
            .collect();
        let expected: HashSet<String> = allowed_create_ats
            .iter()
            .map(|create_at| format!("post{create_at}"))
            .collect();
        assert_eq!(expected.len(), 9, "expected allowed victim posts");

        let state = MultiPagePollState {
            posts: Arc::new(posts),
            queries: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route(
                "/api/v4/channels/{channel_id}/posts",
                axum::routing::get(multi_page_poll),
            )
            .with_state(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("multi-page mock binds a loopback port");
        let address = listener
            .local_addr()
            .expect("multi-page mock reports its address");
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("multi-page mock serves until the test ends");
        });

        let adapter = MattermostAdapter::new(
            MattermostConfig::new_with_private_access(
                format!("http://127.0.0.1:{}", address.port()),
                "test-mattermost-token",
                true,
            )
            .expect("loopback mattermost config is valid"),
        )
        .expect("loopback mattermost adapter is valid");
        let config = MattermostNativeConfig::new(
            vec!["channel1".to_owned()],
            "bot",
            vec!["victim".to_owned()],
        )
        .expect("native mattermost config is valid")
        .with_poll_interval(std::time::Duration::from_millis(1))
        .expect("poll interval is valid");
        let native = MattermostNativeLoop::new(adapter, config);
        native.set_cursor(0).expect("replay cursor is valid");
        let native_for_assert = native.clone();

        let delivered: Arc<Mutex<Vec<(String, i64)>>> = Arc::new(Mutex::new(Vec::new()));
        let delivered_for_handler = delivered.clone();
        let native_for_handler = native.clone();
        let handler = move |message: InboundMessage| {
            let delivered = delivered_for_handler.clone();
            let cursor = native_for_handler
                .cursor_for_channel(&message.channel_id)
                .expect("channel cursor")
                .expect("initialized channel cursor");
            async move {
                delivered
                    .lock()
                    .expect("delivery log is not poisoned")
                    .push((message.text, cursor));
                Ok::<Option<String>, HermesError>(None)
            }
        };
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let task = tokio::spawn(async move { native.run(shutdown_rx, handler).await });

        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if native_for_assert
                    .cursor_for_channel("channel1")
                    .expect("channel cursor")
                    == Some(80)
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("backfill completion timeout");

        shutdown_tx.send(true).expect("shutdown receiver exists");
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .expect("loop shutdown timeout")
            .expect("loop task");
        assert!(result.is_ok(), "{result:?}");

        let delivered = delivered.lock().expect("delivery log").clone();
        let delivered_ids: Vec<String> = delivered.iter().map(|(text, _)| text.clone()).collect();
        let delivered_set: HashSet<String> = delivered_ids.iter().cloned().collect();
        let mut delivered_sorted = delivered_ids;
        delivered_sorted.sort();
        let mut expected_sorted: Vec<String> = expected.iter().cloned().collect();
        expected_sorted.sort();
        assert_eq!(
            delivered_set, expected,
            "every allowed post must be delivered"
        );
        assert_eq!(
            delivered_sorted, expected_sorted,
            "complete non-duplicate delivery set"
        );
        assert!(
            delivered.iter().all(|(_, cursor)| *cursor == 0),
            "public cursor must stay pinned until the whole backfill completes"
        );
        assert!(native_for_assert.backfill_for_channel("channel1").is_none());
        assert_eq!(
            native_for_assert.cursor_for_channel("channel1").unwrap(),
            Some(80)
        );

        let queries = state.queries.lock().expect("mock query log").clone();
        let before_queries: Vec<&str> = queries
            .iter()
            .filter_map(|query| query.get("before").map(String::as_str))
            .collect();
        for anchor in [
            "post73", "post65", "post57", "post49", "post41", "post33", "post25", "post17",
            "post9", "post1",
        ] {
            assert!(
                before_queries.contains(&anchor),
                "backfill never requested {anchor}: {before_queries:?}"
            );
        }
    }
}
