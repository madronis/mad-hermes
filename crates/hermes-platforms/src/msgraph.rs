//! Microsoft Graph / Teams adapter.
//!
//! [`MsGraphAdapter`] consumes Microsoft Graph change notifications for Teams
//! chats and channels and sends plain-text messages back through the Graph
//! API:
//!
//! - subscription validation: [`MsGraphAdapter::validate_subscription_token`]
//!   bounds and sanitizes the `validationToken` echoed back to Graph so the
//!   value can never be abused for response-splitting or XSS;
//! - notification authentication: [`MsGraphAdapter::verify_client_state`]
//!   compares `clientState` values in constant time, and
//!   [`MsGraphAdapter::parse_notification_messages`] requires a matching
//!   `clientState` on every notification item before trusting it;
//! - sender authorization through a [`hermes_security::PairingGate`];
//! - outbound delivery: [`PlatformAdapter::send`] chunks long text at 4000
//!   characters and POSTs each chunk as a safe plain-text message
//!   (`body.contentType = "text"`, never HTML) to the Graph API with a bearer
//!   token, redirects disabled, and an SSRF-validated, address-pinned
//!   connection. Outbound text is bounded to 256 KiB across at most 32 chunks,
//!   and the pinned client is reused for every chunk of one send batch.

use std::fmt;
use std::sync::Arc;

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use serde_json::Value;
use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, UtcOffset};
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    PairingAuth, pinned_http_client, post_bearer_json, resolve_and_validate,
    validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
const MSGRAPH_PLATFORM: &str = "msgraph";

/// Default Microsoft Graph REST API base URL.
const DEFAULT_MSGRAPH_API_BASE: &str = "https://graph.microsoft.com/v1.0";

/// Microsoft Graph chat message length limit, in characters.
const MSGRAPH_MAX_TEXT_CHARS: usize = 4_000;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum accepted subscription `validationToken` length, in characters.
#[cfg(test)]
const MAX_VALIDATION_TOKEN_CHARS: usize = 512;

/// Maximum tenant id length, in characters.
const MAX_TENANT_ID_CHARS: usize = 128;

/// Maximum channel/chat resource id length, in characters.
const MAX_CHANNEL_ID_CHARS: usize = 512;

/// Maximum short secret length, in characters.
const MAX_SECRET_CHARS: usize = 1024;

/// Maximum Graph access-token length, in characters.
const MAX_ACCESS_TOKEN_CHARS: usize = 16_384;

/// Configuration for the Microsoft Graph adapter.
///
/// Secrets are held in [`Zeroizing`] buffers and the [`Debug`] implementation
/// redacts every credential. The base URL is validated with
/// [`SsrfPolicy::validate_url`]; loopback targets require the test-only
/// `allow_private` flag.
#[derive(Clone)]
pub struct MsGraphConfig {
    /// Validated Graph API base URL without a trailing slash.
    api_base: String,
    /// Entra (Azure AD) tenant id, informational and validated.
    tenant_id: String,
    /// Graph API bearer token.
    access_token: Zeroizing<String>,
    /// Shared subscription `clientState` secret.
    client_state: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl MsGraphConfig {
    /// Construct a configuration with the default Graph API base URL.
    pub fn new(
        tenant_id: impl Into<String>,
        access_token: impl Into<String>,
        client_state: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::with_private_access(
            DEFAULT_MSGRAPH_API_BASE,
            tenant_id,
            access_token,
            client_state,
            false,
        )
    }

    /// Construct a configuration with a custom Graph API base URL.
    ///
    /// The base URL is validated by [`SsrfPolicy::validate_url`]; private and
    /// loopback hosts are refused.
    pub fn with_api_base(
        api_base: impl Into<String>,
        tenant_id: impl Into<String>,
        access_token: impl Into<String>,
        client_state: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::with_private_access(api_base, tenant_id, access_token, client_state, false)
    }

    /// Construct a configuration with explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; scheme
    /// and embedded-credential checks still apply.
    pub fn with_private_access(
        api_base: impl Into<String>,
        tenant_id: impl Into<String>,
        access_token: impl Into<String>,
        client_state: impl Into<String>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(api_base, allow_private)?;
        let tenant_id = validate_tenant_id(&tenant_id.into())?;
        let access_token = Zeroizing::new(validate_secret(
            "Microsoft Graph access token",
            &access_token.into(),
            MAX_ACCESS_TOKEN_CHARS,
        )?);
        let client_state = Zeroizing::new(validate_secret(
            "Microsoft Graph client state",
            &client_state.into(),
            MAX_SECRET_CHARS,
        )?);
        Ok(Self {
            api_base,
            tenant_id,
            access_token,
            client_state,
            allow_private,
        })
    }

    /// Validated Graph API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Entra tenant id.
    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }
}

impl fmt::Debug for MsGraphConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MsGraphConfig")
            .field("api_base", &self.api_base)
            .field("tenant_id", &self.tenant_id)
            .field("access_token", &"[REDACTED]")
            .field("client_state", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Graph API base URL.
fn normalize_api_base(raw: impl Into<String>, allow_private: bool) -> HermesResult<String> {
    let raw = raw.into();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "Microsoft Graph API base URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| crate::sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "Microsoft Graph API base URL must not contain a query or fragment".to_owned(),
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
            "Microsoft Graph API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate the Entra tenant id (GUID or domain form).
fn validate_tenant_id(raw: &str) -> HermesResult<String> {
    validate_identity_field("Microsoft Graph tenant id", raw, MAX_TENANT_ID_CHARS)?;
    let trimmed = raw.trim();
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'.')
    {
        return Err(HermesError::Validation(
            "Microsoft Graph tenant id must contain only ASCII letters, digits, '-', '.'"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a non-empty, bounded, control-character-free secret.
fn validate_secret(kind: &str, raw: &str, max_chars: usize) -> HermesResult<String> {
    validate_identity_field(kind, raw, max_chars)?;
    Ok(raw.to_owned())
}

/// Maximum bytes accepted for one Teams file download.
pub const MAX_TEAMS_FILE_BYTES: usize = 25 * 1024 * 1024;

const SHAREPOINT_HOST_SUFFIXES: &[&str] = &[
    ".sharepoint.com",
    ".sharepoint.us",
    ".sharepoint-mil.us",
    ".sharepoint.cn",
];

/// Host-scoped token source for Teams file downloads.
///
/// Certificate and managed-identity implementations can supply app-only tokens
/// without exposing their credentials to the adapter. The returned token is
/// zeroized when dropped and is never included in diagnostics.
#[async_trait]
pub trait TeamsFileTokenProvider: Send + Sync {
    /// Obtain an app-only token for `scope_host`, optionally in `tenant_id`.
    ///
    /// # Errors
    ///
    /// Returns an authentication error when the provider cannot issue a token.
    async fn access_token(
        &self,
        scope_host: &str,
        tenant_id: Option<&str>,
    ) -> HermesResult<Zeroizing<String>>;
}

#[derive(Debug)]
struct FileDownloadFailure {
    status: Option<reqwest::StatusCode>,
    message: String,
}

impl FileDownloadFailure {
    fn transport(error: impl std::fmt::Display) -> Self {
        Self {
            status: None,
            message: error.to_string(),
        }
    }

    fn into_hermes(self) -> HermesError {
        HermesError::Provider(self.message)
    }
}

/// Microsoft Graph / Teams adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct MsGraphAdapter {
    /// Validated configuration.
    config: MsGraphConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    file_token_provider: Option<Arc<dyn TeamsFileTokenProvider>>,
}

impl MsGraphAdapter {
    /// Construct an adapter from a validated configuration and pairing
    /// material (a [`hermes_security::PairingGate`] or a raw secret).
    pub fn new(config: MsGraphConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            file_token_provider: None,
        })
    }

    /// Attach a certificate or managed-identity token provider for file downloads.
    #[must_use]
    pub fn with_file_token_provider(mut self, provider: Arc<dyn TeamsFileTokenProvider>) -> Self {
        self.file_token_provider = Some(provider);
        self
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &MsGraphConfig {
        &self.config
    }

    /// Validate a Graph subscription `validationToken` before echoing it back.
    ///
    /// Graph/Teams subscription creation sends a token that the webhook must
    /// return as the response body. The token is trimmed, bounded to 512
    /// characters, and rejected when it contains control characters or
    /// HTML-significant characters (`<`, `>`, `&`, quotes, backtick) so the
    /// echo can never be abused for XSS or response splitting.
    #[allow(clippy::unused_self)]
    pub fn validate_subscription_token(&self, validation_token: &str) -> HermesResult<String> {
        crate::webhook::validate_echo_token(validation_token).map_err(|error| {
            HermesError::Validation(format!("subscription validation token {}", error.message()))
        })
    }

    /// Constant-time comparison of a notification `clientState` against the
    /// configured secret.
    pub fn verify_client_state(&self, provided: &str) -> bool {
        verify_client_state(self.config.client_state.as_bytes(), provided)
    }

    /// Extract chat/channel messages from a Graph change-notification batch.
    ///
    /// A `value` array larger than
    /// [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] is rejected with
    /// [`HermesError::Validation`] before any item is inspected.
    pub fn parse_notification_messages(
        &self,
        payload: &Value,
    ) -> HermesResult<Vec<InboundMessage>> {
        if let Some(items) = payload.get("value").and_then(Value::as_array) {
            if items.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
                return Err(HermesError::Validation(format!(
                    "Microsoft Graph notification batch exceeds {} inspected items",
                    crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
                )));
            }
            for item in items {
                let provided = item
                    .get("clientState")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !self.verify_client_state(provided) {
                    tracing::warn!("rejected Microsoft Graph notification: clientState mismatch");
                    return Err(HermesError::Security(
                        "Microsoft Graph notification rejected: clientState mismatch".to_owned(),
                    ));
                }
            }
        }
        Ok(parse_notifications(payload, Some(&self.config.tenant_id))
            .into_iter()
            .filter_map(|message| message.into_inbound_message(MSGRAPH_PLATFORM))
            .collect())
    }

    /// Authorize an inbound Microsoft Graph message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(MSGRAPH_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{MSGRAPH_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(MSGRAPH_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(MSGRAPH_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(MSGRAPH_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(MSGRAPH_PLATFORM, sender_id, code)
    }

    /// Resource path of the message endpoint for a chat or channel id.
    ///
    /// Ids shaped `teams/{team-id}/channels/{channel-id}` post to the Teams
    /// channel message endpoint; every other id posts to the chat message
    /// endpoint `/chats/{chat-id}/messages`.
    fn message_url(&self, channel: &str) -> String {
        if channel.starts_with("teams/") {
            format!("{}/{channel}/messages", self.config.api_base)
        } else {
            format!("{}/chats/{channel}/messages", self.config.api_base)
        }
    }

    /// POST one plain-text message chunk to a pre-resolved, address-pinned
    /// Graph API endpoint.
    async fn post_chat_message(
        &self,
        client: &reqwest::Client,
        url: &str,
        content: &str,
    ) -> HermesResult<()> {
        let payload = serde_json::json!({
            "body": { "contentType": "text", "content": content },
        });
        post_bearer_json(
            client,
            url,
            self.config.access_token.as_str(),
            &payload,
            "Microsoft Graph message POST",
        )
        .await
    }

    /// Download one Teams file through an SSRF-validated, address-pinned client.
    ///
    /// The file token provider is consulted only for HTTPS SharePoint hosts.
    /// A pre-authorized `tempauth` URL is retried without a bearer if a supplied
    /// token receives HTTP 401 or 403. Response bodies are capped at
    /// [`MAX_TEAMS_FILE_BYTES`].
    pub async fn download_shared_file(
        &self,
        raw_url: &str,
        tenant_id: Option<&str>,
    ) -> HermesResult<Vec<u8>> {
        if let Some(tenant_id) = tenant_id {
            let _ = validate_tenant_id(tenant_id)?;
        }
        let (url, addrs) = resolve_and_validate(raw_url, self.config.allow_private).await?;
        let sharepoint = url.scheme() == "https" && url.host_str().is_some_and(is_sharepoint_host);
        let bearer = if sharepoint {
            match &self.file_token_provider {
                Some(provider) => {
                    let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
                    Some(provider.access_token(&host, tenant_id).await.map_err(|_| {
                        HermesError::Provider(
                            "Teams file token provider could not issue an access token".to_owned(),
                        )
                    })?)
                }
                None => None,
            }
        } else {
            None
        };
        let first = self
            .fetch_file_once(&url, &addrs, bearer.as_ref().map(|token| token.as_str()))
            .await;
        match first {
            Err(failure)
                if bearer.is_some()
                    && has_tempauth(&url)
                    && matches!(
                        failure.status,
                        Some(reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN)
                    ) =>
            {
                self.fetch_file_once(&url, &addrs, None)
                    .await
                    .map_err(FileDownloadFailure::into_hermes)
            }
            Ok(bytes) => Ok(bytes),
            Err(failure) => Err(failure.into_hermes()),
        }
    }

    async fn fetch_file_once(
        &self,
        url: &url::Url,
        addrs: &[std::net::SocketAddr],
        bearer: Option<&str>,
    ) -> Result<Vec<u8>, FileDownloadFailure> {
        let client =
            pinned_http_client(url.domain(), addrs).map_err(FileDownloadFailure::transport)?;
        let mut request = client.get(url.as_str());
        if let Some(token) = bearer {
            request = request.bearer_auth(token);
        }
        let mut response = request.send().await.map_err(|error| {
            FileDownloadFailure::transport(format!(
                "Teams file download transport failure: {}",
                crate::scrub_error_preview(
                    &error.without_url().to_string(),
                    bearer.unwrap_or_default()
                )
            ))
        })?;
        let status = response.status();
        if !status.is_success() {
            return Err(FileDownloadFailure {
                status: Some(status),
                message: format!("Teams file download returned HTTP {status}"),
            });
        }
        if response
            .content_length()
            .is_some_and(|length| length > u64::try_from(MAX_TEAMS_FILE_BYTES).unwrap_or(u64::MAX))
        {
            return Err(FileDownloadFailure::transport(format!(
                "Teams file exceeds the {MAX_TEAMS_FILE_BYTES}-byte limit"
            )));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|error| {
            FileDownloadFailure::transport(format!(
                "Teams file download read failure: {}",
                crate::scrub_error_preview(
                    &error.without_url().to_string(),
                    bearer.unwrap_or_default()
                )
            ))
        })? {
            if bytes.len().saturating_add(chunk.len()) > MAX_TEAMS_FILE_BYTES {
                return Err(FileDownloadFailure::transport(format!(
                    "Teams file exceeds the {MAX_TEAMS_FILE_BYTES}-byte limit"
                )));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }
}

impl fmt::Debug for MsGraphAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MsGraphAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for MsGraphAdapter {
    fn platform(&self) -> &str {
        MSGRAPH_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, MSGRAPH_PLATFORM)?;
        let channel = validate_channel_id(&msg.channel_id)?;
        if msg.text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "Microsoft Graph outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        let chunks = chunk_platform_text(&msg.text, MSGRAPH_MAX_TEXT_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "Microsoft Graph outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        // Every chunk posts to the same Graph endpoint, so resolve and pin once
        // for the whole batch instead of per chunk.
        let target = self.message_url(channel);
        let (url, addrs) = resolve_and_validate(&target, self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            self.post_chat_message(&client, url.as_str(), chunk).await?;
        }
        Ok(())
    }
}

fn is_sharepoint_host(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    SHAREPOINT_HOST_SUFFIXES
        .iter()
        .any(|suffix| host.ends_with(suffix))
}

fn has_tempauth(url: &url::Url) -> bool {
    url.query_pairs()
        .any(|(key, _)| key.eq_ignore_ascii_case("tempauth"))
}

/// Constant-time verification of one Microsoft Graph `clientState` value.
#[must_use]
pub fn verify_client_state(secret: &[u8], provided: &str) -> bool {
    Redactor::constant_time_eq(provided.as_bytes(), secret)
}

/// Parse Graph change-notification messages with optional tenant filtering.
///
/// A `value` array larger than
/// [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] yields an empty vector
/// without inspecting items. Items without bounded text or a bounded event id
/// are skipped. The notification text a model reads arrives whole up to the
/// tool-result limit and, past it, as both ends around a visible, counted
/// notice - never silently dropped for its size or cut without a marker.
#[must_use]
pub fn parse_notifications(
    payload: &Value,
    expected_tenant_id: Option<&str>,
) -> Vec<crate::webhook::InboundWebhook> {
    let mut messages = Vec::new();
    let Some(items) = payload.get("value").and_then(Value::as_array) else {
        return messages;
    };
    if items.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS {
        return messages;
    }
    for item in items {
        if let Some(expected) = expected_tenant_id {
            let reporting = notification_str(item, &["tenantId", "tenant_id"]).map(str::trim);
            if !reporting.is_some_and(|tenant| tenant.eq_ignore_ascii_case(expected)) {
                continue;
            }
        }
        let resource = item.get("resourceData").unwrap_or(item);
        let Some(text) = crate::webhook::agent_payload_text(
            resource
                .pointer("/body/content")
                .or_else(|| resource.get("content"))
                .or_else(|| item.get("text")),
        ) else {
            continue;
        };
        let Some(event_id) = crate::webhook::bounded_event_id_value(
            resource
                .get("id")
                .or_else(|| item.get("id"))
                .or_else(|| item.get("eventId"))
                .or_else(|| item.get("event_id")),
        ) else {
            continue;
        };
        let channel_id = crate::webhook::sender_value(
            resource
                .get("chatId")
                .or_else(|| resource.get("channelId"))
                .or_else(|| resource.get("conversationId"))
                .or_else(|| item.get("chat_id")),
        );
        let sender_id = crate::webhook::sender_value(
            resource
                .pointer("/from/user/id")
                .or_else(|| resource.pointer("/from/id"))
                .or_else(|| resource.get("senderId"))
                .or_else(|| item.get("sender_id")),
        );
        let raw_chat_type = resource
            .get("chatType")
            .or_else(|| resource.get("chat_type"))
            .or_else(|| item.get("chatType"))
            .and_then(Value::as_str);
        messages.push(crate::webhook::InboundWebhook {
            sender_id,
            channel_id,
            chat_type: crate::webhook::session_chat_type(raw_chat_type),
            reported_chat_type: crate::webhook::reported_chat_type(raw_chat_type),
            event_id: Some(event_id),
            text,
            timestamp: notification_timestamp(resource.get("createdDateTime")),
        });
        if messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES {
            break;
        }
    }
    messages
}

/// First string field of `value` named by `keys`.
fn notification_str<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| value.get(*key).and_then(Value::as_str))
}

/// Parse an ISO-8601 `createdDateTime`, falling back to the current time.
fn notification_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    raw.and_then(Value::as_str)
        .and_then(|text| OffsetDateTime::parse(text, &Rfc3339).ok())
        .map_or_else(OffsetDateTime::now_utc, |stamp| {
            stamp.to_offset(UtcOffset::UTC)
        })
}

/// Validate a Teams chat/channel resource id used inside the request path.
///
/// Accepts either one slash-free Teams id segment or exactly
/// `teams/{team-id}/channels/{channel-id}`. Each id segment is bounded by the
/// overall length limit and restricted to URL-path-safe ASCII without
/// traversal, whitespace, query, or fragment characters.
fn validate_channel_id(raw: &str) -> HermesResult<&str> {
    let channel = raw.trim();
    if channel.is_empty() {
        return Err(HermesError::Validation(
            "Microsoft Graph channel id must not be empty".to_owned(),
        ));
    }
    if channel.chars().count() > MAX_CHANNEL_ID_CHARS {
        return Err(HermesError::Validation(format!(
            "Microsoft Graph channel id must be at most {MAX_CHANNEL_ID_CHARS} characters"
        )));
    }
    if channel.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "Microsoft Graph channel id must not contain control characters".to_owned(),
        ));
    }
    if channel.contains("..") {
        return Err(HermesError::Validation(
            "Microsoft Graph channel id must not contain path traversal".to_owned(),
        ));
    }
    if is_valid_channel_id_segment(channel) {
        return Ok(channel);
    }

    let mut segments = channel.split('/');
    match (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) {
        (Some("teams"), Some(team_id), Some("channels"), Some(channel_id), None)
            if is_valid_channel_id_segment(team_id)
                && is_valid_channel_id_segment(channel_id) =>
        {
            Ok(channel)
        }
        _ => Err(HermesError::Validation(
            "Microsoft Graph channel id must be a single id segment or teams/{team-id}/channels/{channel-id}"
                .to_owned(),
        )),
    }
}

/// Whether one Teams id segment can be safely embedded in a URL path.
fn is_valid_channel_id_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && !segment.contains("..")
        && segment.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(byte, b':' | b'@' | b'.' | b'_' | b'-' | b';' | b'=' | b',')
        })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use crate::testutil::MockServer;
    use axum::http::StatusCode;
    use serde_json::json;

    /// Adapter wired to the default (public) Graph API base URL.
    fn default_adapter() -> MsGraphAdapter {
        let config = MsGraphConfig::new(
            "11111111-2222-3333-4444-555555555555",
            "graph-access-token",
            "client-state-secret",
        )
        .unwrap();
        MsGraphAdapter::new(config, "pairing-secret-value").unwrap()
    }

    /// Adapter wired to a loopback mock server (private targets allowed).
    fn loopback_adapter(server: &MockServer) -> MsGraphAdapter {
        let config = MsGraphConfig::with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "11111111-2222-3333-4444-555555555555",
            "graph-access-token",
            "client-state-secret",
            true,
        )
        .unwrap();
        MsGraphAdapter::new(config, "pairing-secret-value").unwrap()
    }

    #[test]
    fn teams_file_hosts_and_tempauth_queries_are_classified_exactly() {
        for host in [
            "tenant.sharepoint.com",
            "TENANT.SHAREPOINT.US.",
            "tenant.sharepoint-mil.us",
            "tenant.sharepoint.cn",
        ] {
            assert!(is_sharepoint_host(host), "{host}");
        }
        for host in [
            "sharepoint.com",
            "evilsharepoint.com",
            "tenant.sharepoint.com.evil.example",
            "localhost",
        ] {
            assert!(!is_sharepoint_host(host), "{host}");
        }
        assert!(has_tempauth(
            &url::Url::parse("https://tenant.sharepoint.com/file?TempAuth=opaque").unwrap()
        ));
        assert!(!has_tempauth(
            &url::Url::parse("https://tenant.sharepoint.com/file?other=tempauth").unwrap()
        ));
    }

    #[tokio::test]
    async fn teams_file_download_is_bounded_pinned_and_hides_error_secrets() {
        use axum::http::StatusCode;
        use axum::routing::get;

        let app = axum::Router::new()
            .route("/file", get(|| async { "file-body" }))
            .route(
                "/denied",
                get(|| async {
                    (
                        StatusCode::FORBIDDEN,
                        "graph-access-token should never be reflected",
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let config = MsGraphConfig::with_private_access(
            format!("http://{address}"),
            "tenant",
            "graph-access-token",
            "client-state-secret",
            true,
        )
        .unwrap();
        let adapter = MsGraphAdapter::new(config, "pairing-secret-value").unwrap();

        let bytes = adapter
            .download_shared_file(&format!("http://{address}/file"), None)
            .await
            .unwrap();
        assert_eq!(bytes, b"file-body");
        let error = adapter
            .download_shared_file(&format!("http://{address}/denied"), None)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("403"), "{error}");
        assert!(!error.contains("graph-access-token"), "{error}");
        server.abort();
    }

    #[test]
    fn msgraph_config_validation_and_ssrf() {
        assert!(MsGraphConfig::new("", "t", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "t", "").is_err());
        assert!(MsGraphConfig::new("bad tenant!", "t", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "bad\n token", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "a".repeat(2_500), "c").is_ok());
        assert!(MsGraphConfig::new("tenant", "a".repeat(MAX_ACCESS_TOKEN_CHARS), "c").is_ok());
        assert!(MsGraphConfig::new("tenant", "a".repeat(MAX_ACCESS_TOKEN_CHARS + 1), "c").is_err());
        assert!(MsGraphConfig::new("tenant", "t", "c".repeat(MAX_SECRET_CHARS + 1)).is_err());
        assert!(MsGraphConfig::with_api_base("http://127.0.0.1:9", "tenant", "t", "c").is_err());
        assert!(
            MsGraphConfig::with_private_access("http://127.0.0.1:9", "tenant", "t", "c", true)
                .is_ok()
        );

        let config = MsGraphConfig::new("tenant", "t", "c").unwrap();
        assert_eq!(config.api_base(), "https://graph.microsoft.com/v1.0");
        assert_eq!(config.tenant_id(), "tenant");
        assert!(!config.allows_private_targets());
    }

    #[test]
    fn api_base_rejects_non_loopback_http_query_and_fragment() {
        for raw in ["http://graph.microsoft.com/v1.0", "http://192.168.1.5/v1.0"] {
            for allow_private in [false, true] {
                assert!(
                    normalize_api_base(raw, allow_private).is_err(),
                    "{raw} passed with allow_private={allow_private}"
                );
            }
        }
        for raw in [
            "https://graph.microsoft.com/v1.0?tenant=example",
            "https://graph.microsoft.com/v1.0#fragment",
        ] {
            assert!(normalize_api_base(raw, false).is_err(), "{raw} passed");
        }
    }

    #[test]
    fn msgraph_debug_redacts_secrets() {
        let config = MsGraphConfig::new("tenant-id", "eyJ-access-token", "state-secret-1").unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("eyJ-access-token"), "{rendered}");
        assert!(!rendered.contains("state-secret-1"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let adapter = MsGraphAdapter::new(config, "pairing-secret-value").unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains("eyJ-access-token"), "{rendered}");
        assert!(!rendered.contains("pairing-secret-value"), "{rendered}");
    }

    #[test]
    fn subscription_token_validation_bounds_and_rejects_xss() {
        let adapter = default_adapter();
        assert_eq!(
            adapter
                .validate_subscription_token("  token-123  ")
                .unwrap(),
            "token-123"
        );
        assert_eq!(
            adapter
                .validate_subscription_token(&"x".repeat(MAX_VALIDATION_TOKEN_CHARS))
                .unwrap()
                .chars()
                .count(),
            MAX_VALIDATION_TOKEN_CHARS
        );

        assert!(adapter.validate_subscription_token("").is_err());
        assert!(adapter.validate_subscription_token("   ").is_err());
        assert!(
            adapter
                .validate_subscription_token(&"x".repeat(MAX_VALIDATION_TOKEN_CHARS + 1))
                .is_err()
        );
        assert!(
            adapter
                .validate_subscription_token("<script>alert(1)</script>")
                .is_err()
        );
        assert!(adapter.validate_subscription_token("a<b").is_err());
        assert!(adapter.validate_subscription_token("a>b").is_err());
        assert!(adapter.validate_subscription_token("a&b").is_err());
        assert!(adapter.validate_subscription_token("a\"b").is_err());
        assert!(adapter.validate_subscription_token("a'b").is_err());
        assert!(adapter.validate_subscription_token("bad\ntoken").is_err());
    }

    #[test]
    fn client_state_uses_constant_time_comparison() {
        let adapter = default_adapter();
        assert!(adapter.verify_client_state("client-state-secret"));
        assert!(!adapter.verify_client_state("client-state-secreT"));
        assert!(!adapter.verify_client_state(""));
        assert!(!adapter.verify_client_state("client-state-secret "));
        assert!(!adapter.verify_client_state("x"));
    }

    #[test]
    fn parse_notifications_require_matching_client_state_on_every_item() {
        let adapter = default_adapter();
        let ok = json!({
            "value": [{
                "clientState": "client-state-secret",
                "tenantId": "11111111-2222-3333-4444-555555555555",
                "resourceData": {
                    "id": "ok-1",
                    "chatId": "19:a@thread.tacv2",
                    "from": { "user": { "id": "user-1" } },
                    "body": { "content": "hello" }
                }
            }]
        });
        assert_eq!(adapter.parse_notification_messages(&ok).unwrap().len(), 1);

        let mixed = json!({
            "value": [
                {
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resourceData": {
                        "chatId": "19:a@x",
                        "from": { "user": { "id": "u" } },
                        "body": { "content": "one" }
                    }
                },
                {
                    "clientState": "attacker-guess",
                    "resourceData": {
                        "chatId": "19:b@x",
                        "from": { "user": { "id": "u" } },
                        "body": { "content": "two" }
                    }
                }
            ]
        });
        let error = adapter.parse_notification_messages(&mixed).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        let missing = json!({
            "value": [{ "resourceData": { "chatId": "19:a@x" } }]
        });
        assert!(adapter.parse_notification_messages(&missing).is_err());
    }

    #[test]
    fn parse_notifications_extract_chat_channel_and_sender() {
        let adapter = default_adapter();
        let payload = json!({
            "value": [
                {
                    "subscriptionId": "sub-1",
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resource": "/chats/19:a@thread.tacv2/messages/1",
                    "resourceData": {
                        "@odata.type": "#Microsoft.Graph.chatMessage",
                        "id": "1",
                        "chatId": "19:a@thread.tacv2",
                        "from": { "user": { "id": "user-1", "displayName": "Ada" } },
                        "body": { "contentType": "text", "content": "hi there" },
                        "createdDateTime": "2026-01-02T03:04:05Z"
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resourceData": {
                        "id": "2",
                        "channelId": "19:channel@thread.tacv2",
                        "from": { "id": "user-2" },
                        "content": "channel text"
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resourceData": { "chatId": "19:c@x" }
                }
            ]
        });

        let messages = adapter.parse_notification_messages(&payload).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].platform, "msgraph");
        assert_eq!(messages[0].channel_id, "19:a@thread.tacv2");
        assert_eq!(messages[0].sender_id, "user-1");
        assert_eq!(messages[0].text, "hi there");
        assert_eq!(
            messages[0].timestamp.format(&Rfc3339).unwrap(),
            "2026-01-02T03:04:05Z"
        );
        assert_eq!(messages[1].channel_id, "19:channel@thread.tacv2");
        assert_eq!(messages[1].sender_id, "user-2");
        assert_eq!(messages[1].text, "channel text");
        assert!(
            adapter
                .parse_notification_messages(&json!({}))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn parse_notifications_skip_missing_or_mismatched_tenant_ids() {
        let adapter = default_adapter();
        let payload = json!({
            "value": [
                {
                    "clientState": "client-state-secret",
                    "tenantId": "99999999-8888-7777-6666-555555555555",
                    "resourceData": {
                        "chatId": "19:wrong@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "wrong tenant" }
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "resourceData": {
                        "chatId": "19:missing@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "missing tenant" }
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenantId": "",
                    "resourceData": {
                        "chatId": "19:empty@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "empty tenant" }
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenant_id": "11111111-2222-3333-4444-555555555555",
                    "resourceData": {
                        "id": "expected-1",
                        "chatId": "19:expected@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "expected tenant" }
                    }
                }
            ]
        });

        let messages = adapter.parse_notification_messages(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].channel_id, "19:expected@thread.tacv2");
        assert_eq!(messages[0].text, "expected tenant");
    }

    #[test]
    fn notification_parser_enforces_item_text_and_event_id_budgets() {
        let adapter = default_adapter();

        let oversized_items: Vec<Value> = (0..=crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS)
            .map(|_| json!({}))
            .collect();
        let oversized_batch = json!({ "value": oversized_items });
        assert!(parse_notifications(&oversized_batch, None).is_empty());
        let error = adapter
            .parse_notification_messages(&oversized_batch)
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Text an agent reads is never dropped for its size: just past the
        // old 64 KiB normalizer cap it now arrives whole, because the
        // agent-readable limit is the tool-result limit.
        let just_over_old_cap = "a".repeat(crate::webhook::MAX_WEBHOOK_TEXT_BYTES + 1);
        let whole_payload = json!({
            "value": [{
                "resourceData": {
                    "id": "text-1",
                    "body": { "content": just_over_old_cap }
                }
            }]
        });
        let messages = parse_notifications(&whole_payload, None);
        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].text.len(),
            crate::webhook::MAX_WEBHOOK_TEXT_BYTES + 1
        );

        // Past the tool-result limit the notification keeps both ends
        // around a visible, counted notice instead of a silent cut.
        let total = crate::webhook::MAX_AGENT_TEXT_CHARS + 5_000;
        let oversized_text = format!("START{}END", "b".repeat(total - 10));
        let text_payload = json!({
            "value": [{
                "resourceData": {
                    "id": "text-1",
                    "body": { "content": oversized_text }
                }
            }]
        });
        let messages = parse_notifications(&text_payload, None);
        assert_eq!(messages.len(), 1);
        let text = &messages[0].text;
        assert!(
            text.chars().count() <= crate::webhook::MAX_AGENT_TEXT_CHARS,
            "{}",
            text.chars().count()
        );
        assert!(text.starts_with("START"), "{text}");
        assert!(text.ends_with("END"), "{text}");
        assert!(
            text.contains("[WEBHOOK PAYLOAD TRUNCATED - ")
                && text.contains(" chars omitted out of "),
            "{text}"
        );

        let oversized_id = "e".repeat(crate::webhook::MAX_WEBHOOK_EVENT_ID_BYTES + 1);
        let id_payload = json!({
            "value": [{
                "resourceData": {
                    "id": oversized_id,
                    "body": { "content": "bounded text" }
                }
            }]
        });
        assert!(parse_notifications(&id_payload, None).is_empty());

        let blank_payload = json!({
            "value": [{
                "resourceData": {
                    "id": "event-1",
                    "body": { "content": "   " }
                }
            }]
        });
        assert!(parse_notifications(&blank_payload, None).is_empty());

        let bounded = json!({
            "value": [{
                "resourceData": {
                    "id": "event-1",
                    "body": { "content": "bounded text" }
                }
            }]
        });
        assert_eq!(parse_notifications(&bounded, None).len(), 1);
    }

    #[test]
    fn pairing_gate_authorizes_senders() {
        let adapter = default_adapter();
        assert!(!adapter.is_authorized("user-1"));
        assert!(adapter.authorize("user-1").is_err());

        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("user-1", &code).unwrap();
        assert!(adapter.is_authorized("user-1"));
        adapter.authorize("user-1").unwrap();

        let msg = InboundMessage::new("msgraph", "19:a@thread.tacv2", "user-1", "hi");
        adapter.authorize_inbound(&msg).unwrap();
        let foreign = InboundMessage::new("whatsapp", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[test]
    fn send_rejects_unsafe_channel_ids() {
        assert!(validate_channel_id("").is_err());
        assert!(validate_channel_id("  ").is_err());
        assert!(validate_channel_id("19:a@x?query=1").is_err());
        assert!(validate_channel_id("19:a@x#frag").is_err());
        assert!(validate_channel_id("has space").is_err());
        assert!(validate_channel_id("../escape").is_err());
        assert!(validate_channel_id("../x").is_err());
        assert!(validate_channel_id("/leading").is_err());
        assert!(validate_channel_id("trailing/").is_err());
        assert!(validate_channel_id(".").is_err());
        assert!(validate_channel_id("users/victim").is_err());
        assert!(validate_channel_id("teams/a/b/c").is_err());
        assert!(validate_channel_id("teams//channels/x").is_err());
        assert!(validate_channel_id("teams/a/channels/x/extra").is_err());
        assert!(validate_channel_id("teams/a/channels/").is_err());
        assert!(validate_channel_id(&"x".repeat(MAX_CHANNEL_ID_CHARS + 1)).is_err());
        assert!(validate_channel_id("19:ok@thread.tacv2").is_ok());
        assert!(validate_channel_id("19:x@thread.tacv2;messageid=123").is_ok());
        assert!(validate_channel_id("teams/tid/channels/19:ok@thread.tacv2").is_ok());
    }

    #[tokio::test]
    async fn send_posts_plain_text_chat_messages() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                "hello teams",
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "POST");
        assert_eq!(calls[0].path, "/chats/19:abc@thread.tacv2/messages");
        assert_eq!(
            calls[0].authorization.as_deref(),
            Some("Bearer graph-access-token")
        );
        // Plain text only: never a contentType that Graph would render as HTML.
        assert_eq!(calls[0].body["body"]["contentType"], "text");
        assert_eq!(calls[0].body["body"]["content"], "hello teams");
    }

    #[tokio::test]
    async fn send_chunks_long_text_and_supports_channel_paths() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "b".repeat(9_500);

        adapter
            .send(OutboundMessage::new(
                "msgraph",
                "teams/tid-1/channels/19:chan@thread.tacv2",
                &text,
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        for call in &calls {
            assert_eq!(
                call.path,
                "/teams/tid-1/channels/19:chan@thread.tacv2/messages"
            );
            assert_eq!(call.body["body"]["contentType"], "text");
        }
        assert_eq!(
            calls[0].body["body"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4_000
        );
        assert_eq!(
            calls[1].body["body"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4_000
        );
        assert_eq!(
            calls[2].body["body"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            1_500
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["body"]["content"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_rejects_oversized_outbound_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        // Four-byte characters keep the chunk count under the cap, so only the
        // byte bound can reject this message.
        let oversized_bytes = "\u{1F600}".repeat(MAX_OUTBOUND_BYTES / 4 + 1);
        assert!(oversized_bytes.len() > MAX_OUTBOUND_BYTES);
        assert!(
            chunk_platform_text(&oversized_bytes, MSGRAPH_MAX_TEXT_CHARS).len()
                <= MAX_OUTBOUND_CHUNKS
        );
        let error = adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                &oversized_bytes,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // One chunk past the cap while still inside the byte bound.
        let too_many_chunks = "b".repeat(MSGRAPH_MAX_TEXT_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(too_many_chunks.len() <= MAX_OUTBOUND_BYTES);
        let error = adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                &too_many_chunks,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        assert!(
            server.captured().is_empty(),
            "rejected messages must never reach the network"
        );
    }

    #[tokio::test]
    async fn send_surfaces_http_errors() {
        let server = MockServer::spawn(StatusCode::UNAUTHORIZED).await;
        let adapter = loopback_adapter(&server);

        let error = adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                "hello",
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("401"), "{error}");
    }

    #[test]
    fn normalize_api_base_sanitizes_credentials_and_query_on_ssrf_errors() {
        for bad_url in [
            "https://user:supersecret@graph.example:badport?token=tok123",
            "https://user:supersecret@/?token=tok123",
            "https://user:supersecret@127.0.0.1:8443/v1?token=tok123",
            "https://:supersecret@127.0.0.1/v1?token=tok123",
        ] {
            let error = normalize_api_base(bad_url, false).unwrap_err().to_string();
            assert!(!error.contains("supersecret"), "{bad_url} -> {error}");
            assert!(!error.contains("tok123"), "{bad_url} -> {error}");
        }
    }
}
