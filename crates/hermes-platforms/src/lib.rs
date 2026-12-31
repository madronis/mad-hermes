//! `hermes-platforms`: production-grade, pure-Rust adapters for extended chat
//! platforms.
//!
//! The crate ships nineteen adapters on top of the shared
//! [`PlatformAdapter`] contract:
//!
//! - [`whatsapp`]: WhatsApp Cloud API (Graph API `v21.0`) with webhook
//!   challenge and `X-Hub-Signature-256` verification, inbound message
//!   parsing, pairing-gated senders, and chunked outbound text delivery;
//! - [`msgraph`]: Microsoft Graph / Teams change notifications with
//!   `clientState` verification, subscription-token validation, and outbound
//!   plain-text chat/channel messages;
//! - [`ntfy`]: self-hosted ntfy notifications with SSRF-validated server URLs,
//!   strictly validated topics, and chunked plain-text publishing;
//! - [`matrix`]: self-hosted Matrix Client-Server `m.room.message` delivery
//!   with strictly validated room ids, SSRF-validated homeserver URLs, chunked
//!   sends under unique transaction ids, and constant-time webhook token auth
//!   with appservice event parsing;
//! - [`mattermost`]: self-hosted Mattermost REST API v4 post delivery with
//!   strictly validated channel ids, SSRF-validated server URLs, optional
//!   thread replies, chunked JSON sends, and constant-time outgoing-webhook
//!   token auth with payload parsing;
//! - [`signal`]: signal-cli REST bridge delivery with validated E.164 and
//!   group targets, optional zeroizing bridge credentials, JSON-RPC/REST
//!   envelope parsing, constant-time webhook auth, and chunked `/v2/send`
//!   requests;
//! - [`google_chat`]: Google Chat API v1 message creation with strict space
//!   and thread resource names, constant-time callback-token verification, and
//!   chunked JSON sends;
//! - [`mod@line`]: LINE Messaging API v2 push/reply delivery with constant-time
//!   `X-Line-Signature` verification, validated user/group/room ids, and
//!   five-message API batches;
//! - [`bluebubbles`]: BlueBubbles REST text delivery with validated chat GUIDs,
//!   constant-time webhook credentials, and redacted password query handling;
//! - [`sms`]: Twilio Messages delivery with strict account/phone validation,
//!   constant-time `X-Twilio-Signature` verification, and chunked form sends;
//! - [`email`]: HTTP email-gateway delivery with header-injection defenses,
//!   constant-time webhook secrets, and optional subject/threading fields;
//! - [`irc`]: RFC 1459/IRCv3 parsing and formatting with strict nick/channel
//!   grammars, byte-bounded `PRIVMSG` splitting, and a validated relay;
//! - [`simplex`]: SimpleX bridge delivery with strict `@contact`/`#group`
//!   targets, command-injection defenses, and `newChatItem` event parsing;
//! - [`dingtalk`]: DingTalk custom robots with timestamped HMAC-SHA256
//!   signatures, replay bounds, and validated conversation identifiers;
//! - [`feishu`]: Feishu / Lark event callbacks with SHA-256 signatures,
//!   AES-256-CBC encrypted payloads, verification-token checks, challenge
//!   handling, and tenant-token sends;
//! - [`wecom`]: WeCom callbacks with pure-Rust SHA-1 `msg_signature`
//!   verification, AES-256-CBC XML envelopes, DOCTYPE-free XML parsing, and
//!   recipient validation;
//! - [`weixin`]: Weixin Official Account callbacks with SHA-1 signatures,
//!   bounded entity-free XML parsing, and custom-message delivery;
//! - [`qq`]: QQ Bot v2 delivery with pure-Rust Ed25519 or HMAC-SHA256
//!   signature verification and opcode 13 validation handling;
//! - [`home_assistant`]: Home Assistant notify and Assist calls with strict
//!   `domain.service` grammar and constant-time webhook secrets.
//!
//! [`delivery`] provides the shared outbound plumbing: UTF-8-boundary-safe
//! text chunking, a bounded idempotent delivery ledger, a media sniffer that
//! rejects executable/HTML polyglot payloads, and outbound marker, profile
//! export, and media-file path safety enforced with
//! [`hermes_security::OutboundSafetyPolicy`].
//!
//! Security invariants (mirroring `hermes-gateway`):
//!
//! - every outbound URL is resolved and validated with
//!   [`SsrfPolicy::resolve_and_validate_url`] and the connection is pinned to
//!   the vetted addresses;
//! - HTTP clients disable redirects so an approved URL cannot bounce a request
//!   into a private address;
//! - bearer tokens and secrets are held in [`zeroize::Zeroizing`] buffers and never
//!   appear in `Debug` output;
//! - webhook token and signature comparisons use
//!   [`Redactor::constant_time_eq`] so they do not leak timing information;
//! - inbound senders are admitted only through a per-platform
//!   [`PairingGate`].
//!
//! [`registry`] is the canonical typed catalog of all twenty-three mounted
//! gateway platforms: transport tiers, capability flags, default runtime and
//! parity status, webhook paths, and required configuration keys.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod adapter;
mod aes_cbc;
/// BlueBubbles Private/REST outbound adapter.
pub mod bluebubbles;
pub mod channel_security_guards;
/// Reconnect-safe manual compression and reply-anchor replay budget parity.
pub mod compress_reconnect_and_reply_anchor_parity;
pub mod delivery;
/// DingTalk custom robot adapter.
pub mod dingtalk;
/// Which mentions a Discord message may ping: one policy for the live client
/// and the REST sender.
pub mod discord;
/// HTTP email-gateway and webhook-ingress adapter.
pub mod email;
/// Feishu / Lark Open Platform adapter.
pub mod feishu;
pub mod fence_chunking;
/// Google Chat API v1 adapter.
pub mod google_chat;
/// Home Assistant notify and Assist adapter.
pub mod home_assistant;
/// IRC protocol parser, formatter, and relay adapter.
pub mod irc;
/// LINE Messaging API v2 adapter.
pub mod line;
pub mod markdown_breaks;
/// Self-hosted Matrix Client-Server outbound adapter.
pub mod matrix;
pub mod matrix_cross_room_resume;
/// Self-hosted Mattermost REST API v4 outbound adapter.
pub mod mattermost;
/// Linear-time Matrix mention pills, Slack rich-block fences, picker search, and legacy DM keys.
pub mod mention_and_rich_blocks;
pub mod msgraph;
/// Self-hosted ntfy notification adapter.
pub mod ntfy;
/// Pairing, update safety, rich-text, compaction, and binary-read parity helpers.
pub mod pairing_telegram_gchat_matrix_and_magic_parity;
/// Shared plain-text Markdown normalization for non-rich transports.
pub mod plain_text;
/// QQ Bot Open API v2 adapter.
pub mod qq;
/// Canonical typed registry of mounted gateway platforms.
pub mod registry;
/// Wave 49D upstream security parity: iteration-summary execution middleware
/// with turn context, MCP repeated-consent refusal and header-parameter scope
/// reading, compaction redaction of quoted message keys and field-name hooks,
/// code-execution withholding of prefixed password variables, catalog
/// external-login opt-out fingerprints, relay refusal of unfronted platform
/// frames, login label display text, gateway `/resume` uniform refusal
/// replies, and Docker idle state.db owner-only modes.
pub mod relay_resume_consent_summary_security_parity;
pub mod rich_links_and_delivery;
/// Credential stores a reply must never attach, and the bare paths it may.
pub mod sandbox_credential_delivery;
/// signal-cli REST bridge adapter.
pub mod signal;
/// SimpleX Chat bridge adapter.
pub mod simplex;
/// Slack manifest curation and exact slash-command routing.
pub mod slack_slash_cap_and_routes;
/// Twilio SMS adapter.
pub mod sms;
/// Telegram rich-message normalization helpers.
pub mod telegram;
pub mod webhook;
/// WeCom (WeChat Work) adapter.
pub mod wecom;
/// Weixin Official Account adapter.
pub mod weixin;
pub mod whatsapp;

use std::fmt;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};
use hermes_security::{PairingGate, Redactor, SsrfPolicy};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;

use crate::adapter::{IntoPairingGate, OutboundMessage};
pub use adapter::{InboundMessage, PlatformAdapter};
pub use bluebubbles::{BlueBubblesAdapter, BlueBubblesConfig};
pub use delivery::{
    DEFAULT_LONG_REPLY_PREVIEW_CHARS, DEFAULT_MAX_INLINE_CHUNKS, DeliveryLedger, DeliveryRecord,
    DeliveryStatus, LONG_REPLY_CONTENT_TYPE, LongReplyPlan, MAX_LEDGER_ENTRIES,
    MAX_LONG_REPLY_BYTES, MediaKind, SafeProfileExportFile, ValidatedOutboundMedia,
    capped_attachment_notice, chunk_platform_text, chunk_platform_text_bytes, delete_spans,
    extract_safe_media_markers_with_policy, filter_safe_media_markers_with_policy, format_bytes,
    media_link_spans, open_safe_profile_export_files, plan_long_reply,
    read_safe_outbound_media_file, read_safe_outbound_media_file_with_secrets,
    sanitize_attachment_field, sanitize_attachment_stem, skipped_attachment_notice,
    sniff_media_kind, validate_media_payload, write_long_reply_attachment,
};
pub use dingtalk::{DingTalkAdapter, DingTalkConfig};
pub use discord::{
    DiscordClarifyAnswer, DiscordGatewayCommand, DiscordHistoryWindow, DiscordInboundPipeline,
    DiscordInboundTurn, DiscordMedia, DiscordMediaEvent, DiscordMediaOrigin, FORWARD_PREFIX,
    InboundMessageInput, MentionFlags, allow_mentions_flags, allowed_mentions_payload,
    borrowed_text, collect_media_by_origin, discord_webhook_payload, embed_text,
    history_backfill_rows, inbound_message_input, is_reply, message_text, quoted_attachments,
    quoted_forward_files, snapshot_attachments, thread_starter_rows,
};
pub use email::{EmailAdapter, EmailConfig, EmailInbound};
pub use feishu::{
    FeishuAdapter, FeishuCallbackReplay, FeishuConfig, FeishuReservedWebhook, FeishuWebhookPayload,
};
pub use google_chat::{GoogleChatAdapter, GoogleChatConfig};
pub use home_assistant::{HomeAssistantAdapter, HomeAssistantConfig};
pub use irc::{IrcAdapter, IrcConfig, IrcMessage};
pub use line::{LineAdapter, LineConfig, LineMessagingTransport};
pub use matrix::{MatrixAdapter, MatrixConfig};
pub use mattermost::{MattermostAdapter, MattermostConfig};
pub use msgraph::{MsGraphAdapter, MsGraphConfig};
pub use ntfy::{NtfyAdapter, NtfyConfig};
pub use plain_text::{
    strip_markdown, strip_markdown_for_irc, strip_markdown_for_line,
    strip_markdown_keeping_link_targets,
};
pub use qq::{QqAdapter, QqCallbackReplay, QqConfig};
pub use registry::{
    MAX_PLATFORM_LOOKUP_BYTES, ParityTier, PlatformCapabilities, PlatformDescriptor,
    PlatformParityTier, PlatformRegistry, PlatformRuntimeStatus, PlatformTransportTier,
};
pub use signal::{SignalAdapter, SignalConfig};
pub use simplex::{SimpleXAdapter, SimpleXConfig};
pub use slack_slash_cap_and_routes::{
    DEFAULT_DEMOTED_SLACK_COMMANDS, HERMES_SLASH_NAME, RetiredSlash, SETUP_HOME_CHANNEL_HINT,
    SLACK_MANIFEST_DESCRIPTION_LIMIT, SLACK_MANIFEST_SLASH_CAP, SLACK_MANIFEST_USAGE_LIMIT,
    SLACK_RESERVED_COMMANDS, SLACK_SLASH_NAME_LIMIT, SlackCommand, SlackManifest,
    SlackPluginCommand, SlackRegistry, SlackRoute, SlackSlashEntry, default_demoted_slack_commands,
    sanitize_slack_name,
};
pub use sms::{SmsAdapter, SmsConfig};
pub use wecom::{WecomAdapter, WecomConfig, WecomEncryptedEnvelope};
pub use weixin::{WeixinAdapter, WeixinCallbackReplay, WeixinConfig};
pub use whatsapp::{WhatsAppAdapter, WhatsAppCloudTransport, WhatsAppConfig};

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maximum number of raw bytes streamed from an upstream error response body.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 8_192;

/// Maximum number of raw bytes read from a successful response to inspect an
/// application-level error envelope.
pub(crate) const MAX_APPLICATION_BODY_BYTES: usize = 64 * 1024;

/// Maximum number of characters of an upstream response body echoed in errors.
pub(crate) const MAX_ERROR_BODY_CHARS: usize = 512;

/// Validate a non-empty, bounded, control-character-free configuration field.
pub(crate) fn validate_identity_field(
    kind: &str,
    value: &str,
    max_chars: usize,
) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if value.chars().count() > max_chars {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {max_chars} characters"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    Ok(())
}

/// Validate platform identity and non-empty addressing for an outbound message.
///
/// Media-unaware platforms reject any nonempty `msg.media` before the adapter
/// performs network I/O, so attachments are never silently dropped.
pub(crate) fn validate_outbound(
    msg: &OutboundMessage,
    expected_platform: &str,
) -> HermesResult<()> {
    if !msg.platform.eq_ignore_ascii_case(expected_platform) {
        return Err(HermesError::Validation(format!(
            "expected platform '{expected_platform}', got '{}'",
            msg.platform
        )));
    }
    if msg.channel_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "outbound message channel id must not be empty".to_owned(),
        ));
    }
    if !msg.media.is_empty() {
        return Err(HermesError::Validation(format!(
            "{expected_platform} does not support outbound media attachments"
        )));
    }
    if msg.text.is_empty() {
        return Err(HermesError::Validation(
            "outbound message text must not be empty".to_owned(),
        ));
    }
    Ok(())
}

/// Shared, cloneable pairing-gate holder used by every adapter in this crate.
#[derive(Clone)]
pub(crate) struct PairingAuth {
    gate: Arc<RwLock<PairingGate>>,
}

impl PairingAuth {
    /// Build shared auth state from a gate or raw pairing secret.
    pub(crate) fn new(pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Ok(Self {
            gate: Arc::new(RwLock::new(pairing.into_pairing_gate()?)),
        })
    }

    /// Authorize a sender on a platform or return a security refusal.
    pub(crate) fn authorize(&self, platform: &str, sender_id: &str) -> HermesResult<()> {
        if self.is_authorized(platform, sender_id) {
            Ok(())
        } else {
            Err(HermesError::Security(format!(
                "sender '{sender_id}' is not paired for platform '{platform}'"
            )))
        }
    }

    /// Whether a sender has completed pairing on a platform.
    pub(crate) fn is_authorized(&self, platform: &str, sender_id: &str) -> bool {
        if sender_id.trim().is_empty() {
            return false;
        }
        self.read_gate().is_authorized(platform, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub(crate) fn issue_code(&self) -> HermesResult<String> {
        self.write_gate().issue_code()
    }

    /// Redeem a pairing code for a sender.
    pub(crate) fn pair(&self, platform: &str, sender_id: &str, code: &str) -> HermesResult<()> {
        self.write_gate().pair(platform, sender_id, code)
    }

    /// Acquire the gate for reading, recovering from lock poisoning.
    fn read_gate(&self) -> RwLockReadGuard<'_, PairingGate> {
        match self.gate.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Acquire the gate for mutation, recovering from lock poisoning.
    fn write_gate(&self) -> RwLockWriteGuard<'_, PairingGate> {
        match self.gate.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl fmt::Debug for PairingAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PairingAuth")
            .finish_non_exhaustive()
    }
}

/// Maximum concurrent blocking DNS lookups across platform transports.
const DNS_LOOKUP_CONCURRENCY: usize = 16;

/// Timeout applied separately to acquiring a DNS lookup slot and awaiting DNS resolution.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Time a built client stays reusable.
///
/// A client carries the trust store and proxy settings read when it was
/// built, so it is rebuilt regularly even when its destination is unchanged.
const PINNED_CLIENT_TTL: Duration = Duration::from_secs(600);

/// Most destinations whose clients are kept.
const PINNED_CLIENT_CACHE_LIMIT: usize = 64;

/// Destination a client is pinned to: the name its addresses were resolved
/// for, and those addresses.
type PinnedClientKey = (Option<String>, Vec<SocketAddr>);

struct PinnedClientEntry {
    key: PinnedClientKey,
    client: reqwest::Client,
    built: Instant,
    used: Instant,
}

/// Clients built for one destination, reused while its pinned addresses and
/// the build settings stay the same.
///
/// Building a client initializes a TLS trust store and a connection pool. A
/// platform that built one for every message paid that cost per send and
/// could never reuse a connection, so clients are kept per destination and
/// handed out as cheap clones. The lock is held only to read or update the
/// list; nothing slow and nothing asynchronous runs under it.
struct PinnedClientCache {
    entries: Mutex<Vec<PinnedClientEntry>>,
}

impl PinnedClientCache {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<PinnedClientEntry>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A client for `key` that is still current, if one was built.
    fn get(&self, key: &PinnedClientKey) -> Option<reqwest::Client> {
        let mut entries = self.lock();
        let now = Instant::now();
        entries.retain(|entry| now.saturating_duration_since(entry.built) < PINNED_CLIENT_TTL);
        let entry = entries.iter_mut().find(|entry| entry.key == *key)?;
        entry.used = now;
        Some(entry.client.clone())
    }

    /// Keep the client built for `key`, replacing an earlier one and evicting
    /// the destination used longest ago when the cache is full.
    fn insert(&self, key: PinnedClientKey, client: reqwest::Client) {
        let mut entries = self.lock();
        let now = Instant::now();
        entries.retain(|entry| {
            now.saturating_duration_since(entry.built) < PINNED_CLIENT_TTL && entry.key != key
        });
        while entries.len() >= PINNED_CLIENT_CACHE_LIMIT {
            let oldest = entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(index, _)| index);
            let Some(oldest) = oldest else {
                break;
            };
            entries.remove(oldest);
        }
        entries.push(PinnedClientEntry {
            key,
            client,
            built: now,
            used: now,
        });
    }

    /// Number of destinations currently kept.
    ///
    /// Only the cache's own bound is checked against it, by tests; production
    /// code reads the list through `get` and `insert`.
    #[cfg(test)]
    fn entry_count(&self) -> usize {
        self.lock().len()
    }
}

static PINNED_CLIENTS: PinnedClientCache = PinnedClientCache {
    entries: Mutex::new(Vec::new()),
};

/// Parse a callback timestamp the way the vendors that sign one in seconds or
/// milliseconds express it.
///
/// The value is decimal digits only, in its canonical spelling: no leading
/// zero, and a millisecond value carries exactly thirteen digits. A timestamp
/// with a leading zero parses to the same instant as its canonical spelling
/// while being a different signed string, which is exactly what a replay built
/// by moving a digit between the timestamp and the nonce depends on.
pub(crate) fn parse_vendor_timestamp_secs(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 13
        || !trimmed.bytes().all(|byte| byte.is_ascii_digit())
        || trimmed.starts_with('0')
    {
        return None;
    }
    let value = trimmed.parse::<i64>().ok()?;
    if trimmed.len() == 13 {
        value.checked_div(1_000)
    } else {
        Some(value)
    }
}

/// Replay digest binding a verified callback to what its signature proves.
///
/// Feishu, WeCom, and Weixin sign the timestamp and the nonce as one
/// undelimited string, so the spelling of the two headers is not evidence:
/// two spellings that concatenate to the same signed string produce the same
/// signature. A replay key built from the headers would therefore admit a
/// captured request re-sent with a digit moved between them. The digest is
/// built instead from
///
/// - the signature exactly as it was verified, in lowercase hex, which every
///   such spelling shares;
/// - the SHA-256 of the payload the signature was computed over, which is the
///   whole body for Feishu and the encrypted value for WeCom and Weixin;
/// - the timestamp as whole seconds, the precision the vendors sign.
///
/// Each part is length-prefixed or fixed in size, so no two inputs can be
/// shifted into producing the same digest.
pub(crate) fn callback_replay_digest(
    signature: &str,
    payload: &[u8],
    timestamp_secs: Option<i64>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"hermes-webhook-replay-v2");
    let signature = signature.trim().to_ascii_lowercase();
    hasher.update(
        u64::try_from(signature.len())
            .unwrap_or(u64::MAX)
            .to_be_bytes(),
    );
    hasher.update(signature.as_bytes());
    hasher.update(Sha256::digest(payload));
    match timestamp_secs {
        Some(seconds) => {
            hasher.update([1]);
            hasher.update(seconds.to_be_bytes());
        }
        None => hasher.update([0]),
    }
    let mut digest = [0_u8; 32];
    digest.copy_from_slice(&hasher.finalize());
    digest
}

/// Build a redirect-disabled, proxy-bypass-immune HTTP client whose DNS answers
/// are pinned to SSRF-vetted addresses, closing the rebinding window between
/// validation and connection.
///
/// A client is reused for as long as a destination keeps resolving to the same
/// addresses and its build is current; otherwise a new one is built for the
/// new pin.
pub(crate) fn pinned_http_client(
    domain: Option<&str>,
    addrs: &[SocketAddr],
) -> HermesResult<reqwest::Client> {
    let key: PinnedClientKey = (domain.map(str::to_owned), addrs.to_vec());
    if let Some(client) = PINNED_CLIENTS.get(&key) {
        return Ok(client);
    }
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(30));
    if let Some(domain) = domain {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    let client = builder.build().map_err(|error| {
        HermesError::Provider(format!(
            "failed to build pinned platform HTTP client: {}",
            error.without_url()
        ))
    })?;
    PINNED_CLIENTS.insert(key, client.clone());
    Ok(client)
}

/// Resolve, validate, and pin the destination of an outbound URL under a bounded
/// concurrency semaphore and timeout.
pub(crate) async fn resolve_and_validate(
    target: &str,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let owned = target.to_owned();
    let permit = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire())
        .await
        .map_err(|_| HermesError::Timeout("timed out waiting for a DNS lookup slot".to_owned()))?
        .map_err(|error| HermesError::Protocol(format!("DNS lookup semaphore failed: {error}")))?;
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&owned, allow_private)
            .map_err(|error| sanitize_url_error(error, &owned))
    });
    tokio::time::timeout(DNS_LOOKUP_TIMEOUT, handle)
        .await
        .map_err(|_| HermesError::Timeout("DNS lookup timed out".to_owned()))?
        .map_err(|error| HermesError::Protocol(format!("DNS resolution task failed: {error}")))?
}

fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    let mut sanitized = message.to_owned();
    if !raw_url.is_empty() {
        let trimmed = raw_url.trim();
        let parsed = Url::parse(trimmed).ok();
        let replacement = parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() {
                    return "[REDACTED_URL]".to_owned();
                }
                match url.host_str() {
                    Some(host) => match url.port() {
                        Some(port) => format!("{}://{host}:{port}", url.scheme()),
                        None => format!("{}://{host}", url.scheme()),
                    },
                    None => "[REDACTED_URL]".to_owned(),
                }
            },
        );
        sanitized = sanitized.replace(raw_url, &replacement);
        if trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, "[REDACTED]");
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, "[REDACTED]");
            }
            if !url.username().is_empty() || url.password().is_some() {
                let authority = match url.password() {
                    Some(password) => format!("{}:{password}@", url.username()),
                    None => format!("{}@", url.username()),
                };
                sanitized = sanitized.replace(&authority, "");
                if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                    sanitized = sanitized.replace(password, "[REDACTED]");
                }
            }
        }
    }
    Redactor::redact_text(&sanitized, None)
}

pub(crate) fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(sanitize_url_message(&message, raw_url))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(sanitize_url_message(&message, raw_url))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_url_message(&message, raw_url))
        }
        HermesError::Tool(message) => HermesError::Tool(sanitize_url_message(&message, raw_url)),
        other => other,
    }
}

/// Read at most `max_bytes` from an HTTP error response using streaming chunks
/// so an oversized upstream error payload cannot cause unbounded allocation.
async fn read_error_body_bounded(mut response: reqwest::Response, max_bytes: usize) -> String {
    let mut bytes = Vec::new();
    while bytes.len() < max_bytes {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                let remaining = max_bytes.saturating_sub(bytes.len());
                let take = chunk.len().min(remaining);
                bytes.extend_from_slice(&chunk[..take]);
                if bytes.len() >= max_bytes {
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Extract a non-zero integer application error code from a JSON response body.
///
/// Empty, non-JSON, and non-object bodies yield `None`, so 2xx responses
/// without an application envelope remain successful. A present integer field
/// that is nonzero always yields `Some`, so callers fail closed.
pub fn application_error_code(body: &str, field: &str) -> Option<i64> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(body)
        .ok()?
        .get(field)
        .and_then(Value::as_i64)
        .filter(|code| *code != 0)
}

/// Strip terminal escape sequences, invisible formatting characters, and
/// control characters from an upstream error preview.
///
/// Complete ANSI/ECMA-48 CSI, OSC, DCS, SOS, PM, APC, and ESC sequences are
/// removed as units, so a secret split by terminal control bytes is recovered
/// before callers replace configured credentials. Carriage returns, line
/// feeds, and tabs collapse to one space; remaining C0/C1 controls and
/// invisible/bidi formatting characters are dropped. Callers apply the shared
/// [`MAX_ERROR_BODY_CHARS`] cap after secret replacement so a configured
/// credential can never be truncated in place.
pub(crate) fn strip_error_control_sequences(raw: &str) -> String {
    let mut normalized = String::with_capacity(raw.len());
    let mut characters = raw.chars().peekable();
    let mut pending_space = false;

    while let Some(character) = characters.next() {
        match character {
            '\u{1b}' => consume_escape_sequence(&mut characters),
            '\u{9b}' => consume_csi_sequence(&mut characters),
            '\u{9d}' => consume_escape_string_sequence(&mut characters),
            '\u{90}' | '\u{98}' | '\u{9e}' | '\u{9f}' => {
                consume_escape_string_sequence(&mut characters);
            }
            '\t' | '\n' | '\r' => pending_space = true,
            '\u{0}'..='\u{1f}' | '\u{7f}' | '\u{80}'..='\u{9f}' => {}
            _ if is_invisible_format_char(character) => {}
            _ => {
                if pending_space {
                    pending_space = false;
                    if !normalized.is_empty() && !normalized.ends_with(' ') {
                        normalized.push(' ');
                    }
                }
                normalized.push(character);
            }
        }
    }
    normalized
}

/// Consume one ESC-initiated sequence after its leading `ESC` character.
fn consume_escape_sequence(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    match characters.peek().copied() {
        Some('[') => {
            characters.next();
            consume_csi_sequence(characters);
        }
        Some(']' | 'P' | 'X' | '^' | '_') => {
            characters.next();
            consume_escape_string_sequence(characters);
        }
        Some('(' | ')' | '*' | '+' | '-' | '.' | '/' | '#' | '%') => {
            characters.next();
            characters.next();
        }
        Some(next) if ('\u{20}'..='\u{2f}').contains(&next) => {
            while characters
                .peek()
                .is_some_and(|next| ('\u{20}'..='\u{2f}').contains(next))
            {
                characters.next();
            }
            if let Some(&next) = characters.peek()
                && ('\u{30}'..='\u{7e}').contains(&next)
            {
                characters.next();
            }
        }
        Some(next) if ('\u{30}'..='\u{7e}').contains(&next) => {
            characters.next();
        }
        Some(_) | None => {}
    }
}

/// Consume the parameter/intermediate/final bytes of a CSI sequence.
fn consume_csi_sequence(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while characters
        .peek()
        .is_some_and(|next| matches!(*next, '\u{30}'..='\u{3f}' | '\u{20}'..='\u{2f}'))
    {
        characters.next();
    }
    if let Some(&next) = characters.peek()
        && ('\u{40}'..='\u{7e}').contains(&next)
    {
        characters.next();
    }
}

/// Consume an OSC/DCS/SOS/PM/APC string through BEL, ST, or C1 ST.
fn consume_escape_string_sequence(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(character) = characters.next() {
        if matches!(character, '\u{7}' | '\u{9c}') {
            break;
        }
        if character == '\u{1b}' && characters.peek() == Some(&'\\') {
            characters.next();
            break;
        }
    }
}

/// Whether a character is an invisible or bidirectional formatting control.
fn is_invisible_format_char(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{115f}'
            | '\u{1160}'
            | '\u{17b4}'
            | '\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0000}'..='\u{e007f}'
            | '\u{e0100}'..='\u{e01ef}'
    )
}

/// Scrub secrets and any echoed `bearer_token` from an upstream error string
/// before bounding it to [`MAX_ERROR_BODY_CHARS`].
pub(crate) fn scrub_error_preview(raw: &str, bearer_token: &str) -> String {
    let normalized = strip_error_control_sequences(raw);
    let stripped = if bearer_token.is_empty() {
        normalized
    } else {
        normalized.replace(bearer_token, "[REDACTED]")
    };
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(MAX_ERROR_BODY_CHARS).collect()
}

/// Render a server URL as `scheme://host[:port]path` for `Debug` output,
/// dropping any userinfo, query, or fragment that could leak credentials.
pub(crate) fn scrub_url_for_debug(raw: &str) -> String {
    let Ok(url) = Url::parse(raw) else {
        return "[REDACTED_URL]".to_owned();
    };
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return "[REDACTED_URL]".to_owned();
    };
    let port = match url.port() {
        Some(port) => format!(":{port}"),
        None => String::new(),
    };
    format!("{}://{host}{port}{}", url.scheme(), url.path())
}

/// POST a JSON payload with a bearer token, translating transport and HTTP
/// failures into bounded, secret-redacted provider errors without echoing
/// credential-bearing URLs or tokens.
pub(crate) async fn post_bearer_json<B: Serialize>(
    client: &reqwest::Client,
    url: &str,
    bearer_token: &str,
    payload: &B,
    operation: &str,
) -> HermesResult<()> {
    let response = client
        .post(url)
        .bearer_auth(bearer_token)
        .json(payload)
        .send()
        .await
        .map_err(|error| {
            let detail = scrub_error_preview(&error.without_url().to_string(), bearer_token);
            HermesError::Provider(format!("{operation} transport failure: {detail}"))
        })?;

    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
    let preview = scrub_error_preview(&body, bearer_token);
    Err(HermesError::Provider(format!(
        "{operation} returned HTTP {status}: {preview}"
    )))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
pub(crate) mod testutil {
    //! Shared test helpers: a capturing Axum mock HTTP server.

    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::header::AUTHORIZATION;
    use axum::http::{HeaderMap, Method, StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    /// One captured HTTP request made by an adapter under test.
    #[derive(Debug, Clone)]
    pub(crate) struct CapturedRequest {
        /// HTTP method as text (for example `POST`).
        pub(crate) method: String,
        /// Request path (for example `/1234567890/messages`).
        pub(crate) path: String,
        /// Raw query string, when present.
        pub(crate) query: Option<String>,
        /// Raw `Authorization` header, when present.
        pub(crate) authorization: Option<String>,
        /// Request body parsed as JSON (`Null` when not valid JSON).
        pub(crate) body: Value,
    }

    /// Local Axum server that records every POST it receives.
    pub(crate) struct MockServer {
        /// Bound loopback address of the server.
        pub(crate) address: SocketAddr,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
        _task: JoinHandle<()>,
    }

    impl MockServer {
        /// Spawn a mock server on a random loopback port that always answers
        /// with `status` and an empty body.
        pub(crate) async fn spawn(status: StatusCode) -> Self {
            Self::spawn_with_body(status, "").await
        }

        /// Spawn a mock server on a random loopback port that always answers
        /// with `status` and the supplied response body.
        pub(crate) async fn spawn_with_body(status: StatusCode, body: impl Into<String>) -> Self {
            let response_body = body.into();
            let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let requests_for_handler = requests.clone();
            let body_for_handler = response_body.clone();
            let app = Router::new().route(
                "/{*path}",
                post(
                    move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
                        let requests = requests_for_handler.clone();
                        let response_body = body_for_handler.clone();
                        async move {
                            let parsed =
                                serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
                            requests
                                .lock()
                                .expect("mock request log is not poisoned")
                                .push(CapturedRequest {
                                    method: method.to_string(),
                                    path: uri.path().to_owned(),
                                    query: uri.query().map(str::to_owned),
                                    authorization: headers
                                        .get(AUTHORIZATION)
                                        .and_then(|value| value.to_str().ok())
                                        .map(str::to_owned),
                                    body: parsed,
                                });
                            (status, response_body)
                        }
                    },
                ),
            );
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("mock server binds a loopback port");
            let address = listener
                .local_addr()
                .expect("mock server reports its address");
            let task = tokio::spawn(async move {
                axum::serve(listener, app)
                    .await
                    .expect("mock server serves until the test ends");
            });
            Self {
                address,
                requests,
                _task: task,
            }
        }

        /// Snapshot of every request captured so far.
        pub(crate) fn captured(&self) -> Vec<CapturedRequest> {
            self.requests
                .lock()
                .expect("mock request log is not poisoned")
                .clone()
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::post;
    use serde_json::json;
    use tokio::net::TcpListener;

    use super::*;

    #[test]
    fn pinned_clients_are_kept_per_destination_within_a_bound() {
        let cache = PinnedClientCache {
            entries: Mutex::new(Vec::new()),
        };
        let key: PinnedClientKey = (Some("platform.example.invalid".to_owned()), Vec::new());
        assert!(cache.get(&key).is_none());
        cache.insert(key.clone(), pinned_http_client(None, &[]).unwrap());
        assert!(cache.get(&key).is_some());

        // A destination is its name and its addresses: a change in either is
        // a different destination with no client yet.
        let other_port: SocketAddr = ([127, 0, 0, 1], 9).into();
        assert!(cache.get(&(key.0.clone(), vec![other_port])).is_none());
        assert!(cache.get(&(None, Vec::new())).is_none());
        // Rebuilding for the same destination replaces the earlier client.
        cache.insert(key.clone(), pinned_http_client(None, &[]).unwrap());
        assert_eq!(cache.entry_count(), 1);

        let overflow = u16::try_from(PINNED_CLIENT_CACHE_LIMIT + 2).unwrap_or(u16::MAX);
        for port in 1..=overflow {
            let destination = (None, vec![SocketAddr::from(([127, 0, 0, 1], port))]);
            cache.insert(destination, pinned_http_client(None, &[]).unwrap());
        }
        assert_eq!(cache.entry_count(), PINNED_CLIENT_CACHE_LIMIT);
        // The destination used longest ago makes room.
        assert!(cache.get(&key).is_none());
        let newest = (None, vec![SocketAddr::from(([127, 0, 0, 1], overflow))]);
        assert!(cache.get(&newest).is_some());
    }

    #[tokio::test]
    async fn post_bearer_json_bounds_and_redacts_error_bodies() {
        let bearer = format!("{}-custom-{}-{}", "wa", "bearer", "placeholder");
        let api_key = format!("{}-proj_{}{}", "sk", "1234567890", "abcdefghijklmnop");
        let password_value = format!("{}_{}", "top-secret", "placeholder");
        let huge_tail = "Z".repeat(65_536);
        let response_body = format!(
            "upstream rejected token {bearer} and key {api_key} with \"password\": \"{password_value}\" {huge_tail}"
        );

        let body_for_route = response_body.clone();
        let app = Router::new().route(
            "/fail",
            post(move || {
                let payload = body_for_route.clone();
                async move { (StatusCode::BAD_GATEWAY, payload) }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = pinned_http_client(None, &[addr]).unwrap();
        let url = format!("http://{addr}/fail");
        let err = post_bearer_json(
            &client,
            &url,
            &bearer,
            &json!({"msg": "hi"}),
            "platform test",
        )
        .await
        .unwrap_err();

        let msg = err.to_string();
        assert!(matches!(err, HermesError::Provider(_)), "{msg}");
        assert!(msg.contains("502"), "{msg}");
        assert!(!msg.contains(&bearer), "bearer token leaked: {msg}");
        assert!(!msg.contains(&api_key), "API key leaked: {msg}");
        assert!(
            !msg.contains(&password_value),
            "password field leaked: {msg}"
        );
        assert!(
            msg.contains("[REDACTED]"),
            "expected redaction marker: {msg}"
        );
        assert!(
            msg.chars().count() <= MAX_ERROR_BODY_CHARS + 128,
            "error body not bounded: len={}",
            msg.chars().count()
        );
    }

    #[tokio::test]
    async fn resolve_and_validate_sanitizes_credentials_and_query() {
        let raw = "https://user:pw_plat_secret@10.0.0.5/hook?token=tok_plat_88#frag";
        let err = resolve_and_validate(raw, false)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("pw_plat_secret"), "{err}");
        assert!(!err.contains("tok_plat_88"), "{err}");
        assert!(!err.contains("user:"), "{err}");
        assert!(!err.contains("frag"), "{err}");
    }

    #[test]
    fn error_previews_strip_terminal_sequences_before_secret_redaction() {
        let secret = "prefixSuffix";
        assert_eq!(
            strip_error_control_sequences("prefix\u{1b}[31mSuffix"),
            secret
        );
        let preview = scrub_error_preview("prefix\u{1b}[31mSuffix", secret);
        assert!(!preview.contains(secret), "{preview}");
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert!(!preview.chars().any(char::is_control), "{preview}");

        let normalized = strip_error_control_sequences(
            "one\r\ntwo\tthree\u{1b}[2J\u{1b}]0;title\u{7}\u{202e}four\u{200b}five",
        );
        assert_eq!(normalized, "one two threefourfive");
        assert!(!normalized.chars().any(char::is_control), "{normalized:?}");
        assert!(!normalized.contains('\u{202e}'), "{normalized:?}");
        assert!(!normalized.contains('\u{200b}'), "{normalized:?}");
        assert_eq!(strip_error_control_sequences("\u{1b}7a\u{1b}8"), "a");
        assert_eq!(strip_error_control_sequences("a\u{9b}31mb"), "ab");

        let bounded = scrub_error_preview(&"x".repeat(2_000), secret);
        assert_eq!(bounded.chars().count(), MAX_ERROR_BODY_CHARS);
    }

    #[test]
    fn validate_outbound_rejects_media_on_every_media_unaware_platform() {
        let platforms = [
            "whatsapp",
            "msgraph",
            "mattermost",
            "ntfy",
            "matrix",
            "signal",
            "google_chat",
            "line",
            "bluebubbles",
            "sms",
            "email",
            "irc",
            "simplex",
            "dingtalk",
            "feishu",
            "wecom",
            "weixin",
            "qq",
            "home_assistant",
        ];
        assert_eq!(platforms.len(), 19);
        for platform in platforms {
            assert!(
                validate_outbound(
                    &OutboundMessage::new(platform, "channel-1", "summary text"),
                    platform,
                )
                .is_ok(),
                "{platform}: valid text rejected"
            );
            let mut text_and_media = OutboundMessage::new(platform, "channel-1", "summary text");
            text_and_media
                .media
                .push("https://example.com/chart.png".to_owned());
            let mut media_only = OutboundMessage::new(platform, "channel-1", "");
            media_only.media.push("/tmp/secret-chart.png".to_owned());
            for message in [text_and_media, media_only] {
                let error = validate_outbound(&message, platform).unwrap_err();
                let rendered = error.to_string();
                assert!(
                    matches!(error, HermesError::Validation(_)),
                    "{platform}: {rendered}"
                );
                assert!(
                    rendered.contains("does not support outbound media attachments"),
                    "{platform}: {rendered}"
                );
            }
        }
    }
}
