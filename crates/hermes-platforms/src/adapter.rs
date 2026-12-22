//! Shared message and transport contracts for chat-platform adapters.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use hermes_core::HermesResult;
use hermes_security::{
    OutboundSafetyPolicy, PairingGate, SsrfPolicy, is_sensitive_home_credential_path,
};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;

/// A message received from a chat platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboundMessage {
    /// Source platform label (`telegram`, `discord`, `slack`, `webhook`, ...).
    pub platform: String,
    /// Platform-specific channel, chat, or conversation identifier.
    pub channel_id: String,
    /// Platform-specific sender identifier checked by the pairing gate.
    pub sender_id: String,
    /// Message text.
    pub text: String,
    /// Time at which the platform accepted or observed the message.
    #[serde(with = "time::serde::rfc3339")]
    pub timestamp: OffsetDateTime,
}

impl InboundMessage {
    /// Construct an inbound message stamped with the current UTC time.
    pub fn new(
        platform: impl Into<String>,
        channel_id: impl Into<String>,
        sender_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            platform: platform.into(),
            channel_id: channel_id.into(),
            sender_id: sender_id.into(),
            text: text.into(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }
}

/// A message to deliver to a chat platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboundMessage {
    /// Destination platform label.
    pub platform: String,
    /// Platform-specific channel, chat, or conversation identifier.
    pub channel_id: String,
    /// Message text.
    pub text: String,
    /// Validated outbound media attachment paths or URLs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<String>,
}

/// Validated outbound message plus the number of omitted media markers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboundMessageExtraction {
    /// Message containing only accepted attachments.
    pub message: OutboundMessage,
    /// Malformed, policy-blocked, non-UTF-8, or over-cap media markers.
    pub dropped_media_count: usize,
}

/// Extract reply media without losing track of refused or over-cap markers.
#[must_use]
pub fn extract_reply_media_with_dropped_count(
    platform: impl Into<String>,
    channel_id: impl Into<String>,
    text: &str,
    policy: &OutboundSafetyPolicy,
    home: Option<&Path>,
) -> OutboundMessageExtraction {
    let (cleaned, markers, mut dropped_media_count) =
        crate::delivery::extract_media_markers_with_dropped_count(text);
    let mut media = Vec::new();
    let mut seen_local_paths = BTreeSet::new();
    for candidate in markers {
        if is_blocked_media_marker(&candidate, home) {
            dropped_media_count = dropped_media_count.saturating_add(1);
            continue;
        }
        if is_http_media_target(&candidate) {
            if media.len() >= crate::delivery::MAX_MEDIA_ATTACHMENTS {
                dropped_media_count = dropped_media_count.saturating_add(1);
            } else {
                media.push(candidate);
            }
            continue;
        }
        let expanded = expand_home_relative_media_path(&candidate, home);
        let canonical_path = expanded.and_then(|path| policy.check_outbound_upload(&path).ok());
        let canonical_str = canonical_path.and_then(|path| path.to_str().map(str::to_owned));
        let Some(canonical_str) = canonical_str else {
            dropped_media_count = dropped_media_count.saturating_add(1);
            continue;
        };
        if !seen_local_paths.insert(canonical_str.clone()) {
            continue;
        }
        if media.len() >= crate::delivery::MAX_MEDIA_ATTACHMENTS {
            dropped_media_count = dropped_media_count.saturating_add(1);
        } else {
            media.push(canonical_str);
        }
    }
    OutboundMessageExtraction {
        message: OutboundMessage {
            platform: platform.into(),
            channel_id: channel_id.into(),
            text: cleaned,
            media,
        },
        dropped_media_count,
    }
}

impl OutboundMessage {
    /// Construct an outbound message.
    pub fn new(
        platform: impl Into<String>,
        channel_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            platform: platform.into(),
            channel_id: channel_id.into(),
            text: text.into(),
            media: Vec::new(),
        }
    }

    /// Build an outbound message from reply text while stripping `MEDIA:`
    /// markers and retaining only policy-approved attachments.
    #[must_use]
    pub fn from_reply_text_safe(
        platform: impl Into<String>,
        channel_id: impl Into<String>,
        text: &str,
        policy: &OutboundSafetyPolicy,
        home: Option<&Path>,
    ) -> Self {
        extract_reply_media_with_dropped_count(platform, channel_id, text, policy, home).message
    }
}

fn is_blocked_media_marker(marker: &str, home: Option<&Path>) -> bool {
    if marker != marker.trim() || marker.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return true;
    }
    if is_http_media_target(marker) {
        return SsrfPolicy::validate_url(marker, false).is_err();
    }
    if has_disallowed_uri_scheme(marker) {
        return true;
    }
    is_sensitive_home_credential_path(Path::new(marker), home)
}

fn is_http_media_target(target: &str) -> bool {
    let bytes = target.as_bytes();
    (bytes.len() >= 7 && bytes[..7].eq_ignore_ascii_case(b"http://"))
        || (bytes.len() >= 8 && bytes[..8].eq_ignore_ascii_case(b"https://"))
}

fn expand_home_relative_media_path(candidate: &str, home: Option<&Path>) -> Option<PathBuf> {
    match (candidate.strip_prefix("~/"), home) {
        (Some(relative), Some(home)) => Some(home.join(relative)),
        (Some(_), None) => None,
        (None, _) => Some(PathBuf::from(candidate)),
    }
}

fn has_disallowed_uri_scheme(marker: &str) -> bool {
    let Some((scheme, rest)) = marker.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    if !chars.next().is_some_and(|ch| ch.is_ascii_alphabetic()) {
        return false;
    }
    if !chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.')) {
        return false;
    }
    if scheme.len() == 1 && rest.starts_with(['/', '\\']) {
        return false;
    }
    true
}

/// Asynchronous transport implemented by every chat platform.
#[async_trait::async_trait]
pub trait PlatformAdapter: Send + Sync {
    /// Stable lowercase platform label.
    fn platform(&self) -> &str;
    /// Deliver one already-split outbound message.
    async fn send(&self, msg: OutboundMessage) -> HermesResult<()>;
}

/// Conversion into a validated [`PairingGate`].
pub trait IntoPairingGate {
    /// Consume the value and produce a pairing gate.
    fn into_pairing_gate(self) -> HermesResult<PairingGate>;
}

impl IntoPairingGate for PairingGate {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        Ok(self)
    }
}

impl IntoPairingGate for Vec<u8> {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self)
    }
}

impl IntoPairingGate for String {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.into_bytes())
    }
}

impl IntoPairingGate for &str {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.as_bytes().to_vec())
    }
}

impl IntoPairingGate for &String {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.as_bytes().to_vec())
    }
}

impl IntoPairingGate for &[u8] {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.to_vec())
    }
}

impl<const N: usize> IntoPairingGate for &[u8; N] {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.to_vec())
    }
}

/// Maximum tolerated future clock skew between a platform record timestamp
/// and the local wall clock, in milliseconds.
///
/// A record stamped further than this ceiling into the future is treated as
/// poisoned: it is refused for dispatch and can never advance a poll cursor,
/// so one forged message cannot jump a cursor past future legitimate messages.
pub const MAX_RECORD_FUTURE_SKEW_MILLIS: i64 = 600_000;

/// Whether a Unix-millisecond record timestamp is sane against `now`.
///
/// Timestamps further than [`MAX_RECORD_FUTURE_SKEW_MILLIS`] ahead of the local
/// wall clock are rejected so poisoned records cannot advance a poll cursor.
#[must_use]
pub fn record_timestamp_within_future_skew(timestamp_millis: i64, now: OffsetDateTime) -> bool {
    let ceiling = now
        .unix_timestamp()
        .saturating_mul(1_000)
        .saturating_add(MAX_RECORD_FUTURE_SKEW_MILLIS);
    timestamp_millis <= ceiling
}
